"""Cycle 147 tests: strict http(s) URL validation in JevWireJudge/DecisionsJudge/VLLMJudge/CloudflareClefJudge,
skip-cache on corrupt empty Jev answers, Cloudflare success=false auth/quota BackendUnavailable, and np.int64 parity."""

from __future__ import annotations

import httpx
import numpy as np
import pytest

from pairsort.backends import (
    BackendUnavailable,
    Choice,
    CloudflareClefJudge,
    DecisionsJudge,
    FallbackJudge,
    JevWireJudge,
    VLLMJudge,
)
from pairsort.backends.jev import parse_answer_checked


def test_jev_decisions_cloudflare_and_vllm_strict_url_validation_and_np_int() -> None:
    for bad in ("not-a-url", "ftp://host.local", "/v1", "/v1/systemone"):
        with pytest.raises(ValueError, match="host/root URL"):
            JevWireJudge(bad)
    for bad in ("bad-host", "ftp://host.local/v1", "/v1/decisions"):
        with pytest.raises(ValueError, match="host/root URL"):
            DecisionsJudge(bad)
    with pytest.raises(ValueError, match="host/root URL"):
        CloudflareClefJudge(api_key="k", account_id="acct", base_url="/accounts")
    for bad in ("/v1", "/v1/systemone", "ftp://127.0.0.1:8000"):
        with pytest.raises(ValueError, match="host/root URL"):
            VLLMJudge(base_url=bad)

    j = JevWireJudge("https://example.test", max_questions_per_request=np.int64(32))  # type: ignore[arg-type]
    try:
        assert j.max_questions_per_request == 32 and type(j.max_questions_per_request) is int
    finally:
        j.close()

    with pytest.raises(ValueError, match="max_questions_per_request"):
        JevWireJudge("https://example.test", max_questions_per_request=None)  # type: ignore[arg-type]


def test_jev_wire_corrupt_empty_answer_skips_disk_cache_while_valid_tie_caches(tmp_path) -> None:
    _, ok_empty = parse_answer_checked({}, {"A": None, "B": None})
    assert ok_empty is False
    _, ok_bad_choice = parse_answer_checked({"choice": "Z"}, {"A": None, "B": None})
    assert ok_bad_choice is False
    dist_tie, ok_tie = parse_answer_checked({"probabilities": {"A": 0.5, "B": 0.5}}, {"A": None, "B": None})
    assert ok_tie is True and dist_tie["A"] == pytest.approx(0.5)

    calls = {"n": 0}

    def _transport(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            # Corrupt/empty answer object on HTTP 200 -> 50/50 fallback MUST NOT be cached.
            return httpx.Response(200, json={"answers": {"q1": {}}})
        return httpx.Response(200, json={"answers": {"q1": {"probabilities": {"A": 0.85, "B": 0.15}}}})

    q = Choice("Which?", {"A": "alpha", "B": "beta"})
    j = JevWireJudge("https://example.test", model="jev-test", cache_dir=tmp_path)
    j._client = httpx.Client(transport=httpx.MockTransport(_transport))
    try:
        r1 = j.system_one("ctx", {"q1": q})
        assert r1["q1"]["A"] == pytest.approx(0.5, abs=1e-3)
        assert calls["n"] == 1
        # Call 2 must miss cache (since corrupt empty response was NOT cached) and fetch real answer!
        r2 = j.system_one("ctx", {"q1": q})
        assert calls["n"] == 2 and r2["q1"]["A"] == pytest.approx(0.85, abs=1e-3)
        # Call 3 hits cache cleanly.
        r3 = j.system_one("ctx", {"q1": q})
        assert calls["n"] == 2 and r3["q1"]["A"] == pytest.approx(0.85, abs=1e-3)
    finally:
        j.close()


def test_cloudflare_success_false_auth_and_quota_envelopes_raise_backend_unavailable() -> None:
    cf = CloudflareClefJudge(api_key="tok", account_id="acct123", cache_dir=None)
    q = {"q1": Choice("Which?", {"A": "a", "B": "b"})}
    try:
        with pytest.raises(BackendUnavailable, match="Authentication error"):
            cf._record_and_parse(
                {"success": False, "errors": [{"code": 10000, "message": "Authentication error"}]}, q
            )
        with pytest.raises(BackendUnavailable, match="insufficient credits"):
            cf._record_and_parse(
                {"success": False, "errors": [{"code": 9000, "message": "insufficient credits"}]}, q
            )
        with pytest.raises(RuntimeError, match="inference failed") as ei:
            cf._record_and_parse(
                {"success": False, "errors": [{"code": 5000, "message": "inference failed"}]}, q
            )
        assert not isinstance(ei.value, BackendUnavailable)

        # Verify FallbackJudge fails over automatically on Cloudflare auth success=false!
        cf._client = httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200, json={"success": False, "errors": [{"code": 10000, "message": "Authentication error"}]}
                )
            )
        )
        from pairsort.api import FunctionJudge

        fb = FallbackJudge(cf, FunctionJudge(lambda qu, a, b: 0.75, cache_dir=None))  # type: ignore[arg-type]
        out = fb.system_one("ctx", q)
        assert out["q1"]["A"] == pytest.approx(0.75, abs=1e-3)
        assert fb.active is fb.fallback
    finally:
        cf.close()
