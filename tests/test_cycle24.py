"""Cycle 24 regression tests: signed-weight explain/table/markdown, Fastino cache_id,
non-JSON HTTP error resilience, Cloudflare Workers AI Clef judge, overflow-safe eval,
and chunked HTTP body reading in pairsort serve."""

from __future__ import annotations

import asyncio
import io
import warnings
from email.message import Message

import httpx
import numpy as np
import pytest

import pairsort
from pairsort.api import resolve_default_judge
from pairsort.backends import (
    CloudflareClefJudge,
    FastinoJudge,
    OpenAICompatJudge,
    TypeSafeJevJudge,
    make_backend,
)
from pairsort.backends.base import BackendUnavailable, Choice
from pairsort.eval import sampled_outcomes
from pairsort.serve import _BodyTooLarge, _read_request_body


def test_explain_aligns_negative_and_weighted_dimensions():
    """explain(item) must flip negative-weight dims and weight by |w| so W-L record matches the ranking."""
    items = ["cheap_good", "expensive_bad"]
    # Quality prefers cheap_good (0.9 vs 0.1); cost asks "Which costs MORE?" so expensive_bad wins cost (0.95 vs 0.05).
    def judge(q, a, b):
        if "cost" in q.lower():
            return 0.05 if a == "cheap_good" else 0.95
        return 0.90 if a == "cheap_good" else 0.10

    res = pairsort.sort(
        items,
        {"quality": ("Which has higher quality?", 3.0), "cost": ("Which costs more?", -1.0)},
        judge=judge,
        cache=False,
    )
    assert res.sorted[0] == "cheap_good"
    exp_win = res.explain(0)  # cheap_good
    exp_lose = res.explain(1)  # expensive_bad

    # cheap_good won on quality (0.90, w=3) AND effectively won on -cost (1 - 0.05 = 0.95, w=1) -> weighted avg 0.9125
    assert exp_win["record"]["wins"] == 1
    assert exp_win["record"]["losses"] == 0
    assert exp_win["strongest_wins"][0]["p_observed"] == pytest.approx(0.9125, abs=1e-3)
    # Raw per_dim retains actual judge probabilities for auditability
    assert exp_win["strongest_wins"][0]["per_dim"]["cost"] == pytest.approx(0.05, abs=1e-3)

    # expensive_bad lost on quality (0.10, w=3) and lost on -cost (1 - 0.95 = 0.05, w=1) -> 0.0875
    assert exp_lose["record"]["wins"] == 0
    assert exp_lose["record"]["losses"] == 1
    assert exp_lose["toughest_losses"][0]["p_observed"] == pytest.approx(0.0875, abs=1e-3)


def test_table_and_markdown_show_negative_weight_sign():
    """Negative-weight dimension headers must display a minus sign in both table() and markdown()."""
    def judge(q, a, b):
        return 0.8 if a < b else 0.2

    res_even = pairsort.sort(
        ["alpha", "beta"],
        {"quality": ("Better?", 1.0), "cost": ("Costlier?", -1.0)},
        judge=judge,
        cache=False,
    )
    tbl_even = res_even.table(width=40)
    md_even = res_even.markdown()
    assert "-cost" in tbl_even.splitlines()[0]
    assert "| -cost |" in md_even.splitlines()[0]

    res_uneven = pairsort.sort(
        ["alpha", "beta"],
        {"quality": ("Better?", 3.0), "cost": ("Costlier?", -1.0)},
        judge=judge,
        cache=False,
    )
    tbl_uneven = res_uneven.table(width=40)
    md_uneven = res_uneven.markdown()
    assert "-25%" in tbl_uneven.splitlines()[0]
    assert "cost (-25%)" in md_uneven.splitlines()[0]


def test_sampled_outcomes_overflow_safe():
    """sampled_outcomes must not emit RuntimeWarning on large latent differences."""
    lat = np.array([[1000.0, -1000.0], [-1000.0, 1000.0], [0.0, 0.0]], dtype=float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Y = sampled_outcomes(lat, seed=42)
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert Y.shape == (2, 3, 3)
    assert bool(Y[0, 0, 1]) is True
    assert bool(Y[0, 1, 0]) is False
    assert bool(Y[1, 0, 1]) is False
    assert bool(Y[1, 1, 0]) is True


def test_fastino_cache_id_does_not_collide_with_typesafe():
    """FastinoJudge.cache_id must use the fastino: namespace, not jev-wire:."""
    fst = FastinoJudge(model="shared-alias", api_key="k1")
    ts = TypeSafeJevJudge(model="shared-alias", api_key="k2")
    assert fst.cache_id == "fastino:shared-alias"
    assert ts.cache_id == "jev-wire:shared-alias"
    assert fst.cache_id != ts.cache_id


def test_openai_compat_non_json_4xx_fails_fast_and_auto_falls_back(monkeypatch):
    """Non-JSON 413 fails immediately (1 call, 0 retries); non-JSON 400 on logprobs falls back to verbal."""
    calls_413 = []

    def transport_413(request: httpx.Request) -> httpx.Response:
        calls_413.append(request)
        return httpx.Response(413, text="<html>413 Request Entity Too Large</html>")

    j_413 = OpenAICompatJudge(
        model="demo", base_url="https://example.test/v1", api_key="k", mode="verbal", max_retries=4, cache_dir=None
    )
    j_413._client = httpx.Client(transport=httpx.MockTransport(transport_413))
    with pytest.raises(RuntimeError, match="HTTP 413"):
        j_413.system_one("ctx", {"q": Choice("Better?", {"A": "x", "B": "y"})})
    assert len(calls_413) == 1  # failed fast without retrying 4 times
    j_413.close()

    # Plain-text 400 rejecting logprobs must trigger immediate verbal fallback in mode="auto"
    calls_fb = []

    def transport_fb(request: httpx.Request) -> httpx.Response:
        calls_fb.append(request)
        if len(calls_fb) == 1:
            return httpx.Response(400, text="plain text error: logprobs unsupported")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"A": 0.8, "B": 0.2}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    j_fb = OpenAICompatJudge(
        model="demo", base_url="https://example.test/v1", api_key="k", mode="auto", max_retries=4, cache_dir=None
    )
    j_fb._client = httpx.Client(transport=httpx.MockTransport(transport_fb))
    ans = j_fb.system_one("ctx", {"q": Choice("Better?", {"A": "x", "B": "y"})})
    assert ans["q"]["A"] == pytest.approx(0.8, abs=1e-3)
    assert len(calls_fb) == 2
    assert j_fb._logprobs_ok is False
    j_fb.close()


def test_cloudflare_clef_judge_sync_async_and_auto_detect(monkeypatch):
    """CloudflareClefJudge speaks Workers AI /ai/run/@cf/cloudflare/clef-* and unwraps result envelope."""
    seen: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json as _json

        seen.append((str(request.url), _json.loads(request.content.decode("utf-8"))))
        return httpx.Response(
            200,
            json={
                "result": {
                    "model": "clef-flash",
                    "answers": {
                        "q1": {
                            "type": "choice",
                            "choice": "A",
                            "confidence": 0.9,
                            "probabilities": {"A": 0.88, "B": 0.12},
                        }
                    },
                    "usage": {"input_tokens": 42, "output_tokens": 0},
                },
                "success": True,
                "errors": [],
                "messages": [],
            },
        )

    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-test-123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok-secret")

    j = make_backend("clef-flash", cache_dir=None)
    assert isinstance(j, CloudflareClefJudge)
    assert j.model == "@cf/cloudflare/clef-flash"
    assert j.cache_id == "cloudflare:@cf/cloudflare/clef-flash"
    assert j.available() is True
    j._client = httpx.Client(transport=httpx.MockTransport(handler))
    res = j.system_one("state text", {"q1": Choice("Better?", {"A": "foo", "B": "bar"})})
    assert res["q1"]["A"] == pytest.approx(0.88, abs=1e-4)
    assert seen[0][0].endswith("/accounts/acct-test-123/ai/run/@cf/cloudflare/clef-flash")
    assert seen[0][1]["model"] == "clef-flash"
    assert j.usage.input_tokens == 42
    j.close()

    # Async path + success=False error handling
    async def run_async():
        ja = CloudflareClefJudge(model="clef-omni", account_id="acct-9", api_key="tok", cache_dir=None)
        ja._aclient = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        ja._aclient_loop = asyncio.get_running_loop()
        out = await ja.asystem_one("s", {"q1": Choice("Better?", {"A": "foo", "B": "bar"})})
        await ja.aclose()
        return out

    ares = asyncio.run(run_async())
    assert ares["q1"]["A"] == pytest.approx(0.88, abs=1e-4)

    # Error envelope (success: false)
    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"success": False, "errors": [{"code": 7000, "message": "bad model"}]})

    je = CloudflareClefJudge(model="clef", account_id="a", api_key="t", cache_dir=None)
    je._client = httpx.Client(transport=httpx.MockTransport(err_handler))
    with pytest.raises(RuntimeError, match="bad model"):
        je.system_one("s", {"q1": Choice("Better?", {"A": "foo", "B": "bar"})})
    je.close()

    # Auto-selection prefers Cloudflare native decision model over generic OpenAI/Anthropic when no OpenRouter key
    for k in ("PAIRSORT_JUDGE", "PAIRSORT_BACKEND", "OPENROUTER_API_KEY", "TYPESAFE_API_KEY", "FASTINO_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    spec, src = resolve_default_judge()
    assert spec == "cloudflare"
    assert src == "CLOUDFLARE_ACCOUNT_ID+CLOUDFLARE_API_TOKEN"

    # Missing creds raises BackendUnavailable
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    jm = CloudflareClefJudge(cache_dir=None)
    assert jm.available() is False
    with pytest.raises(BackendUnavailable, match="CLOUDFLARE_ACCOUNT_ID"):
        jm.system_one("s", {"q1": Choice("Better?", {"A": "foo", "B": "bar"})})


def test_serve_read_request_body_chunked_and_bounded():
    """_read_request_body decodes Transfer-Encoding: chunked and enforces max_body_bytes."""
    hdr = Message()
    hdr["Transfer-Encoding"] = "chunked"
    raw_stream = io.BytesIO(b"5;ext=1\r\n{\"a\":\r\n4\r\n123}\r\n0\r\nX-Trailer: ok\r\n\r\n")
    body = _read_request_body(raw_stream, hdr, max_body_bytes=1024)
    assert body == b'{"a":123}'

    # Enforces size cap on chunked bodies
    raw_big = io.BytesIO(b"a\r\n0123456789\r\n0\r\n\r\n")
    with pytest.raises(_BodyTooLarge):
        _read_request_body(raw_big, hdr, max_body_bytes=5)
