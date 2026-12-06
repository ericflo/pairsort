"""Cycle 136 tests: JevWireJudge HTTP-200 error envelopes (retry & failover), opaque list decision IDs, DecisionsJudge normalization & suffix-only base_url guards."""

from __future__ import annotations

import httpx
import pytest

from pairsort.backends.base import BackendUnavailable, Choice
from pairsort.backends.jev import DecisionsJudge, JevWireJudge, _EndpointUnsupported
from pairsort.backends.mock import SyntheticJudge
from pairsort.backends.openrouter import FallbackJudge, OpenRouterJevJudge
from pairsort.serve import handle_decisions


def test_jev_http_200_error_envelopes_retry_failover_and_surface_message(monkeypatch) -> None:
    monkeypatch.setattr("pairsort.backends._http.time.sleep", lambda s: None)

    # 1. Transient HTTP-200 429 retries and succeeds on next attempt
    calls = {"n": 0}

    def _retry_transport(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, json={"error": {"code": 429, "message": "Rate limited"}})
        return httpx.Response(200, json={"answers": {"q1": {"probabilities": {"A": 0.8, "B": 0.2}}}})

    j = JevWireJudge("https://example.test", model="jev-test", max_retries=3, cache_dir=None)
    j._client = httpx.Client(transport=httpx.MockTransport(_retry_transport))
    res = j.system_one("state", {"q1": Choice("better?", {"A": "x", "B": "y"})})
    assert calls["n"] == 2
    assert res["q1"]["A"] == pytest.approx(0.8)
    assert j.usage.requests == 1

    # 2. Permanent HTTP-200 402 raises BackendUnavailable and triggers FallbackJudge failover
    def _unavail_transport(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": {"code": 402, "message": "Insufficient credits"}})

    or_jev = OpenRouterJevJudge(api_key="test-key", max_retries=3, cache_dir=None)
    or_jev._client = httpx.Client(transport=httpx.MockTransport(_unavail_transport))
    fb_judge = SyntheticJudge({"a": 2.0, "b": 0.0}, seed=0)
    warned: list[str] = []
    fb = FallbackJudge(or_jev, fb_judge, warn=warned.append)
    ans = fb.system_one(
        {"objective": "pick", "items": {"a": "good", "b": "bad"}},
        {"q1": Choice("better?", {"A": "the item at `items.a`", "B": "the item at `items.b`"})},
    )
    assert fb.active is fb_judge
    assert any("Insufficient credits" in w for w in warned)
    assert ans["q1"]["A"] > 0.5

    # 3. HTTP-200 404 (not missing model) raises _EndpointUnsupported
    r404 = httpx.Response(200, json={"error": {"code": 404, "message": "Route not found"}})
    with pytest.raises(_EndpointUnsupported):
        j._handle_jev_response(r404, {}, 0)

    # 4. Uncoded HTTP-200 {"error": {"message": ...}} preserves provider message
    r_err = httpx.Response(200, json={"error": {"message": "custom schema violation"}})
    with pytest.raises(RuntimeError, match="custom schema violation"):
        j._handle_jev_response(r_err, {}, 0)


def test_decisions_list_response_handles_opaque_server_ids_and_serve_precedence() -> None:
    qs = {
        "q_first": Choice("which?", {"A": "a1", "B": "b1"}),
        "q_second": Choice("which?", {"A": "a2", "B": "b2"}),
    }

    # Case A: opaque "id" alongside explicit "question_id" (out of order)
    def _transport_qid(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "decisions": [
                    {"id": "dec_999", "question_id": "q_second", "probabilities": {"A": 0.2, "B": 0.8}},
                    {"id": "dec_888", "question_id": "q_first", "probabilities": {"A": 0.9, "B": 0.1}},
                ]
            },
        )

    dj = DecisionsJudge("https://example.test", model="gpt-6-luna", question_format=" LIST ", cache_dir=None)
    assert dj.question_format == "list"
    dj._client = httpx.Client(transport=httpx.MockTransport(_transport_qid))
    out_qid = dj.system_one("ctx", qs)
    assert out_qid["q_first"]["A"] == pytest.approx(0.9)
    assert out_qid["q_second"]["A"] == pytest.approx(0.2)

    # Case B: opaque "id" only, aligned positionally with request questions
    def _transport_pos(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "decisions": [
                    {"id": "dec_001", "probabilities": {"A": 0.75, "B": 0.25}},
                    {"id": "dec_002", "probabilities": {"A": 0.35, "B": 0.65}},
                ]
            },
        )

    dj2 = DecisionsJudge("https://example.test", model="gpt-6-luna", cache_dir=None)
    dj2._client = httpx.Client(transport=httpx.MockTransport(_transport_pos))
    out_pos = dj2.system_one("ctx", qs)
    assert out_pos["q_first"]["A"] == pytest.approx(0.75)
    assert out_pos["q_second"]["A"] == pytest.approx(0.35)

    # serve.handle_decisions prefers explicit question_id / key over generic id
    sj = SyntheticJudge({"a": 2.0, "b": 0.0}, seed=0)
    resp = handle_decisions(
        sj,
        {
            "input": "ctx",
            "questions": [
                {"id": "opaque_1", "question_id": "clarity", "instructions": "better?", "criteria": {"A": "[a]", "B": "[b]"}},
                {"id": "opaque_2", "key": "style", "instructions": "better?", "criteria": {"A": "[a]", "B": "[b]"}},
            ],
        },
    )
    assert set(resp["results"]) == {"clarity", "style"}


def test_jev_and_decisions_reject_suffix_only_base_url_and_bad_question_format() -> None:
    with pytest.raises(ValueError, match="host/root URL"):
        JevWireJudge("/v1/systemone")
    with pytest.raises(ValueError, match="host/root URL"):
        JevWireJudge("/v1")
    with pytest.raises(ValueError, match="host/root URL"):
        DecisionsJudge("/v1/decisions")
    with pytest.raises(ValueError, match="question_format"):
        DecisionsJudge("https://example.test", question_format=123)  # type: ignore[arg-type]
