"""Cycle 110 regression tests: permanent 429/400 quota fast-fail, transient 429 retry preservation, OpenRouterJevJudge offline key guard, and JevWireJudge id=0 list responses."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from pairsort.backends.base import BackendUnavailable, Choice
from pairsort.backends.jev import DecisionsJudge, JevWireJudge
from pairsort.backends.openrouter import OpenRouterJevJudge, OpenRouterJudge
from pairsort.backends.providers import AnthropicJudge, GeminiJudge, OpenAICompatJudge


def _choice() -> dict[str, Choice]:
    return {"q": Choice("Better?", {"A": "one", "B": "two"})}


def test_quota_exhausted_429_and_anthropic_400_fail_fast_without_retrying(monkeypatch):
    # Ensure sleep would never even be reached on permanent billing errors.
    monkeypatch.setattr("pairsort.backends._http.time.sleep", lambda s: (_ for _ in ()).throw(AssertionError("should not retry")))

    # 1) OpenAICompatJudge HTTP 429 insufficient_quota -> BackendUnavailable in 1 call.
    oa_calls = {"n": 0}

    def oa_transport(req: httpx.Request) -> httpx.Response:
        oa_calls["n"] += 1
        return httpx.Response(
            429,
            json={"error": {"message": "You have no credits remaining.", "type": "insufficient_quota"}},
        )

    oa = OpenAICompatJudge(model="gpt-4o-mini", base_url="https://example.test/v1/chat/completions", api_key="k", max_retries=5)
    oa._client = httpx.Client(transport=httpx.MockTransport(oa_transport))
    with pytest.raises(BackendUnavailable, match="quota exhausted"):
        oa.system_one("s", _choice())
    assert oa_calls["n"] == 1
    oa.close()

    # 2) OpenAICompatJudge HTTP 200 JSON error envelope with insufficient_quota -> BackendUnavailable in 1 call.
    oa2_calls = {"n": 0}

    def oa2_transport(req: httpx.Request) -> httpx.Response:
        oa2_calls["n"] += 1
        return httpx.Response(200, json={"error": {"code": 429, "message": "exceeded your current quota"}})

    oa2 = OpenAICompatJudge(model="gpt-4o-mini", base_url="https://example.test/v1/chat/completions", api_key="k", max_retries=5)
    oa2._client = httpx.Client(transport=httpx.MockTransport(oa2_transport))
    with pytest.raises(BackendUnavailable, match="quota exhausted"):
        oa2.system_one("s", _choice())
    assert oa2_calls["n"] == 1
    oa2.close()

    # 3) AnthropicJudge HTTP 400 "Your credit balance is too low" -> BackendUnavailable in 1 call.
    an_calls = {"n": 0}

    def an_transport(req: httpx.Request) -> httpx.Response:
        an_calls["n"] += 1
        return httpx.Response(
            400,
            json={"type": "error", "error": {"type": "invalid_request_error", "message": "Your credit balance is too low to access the Anthropic API."}},
        )

    an = AnthropicJudge(api_key="k", base_url="https://example.test/v1/messages", max_retries=5)
    an._client = httpx.Client(transport=httpx.MockTransport(an_transport))
    with pytest.raises(BackendUnavailable, match="HTTP 400"):
        an.system_one("s", _choice())
    assert an_calls["n"] == 1
    an.close()

    # 4) GeminiJudge HTTP 429 insufficient_quota -> BackendUnavailable in 1 call.
    gm_calls = {"n": 0}

    def gm_transport(req: httpx.Request) -> httpx.Response:
        gm_calls["n"] += 1
        return httpx.Response(429, json={"error": {"code": 429, "message": "You have exceeded your current quota."}})

    gm = GeminiJudge(api_key="k", base_url="https://example.test/v1beta/models", max_retries=5)
    gm._client = httpx.Client(transport=httpx.MockTransport(gm_transport))
    with pytest.raises(BackendUnavailable, match="quota exhausted"):
        gm.system_one("s", _choice())
    assert gm_calls["n"] == 1
    gm.close()

    # 5) JevWireJudge / DecisionsJudge HTTP 429 insufficient_quota -> BackendUnavailable in 1 call.
    jv_calls = {"n": 0}

    def jv_transport(req: httpx.Request) -> httpx.Response:
        jv_calls["n"] += 1
        return httpx.Response(429, json={"error": {"type": "insufficient_quota", "message": "Out of credits"}})

    jv = DecisionsJudge(base_url="https://example.test", model="gpt-6-luna", api_key="k", max_retries=5)
    jv._client = httpx.Client(transport=httpx.MockTransport(jv_transport))
    with pytest.raises(BackendUnavailable, match="quota exhausted"):
        jv.system_one("s", _choice())
    assert jv_calls["n"] == 1
    jv.close()


def test_transient_429_rate_limit_still_retries_and_recovers(monkeypatch):
    monkeypatch.setattr("pairsort.backends._http.time.sleep", lambda s: None)
    calls = {"n": 0}

    def transport(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "0"},
                json={"error": {"type": "rate_limit_exceeded", "message": "Rate limit reached for requests per minute."}},
            )
        return httpx.Response(
            200,
            json={"answers": {"q": {"type": "choice", "choice": "A", "probabilities": {"A": 0.85, "B": 0.15}}}},
        )

    jv = JevWireJudge(base_url="https://example.test", model="jev", api_key="k", max_retries=3)
    jv._client = httpx.Client(transport=httpx.MockTransport(transport))
    res = jv.system_one("s", _choice())
    assert calls["n"] == 2
    assert res["q"]["A"] == pytest.approx(0.85)
    jv.close()


def test_openrouter_jev_offline_missing_key_guard_and_provider_validation(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    # Must fail offline without touching _http / _ahttp.
    j = OpenRouterJevJudge(api_key=None, cache_dir=None)
    j._http = lambda: (_ for _ in ()).throw(AssertionError("should not open HTTP client without key"))  # type: ignore[method-assign]
    j._ahttp = lambda: (_ for _ in ()).throw(AssertionError("should not open async HTTP client without key"))  # type: ignore[method-assign]

    with pytest.raises(BackendUnavailable, match="OPENROUTER_API_KEY"):
        j.system_one("s", _choice())
    with pytest.raises(BackendUnavailable, match="OPENROUTER_API_KEY"):
        asyncio.run(j.asystem_one("s", _choice()))

    with pytest.raises(TypeError, match="provider"):
        OpenRouterJudge(api_key="k", provider="together")  # type: ignore[arg-type]


def test_jev_wire_list_response_preserves_falsy_zero_id():
    def transport(req: httpx.Request) -> httpx.Response:
        # Deliberately reversed order so positional fallback would return wrong answer if id=0 were treated as falsy.
        return httpx.Response(
            200,
            json={
                "decisions": [
                    {"id": "1", "probabilities": {"A": 0.1, "B": 0.9}},
                    {"id": 0, "probabilities": {"A": 0.8, "B": 0.2}},
                ]
            },
        )

    jv = DecisionsJudge(base_url="https://example.test", model="gpt-6-luna", api_key="k")
    jv._client = httpx.Client(transport=httpx.MockTransport(transport))
    out = jv.system_one(
        "s",
        {
            "0": Choice("Q0?", {"A": "a", "B": "b"}),
            "1": Choice("Q1?", {"A": "a", "B": "b"}),
        },
    )
    assert out["0"]["A"] == pytest.approx(0.8)
    assert out["1"]["B"] == pytest.approx(0.9)
    jv.close()
