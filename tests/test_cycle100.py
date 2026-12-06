"""Cycle 100 regression tests: per-question logprobs rescue without poisoning _logprobs_ok,
Gemini/OpenAI HTTP 400 invalid-key BackendUnavailable classification, env/URL suffix hygiene,
FallbackJudge lock-free warning callback, and providers.py input validation."""

from __future__ import annotations

import asyncio
import json
import math

import httpx
import pytest

from pairsort.backends.base import BackendUnavailable, Choice, JudgeBackend
from pairsort.backends.jev import _strip_v1_suffix
from pairsort.backends.openrouter import FallbackJudge, OpenRouterJevJudge
from pairsort.backends.providers import AnthropicJudge, GeminiJudge, OpenAICompatJudge, estimate_token_cost


def test_openai_compat_transient_off_label_rescues_without_poisoning_logprobs() -> None:
    """Once logprobs is verified working, one noisy off-label pair rescues via verbal without disabling logprobs."""
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if body.get("logprobs"):
            user_msg = body["messages"][-1]["content"]
            if "NOISY" in user_msg:
                # Server still returns top_logprobs, just off-label token on this one prompt.
                return httpx.Response(
                    200,
                    json={
                        "choices": [{
                            "message": {"content": "Option"},
                            "logprobs": {
                                "content": [{
                                    "token": "Option",
                                    "logprob": -0.05,
                                    "top_logprobs": [{"token": "Option", "logprob": -0.05}],
                                }]
                            },
                        }],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 1},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "choices": [{
                        "message": {"content": "A"},
                        "logprobs": {
                            "content": [{
                                "token": "A",
                                "logprob": math.log(0.8),
                                "top_logprobs": [
                                    {"token": "A", "logprob": math.log(0.8)},
                                    {"token": "B", "logprob": math.log(0.2)},
                                ],
                            }]
                        },
                    }],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"A": 0.7, "B": 0.3}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 10},
            },
        )

    j = OpenAICompatJudge("gpt-4o-mini", api_key="sk-test", provider_name="openai", cache_dir=None)
    j._client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        r1 = j.system_one("s1", {"q": Choice("Which?", {"A": "good", "B": "bad"})})["q"]
        assert r1["A"] == pytest.approx(0.8, abs=1e-3)
        assert j._logprobs_ok is True

        # Single off-label pair falls back to verbal, but keeps _logprobs_ok True!
        r2 = j.system_one("s2", {"q": Choice("NOISY?", {"A": "good", "B": "bad"})})["q"]
        assert r2["A"] == pytest.approx(0.7, abs=1e-3)
        assert j._logprobs_ok is True

        # Subsequent pair resumes fast 1-token logprobs directly (1 HTTP call, not verbal).
        n_before = len(calls)
        r3 = j.system_one("s3", {"q": Choice("Which?", {"A": "x", "B": "y"})})["q"]
        assert r3["A"] == pytest.approx(0.8, abs=1e-3)
        assert len(calls) == n_before + 1
        assert calls[-1].get("logprobs") is True
    finally:
        j.close()

    # Async parity + verify stripped logprobs DOES still permanently flip _logprobs_ok to False
    async def _run_async() -> None:
        ja = OpenAICompatJudge("gpt-4o-mini", base_url="https://example.test/v1", api_key="sk-test", provider_name="openai", cache_dir=None)
        ac1 = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        ja._ahttp = lambda: ac1  # type: ignore[method-assign]
        try:
            await ja.asystem_one("s1", {"q": Choice("Which?", {"A": "good", "B": "bad"})})
            assert ja._logprobs_ok is True
            r_noisy = (await ja.asystem_one("s2", {"q": Choice("NOISY?", {"A": "good", "B": "bad"})}))["q"]
            assert r_noisy["A"] == pytest.approx(0.7, abs=1e-3)
            assert ja._logprobs_ok is True
        finally:
            await ac1.aclose()

        def stripped_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if body.get("logprobs"):
                return httpx.Response(200, json={"choices": [{"message": {"content": "A"}, "logprobs": None}]})
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"A": 0.6, "B": 0.4}'}}]})

        js = OpenAICompatJudge("gpt-4o-mini", base_url="https://example.test/v1", api_key="sk-test", provider_name="openai", cache_dir=None)
        js._logprobs_ok = True
        ac2 = httpx.AsyncClient(transport=httpx.MockTransport(stripped_handler))
        js._ahttp = lambda: ac2  # type: ignore[method-assign]
        try:
            res = (await js.asystem_one("s", {"q": Choice("Which?", {"A": "a", "B": "b"})}))["q"]
            assert res["A"] == pytest.approx(0.6, abs=1e-3)
            assert js._logprobs_ok is False
        finally:
            await ac2.aclose()

    asyncio.run(_run_async())


def test_gemini_transient_off_label_and_http_400_invalid_key_raises_backend_unavailable() -> None:
    """Gemini HTTP 400 API_KEY_INVALID raises BackendUnavailable immediately without a doomed verbal retry."""
    bad_calls = 0

    def bad_key_handler(request: httpx.Request) -> httpx.Response:
        nonlocal bad_calls
        bad_calls += 1
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": 400,
                    "message": "API key not valid. Please pass a valid API key.",
                    "status": "INVALID_ARGUMENT",
                    "details": [{"reason": "API_KEY_INVALID"}],
                }
            },
        )

    g_bad = GeminiJudge(model="gemini-2.5-flash-lite", api_key="bad-key", cache_dir=None)
    g_bad._client = httpx.Client(transport=httpx.MockTransport(bad_key_handler))
    try:
        with pytest.raises(BackendUnavailable, match="API key not valid"):
            g_bad.system_one("s", {"q": Choice("Which?", {"A": "a", "B": "b"})})
        assert bad_calls == 1
        assert g_bad._logprobs_ok is None  # did not misclassify auth failure as logprobs unsupported
    finally:
        g_bad.close()

    # OpenAI-compat HTTP 400 invalid_api_key also raises BackendUnavailable in 1 call
    o_calls = 0

    def oai_bad_key(request: httpx.Request) -> httpx.Response:
        nonlocal o_calls
        o_calls += 1
        return httpx.Response(400, json={"error": {"message": "Incorrect API key provided"}})

    o_bad = OpenAICompatJudge("gpt-4o-mini", api_key="bad", provider_name="openai", cache_dir=None)
    o_bad._client = httpx.Client(transport=httpx.MockTransport(oai_bad_key))
    try:
        with pytest.raises(BackendUnavailable, match="Incorrect API key"):
            o_bad.system_one("s", {"q": Choice("Which?", {"A": "a", "B": "b"})})
        assert o_calls == 1
    finally:
        o_bad.close()

    # Gemini proven logprobs survives one transient off-label pair without poisoning _logprobs_ok
    g_calls: list[dict] = []

    def g_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        g_calls.append(body)
        if body.get("generationConfig", {}).get("responseLogprobs"):
            prompt = body["contents"][0]["parts"][0]["text"]
            if "NOISY" in prompt:
                return httpx.Response(
                    200,
                    json={
                        "candidates": [{
                            "logprobsResult": {
                                "chosenCandidates": [{"token": "Option", "logProbability": -0.05}],
                                "topCandidates": [{"candidates": [{"token": "Option", "logProbability": -0.05}]}],
                            }
                        }]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "candidates": [{
                        "logprobsResult": {
                            "chosenCandidates": [{"token": "A", "logProbability": math.log(0.75)}],
                            "topCandidates": [{
                                "candidates": [
                                    {"token": "A", "logProbability": math.log(0.75)},
                                    {"token": "B", "logProbability": math.log(0.25)},
                                ]
                            }],
                        }
                    }]
                },
            )
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": '{"A": 0.65, "B": 0.35}'}]}}]},
        )

    g = GeminiJudge(model="gemini-2.5-flash-lite", api_key="k", cache_dir=None)
    g._client = httpx.Client(transport=httpx.MockTransport(g_handler))
    try:
        r1 = g.system_one("s1", {"q": Choice("Which?", {"A": "a", "B": "b"})})["q"]
        assert r1["A"] == pytest.approx(0.75, abs=1e-3)
        assert g._logprobs_ok is True

        r2 = g.system_one("s2", {"q": Choice("NOISY?", {"A": "a", "B": "b"})})["q"]
        assert r2["A"] == pytest.approx(0.65, abs=1e-3)
        assert g._logprobs_ok is True

        n_before = len(g_calls)
        r3 = g.system_one("s3", {"q": Choice("Which?", {"A": "x", "B": "y"})})["q"]
        assert r3["A"] == pytest.approx(0.75, abs=1e-3)
        assert len(g_calls) == n_before + 1
        assert g_calls[-1]["generationConfig"].get("responseLogprobs") is True
    finally:
        g.close()


def test_openrouter_surface_url_normalization_fallback_reentrancy_and_provider_guards(monkeypatch) -> None:
    monkeypatch.setenv("PAIRSORT_JEV_SURFACE", "   ")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/alpha/decisions/")
    j = OpenRouterJevJudge(api_key="sk-or-test")
    assert j.surface == "decisions"
    assert j.base_url == "https://openrouter.ai/api"
    assert _strip_v1_suffix("https://proxy.test/chat/completions/") == "https://proxy.test"

    monkeypatch.setenv("PAIRSORT_JEV_SURFACE", "  SystemOne  ")
    j2 = OpenRouterJevJudge(api_key="sk-or-test")
    assert j2.surface == "systemone"

    # Re-entrant warn callback on FallbackJudge does not deadlock
    class _FailPrimary(JudgeBackend):
        name = "fail-prim"
        def _answer(self, state, questions):
            raise BackendUnavailable("down")

    class _OkFallback(JudgeBackend):
        name = "ok-fb"
        def _answer(self, state, questions):
            return {k: {o: 1.0 / len(q.options) for o in q.options} for k, q in questions.items()}

    seen: list[str] = []
    fb_holder: list[FallbackJudge] = []

    def reentrant_warn(reason: str) -> None:
        seen.append(reason)
        # Re-entering _trigger_fallback while warning must not deadlock!
        fb_holder[0]._trigger_fallback("nested")

    fb = FallbackJudge(_FailPrimary(), _OkFallback(), warn=reentrant_warn)  # type: ignore[arg-type]
    fb_holder.append(fb)
    out = fb.system_one("s", {"q": Choice("?", {"A": "a", "B": "b"})})
    assert out["q"]["A"] == pytest.approx(0.5)
    assert seen == ["down"]

    # Provider input validation guards
    with pytest.raises(ValueError, match="model must be"):
        OpenAICompatJudge("   ", api_key="k")
    with pytest.raises(ValueError, match="base_url must be"):
        OpenAICompatJudge("m", base_url="   ", api_key="k")
    with pytest.raises(ValueError, match="prompt_cache must be a boolean"):
        AnthropicJudge(api_key="k", prompt_cache="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="input_tokens must be finite"):
        estimate_token_cost(float("nan"), 10, input_usd_per_1m=1.0, output_usd_per_1m=1.0)  # type: ignore[arg-type]
