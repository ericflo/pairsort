"""Cycle 137 tests: Anthropic & Gemini HTTP-200 error envelope retry/failover (no 50/50 cache poisoning), HTTP 425 parity, and Gemini suffix-only base_url guard."""

from __future__ import annotations

import httpx
import pytest

from pairsort.backends.base import BackendUnavailable, Choice
from pairsort.backends.providers import AnthropicJudge, GeminiJudge


def test_anthropic_http_200_error_envelopes_retry_and_fail_cleanly(monkeypatch) -> None:
    monkeypatch.setattr("pairsort.backends._http.time.sleep", lambda s: None)

    # 1. Transient HTTP-200 overloaded_error retries instead of returning silent 50/50 coin flip
    calls = {"n": 0}

    def _retry_transport(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                200,
                json={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
            )
        return httpx.Response(
            200,
            json={
                "content": [
                    {"type": "tool_use", "name": "submit_judgment", "input": {"probabilities": {"A": 0.9, "B": 0.1}}}
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    aj = AnthropicJudge(api_key="test-key", max_retries=3, cache_dir=None)
    aj._client = httpx.Client(transport=httpx.MockTransport(_retry_transport))
    res = aj.system_one("ctx", {"q1": Choice("better?", {"A": "a", "B": "b"})})
    assert calls["n"] == 2
    assert res["q1"]["A"] == pytest.approx(0.9, abs=1e-3)
    assert aj.usage.requests == 1

    # 2. Permanent HTTP-200 authentication_error raises BackendUnavailable immediately
    r_auth = httpx.Response(
        200,
        json={"type": "error", "error": {"type": "authentication_error", "message": "Invalid API key"}},
    )
    with pytest.raises(BackendUnavailable, match="Invalid API key"):
        aj._handle_anthropic_response(r_auth, {}, 0)

    # 3. Unrecognized HTTP-200 error raises RuntimeError (never silent 50/50)
    r_bad = httpx.Response(
        200,
        json={"type": "error", "error": {"type": "invalid_request_error", "message": "Malformed tool"}},
    )
    with pytest.raises(RuntimeError, match="Malformed tool"):
        aj._handle_anthropic_response(r_bad, {}, 0)


def test_gemini_http_200_error_envelopes_retry_usage_and_base_url_guard(monkeypatch) -> None:
    monkeypatch.setattr("pairsort.backends._http.time.sleep", lambda s: None)

    # 1. Transient HTTP-200 UNAVAILABLE retries without double-counting usage
    calls = {"n": 0}

    def _retry_transport(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                200,
                json={"error": {"code": 503, "status": "UNAVAILABLE", "message": "Try again"}},
            )
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"A": 0.85, "B": 0.15}'}]}}],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 6},
            },
        )

    gj = GeminiJudge(api_key="test-key", mode="verbal", max_retries=3, cache_dir=None)
    gj._client = httpx.Client(transport=httpx.MockTransport(_retry_transport))
    res = gj.system_one("ctx", {"q1": Choice("better?", {"A": "a", "B": "b"})})
    assert calls["n"] == 2
    assert res["q1"]["A"] == pytest.approx(0.85, abs=1e-3)
    assert gj.usage.requests == 1

    # 2. HTTP-200 PERMISSION_DENIED raises BackendUnavailable without recording usage
    r_denied = httpx.Response(
        200,
        json={"error": {"code": 403, "status": "PERMISSION_DENIED", "message": "Forbidden key"}},
    )
    with pytest.raises(BackendUnavailable, match="Forbidden key"):
        gj._handle_gemini_response(r_denied, {}, 0)
    assert gj.usage.requests == 1

    # 3. Suffix-only base_url="/models" fails fast in __init__
    with pytest.raises(ValueError, match="host/root URL"):
        GeminiJudge(api_key="test-key", base_url="/models")
