"""Cycle 131 regression tests: first-call low-mass logprobs probe preservation (OpenAI-compat & Gemini, sync+async) & IPv6 OLLAMA_HOST."""
from __future__ import annotations

import asyncio
import math

import httpx
import pytest

from pairsort.backends import Choice, GeminiJudge, OpenAICompatJudge
from pairsort.backends.providers import _normalize_ollama_host


def test_openai_compat_first_call_low_mass_preserves_logprobs_for_subsequent_calls():
    # Call 1 returns top_logprobs (provider supports logprobs!) with low option-letter mass (<0.5).
    # Call 2 is the verbal fallback for Call 1 only (NO duplicate logprobs request for Call 1!).
    # Call 3 is the second question — MUST still use logprobs, not stay stuck in verbal mode.
    calls: list[dict] = []

    def _fake_post(body: dict) -> dict:
        calls.append(body)
        if len(calls) == 1:
            assert body.get("logprobs") is True
            return {
                "choices": [{
                    "logprobs": {
                        "content": [{
                            "token": "The",
                            "top_logprobs": [
                                {"token": "The", "logprob": math.log(0.75)},
                                {"token": "A", "logprob": math.log(0.20)},
                            ],
                        }]
                    }
                }]
            }
        if len(calls) == 2:
            assert "logprobs" not in body
            return {"choices": [{"message": {"content": '{"A": 0.7, "B": 0.3}'}}]}
        assert body.get("logprobs") is True
        return {
            "choices": [{
                "logprobs": {
                    "content": [{
                        "token": "A",
                        "top_logprobs": [
                            {"token": "A", "logprob": math.log(0.85)},
                            {"token": "B", "logprob": math.log(0.15)},
                        ],
                    }]
                }
            }]
        }

    j = OpenAICompatJudge("gpt-4o-mini", base_url="https://api.example.com/v1", api_key="k", cache_dir=None)
    j._post = _fake_post  # type: ignore[method-assign]
    r1 = j.system_one("s", {"q1": Choice("Which?", {"A": "x", "B": "y"})})
    assert j._logprobs_ok is True
    assert len(calls) == 2  # 1 logprobs probe + 1 verbal fallback (no duplicate logprobs call)
    assert r1["q1"]["A"] == pytest.approx(0.7, abs=1e-3)

    r2 = j.system_one("s", {"q2": Choice("Which?", {"A": "m", "B": "n"})})
    assert len(calls) == 3  # used logprobs directly on q2!
    assert r2["q2"]["A"] == pytest.approx(0.85, abs=1e-3)

    # Async parity.
    acalls: list[dict] = []

    async def _fake_apost(body: dict) -> dict:
        acalls.append(body)
        if len(acalls) == 1:
            return {
                "choices": [{
                    "logprobs": {
                        "content": [{
                            "token": "Well",
                            "top_logprobs": [{"token": "Well", "logprob": math.log(0.9)}],
                        }]
                    }
                }]
            }
        if len(acalls) == 2:
            return {"choices": [{"message": {"content": '{"A": 0.65, "B": 0.35}'}}]}
        assert body.get("logprobs") is True
        return {
            "choices": [{
                "logprobs": {
                    "content": [{
                        "token": "B",
                        "top_logprobs": [
                            {"token": "B", "logprob": math.log(0.8)},
                            {"token": "A", "logprob": math.log(0.2)},
                        ],
                    }]
                }
            }]
        }

    ja = OpenAICompatJudge("gpt-4o-mini", base_url="https://api.example.com/v1", api_key="k", cache_dir=None)
    ja._apost = _fake_apost  # type: ignore[method-assign]
    ar1 = asyncio.run(ja.asystem_one("s", {"q1": Choice("Which?", {"A": "x", "B": "y"})}))
    assert ja._logprobs_ok is True
    assert len(acalls) == 2
    assert ar1["q1"]["A"] == pytest.approx(0.65, abs=1e-3)
    ar2 = asyncio.run(ja.asystem_one("s", {"q2": Choice("Which?", {"A": "m", "B": "n"})}))
    assert len(acalls) == 3
    assert ar2["q2"]["B"] == pytest.approx(0.8, abs=1e-3)


def test_gemini_first_call_low_mass_preserves_logprobs_sync_and_async():
    calls: list[dict] = []

    def _fake_post(body: dict) -> dict:
        calls.append(body)
        if len(calls) == 1:
            assert body["generationConfig"].get("responseLogprobs") is True
            return {
                "candidates": [{
                    "logprobsResult": {
                        "chosenCandidates": [{"token": "Sure"}],
                        "topCandidates": [{"candidates": [{"token": "Sure", "logProbability": math.log(0.9)}]}],
                    }
                }]
            }
        if len(calls) == 2:
            assert "responseLogprobs" not in body["generationConfig"]
            return {"candidates": [{"content": {"parts": [{"text": '{"A": 0.72, "B": 0.28}'}]}}]}
        assert body["generationConfig"].get("responseLogprobs") is True
        return {
            "candidates": [{
                "logprobsResult": {
                    "chosenCandidates": [{"token": "A"}],
                    "topCandidates": [{
                        "candidates": [
                            {"token": "A", "logProbability": math.log(0.9)},
                            {"token": "B", "logProbability": math.log(0.1)},
                        ]
                    }],
                }
            }]
        }

    g = GeminiJudge("gemini-2.5-flash-lite", api_key="gk", cache_dir=None)
    g._post = _fake_post  # type: ignore[method-assign]
    r1 = g.system_one("s", {"q1": Choice("Which?", {"A": "x", "B": "y"})})
    assert g._logprobs_ok is True
    assert len(calls) == 2
    assert r1["q1"]["A"] == pytest.approx(0.72, abs=1e-3)

    r2 = g.system_one("s", {"q2": Choice("Which?", {"A": "m", "B": "n"})})
    assert len(calls) == 3
    assert r2["q2"]["A"] == pytest.approx(0.9, abs=1e-3)

    # Async parity.
    acalls: list[dict] = []

    async def _fake_apost(body: dict) -> dict:
        acalls.append(body)
        if len(acalls) == 1:
            return {
                "candidates": [{
                    "logprobsResult": {
                        "chosenCandidates": [{"token": "Sure"}],
                        "topCandidates": [{"candidates": [{"token": "Sure", "logProbability": math.log(0.9)}]}],
                    }
                }]
            }
        if len(acalls) == 2:
            return {"candidates": [{"content": {"parts": [{"text": '{"A": 0.6, "B": 0.4}'}]}}]}
        assert body["generationConfig"].get("responseLogprobs") is True
        return {
            "candidates": [{
                "logprobsResult": {
                    "chosenCandidates": [{"token": "B"}],
                    "topCandidates": [{
                        "candidates": [
                            {"token": "B", "logProbability": math.log(0.88)},
                            {"token": "A", "logProbability": math.log(0.12)},
                        ]
                    }],
                }
            }]
        }

    ga = GeminiJudge("gemini-2.5-flash-lite", api_key="gk", cache_dir=None)
    ga._apost = _fake_apost  # type: ignore[method-assign]
    ar1 = asyncio.run(ga.asystem_one("s", {"q1": Choice("Which?", {"A": "x", "B": "y"})}))
    assert ga._logprobs_ok is True
    assert len(acalls) == 2
    assert ar1["q1"]["A"] == pytest.approx(0.6, abs=1e-3)
    ar2 = asyncio.run(ga.asystem_one("s", {"q2": Choice("Which?", {"A": "m", "B": "n"})}))
    assert len(acalls) == 3
    assert ar2["q2"]["B"] == pytest.approx(0.88, abs=1e-3)


def test_normalize_ollama_host_preserves_ipv6_brackets():
    for raw, expected in (
        ("[::1]", "http://[::1]:11434/v1"),
        ("http://[::1]", "http://[::1]:11434/v1"),
        ("http://[::1]:11434", "http://[::1]:11434/v1"),
        ("[2001:db8::1]", "http://[2001:db8::1]:11434/v1"),
        ("[::]:11434", "http://127.0.0.1:11434/v1"),
    ):
        url = _normalize_ollama_host(raw)
        assert url == expected
        # Ensure httpx parses it cleanly without InvalidURL.
        parsed = httpx.URL(url)
        assert parsed.port == 11434
