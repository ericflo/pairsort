"""Cycle 59 regression tests: VLLMJudge thinking-model discovery & cache-only replay, direct OpenAI gpt-5-chat handling."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from pairsort.backends import BudgetExceededError, Choice, OpenAICompatJudge, VLLMJudge


def test_vllm_discovered_thinking_model_skips_logprobs_probe():
    seen_chat_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"}]})
        if request.url.path in ("/v1/systemone", "/v1/decisions"):
            return httpx.Response(404, json={"detail": "Not Found"})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            seen_chat_bodies.append(body)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '<think>A wins.</think>{"A": 0.9, "B": 0.1}'}}]},
            )
        return httpx.Response(404)

    v = VLLMJudge(base_url="http://127.0.0.1:8000/v1", cache_dir=None)
    transport = httpx.MockTransport(handler)
    v._sys1._client = httpx.Client(transport=transport, headers=v._sys1._headers())
    v._dec._client = httpx.Client(transport=transport, headers=v._dec._headers())
    v._chat._client = httpx.Client(transport=transport, headers=v._chat._headers())

    out = v.system_one("state", {"q0": Choice("Which?", {"A": "one", "B": "two"})})
    assert v.model == "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"
    assert v.active_protocol == "chat"
    assert v._chat._logprobs_ok is False
    # Single verbal chat request — no doomed 1-token logprobs probe!
    assert len(seen_chat_bodies) == 1
    assert "logprobs" not in seen_chat_bodies[0]
    assert out["q0"]["A"] == pytest.approx(0.9, abs=1e-3)


def test_vllm_allows_cache_only_replay_with_max_requests_zero(tmp_path: Path):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={"results": {"q0": {"probabilities": {"A": 0.8, "B": 0.2}}}},
        )

    # Warm disk cache
    v_warm = VLLMJudge(model="test-m", base_url="http://127.0.0.1:8000", protocol="decisions", cache_dir=tmp_path)
    v_warm._dec._client = httpx.Client(transport=httpx.MockTransport(handler), headers=v_warm._dec._headers())
    q = {"q0": Choice("Pick", {"A": "alpha", "B": "beta"})}
    out1 = v_warm.system_one("ctx", q)
    assert calls == 1 and out1["q0"]["A"] == pytest.approx(0.8, abs=1e-3)

    # Cache-only replay with max_requests=0 (sync + async) must succeed without network calls!
    v_ro = VLLMJudge(model="test-m", base_url="http://127.0.0.1:8000", protocol="decisions", cache_dir=tmp_path, max_requests=0)
    out2 = v_ro.system_one("ctx", q)
    assert out2["q0"]["A"] == pytest.approx(0.8, abs=1e-3)
    assert v_ro.usage.requests == 0 and v_ro.usage.cache_hits == 1

    out3 = asyncio.run(v_ro.asystem_one("ctx", q))
    assert out3["q0"]["A"] == pytest.approx(0.8, abs=1e-3)

    # Cold question still trips BudgetExceededError immediately
    with pytest.raises(BudgetExceededError):
        v_ro.system_one("cold-ctx", q)


def test_direct_openai_gpt5_chat_is_not_treated_as_reasoning():
    j_chat = OpenAICompatJudge("gpt-5-chat-latest", base_url="https://api.openai.com/v1", api_key="k", provider_name="openai", cache_dir=None)
    assert j_chat._is_openai_reasoning() is False
    assert j_chat._logprobs_ok is None
    vb = j_chat._verbal_body("prompt", 2)
    assert "reasoning_effort" not in vb
    assert vb["temperature"] == 0
    assert "max_tokens" in vb

    j_reason = OpenAICompatJudge("gpt-5-mini", base_url="https://api.openai.com/v1", api_key="k", provider_name="openai", cache_dir=None)
    assert j_reason._is_openai_reasoning() is True
    assert j_reason._logprobs_ok is False
    assert "reasoning_effort" in j_reason._verbal_body("prompt", 2)
