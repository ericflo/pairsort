"""Cycle 21 tests: OLLAMA_HOST normalization, Anthropic/OpenAI base_url overrides, local cache scoping, 400/422 logprobs fallback, result.py modularity."""

from __future__ import annotations

import json

import httpx
import pytest

import pairsort
from pairsort import result as result_mod
from pairsort.backends import AnthropicJudge, Choice, OpenAICompatJudge, make_backend
from pairsort.backends.providers import make_preset_judge


def test_ollama_host_and_gateway_base_url_env_normalization(monkeypatch):
    # OLLAMA_HOST without scheme AND with 0.0.0.0 bind address -> normalized to http://127.0.0.1:.../v1
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:11434")
    j_ol = make_preset_judge("ollama", model="qwen3:8b")
    assert j_ol.base_url == "http://127.0.0.1:11434/v1"

    monkeypatch.setenv("OLLAMA_HOST", "192.168.1.50:11434/")
    assert make_preset_judge("ollama").base_url == "http://192.168.1.50:11434/v1"

    # OPENAI_BASE_URL override honored cleanly
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example.com/openai/v1/")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    j_oa = make_preset_judge("openai")
    assert j_oa.base_url == "https://gateway.example.com/openai/v1"

    # AnthropicJudge base_url ending in /v1 must NOT double-append /v1/v1/messages!
    a1 = AnthropicJudge(api_key="ak", base_url="https://gw.example.com/v1")
    assert a1._endpoint == "https://gw.example.com/v1/messages"
    a2 = AnthropicJudge(api_key="ak", base_url="https://gw.example.com")
    assert a2._endpoint == "https://gw.example.com/v1/messages"
    a3 = AnthropicJudge(api_key="ak", base_url="https://gw.example.com/v1/messages")
    assert a3._endpoint == "https://gw.example.com/v1/messages"

    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://env-gw.example.com/v1/")
    a4 = AnthropicJudge(api_key="ak")
    assert a4._endpoint == "https://env-gw.example.com/v1/messages"


def test_local_and_openai_compat_cache_id_scoped_by_base_url():
    s1 = make_backend("openai-compat:http://127.0.0.1:8001/v1#default")
    s2 = make_backend("openai-compat:http://127.0.0.1:8002/v1#default")
    assert s1.cache_id != s2.cache_id
    assert "8001" in s1.cache_id and "8002" in s2.cache_id

    # Cloud presets stay provider-scoped without URL bloat
    c1 = OpenAICompatJudge("gpt-4o-mini", base_url="https://api.openai.com/v1", api_key="k", provider_name="openai")
    assert c1.cache_id.startswith("openai:gpt-4o-mini:")


def test_openai_compat_auto_mode_falls_back_on_400_or_422_without_logprob_keyword():
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if body.get("logprobs"):
            # Provider rejects logprobs with HTTP 422 without the substring "logprob" in the error message
            return httpx.Response(422, json={"error": {"message": "unsupported parameter in request schema"}})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"A": 0.78, "B": 0.22}'}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 12},
            },
        )

    j = OpenAICompatJudge("custom-model", base_url="https://api.example.com/v1", api_key="k", mode="auto")
    j._client = httpx.Client(transport=httpx.MockTransport(handler), headers=j._headers())
    out = j.system_one("ctx", {"q": Choice("Which?", {"A": "one", "B": "two"})})
    assert out["q"]["A"] == pytest.approx(0.78, abs=1e-3)
    assert j._logprobs_ok is False
    assert len(calls) == 2


def test_result_module_reexports_match_sorter_identically():
    import sys

    sorter_mod = sys.modules["pairsort.sorter"]
    for name in ("SortResult", "Item", "Dimension", "PAPER_DIMENSIONS", "PRESETS", "_sanitize_json", "_effective_delta"):
        assert getattr(sorter_mod, name) is getattr(result_mod, name)
    assert pairsort.SortResult is result_mod.SortResult
