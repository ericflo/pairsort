"""Cycle 58 regression tests: truncated/scratchpad-only thinking models, Gemini thinking budget, proxy-routed GPT-5 detection."""

from __future__ import annotations

import pytest

from pairsort.backends import GeminiJudge, OpenAICompatJudge, OpenRouterJudge
from pairsort.backends.providers import _parse_verbal_response


def test_truncated_or_scratchpad_only_think_blocks_return_neutral_uniform():
    # Unclosed truncated <think> block must NOT hallucinate Option A with 0.90 confidence
    d1 = _parse_verbal_response("<think>Let me analyze Option A first. Option A has nice structure, now let me check", "AB")
    assert d1["A"] == pytest.approx(0.5)
    assert d1["B"] == pytest.approx(0.5)

    # Closed <think>...</think> with empty visible answer must also return neutral uniform
    d2 = _parse_verbal_response('<thought>Initially {"A": 0.95, "B": 0.05}, wait let me reconsider</thought>   ', "AB")
    assert d2["A"] == pytest.approx(0.5)
    assert d2["B"] == pytest.approx(0.5)

    # Closed <think> followed by visible answer still parses the visible answer cleanly
    d3 = _parse_verbal_response('<think>Maybe A?</think>{"A": 0.2, "B": 0.8}', "AB")
    assert d3["B"] == pytest.approx(0.8, abs=1e-3)


def test_gemini_thought_only_returns_empty_and_thinking_models_get_1024_budget():
    g_think = GeminiJudge(model="gemini-2.0-flash-thinking-exp", api_key="k", mode="auto", cache_dir=None)
    assert g_think._verbal_body("p", 2)["generationConfig"]["maxOutputTokens"] >= 1024

    g_pro = GeminiJudge(model="gemini-2.5-pro", api_key="k", mode="auto", cache_dir=None)
    assert g_pro._verbal_body("p", 2)["generationConfig"]["maxOutputTokens"] >= 1024

    # Thought-only response (e.g. MAX_TOKENS during thinking) returns "" -> uniform 0.5/0.5
    thought_only = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": 'Option A is strong, maybe {"A": 0.9, "B": 0.1}', "thought": True},
                    ]
                }
            }
        ]
    }
    assert g_pro._extract_text(thought_only) == ""
    assert g_pro._extract_text({"candidates": ["malformed"]}) == ""
    assert g_pro._extract_text({"candidates": [{"content": "malformed"}]}) == ""


def test_proxy_routed_gpt5_reasoning_detected_as_thinking_excluding_chat():
    or_gpt5 = OpenRouterJudge(model="openai/gpt-5-mini", api_key="k", cache_dir=None)
    assert or_gpt5._is_thinking_model() is True
    assert or_gpt5._logprobs_ok is False
    assert "reasoning" not in or_gpt5._extra_body

    or_chat = OpenRouterJudge(model="openai/gpt-5-chat-latest", api_key="k", cache_dir=None)
    assert or_chat._is_thinking_model() is False
    assert or_chat._logprobs_ok is None

    # Direct OpenAI still uses _is_openai_reasoning() -> max_completion_tokens
    oa_gpt5 = OpenAICompatJudge("gpt-5", base_url="https://api.openai.com/v1", api_key="k", provider_name="openai", cache_dir=None)
    assert oa_gpt5._is_openai_reasoning() is True
    assert "max_completion_tokens" in oa_gpt5._verbal_body("p", 2)
