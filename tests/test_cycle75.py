"""Cycle 75 regression tests: hybrid Qwen3 default-thinking headroom, OpenRouter toggle & orphan </think> stripping."""

from __future__ import annotations

import pytest

from pairsort.backends import make_backend
from pairsort.backends.openrouter import OpenRouterJudge
from pairsort.backends.providers import OpenAICompatJudge, _parse_verbal_response


def test_orphan_closing_think_tag_stripped_cleanly():
    # Chat template injected opening <think>\n so completion contains only reasoning + </think> + answer
    txt = 'Let me check Option B first... {"A": 0.1, "B": 0.9} looks wrong.\n</think>\nFinal answer: A'
    d = _parse_verbal_response(txt, "AB")
    assert d["A"] == pytest.approx(0.9, abs=1e-3)
    assert d["B"] == pytest.approx(0.1, abs=1e-3)

    # Orphan closing </think> with nothing visible after returns neutral 0.5 / 0.5
    d_empty = _parse_verbal_response("Comparing Option A and Option B...\n</think>\n   ", "AB")
    assert d_empty["A"] == pytest.approx(0.5, abs=1e-3)
    assert d_empty["B"] == pytest.approx(0.5, abs=1e-3)


def test_hybrid_qwen3_thinking_detection_on_local_vs_openrouter_vs_instruct():
    # Local Ollama / HF-Router Qwen3 defaults to thinking ON -> skip 1-token probe & allocate >= 1024 tokens
    j_ollama = make_backend("ollama:qwen3:8b", cache_dir=None)
    assert isinstance(j_ollama, OpenAICompatJudge)
    assert j_ollama._is_thinking_model() is True
    assert j_ollama._logprobs_ok is False
    assert j_ollama._verbal_body("prompt", 2)["max_tokens"] >= 1024

    j_hf = make_backend("hf-router", cache_dir=None)
    assert isinstance(j_hf, OpenAICompatJudge)
    assert j_hf.model == "Qwen/Qwen3-32B"
    assert j_hf._is_thinking_model() is True
    assert j_hf._verbal_body("prompt", 2)["max_tokens"] >= 1024

    # Explicit Qwen3-Instruct does NOT default to thinking -> stays on fast 1-token logprobs probe
    j_inst = OpenAICompatJudge("Qwen/Qwen3-30B-A3B-Instruct-2507", api_key="k", provider_name="hf-router", cache_dir=None)
    assert j_inst._is_thinking_model() is False
    assert j_inst._logprobs_ok is None

    # OpenRouter Qwen3 keeps reasoning.enabled=False (toggleable hybrid), while DeepSeek-R1 drops it (mandatory)
    or_qwen = OpenRouterJudge("qwen/qwen3-32b", api_key="k", cache_dir=None)
    assert or_qwen._extra_body.get("reasoning") == {"enabled": False}
    assert or_qwen._is_thinking_model() is False

    or_r1 = OpenRouterJudge("deepseek/deepseek-r1", api_key="k", cache_dir=None)
    assert "reasoning" not in or_r1._extra_body
    assert or_r1._is_thinking_model() is True
