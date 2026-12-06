"""Cycle 65 regression tests: parse_answer, VLLMJudge cache-only replay, open-model model= kwarg, OpenRouter base URL & Gemini models/ prefix."""

from __future__ import annotations

import asyncio

import pytest

from pairsort.backends import make_backend
from pairsort.backends.base import Choice
from pairsort.backends.jev import VLLMJudge, parse_answer
from pairsort.backends.openrouter import OpenRouterJudge
from pairsort.backends.providers import GeminiJudge


def test_parse_answer_short_list_clamping_bool_and_case_fallback():
    opts = {"A": "first", "B": "second", "C": "third"}

    # Short probability list preserves all option keys instead of dropping trailing options
    got = parse_answer({"probabilities": [0.8]}, opts)
    assert set(got.keys()) == {"A", "B", "C"}
    assert got == {"A": 0.8, "B": 0.0, "C": 0.0}

    # Empty list falls back to uniform over all options
    empty = parse_answer({"probabilities": []}, opts)
    assert set(empty.keys()) == {"A", "B", "C"}
    assert all(v == pytest.approx(1.0 / 3.0) for v in empty.values())

    # Negative and boolean values are sanitized cleanly
    san = parse_answer({"probabilities": {"A": -0.5, "B": True, "C": 0.7}}, opts)
    assert san == {"A": 0.0, "B": 0.0, "C": 0.7}

    # Case-insensitive choice fallback when provider returns lowercase option letter
    ci = parse_answer({"choice": "b", "confidence": 0.9}, {"A": "x", "B": "y"})
    assert ci["B"] == pytest.approx(0.9)
    assert ci["A"] == pytest.approx(0.1)


def test_vllm_max_requests_zero_skips_network_model_discovery(tmp_path):
    # Pre-warm disk cache for default model under /v1/systemone
    warm = VLLMJudge(base_url="http://127.0.0.1:8000", protocol="systemone", cache_dir=tmp_path)
    q = {"p": Choice("Which?", {"A": "x", "B": "y"})}
    warm._sys1._answer = lambda s, qs: {"p": {"A": 0.85, "B": 0.15}}  # type: ignore[method-assign]
    warm._sys1.system_one("ctx", q)

    # Now construct a fresh VLLMJudge with model=None and max_requests=0: must NEVER touch the network
    cold = VLLMJudge(base_url="http://127.0.0.1:8000", protocol="systemone", cache_dir=tmp_path, max_requests=0)

    def _boom(*a, **kw):
        raise AssertionError("network call should not happen when max_requests=0")

    cold._sys1._http = _boom  # type: ignore[method-assign]
    cold._sys1._ahttp = _boom  # type: ignore[method-assign]

    res = cold.system_one("ctx", q)
    assert res["p"]["A"] == pytest.approx(0.85)
    assert cold.usage.requests == 0

    # Same for async path
    cold_a = VLLMJudge(base_url="http://127.0.0.1:8000", protocol="systemone", cache_dir=tmp_path, max_requests=0)
    cold_a._sys1._ahttp = _boom  # type: ignore[method-assign]
    res_a = asyncio.run(cold_a.asystem_one("ctx", q))
    assert res_a["p"]["A"] == pytest.approx(0.85)


def test_make_backend_open_models_honor_model_kwarg(monkeypatch):
    from pairsort.backends import open_models as om
    from pairsort.backends.open_models import InProcessSystemOne

    seen: dict[str, object] = {}

    def _fake_d3(variant="ultra", cache_dir=None):
        seen["d3"] = variant
        return InProcessSystemOne(lambda s, q: {}, f"d3:{variant}", cache_dir)

    def _fake_hf_s1(repo, cache_dir=None):
        seen["hf-systemone"] = repo
        return InProcessSystemOne(lambda s, q: {}, f"hf-systemone:{repo}", cache_dir)

    def _fake_karpo(repo="MachinePulseAI/karpo-decision-31B", cache_dir=None):
        seen["karpo"] = repo
        return InProcessSystemOne(lambda s, q: {}, f"karpo:{repo}", cache_dir)

    monkeypatch.setattr(om, "d3_judge", _fake_d3)
    monkeypatch.setattr(om, "hf_systemone_judge", _fake_hf_s1)
    monkeypatch.setattr(om, "karpo_judge", _fake_karpo)

    make_backend("d3", model="nano", cache_dir=None)
    assert seen["d3"] == "nano"

    make_backend("hf-systemone", model="vllm-sr/d3-ultra", cache_dir=None)
    assert seen["hf-systemone"] == "vllm-sr/d3-ultra"

    make_backend("karpo", model="custom/karpo-repo", cache_dir=None)
    assert seen["karpo"] == "custom/karpo-repo"


def test_openrouter_judge_respects_base_url_and_gemini_strips_models_prefix(monkeypatch):
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://proxy.example.com/api")
    j1 = OpenRouterJudge(api_key="k", cache_dir=None)
    assert j1.base_url == "https://proxy.example.com/api/v1/chat/completions"

    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://proxy.example.com/api/v1")
    j2 = OpenRouterJudge(api_key="k", cache_dir=None)
    assert j2.base_url == "https://proxy.example.com/api/v1/chat/completions"

    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://proxy.example.com/v1/chat/completions")
    j3 = OpenRouterJudge(api_key="k", cache_dir=None)
    assert j3.base_url == "https://proxy.example.com/v1/chat/completions"

    gem = GeminiJudge("models/gemini-2.5-flash", api_key="k", cache_dir=None)
    assert gem.model == "gemini-2.5-flash"
    assert gem._endpoint.endswith("/models/gemini-2.5-flash:generateContent")
    assert "/models/models/" not in gem._endpoint
