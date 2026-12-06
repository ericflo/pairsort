"""Cycle 18 tests: Default-to-Success auto-judge resolution, PAIRSORT_JUDGE, scale-aware delta, connected Round-1, estimate()."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pairsort
from pairsort.api import _AUTO_JUDGE_ENV, as_judge, resolve_default_judge
from pairsort.backends import FastinoJudge, OpenAICompatJudge, OpenRouterJevJudge, VLLMJudge
from pairsort.backends.mock import SyntheticJudge
from pairsort.couple import Coupled
from pairsort.sorter import Dimension, Item, PairSorter, _effective_delta


def _clear_all_provider_keys(monkeypatch) -> None:
    monkeypatch.delenv("PAIRSORT_JUDGE", raising=False)
    monkeypatch.delenv("PAIRSORT_BACKEND", raising=False)
    for env_name, _ in _AUTO_JUDGE_ENV:
        monkeypatch.delenv(env_name, raising=False)


def test_default_to_success_auto_judge_and_pairsort_judge_env(monkeypatch):
    _clear_all_provider_keys(monkeypatch)

    # 1) Zero keys -> actionable error
    assert resolve_default_judge() == (None, None)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        as_judge(None)

    # 2) Only OPENAI_API_KEY set -> auto-selects openai with a helpful warning
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert resolve_default_judge() == ("openai", "OPENAI_API_KEY")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        j = as_judge(None)
    assert isinstance(j, OpenAICompatJudge)
    assert any("auto-selected judge='openai'" in str(x.message) for x in w)

    # 3) Explicit "openrouter" STILL fails cleanly instead of silently swapping
    with pytest.raises(RuntimeError, match="judge='openai'"):
        as_judge("openrouter")

    # 4) Native decision key (FASTINO_API_KEY) beats generic LLM key (OPENAI_API_KEY)
    monkeypatch.setenv("FASTINO_API_KEY", "fk-test")
    assert resolve_default_judge() == ("fastino", "FASTINO_API_KEY")
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        j_fast = as_judge("auto")
    assert isinstance(j_fast, FastinoJudge)

    # 5) OPENROUTER_API_KEY takes precedence over other keys with NO auto-switch warning
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    assert resolve_default_judge() == ("openrouter", "OPENROUTER_API_KEY")
    with warnings.catch_warnings(record=True) as w2:
        warnings.simplefilter("always")
        j_or = as_judge(None)
    assert not any("auto-selected" in str(x.message) for x in w2)
    assert isinstance(j_or.primary, OpenRouterJevJudge)

    # 6) PAIRSORT_JUDGE overrides EVERYTHING cleanly with no warning
    monkeypatch.setenv("PAIRSORT_JUDGE", "vllm:http://127.0.0.1:8000#vllm-sr/d3")
    assert resolve_default_judge() == ("vllm:http://127.0.0.1:8000#vllm-sr/d3", "PAIRSORT_JUDGE")
    with warnings.catch_warnings(record=True) as w3:
        warnings.simplefilter("always")
        j_env = as_judge(None)
    assert isinstance(j_env, VLLMJudge)
    assert j_env.model == "vllm-sr/d3"
    assert not any("auto-selected" in str(x.message) for x in w3)


def test_scale_aware_delta_avoids_false_abstention_on_large_k():
    assert _effective_delta(None, 5) == pytest.approx(0.02)
    assert _effective_delta(None, 10) == pytest.approx(0.02)
    assert _effective_delta(None, 100) == pytest.approx(0.002)
    assert _effective_delta(0.05, 100) == pytest.approx(0.05)

    # At K=100, uniform posterior is 0.01. A decisive #1 (0.045) vs #2 (0.030) has gap=0.015.
    post = np.full(100, (1.0 - 0.075) / 98.0, dtype=float)
    post[0] = 0.045
    post[1] = 0.030
    fused = Coupled(post, "linear")

    s_auto = PairSorter(lambda q, a, b: 0.5, [Dimension("q", "Which?")])
    ab, _ = s_auto._abstain(fused)
    assert ab is False  # accepted (0.015 >= 0.002)

    # Genuine tie at K=100 (0.031 vs 0.030, gap=0.001 < 0.002) still abstains!
    post_tie = np.full(100, (1.0 - 0.061) / 98.0, dtype=float)
    post_tie[0] = 0.031
    post_tie[1] = 0.030
    ab_tie, _ = s_auto._abstain(Coupled(post_tie, "linear"))
    assert ab_tie is True

    # Explicit delta=0.05 is still strictly honored
    s_strict = PairSorter(lambda q, a, b: 0.5, [Dimension("q", "Which?")], delta=0.05)
    ab_strict, _ = s_strict._abstain(fused)
    assert ab_strict is True


def test_default_round_1_builds_connected_cycle():
    K = 20
    truth = {f"i{k}": {"q": float(k)} for k in range(K)}
    items = [Item(f"i{k}", f"item {k}") for k in range(K)]
    j = SyntheticJudge(truth, opinion_noise=0.2, seed=0)

    round1_pairs: list[int] = []
    res = PairSorter(
        j,
        [Dimension("q", "Which?")],
        pair_strategy="active",
        max_pairs=20,  # stop right after Round 1 to inspect connectivity
        on_round=lambda n, _: round1_pairs.append(n),
        seed=0,
    ).sort(items)
    assert round1_pairs[0] == K
    assert res.matrices["q"].connected_components() == 1


def test_estimate_accounts_for_decision_models_and_max_shared_chars():
    # Decision models (vllm-sr/d3, gpt-6-luna) have 0 output tokens and use shared state when within 80k chars
    e_d3 = pairsort.estimate(30, 1, model="vllm-sr/d3-ultra", avg_item_chars=200)
    e_gpt = pairsort.estimate(30, 1, model="gpt-4o-mini", avg_item_chars=200)
    assert e_d3["estimated_output_tokens"] == 0
    assert e_d3["estimated_input_tokens"] < e_gpt["estimated_input_tokens"]

    # When corpus exceeds max_shared_chars (500 * 1000 = 500k > 80k), estimate switches to pair-mode math
    e_big = pairsort.estimate(500, 1, model="typesafe/jev-1.13", avg_item_chars=1000, max_pairs=100)
    # Pair mode: 100 pairs * 2 orders * (2 * 250 + 140) = 128,000 tokens (NOT 4 chunks * 125,000 = 500,000!)
    assert e_big["estimated_input_tokens"] < 200_000
    assert e_big["estimated_output_tokens"] == 0
