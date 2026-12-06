"""Cycle 95 tests: balanced pair_scores_labels across strided ties, SyntheticJudge bridge-pair referee priority, OpenAI cost/pricing fallback & guards."""

from __future__ import annotations

import numpy as np
import pytest

from pairsort.backends import Choice, GeminiJudge, OpenAICompatJudge, SyntheticJudge, make_preset_judge
from pairsort.metrics import ndcg, pair_scores_labels, roc_auc, top_k_recall


def test_pair_scores_labels_stays_class_balanced_across_strided_ties_and_guards():
    # Every odd pair in `pairs` is a tie (truth[i] == truth[j]); previously `n % 2` stayed 0 for all kept pairs!
    truth = np.array([1.0, 2.0, 2.0, 3.0, 3.0, 4.0])
    P = np.full((6, 6), 0.5)
    for i in range(6):
        for j in range(6):
            if truth[i] > truth[j]:
                P[i, j] = 0.85
            elif truth[i] < truth[j]:
                P[i, j] = 0.15
    strided_pairs = [(0, 1), (1, 2), (0, 3), (3, 4), (0, 5), (1, 2)]
    s, y = pair_scores_labels(P, truth, pairs=strided_pairs)
    assert len(s) == 3
    assert int(y.sum()) in (1, 2)  # both classes populated!
    assert roc_auc(s, y) == pytest.approx(1.0)

    # Strict k / exponential guards
    with pytest.raises(ValueError, match="k must be"):
        top_k_recall([1.0, 2.0], [1.0, 2.0], k=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="k must be"):
        ndcg([1.0, 2.0], [1.0, 2.0], k=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exponential"):
        ndcg([1.0, 2.0], [1.0, 2.0], exponential="false")  # type: ignore[arg-type]


def test_synthetic_judge_referee_prioritizes_bridge_info_high_and_validates_seed():
    for bad_seed in (True, 1.5, -1):
        with pytest.raises(ValueError, match="seed"):
            SyntheticJudge({"a": {"q": 1.0}}, seed=bad_seed)  # type: ignore[arg-type]

    j = SyntheticJudge({"a": {"q": 1.0}, "b": {"q": 2.0}}, seed=0)
    ans = j.system_one(
        {"stability": []},
        {
            "ref": Choice(
                "Pick next pair",
                {
                    "pair_0": "a vs b (info=0.120)",
                    "pair_1": "c vs d (info=high (unobserved/bridge))",
                    "STOP": "Stop now",
                },
            )
        },
    )["ref"]
    assert ans["pair_1"] > ans["pair_0"] * 50.0


def test_openai_compat_cost_aliases_pricing_fallback_and_preset_whitespace(monkeypatch):
    # total_cost alias + malformed cost falling back to caller pricing
    j = OpenAICompatJudge("m", api_key="k", pricing=(2.0, 4.0))
    j._record_usage({"usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_cost": 0.015}})
    assert j.usage.cost_usd == pytest.approx(0.015)

    j2 = OpenAICompatJudge("m", api_key="k", pricing=(2.0, 4.0))
    j2._record_usage({"usage": {"prompt_tokens": 1_000_000, "completion_tokens": 500_000, "cost": "N/A"}})
    assert j2.usage.cost_usd == pytest.approx(4.0)

    # Whitespace-only base_url / api_key / model never shadow env or preset defaults
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    pj = make_preset_judge("openai", model="   ", base_url="   ", api_key="   ")
    assert pj.model == "gpt-4o-mini"
    assert pj.base_url == "https://api.openai.com/v1"
    assert pj._key == "env-key"

    gj = GeminiJudge(model="   ", api_key="k")
    assert gj.model == "gemini-2.5-flash"
