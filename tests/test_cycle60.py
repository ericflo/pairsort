"""Cycle 60 regression tests: log_strength tie-break ordering, exact mixed-order insert judgments, isolated-item rank_intervals."""

from __future__ import annotations

import numpy as np
import pytest

import pairsort
from pairsort.couple import Coupled, bradley_terry
from pairsort.pairwise import PairwiseMatrix
from pairsort.result import Item, SortResult
from pairsort.sorter import PairSorter


def _len_judge(q, a, b):
    return 0.85 if len(a) > len(b) else (0.15 if len(a) < len(b) else 0.5)


def test_build_result_orders_by_log_strength_without_softmax_underflow_false_ties():
    # Two bottom items with log_strength -25 vs -30 both round to 0.000000000 in posterior space,
    # yet item 'mid' beats item 'low' with 99.3% implied probability!
    items = [Item("top", "top"), Item("mid", "mid"), Item("low", "low")]
    ls = np.array([25.0, -10.0, -15.0], dtype=float)  # after softmax: [1.0, ~6e-16, ~4e-18]
    post = np.exp(ls - ls.max())
    post /= post.sum()
    fused = Coupled(post, "linear", log_strength=ls)
    # Deliberately give 'low' higher single-dim d1 score so a false posterior tie would invert mid & low
    d1_ls = np.array([10.0, -5.0, -4.0], dtype=float)
    d1_post = np.exp(d1_ls - d1_ls.max())
    d1_post /= d1_post.sum()
    per_dim = {"d1": Coupled(d1_post, "bt", log_strength=d1_ls)}
    mats = {"d1": PairwiseMatrix(3)}

    sorter = PairSorter(_len_judge, {"d1": "Which?"})
    res = sorter._build_result(
        items=items,
        originals=["top", "mid", "low"],
        mats=mats,
        per_dim=per_dim,
        fused=fused,
        Z=np.zeros((3, 1)),
        w=np.array([1.0]),
        abstained=False,
        reason="ok",
        audit=[],
        metas=[],
        asked=set(),
        total=3,
        strategy="round_robin",
        budget=3,
        adaptive=False,
        stop_reason="done",
        history=[],
        usage_before=sorter.backend.usage.as_dict(),
    )
    assert res.ids == ["top", "mid", "low"]


def test_insert_counts_exact_judgments_across_mixed_both_orders():
    # Original sort: 3 items = 3 pairs x 2 orders = 6 judgments
    r1 = pairsort.sort(["a", "bb", "ccc"], "Longer?", judge=_len_judge, both_orders=True, cache=False)
    assert r1.usage["judgments"] == 6

    # Insert 1 item with both_orders=False: adds 3 new pairs x 1 order = 3 judgments -> total MUST be 9 (not 6!)
    r2 = pairsort.insert(r1, ["dddd"], judge=_len_judge, both_orders=False, pairs_per_item=3, cache=False)
    assert r2.usage["judgments"] == 9

    # Reverse: 1-order base (3 judgments) + 2-order insert (3 pairs x 2 = 6 judgments) -> total MUST be 9 (not 12!)
    r3 = pairsort.sort(["a", "bb", "ccc"], "Longer?", judge=_len_judge, both_orders=False, cache=False)
    assert r3.usage["judgments"] == 3
    r4 = pairsort.insert(r3, ["dddd"], judge=_len_judge, both_orders=True, pairs_per_item=3, cache=False)
    assert r4.usage["judgments"] == 9


def test_rank_intervals_gives_wide_interval_to_isolated_unobserved_item_under_zero_prior():
    m = PairwiseMatrix(4)
    # Items 0, 1, 2 form a decisive chain; item 3 is completely unobserved!
    m.add(0, 1, 0.9, weight=5.0)
    m.add(1, 2, 0.9, weight=5.0)
    m.add(0, 2, 0.98, weight=5.0)
    c = bradley_terry(m, prior=0.0, compute_cov=True)
    assert np.isinf(c.stderr[3])  # type: ignore[index]

    items = [Item(f"i{i}", f"item {i}") for i in range(4)]
    res = SortResult(
        items=items,
        dims=["q"],
        order=[int(i) for i in c.order],
        fused=c,
        per_dim={"q": c},
        matrices={"q": m},
        features=c.log_strength[:, None],
        weights={"q": 1.0},
        abstained=False,
        reason="ok",
        audit=[],
        usage={},
        config={},
    )
    iv = res.rank_intervals(level=0.95, n_samples=1500, seed=42)
    # Isolated unobserved item i3 must span a wide rank interval [1, 4], NOT a fake zero-variance point!
    assert iv["i3"]["lo"] == 1 and iv["i3"]["hi"] == 4

    with pytest.raises(ValueError, match="n_samples"):
        res.rank_intervals(n_samples=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_k"):
        res.explain(top_k=True)  # type: ignore[arg-type]
