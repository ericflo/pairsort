"""Cycle 43 tests: balanced anchor-major insert scheduling, upfront pairs= validation, nested _unwrap_backend, duplicate-safe RBO & metric length checks."""

from __future__ import annotations

import pytest

import pairsort
from pairsort.backends import Choice
from pairsort.backends.base import BudgetedJudge
from pairsort.metrics import rbo, roc_auc, roc_curve, top_k_recall
from pairsort.sorter import Dimension, PairSorter


def test_insert_initial_pairs_covers_every_new_item_under_tight_budget():
    base_items = [f"base_{i}" for i in range(6)]
    res = pairsort.sort(base_items, "Which?", judge=lambda q, a, b: 0.8 if a > b else 0.2)
    # Insert 4 new items with pairs_per_item=1 (budget = 4 pairs total)
    new_items = ["new_a", "new_b", "new_c", "new_d"]
    res2 = pairsort.insert(res, new_items, judge=lambda q, a, b: 0.8 if a > b else 0.2, pairs_per_item=1)
    m = res2.matrices[res2.dims[0]]
    # Every single newly inserted item (indices 6, 7, 8, 9) MUST have >= 1 comparison!
    for idx in range(6, 10):
        assert float(m.n[idx].sum()) >= 1.0


def test_explicit_pairs_validation_fails_fast_before_judging():
    called = 0

    def spy_judge(q, a, b):
        nonlocal called
        called += 1
        return 0.7

    sorter = PairSorter(pairsort.as_judge(spy_judge), [Dimension("q", "Which?")])
    with pytest.raises(IndexError, match="out of range"):
        sorter.sort(["a", "b", "c"], pairs=[(0, 99)])
    with pytest.raises(ValueError, match="with itself"):
        sorter.sort(["a", "b", "c"], pairs=[(1, 1)])
    assert called == 0


def test_nested_budgeted_function_judge_unwraps_cleanly():
    fn = pairsort.as_judge(lambda q, a, b: 0.5)
    nested = BudgetedJudge(BudgetedJudge(fn, max_requests=500), max_cost_usd=10.0)
    # Multi-dim tie triggers refine_rounds -> must recognize underlying FunctionJudge and NOT crash trying multi-option/meta
    res = pairsort.sort(
        ["a", "b", "c"],
        {"d1": "Which 1?", "d2": "Which 2?"},
        judge=nested,
        refine_rounds=1,
    )
    assert len(res.items) == 3


def test_metrics_rbo_duplicate_safety_and_length_mismatch_validation():
    # Duplicates in ranked lists must never inflate RBO above 1.0 or double-count intersection
    val = rbo(["a", "a", "a"], ["a", "b", "c"], p=0.9)
    assert 0.0 <= val <= 1.0
    # At d=1: overlap=1/1; d=2: overlap=1/2; d=3: overlap=1/3 -> strictly < 1.0
    assert val < 0.7

    # Exact regression on distinct lists
    assert rbo(["a", "b", "c"], ["a", "b", "c"], p=0.9) == pytest.approx(1.0)
    assert rbo(["a", "b", "c"], ["x", "y", "z"], p=0.9) == pytest.approx(0.0)

    # Length mismatches raise clear ValueError
    with pytest.raises(ValueError, match="length mismatch"):
        roc_auc([0.9, 0.1], [True])
    with pytest.raises(ValueError, match="length mismatch"):
        roc_curve([0.9, 0.1], [True])
    with pytest.raises(ValueError, match="length mismatch"):
        top_k_recall([0.9, 0.1], [1.0], 1)


def test_verdict_judge_raises_on_truncated_results():
    from pairsort.backends.open_models import VerdictJudge

    class _FakeEngine:
        def evaluate(self, context, queries):
            return type("R", (), {"results": []})()

    class _FakeRLCD:
        Option = staticmethod(lambda id, description: (id, description))
        Choice = staticmethod(lambda question, options: (question, options))

    vj = object.__new__(VerdictJudge)
    import threading
    from pairsort.backends.base import Usage

    vj.usage = Usage()
    vj._rlcd = _FakeRLCD()
    vj._engine = _FakeEngine()
    vj._infer_lock = threading.Lock()
    with pytest.raises(RuntimeError, match="expected 1 results, got 0"):
        vj._answer("ctx", {"q1": Choice("Which?", {"A": "a", "B": "b"})})
