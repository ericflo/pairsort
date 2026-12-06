"""Cycle 90 tests: float-tie-safe intransitivity_rate, JuryJudge fail-fast cancellation, __main__ import safety, strict int guards & E2E invariants."""

from __future__ import annotations

import asyncio
import importlib
import math
import time

import pytest

from pairsort import PairSorter, SortResult
from pairsort.backends.base import BudgetExceededError, Choice, JudgeBackend
from pairsort.backends.jev import JevWireJudge
from pairsort.backends.jury import JuryJudge
from pairsort.pairwise import PairwiseMatrix


def test_intransitivity_rate_immune_to_ieee754_tie_drift():
    # Exact 50/50 weighted tie where 0.3*0.1 + 0.3*0.9 = 0.30000000000000004 (P[0,1] = 0.5 + 1.1e-16, P[1,0] = 0.5)
    m = PairwiseMatrix(3)
    m.add(0, 1, 0.1, weight=0.3)
    m.add(0, 1, 0.9, weight=0.3)
    m.add(1, 2, 0.8)
    m.add(2, 0, 0.8)
    assert math.isnan(m.intransitivity_rate())

    # Genuine 3-cycle still gives exact 1.0, transitive triangle gives 0.0
    cyc = PairwiseMatrix(3)
    cyc.add(0, 1, 0.7)
    cyc.add(1, 2, 0.7)
    cyc.add(2, 0, 0.7)
    assert cyc.intransitivity_rate() == pytest.approx(1.0)

    tr = PairwiseMatrix(3)
    tr.add(0, 1, 0.7)
    tr.add(1, 2, 0.7)
    tr.add(0, 2, 0.7)
    assert tr.intransitivity_rate() == pytest.approx(0.0)


def test_pairwise_jury_and_http_reject_float_ints_and_bad_shapes():
    with pytest.raises(ValueError, match="k must be"):
        PairwiseMatrix(3.5)  # type: ignore[arg-type]
    m = PairwiseMatrix(3)
    with pytest.raises(ValueError, match="indices"):
        m.add(0.9, 1, 0.7)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="indices"):
        m.add_choice([0.9, 1], [0.6, 0.4])
    with pytest.raises(ValueError, match="1D"):
        m.add_choice([0, 1], [[0.6, 0.4]])
    with pytest.raises(ValueError, match="booleans"):
        m.add_choice([0, 1], [True, False])
    with pytest.raises(ValueError, match="indices"):
        m.add_ranking([0.5, 1])

    class _Dummy(JudgeBackend):
        name = "dummy"
        mean_label_mass = True  # type: ignore[assignment]

        def _answer(self, state, questions):
            return {k: {"A": 0.6, "B": 0.4} for k in questions}

    d1, d2 = _Dummy(), _Dummy()
    with pytest.raises(ValueError, match="min_judges"):
        JuryJudge([d1, d2], min_judges=1.5)  # type: ignore[arg-type]
    jury = JuryJudge([d1, d2])
    assert jury.mean_label_mass is None

    with pytest.raises(ValueError, match="max_concurrency"):
        JevWireJudge(base_url="http://127.0.0.1:8000", max_concurrency=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_retries"):
        JevWireJudge(base_url="http://127.0.0.1:8000", max_retries=1.5)  # type: ignore[arg-type]


def test_jury_async_cancels_slow_siblings_on_budget_or_unreachable_quorum():
    cancelled_flags: list[bool] = []

    class _FailFast(JudgeBackend):
        name = "failfast"

        def __init__(self, exc: Exception):
            super().__init__()
            self._exc = exc

        def _answer(self, state, questions):
            raise self._exc

        async def _aanswer(self, state, questions):
            await asyncio.sleep(0.01)
            raise self._exc

    class _SlowSibling(JudgeBackend):
        name = "slow"

        def _answer(self, state, questions):
            return {k: {"A": 0.5, "B": 0.5} for k in questions}

        async def _aanswer(self, state, questions):
            try:
                await asyncio.sleep(5.0)
                return {k: {"A": 0.5, "B": 0.5} for k in questions}
            except asyncio.CancelledError:
                cancelled_flags.append(True)
                raise

    q = {"p": Choice("Which?", {"A": "x", "B": "y"})}

    # 1. BudgetExceededError cancels slow sibling immediately
    cancelled_flags.clear()
    j_budget = JuryJudge([_FailFast(BudgetExceededError("cap")), _SlowSibling()], min_judges=1)
    t0 = time.monotonic()
    with pytest.raises(BudgetExceededError):
        asyncio.run(j_budget.asystem_one("s", q))
    assert time.monotonic() - t0 < 1.0
    assert cancelled_flags == [True]

    # 2. Unreachable quorum (min_judges=2 of 2, one fails) cancels slow sibling immediately
    cancelled_flags.clear()
    j_quorum = JuryJudge([_FailFast(RuntimeError("down")), _SlowSibling()], min_judges=2)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="down"):
        asyncio.run(j_quorum.asystem_one("s", q))
    assert time.monotonic() - t0 < 1.0
    assert cancelled_flags == [True]


def test_main_module_is_import_safe():
    mod = importlib.import_module("pairsort.__main__")
    assert hasattr(mod, "main")


def test_end_to_end_pipeline_invariants_across_regimes():
    def j_len(q, a, b):
        return 0.85 if len(a) > len(b) else (0.15 if len(a) < len(b) else 0.5)

    def j_const(q, a, b):
        return 0.5

    cases = [
        (["only"], "Which?", j_len, None, {}),
        (["aa", "bb"], "Which?", j_const, None, {}),
        (["a", "bb", "ccc", "dddd"], "Which?", j_len, [(0, 1), (2, 3)], {"coupling": "wlw"}),
        (["a", "bb", "ccc", "dddd"], "Which?", j_len, [(0, 1), (2, 3)], {"coupling": "bt"}),
        (["a", "bb", "ccc", "dddd", "eeeee"], {"a": ("Q1?", 2.0), "b": ("Q2?", -1.0)}, j_len, None, {"norm": "rankgauss"}),
        (["a", "bb", "ccc", "dddd", "eeeee"], "Which?", j_len, None, {"both_orders": False}),
    ]
    for items, dims, jfn, pairs, kw in cases:
        r = PairSorter(jfn, dims, **kw).sort(items, pairs=pairs)
        rt = SortResult.from_dict(r.to_dict())
        assert rt.to_json()
        assert rt.table() and rt.markdown()
        assert rt.explain() and rt.explain(rt.ids[0])
        assert rt.diagnostics() and rt.to_records(include_ci=True)
        assert rt.tiers() and rt.rank_intervals(n_samples=150)
        if len(items) >= 2:
            p, lo, hi = rt.win_prob(0, 1, ci=True)
            assert 0.0 <= lo <= p + 1e-12 and p <= hi + 1e-12 and hi <= 1.0
            assert rt.compare_with(r)["shared_items"] == len(items)
        merged = rt.merge(r)
        assert len(merged.items) == len(items)
        ins = PairSorter(jfn, dims, **kw).insert(rt, ["zzzzzz"], pairs_per_item=2)
        assert len(ins.items) == len(items) + 1
