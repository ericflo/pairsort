"""Cycle 70 regression tests: insert/ainsert commit chunking on BudgetExceededError, tie_break string/validation, _validate_pairs & separation confidence."""

from __future__ import annotations

import asyncio
import math

import numpy as np
import pytest

import pairsort
from pairsort.backends.base import BudgetExceededError, JudgeBackend
from pairsort.couple import Coupled
from pairsort.sorter import PairSorter


class _SharedChunkJudge(JudgeBackend):
    name = "shared-chunk"
    prefers_shared_state = True
    max_questions_per_request = 4  # 2 pairs per request (1 dim x 2 orders)
    max_concurrency = 1

    def _answer(self, state, questions):
        self.usage.add(requests=1)
        items_map = state["items"] if isinstance(state, dict) and "items" in state else {}
        out = {}
        for k, q in questions.items():
            a_ref, b_ref = str(q.options["A"]), str(q.options["B"])
            a_txt = items_map.get(a_ref.split("items.")[-1].rstrip("`"), a_ref)
            b_txt = items_map.get(b_ref.split("items.")[-1].rstrip("`"), b_ref)
            p = 0.85 if len(a_txt) >= len(b_txt) else 0.15
            out[k] = {"A": p, "B": 1.0 - p}
        return out


def test_insert_and_ainsert_commit_shared_chunks_before_budget_cap():
    base_j = _SharedChunkJudge(cache_dir=None)
    base = pairsort.sort(["a", "bb", "ccc", "dddd"], "Which is longer?", judge=base_j)

    # Inserting 4 new items generates 8+ initial pairs in one anchor batch (batch=8);
    # with max_questions_per_request=4 (2 pairs/request) and max_requests=1, the first 2 pairs
    # MUST be committed to exc.partial_result rather than lost!
    capped = _SharedChunkJudge(cache_dir=None, max_requests=1)
    with pytest.raises(BudgetExceededError) as exc_info:
        PairSorter(capped, "Which is longer?").insert(base, ["eeeee", "ffffff", "ggggggg", "hhhhhhhh"])
    assert exc_info.value.partial_result is not None
    assert exc_info.value.partial_result.usage["new_pairs"] == 2

    capped_async = _SharedChunkJudge(cache_dir=None, max_requests=1)
    with pytest.raises(BudgetExceededError) as exc_info_a:
        asyncio.run(PairSorter(capped_async, "Which is longer?").ainsert(base, ["eeeee", "ffffff", "ggggggg", "hhhhhhhh"]))
    assert exc_info_a.value.partial_result is not None
    assert exc_info_a.value.partial_result.usage["new_pairs"] == 2


def test_tie_break_single_string_and_unknown_dimension():
    # Single-string tie_break="b" must break ties by dimension "b", not iterate chars 'b'
    def _tie_judge(q, a, b):
        if "first" in q:
            return 0.8 if a == "x" else 0.2
        return 0.8 if a == "y" else 0.2

    res = pairsort.sort(
        ["x", "y"],
        first="Which is first?",
        second="Which is second?",
        judge=_tie_judge,
        tie_break="second",
    )
    assert res.best == "y"

    with pytest.raises(ValueError, match="unknown tie_break"):
        PairSorter(lambda q, a, b: 0.5, {"first": "Which?"}, tie_break="typo")


def test_validate_pairs_rejects_bool_float_and_separation_confidence_guards_inf():
    with pytest.raises(ValueError, match="integers"):
        PairSorter._validate_pairs([(True, 0)], 3)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="integers"):
        PairSorter._validate_pairs([(0.5, 1)], 3)  # type: ignore[list-item]

    ps = PairSorter(lambda q, a, b: 0.5, "Which?", focus_top_k=1)
    # Unobserved item (stderr=inf) with prior=0 pseudoinverse cov diagonal 0 must return NaN, not 1.0!
    c_unobs = Coupled(
        posterior=np.array([0.8, 0.15, 0.05]),
        method="bt",
        log_strength=np.array([2.0, 0.3, -2.3]),
        stderr=np.array([0.2, 0.2, float("inf")]),
        cov=np.diag([0.04, 0.04, 0.0]),
    )
    assert math.isnan(ps._top_k_separation_confidence(c_unobs))
