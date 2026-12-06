"""Cycle 151 regression tests: K=0 SortResult full/compact JSON round-trip and BudgetedJudge re-export."""

from __future__ import annotations

import json

from pairsort import SortResult
from pairsort.backends import BudgetedJudge, Choice
from pairsort.backends.base import JudgeBackend


def test_empty_sort_result_roundtrips_full_and_compact_json(tmp_path):
    r0 = SortResult.from_dict({"items": [], "dimensions": ["clarity", "depth"]})
    assert len(r0.items) == 0
    assert r0.dims == ["clarity", "depth"]

    # Full mode round-trip via to_json / from_dict
    full_json = r0.to_json(compact=False)
    r_full = SortResult.from_dict(json.loads(full_json))
    assert len(r_full.items) == 0
    assert r_full.dims == ["clarity", "depth"]
    assert r_full.matrices["clarity"].k == 0

    # Compact mode round-trip via save / load
    p = tmp_path / "empty.json"
    r0.save(p, compact=True)
    r_comp = SortResult.load(p)
    assert len(r_comp.items) == 0
    assert r_comp.dims == ["clarity", "depth"]
    assert r_comp.to_records(include_ci=True) == []
    assert r_comp.tiers() == []
    assert r_comp.rank_intervals() == {}


def test_budgeted_judge_reexported_from_backends_package():
    class _Const(JudgeBackend):
        name = "const"

        def _answer(self, state, questions):
            self.usage.add(requests=1)
            return {k: {"A": 0.7, "B": 0.3} for k in questions}

    wrapped = BudgetedJudge(_Const(), max_requests=2)
    ans = wrapped.system_one("s", {"q": Choice("Pick?", {"A": "x", "B": "y"})})
    assert ans["q"]["A"] > 0.65
    assert wrapped.usage.requests == 1
