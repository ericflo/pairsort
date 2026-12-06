"""Cycle 31 regression tests: explain(None) lazy rank_intervals & vectorized upset scan,
zero-allocation row access in explain(item), calibrate_profile audit-less fallback, and
serve.handle_decisions score min/max validation."""

from __future__ import annotations

import pytest

import pairsort
from pairsort.backends.base import JudgeBackend
from pairsort.calibrate import calibrate_profile
from pairsort.serve import handle_decisions


def test_explain_overall_skips_rank_intervals_and_detects_upsets(monkeypatch):
    """explain(None) must not invoke rank_intervals() and must still detect upsets accurately."""
    items = ["a", "b", "c", "d"]

    def noisy_judge(q, a, b):
        # Clear ladder a > b > c > d, EXCEPT an upset where d beats a directly!
        if {a, b} == {"a", "d"}:
            return 0.1 if a == "a" else 0.9
        return 0.85 if a < b else 0.15

    res = pairsort.sort(items, "Better?", judge=noisy_judge, cache=False)
    monkeypatch.setattr(res, "rank_intervals", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not run")))
    ov = res.explain()
    assert ov["scope"] == "overall"
    assert ov["top2"] is not None
    assert len(ov["biggest_upsets"]) >= 1
    assert any({u["a"], u["b"]} == {"item1", "item4"} for u in ov["biggest_upsets"])


def test_explain_item_and_calibrate_fallback_without_audit():
    """explain(item) uses direct wins/n lookup accurately; calibrate_profile works with empty audit."""
    res = pairsort.sort(
        ["x", "y", "z"],
        {"q1": ("Q1?", 2.0), "q2": ("Q2?", -1.0)},
        judge=lambda q, a, b: 0.8 if a < b else 0.2,
        cache=False,
    )
    e0 = res.explain(0)
    assert e0["scope"] == "item"
    assert e0["record"]["comparisons"] == 2
    assert all("per_dim" in w and "q1" in w["per_dim"] and "q2" in w["per_dim"] for w in e0["strongest_wins"] + e0["toughest_losses"])

    # Empty audit forces calibrate_profile fallback to matrix entries
    res_no_audit = pairsort.SortResult.from_dict({**res.to_dict(), "audit": []})
    prof, rep = calibrate_profile(res_no_audit, {"q1": [3.0, 2.0, 1.0], "q2": [3.0, 2.0, 1.0]})
    assert rep["per_dim"]["q1"]["n_pairs"] == 3
    assert prof.temperature("q1") > 0.0


def test_serve_handle_decisions_validates_score_min_max():
    """handle_decisions reports per-question errors on invalid score min/max while answering valid ones."""

    class _Mock(JudgeBackend):
        name = "mock"

        def _answer(self, state, questions):
            return {k: {o: 1.0 / len(q.options) for o in q.options} for k, q in questions.items()}

    resp = handle_decisions(
        _Mock(cache_dir=None),
        {
            "input": "sample text",
            "questions": {
                "bad_order": {"type": "score", "instructions": "Rate", "min": 5, "max": 1},
                "bad_equal": {"type": "score", "instructions": "Rate", "min": 2, "max": 2},
                "bad_type": {"type": "score", "instructions": "Rate", "min": "low", "max": 10},
                "good": {"type": "score", "instructions": "Rate", "min": 0, "max": 10},
            },
        },
    )
    assert "good" in resp["results"]
    assert resp["results"]["good"]["score"] == pytest.approx(5.0, abs=1e-4)
    assert set(resp["errors"]) == {"bad_order", "bad_equal", "bad_type"}
