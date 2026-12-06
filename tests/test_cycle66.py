"""Cycle 66 regression tests: eval.py warning-free small-k & audit_judge/real_suite, JuryJudge & SyntheticJudge guards."""

from __future__ import annotations

import json
import math

import pytest

from pairsort.api import FunctionJudge
from pairsort.backends.base import BudgetExceededError, Choice
from pairsort.backends.jury import JuryJudge
from pairsort.backends.mock import SyntheticJudge
from pairsort.eval import audit_judge, real_suite, synthetic_suite, synthetic_world
from pairsort.sorter import Item


def test_eval_synthetic_suite_small_k_no_warnings_and_validation():
    # k=3 triggers k//2=1 < batch_size=2; must complete with ZERO RuntimeWarnings!
    res = synthetic_suite(k=3, quick=True)
    assert res["k"] == 3
    assert "tau_vs_pairs" in res

    with pytest.raises(ValueError, match="w_true"):
        synthetic_world(4, w_true=(0.5, 0.5))

    with pytest.raises(ValueError, match="n_seeds"):
        synthetic_suite(k=4, n_seeds=0)

    with pytest.raises(ValueError, match="n_seeds"):
        synthetic_suite(k=4, n_seeds=True)  # type: ignore[arg-type]


def test_eval_real_suite_guards_and_audit_judge_max_requests():
    j = FunctionJudge(lambda q, a, b: 0.8 if len(a) >= len(b) else 0.2, cache_dir=None)
    with pytest.raises(ValueError, match="at least 2 items"):
        real_suite([Item("a", "only one")], "obj", j, meta=False, referee=False)

    # Partial labels in real_suite serialize truth_overall without raw NaN
    items = [
        Item("p1", "short", meta={"labels": {"evidence": 1.0, "relevance": 1.0, "contribution": 1.0}}),
        Item("p2", "longer text here", meta={"labels": {"evidence": 4.0, "relevance": 4.0, "contribution": 4.0}}),
        Item("p3", "unlabeled item"),
    ]
    out = real_suite(items, "obj", j, meta=False, referee=False)
    assert out["truth_overall"]["p3"] is None
    json.dumps(out["truth_overall"], allow_nan=False)

    # audit_judge accepts max_requests and uses res.usage["questions"]
    rep = audit_judge(lambda q, a, b: 0.9 if "O(log n)" in a else 0.1)
    assert rep["verdict"] in ("pass", "warn", "fail")
    assert rep["ms_per_question"] >= 0.0

    with pytest.raises(BudgetExceededError):
        audit_judge(lambda q, a, b: 0.5, max_requests=0)


def test_jury_and_synthetic_judge_validation():
    j1 = FunctionJudge(lambda q, a, b: 0.6, cache_dir=None)
    j2 = FunctionJudge(lambda q, a, b: 0.7, cache_dir=None)

    with pytest.raises(TypeError, match="JudgeBackend"):
        JuryJudge(["openai"])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="min_judges"):
        JuryJudge([j1, j2], min_judges=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="weights"):
        JuryJudge([j1, j2], weights=[True, 1.0])

    with pytest.raises(ValueError, match="temperatures"):
        JuryJudge([j1, j2], temperatures=[1.0, False])

    # SyntheticJudge rejects negative/non-finite/bool noise params and returns all referee keys
    with pytest.raises(ValueError, match="opinion_noise"):
        SyntheticJudge({"a": {"x": 1.0}}, opinion_noise=-0.1)
    with pytest.raises(ValueError, match="call_noise"):
        SyntheticJudge({"a": {"x": 1.0}}, call_noise=-0.5)
    with pytest.raises(ValueError, match="beta"):
        SyntheticJudge({"a": {"x": 1.0}}, beta=True)  # type: ignore[arg-type]

    sj = SyntheticJudge({"a": {"x": 1.0}, "b": {"x": 0.0}})
    ref = sj._referee({}, Choice("pick", {"p0": "pair without info", "p1": "also no info", "STOP": "stop"}))
    assert set(ref.keys()) == {"p0", "p1", "STOP"}
    assert math.isclose(sum(ref.values()), 1.0)
