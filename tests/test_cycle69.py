"""Cycle 69 regression tests: log_strength per-dim ranks across rows/explain/to_records, result & blend validation."""

from __future__ import annotations

import numpy as np
import pytest

import pairsort
from pairsort.blend import LinearBlend, _logreg, _validate_meta_params, close_pairs
from pairsort.couple import Coupled
from pairsort.pairwise import PairwiseMatrix
from pairsort.result import Dimension, Item, SortResult


def test_per_dim_ranks_in_rows_explain_and_to_records_match_log_strength():
    # Construct a Coupled dimension where posterior underflows indices 1 & 2 to 0.0,
    # while log_strength strictly orders 0 > 2 > 1.
    ls = np.array([50.0, -750.0, -720.0])
    post = np.exp(ls - ls.max())
    post /= post.sum()
    assert post[1] == 0.0 and post[2] == 0.0

    c_dim = Coupled(posterior=post, method="bt", log_strength=ls, stderr=np.ones(3))
    c_other = Coupled(posterior=np.array([0.5, 0.3, 0.2]), method="bt", log_strength=np.array([0.5, 0.0, -0.5]), stderr=np.ones(3))
    m = PairwiseMatrix(3)
    m.add(0, 1, 0.9)
    m.add(0, 2, 0.8)
    m.add(2, 1, 0.7)

    res = SortResult(
        items=[Item("a", "A"), Item("b", "B"), Item("c", "C")],
        dims=["wide", "other"],
        order=[0, 2, 1],
        fused=c_dim,
        per_dim={"wide": c_dim, "other": c_other},
        matrices={"wide": m, "other": m},
        features=np.zeros((3, 2)),
        weights={"wide": 0.5, "other": 0.5},
        abstained=False,
        reason="ok",
        audit=[],
        usage={"pairs": 3, "pairs_possible": 3, "questions": 6},
        config={"norm": "z", "coupling": "bt"},
    )

    rows_by_id = {r["id"]: r for r in res.rows()}
    assert rows_by_id["c"]["ranks"]["wide"] == 2
    assert rows_by_id["b"]["ranks"]["wide"] == 3

    assert res.explain("c")["per_dim_ranks"]["wide"] == 2
    assert res.explain("b")["per_dim_ranks"]["wide"] == 3

    recs_by_id = {r["id"]: r for r in res.to_records()}
    assert recs_by_id["c"]["wide_rank"] == 2
    assert recs_by_id["b"]["wide_rank"] == 3


def test_result_and_dimension_boolean_and_from_dict_guards():
    with pytest.raises(ValueError, match="weight"):
        Dimension("q", "Which?", weight=True)  # type: ignore[arg-type]

    res = pairsort.sort(["alpha", "beta", "gamma"], "Which?", judge=lambda q, a, b: 0.8 if len(a) > len(b) else 0.2)
    with pytest.raises(ValueError, match="k must be"):
        res.top(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="level"):
        res.win_prob(0, 1, ci=True, level=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="level"):
        res.rank_intervals(level=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="level"):
        res.tiers(level=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_k"):
        res.compare_with(res, top_k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight"):
        res.merge(res, weight=True)  # type: ignore[arg-type]

    d = res.to_dict()
    d_bad_ls = {**d, "fused_log_strength": [True, False, 0.5]}
    with pytest.raises(ValueError, match="booleans"):
        SortResult.from_dict(d_bad_ls)

    dim_name = res.dims[0]
    d_bad_pw = {**d, "pairwise": {dim_name: [[{"bad": 1}, 0.5, 0.5], [0.5, None, 0.5], [0.5, 0.5, None]]}}
    with pytest.raises(ValueError, match="numeric array"):
        SortResult.from_dict(d_bad_pw)


def test_blend_logreg_meta_and_close_pairs_validation():
    X = np.array([[1.0], [-1.0]])
    y = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match="l2"):
        _logreg(X, y, l2=-0.5)
    with pytest.raises(ValueError, match="l2"):
        _logreg(X, y, l2=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="iters"):
        _logreg(X, y, iters=0)

    c = Coupled(posterior=np.array([0.6, 0.4]), method="bt", log_strength=np.array([0.2, -0.2]))
    with pytest.raises(ValueError, match="booleans"):
        _validate_meta_params(True, 2.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="booleans"):
        _validate_meta_params(0.5, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="booleans"):
        close_pairs(c, True, 0.1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="booleans"):
        close_pairs(c, 2, False)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="l2"):
        LinearBlend().fit_pairwise({"d": c}, ["d"], [1.0, 0.0], l2=-1.0)
