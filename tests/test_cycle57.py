"""Cycle 57 regression tests: pairwise_meta zero-stderr warning fix, negative-slice guards, couple bools & synthetic_world validation."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from pairsort.blend import _meta_judge_post, _pairwise_meta_post, _referee_post, apairwise_meta, close_pairs, pairwise_meta
from pairsort.couple import Coupled, bradley_terry, wlw
from pairsort.eval import synthetic_suite, synthetic_world
from pairsort.pairwise import PairwiseMatrix
from pairsort.sorter import Item


def test_pairwise_meta_zero_stderr_emits_no_runtime_warning_and_validates_meta_weight():
    items = [Item("a", "alpha"), Item("b", "beta"), Item("c", "gamma")]
    fused = Coupled(np.array([0.4, 0.35, 0.25]), "bt", stderr=np.array([0.0, 0.2, float("inf")]))
    # Must NOT trigger divide-by-zero RuntimeWarning when stderr contains 0.0
    new_c, _, _ = _pairwise_meta_post(
        items,
        fused,
        [(0, 1)],
        [{"ab": {"A": 0.7, "B": 0.3}, "ba": {"A": 0.3, "B": 0.7}}],
        meta_weight=2.0,
    )
    assert new_c.stderr is not None
    assert np.isfinite(new_c.stderr[0]) and np.isfinite(new_c.stderr[1])

    # meta_weight validated upfront even when pairs is empty
    with pytest.raises(ValueError, match="meta_weight"):
        pairwise_meta(None, "", items, {}, [], fused, [], meta_weight=-1.0)
    with pytest.raises(ValueError, match="meta_weight"):
        asyncio.run(apairwise_meta(None, "", items, {}, [], fused, [], meta_weight=True))  # type: ignore[arg-type]


def test_blend_close_pairs_referee_and_meta_post_edge_cases():
    items = [Item("a", "alpha"), Item("b", "beta"), Item("c", "gamma")]
    fused = Coupled(np.array([0.36, 0.34, 0.30]), "bt")
    assert close_pairs(fused, top_n=-1, margin=0.2) == []
    assert close_pairs(fused, top_n=0, margin=0.2) == []
    assert close_pairs(fused, top_n=1, margin=0.2) == []
    with pytest.raises(ValueError, match="margin"):
        close_pairs(fused, top_n=3, margin=-0.1)

    picks, verdict = _referee_post(items, {"pair_1": 0.8, "pair_2": 0.15, "STOP": 0.05}, {"pair_1": (0, 1), "pair_2": (1, 2)}, n_pick=-1)
    assert picks == [] and verdict["stop"] is True

    # All-zero meta answer falls back cleanly to uniform without 0/0 warning
    new_c, meta_res = _meta_judge_post(
        [0, 1],
        items,
        fused,
        {"meta_fwd": {"a": 0.0, "b": 0.0}, "meta_rev": {"a": 0.0, "b": 0.0}},
        alpha=0.5,
        meta_temperature=1.0,
    )
    assert np.all(np.isfinite(new_c.posterior))
    assert meta_res.probs == pytest.approx([0.5, 0.5])


def test_couple_bool_guards_and_synthetic_world_validation():
    m = PairwiseMatrix(2)
    m.add(0, 1, 0.7)
    with pytest.raises(ValueError, match="prior"):
        bradley_terry(m, prior=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_iter"):
        bradley_terry(m, max_iter=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tol"):
        bradley_terry(m, tol=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="prior"):
        wlw(m, prior=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="k must be"):
        synthetic_world(1)
    with pytest.raises(ValueError, match="rho must be"):
        synthetic_world(5, rho=1.5)
    with pytest.raises(ValueError, match="k must be"):
        synthetic_suite(k=1)
