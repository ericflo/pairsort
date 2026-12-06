"""Cycle 88 tests: multi-dim fused component_ids, tail-preserving meta_judge, pairwise_meta bridging, referee info & _logreg/fit guards."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pairsort.blend import (
    LinearBlend,
    _logreg,
    _meta_judge_post,
    _pairwise_meta_post,
    _referee_prep,
)
from pairsort.couple import Coupled, bradley_terry
from pairsort.pairwise import PairwiseMatrix
from pairsort.sorter import Item


def test_linear_blend_fuses_component_ids_across_multiple_dimensions():
    # Two dims with identical disconnected components {0,1} and {2,3}
    m1 = PairwiseMatrix(4)
    m1.add(0, 1, 0.8)
    m1.add(2, 3, 0.7)
    m2 = PairwiseMatrix(4)
    m2.add(0, 1, 0.75)
    m2.add(2, 3, 0.65)
    c1 = bradley_terry(m1, prior=0.0)
    c2 = bradley_terry(m2, prior=0.0)

    fused, _, _ = LinearBlend().fuse({"d1": c1, "d2": c2}, ["d1", "d2"])
    assert fused.component_ids is not None
    assert int(fused.component_ids[0]) == int(fused.component_ids[1])
    assert int(fused.component_ids[2]) == int(fused.component_ids[3])
    assert int(fused.component_ids[0]) != int(fused.component_ids[2])
    assert math.isinf(fused.pair_stderr(0, 2))

    # Cross-bridged dims ({0,1}+{2,3} and {0,2}+{1,3}) -> globally connected -> component_ids is None
    m_cross = PairwiseMatrix(4)
    m_cross.add(0, 2, 0.7)
    m_cross.add(1, 3, 0.6)
    c_cross = bradley_terry(m_cross, prior=0.0)
    fused_conn, _, _ = LinearBlend().fuse({"d1": c1, "d2": c_cross}, ["d1", "d2"])
    assert fused_conn.component_ids is None

    # Zero-weight connected dim does not mask active disconnected dim
    c_reg = bradley_terry(m1, prior=0.5)
    fused_zero, _, _ = LinearBlend(weights={"d1": 1.0, "d2": 0.0}).fuse({"d1": c1, "d2": c_reg}, ["d1", "d2"])
    assert fused_zero.component_ids is not None
    assert math.isinf(fused_zero.pair_stderr(0, 2))


def test_meta_judge_preserves_tail_log_strength_under_softmax_underflow():
    items = [Item(f"x{i}", f"item {i}") for i in range(4)]
    ls = np.array([1000.0, 999.0, -500.0, -900.0])
    ls = ls - ls.mean()
    ex = np.exp(ls - ls.max())
    fused = Coupled(ex / ex.sum(), "linear", log_strength=ls)
    assert fused.posterior[2] == 0.0 and fused.posterior[3] == 0.0  # tail underflows in posterior

    ans = {
        "meta_fwd": {"x0": 0.3, "x1": 0.7},
        "meta_rev": {"x0": 0.3, "x1": 0.7},
    }
    new, _ = _meta_judge_post([0, 1], items, fused, ans, alpha=0.5, meta_temperature=1.0)
    # Tail ordering and exact 400-logit gap between items 2 and 3 must survive untouched
    assert float(new.log_strength[2] - new.log_strength[3]) == pytest.approx(400.0, abs=1e-9)
    assert list(new.order[2:]) == [2, 3]

    # Exact identity at alpha=0.0 across both top and tail
    same, _ = _meta_judge_post([0, 1], items, fused, ans, alpha=0.0, meta_temperature=1.0)
    np.testing.assert_allclose(same.log_strength, fused.log_strength, atol=1e-9)


def test_pairwise_meta_bridges_components_and_referee_reports_infinite_se():
    items = [Item(f"x{i}", f"item {i}") for i in range(4)]
    m = PairwiseMatrix(4)
    m.add(0, 1, 0.8)
    m.add(2, 3, 0.7)
    fused = bradley_terry(m, prior=0.0)
    assert fused.component_ids is not None

    # Non-bridging pairwise meta preserves disconnected components
    within, _, _ = _pairwise_meta_post(items, fused, [(0, 1)], [{"ab": {"A": 0.85}, "ba": {"A": 0.15}}], meta_weight=2.0)
    assert within.component_ids is not None

    # Bridging pairwise meta (0 vs 2) connects both components -> component_ids becomes None
    bridged, _, _ = _pairwise_meta_post(items, fused, [(0, 2)], [{"ab": {"A": 0.6}, "ba": {"A": 0.4}}], meta_weight=2.0)
    assert bridged.component_ids is None

    # Referee prompt marks infinite pair_stderr clearly as high uncertainty (not 0.2500)
    _, options, _ = _referee_prep("obj", items, fused, [(0, 2), (0, 1)], asked=set(), total=6, history=[])
    assert "info=high (unobserved/bridge)" in options["pair_1"]
    assert "info=high (unobserved/bridge)" not in options["pair_2"]


def test_logreg_and_linear_blend_fit_validation_and_tail_stability():
    with pytest.raises(ValueError, match="iters"):
        _logreg(np.array([[1.0], [-1.0]]), np.array([1.0, 0.0]), iters=10.5)  # type: ignore[arg-type]

    # Large-magnitude separable features converge cleanly without overflow/cancellation warnings
    X = np.array([[50.0], [-50.0], [45.0], [-45.0]])
    y = np.array([1.0, 0.0, 1.0, 0.0])
    w, _ = _logreg(X, y, l2=1e-2)
    assert np.all(np.isfinite(w)) and float(w[0]) > 0.0

    m = PairwiseMatrix(3)
    m.add(0, 1, 0.8)
    m.add(1, 2, 0.7)
    m.add(0, 2, 0.9)
    c = bradley_terry(m)
    with pytest.raises(ValueError, match="1D"):
        LinearBlend().fit_pairwise({"d": c}, ["d"], np.ones((3, 2)))
    with pytest.raises(ValueError, match="1D"):
        LinearBlend().fit_pointwise({"d": c}, ["d"], np.ones((3, 2)))
