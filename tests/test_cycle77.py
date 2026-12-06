"""Cycle 77 regression tests: exact cross-component unidentifiability & bridge-edge D-optimal scheduling under prior=0.0."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pairsort.blend import LinearBlend
from pairsort.couple import bradley_terry
from pairsort.pairwise import PairwiseMatrix
from pairsort.result import Item, SortResult
from pairsort.schedule import active_pairs


def test_component_ids_and_cross_component_pair_stderr_under_prior_zero():
    m = PairwiseMatrix(6)
    m.add(0, 1, 0.9)
    m.add(2, 3, 0.8)
    m.add(4, 5, 0.7)

    cids = m.component_ids()
    assert m.connected_components() == 3
    assert cids[0] == cids[1]
    assert cids[2] == cids[3]
    assert cids[4] == cids[5]
    assert len({int(cids[0]), int(cids[2]), int(cids[4])}) == 3

    c0 = bradley_terry(m, prior=0.0)
    # Within-component Fisher SE is exact: 1 / sqrt(p*(1-p)) = 1 / sqrt(0.09) = 10/3
    assert c0.pair_stderr(0, 1) == pytest.approx(1.0 / math.sqrt(0.9 * 0.1), rel=1e-4)
    assert c0.pair_stderr(2, 3) == pytest.approx(1.0 / math.sqrt(0.8 * 0.2), rel=1e-4)
    # Cross-component contrasts are unidentifiable -> +inf; self-contrast -> 0.0
    assert math.isinf(c0.pair_stderr(0, 2))
    assert math.isinf(c0.pair_stderr(1, 5))
    assert c0.pair_stderr(0, 0) == 0.0

    # Regularized prior > 0 remains strictly identifiable with finite cross-component SE > within-component SE
    c_reg = bradley_terry(m, prior=0.5)
    assert c_reg.component_ids is None
    assert math.isfinite(c_reg.pair_stderr(0, 2))


def test_active_pairs_bridges_all_disconnected_components_in_c_minus_1_picks():
    m = PairwiseMatrix(6)
    m.add(0, 1, 0.85)
    m.add(2, 3, 0.80)
    m.add(4, 5, 0.75)
    asked = {(0, 1), (2, 3), (4, 5)}

    c0 = bradley_terry(m, prior=0.0)
    picks = active_pairs(c0, asked, n_pairs=2)
    assert len(picks) == 2

    # Adding the 2 picked edges must connect all 3 components into 1 connected graph!
    m2 = m.copy()
    for a, b in picks:
        m2.add(a, b, 0.5)
    assert m2.connected_components() == 1


def test_rank_intervals_propagate_cross_component_uncertainty():
    m = PairwiseMatrix(4)
    m.add(0, 1, 0.9)
    m.add(2, 3, 0.8)
    c0 = bradley_terry(m, prior=0.0)
    fused, Z, w = LinearBlend().fuse({"q": c0}, ["q"])
    assert fused.component_ids is not None

    res = SortResult(
        items=[Item(f"x{i}", f"item {i}") for i in range(4)],
        dims=["q"],
        order=[int(i) for i in fused.order],
        fused=fused,
        per_dim={"q": c0},
        matrices={"q": m},
        features=Z,
        weights={"q": float(w[0])},
        abstained=False,
        reason="ok",
        audit=[],
        usage={"pairs": 2, "pairs_possible": 6, "questions": 4},
        config={"norm": "z", "coupling": "bt"},
    )
    ri = res.rank_intervals(n_samples=1000, seed=42)
    # Component winners x0 and x2 are in disconnected components -> neither should have p_best=1.0
    assert 0.15 < ri["x0"]["p_best"] < 0.85
    assert 0.15 < ri["x2"]["p_best"] < 0.85
    assert ri["x0"]["hi"] >= 3 and ri["x2"]["hi"] >= 3
