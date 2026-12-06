"""Cycle 116 regression tests: active_pairs focus_top_k un-lifted std0 on disconnected graphs, swiss/random guards, pkpd range & Coupled guards."""

from __future__ import annotations

import numpy as np
import pytest

from pairsort import Coupled, PairwiseMatrix, bradley_terry, pkpd
from pairsort.schedule import active_pairs, random_pairs, swiss_pairs


def test_active_pairs_focus_top_k_preserves_within_component_sharpness_on_disconnected_graph():
    # Two disconnected components:
    #   Component A (items 0..7): strong top pair (0, 1) far above weak bottom items (6, 7),
    #                             with unasked top pair (0, 1) and unasked bottom pair (6, 7).
    #   Component B (items 8, 9): a separate 2-item component.
    # Under prior=0.0, component_ids is set. Pick 1 must bridge A <-> B, and Pick 2 (after A and B
    # merge inside the batch) must focus on the top-2 boundary (items 0/1/2), NOT bottom items (6, 7)
    # whose variance is similar! Previously std0=100 flattened focus_top_k weights across all items.
    m = PairwiseMatrix(10)
    # Build tight stars/chains in Component A: 0,1 >> 2,3 >> 4,5 >> 6,7, leaving (0,1) and (6,7) unasked.
    # Give (6,7) slightly higher variance than (0,1) (fewer edges on 6 and 7) so WITHOUT sharp focus_top_k,
    # D-optimal would prefer (6,7) over (0,1)!
    for top in (0, 1):
        for mid in (2, 3, 4, 5):
            m.add(top, mid, 0.96, weight=2.0)
    m.add(2, 3, 0.55, weight=2.0)
    m.add(2, 4, 0.85, weight=2.0)
    m.add(3, 5, 0.85, weight=2.0)
    m.add(4, 5, 0.55, weight=2.0)
    m.add(4, 6, 0.90, weight=1.0)
    m.add(5, 7, 0.90, weight=1.0)
    # Component B:
    m.add(8, 9, 0.6, weight=2.0)

    c = bradley_terry(m, prior=0.0, compute_cov=True)
    assert c.component_ids is not None
    asked = {(i, j) for i in range(10) for j in range(i + 1, 10) if m.n[i, j] > 0}

    # Without focus_top_k, raw D-optimal picks the higher-variance bottom pair (6, 7) as Pick 2.
    picks_plain = active_pairs(c, asked, n_pairs=2)
    assert picks_plain[1] == (6, 7)

    # With focus_top_k=2 (un-lifted std0), Pick 1 still bridges A <-> B and Pick 2 targets (0, 1), NOT (6, 7).
    picks = active_pairs(c, asked, n_pairs=2, focus_top_k=2)
    assert len(picks) == 2
    a0, b0 = picks[0]
    assert int(c.component_ids[a0]) != int(c.component_ids[b0])
    assert picks[1] == (0, 1)


def test_schedule_random_and_swiss_validation():
    with pytest.raises(ValueError, match="non-negative"):
        random_pairs(-1, 5)
    assert random_pairs(0, 5) == []

    with pytest.raises(ValueError, match="1D"):
        swiss_pairs(np.zeros((2, 3)), asked=[])


def test_pkpd_range_validation_and_coupled_guards():
    # Raw matrix with out-of-[0, 1] off-diagonal probabilities must raise ValueError.
    P_neg = np.array([[0.5, -0.2], [1.2, 0.5]])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        pkpd(P_neg)
    P_high = np.array([[0.5, 5.0], [0.5, 0.5]])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        pkpd(P_high)

    # Coupled.__post_init__ validates 1D matching shapes.
    with pytest.raises(ValueError, match="1D"):
        Coupled(np.ones((2, 2)), "bt")
    with pytest.raises(ValueError, match="match posterior"):
        Coupled(np.array([0.5, 0.5]), "bt", log_strength=np.zeros(3))

    # Coupled.implied rejects bool/float scalar indices cleanly.
    c = Coupled(np.array([0.7, 0.3]), "bt")
    for bad_i, bad_j in [(True, 0), (0, False), (0.5, 1), (0, 1.0)]:
        with pytest.raises(ValueError, match="integers"):
            c.implied(bad_i, bad_j)
    assert c.implied(0, 1) == pytest.approx(0.7)
