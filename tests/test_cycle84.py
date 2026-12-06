"""Cycle 84 tests: permutation-invariant quantile ECE, exact tail fit_temperature, large-K component bridging, int guards."""

from __future__ import annotations

import numpy as np
import pytest

from pairsort.calibrate import adaptive_ece, ece, fit_temperature, reliability
from pairsort.couple import bradley_terry
from pairsort.pairwise import PairwiseMatrix
from pairsort.schedule import active_pairs, random_pairs, round_robin, swiss_pairs


def test_quantile_reliability_and_adaptive_ece_are_permutation_invariant():
    # Perfectly calibrated constant predictor sorted by outcome: true ECE is 0.0 (not 0.5!)
    p_const = np.full(20, 0.5)
    y_sorted = np.array([1.0] * 10 + [0.0] * 10)
    assert ece(p_const, y_sorted, n_bins=10) == pytest.approx(0.0, abs=1e-12)
    assert adaptive_ece(p_const, y_sorted, n_bins=10) == pytest.approx(0.0, abs=1e-12)

    # Discrete tied probabilities spanning bin boundaries: invariant across arbitrary permutations
    p_disc = np.array([0.1] * 4 + [0.5] * 8 + [0.9] * 4)
    y_disc = np.array([0.0, 0.0, 0.0, 1.0] + [1.0] * 5 + [0.0] * 3 + [1.0, 1.0, 1.0, 0.0])
    ref = reliability(p_disc, y_disc, n_bins=5, strategy="quantile")
    rng = np.random.default_rng(84)
    for _ in range(10):
        perm = rng.permutation(len(p_disc))
        rel = reliability(p_disc[perm], y_disc[perm], n_bins=5, strategy="quantile")
        assert rel.ece == pytest.approx(ref.ece, abs=1e-12)
        np.testing.assert_allclose(rel.mean_pred, ref.mean_pred, atol=1e-12)
        np.testing.assert_allclose(rel.frac_pos, ref.frac_pos, atol=1e-12)


def test_fit_temperature_tail_exact_and_calibrate_float_int_guards():
    # Extreme high-confidence separable split reaches exact lo boundary cleanly
    T = fit_temperature([0.999999, 0.000001], [1.0, 0.0], lo=0.05, hi=20.0)
    assert T == pytest.approx(0.05, abs=1e-9)

    with pytest.raises(ValueError, match="iters"):
        fit_temperature([0.8, 0.2], [1.0, 0.0], iters=10.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_bins"):
        reliability([0.8, 0.2], [1.0, 0.0], n_bins=5.5)  # type: ignore[arg-type]


def test_active_pairs_large_bridges_disconnected_components_in_c_minus_1_picks():
    # K=150, 3 internally connected components of 50 items each, compute_cov=False -> _active_pairs_large
    K = 150
    m = PairwiseMatrix(K)
    asked = []
    for block in range(3):
        base = block * 50
        for i in range(50):
            a = base + i
            b = base + ((i + 1) % 50)
            m.add(a, b, 0.65)
            asked.append((min(a, b), max(a, b)))
            c = base + ((i + 7) % 50)
            m.add(a, c, 0.72)
            asked.append((min(a, c), max(a, c)))

    coupled = bradley_terry(m, prior=0.0, compute_cov=False)
    assert coupled.cov is None
    assert coupled.component_ids is not None
    assert len(set(coupled.component_ids.tolist())) == 3

    picks = active_pairs(coupled, asked, n_pairs=6)
    assert len(picks) == 6
    # First 2 picks must bridge all 3 components into 1 connected graph (no redundant 3rd bridge)
    m_after_2 = m.copy()
    for a, b in picks[:2]:
        assert int(coupled.component_ids[a]) != int(coupled.component_ids[b])
        m_after_2.add(a, b, 0.5)
    assert m_after_2.connected_components() == 1
    # Remaining picks stay intra-component once bridged (or normal D-optimal)
    assert len(set(picks)) == 6

    # Large completely disconnected empty graph (C = 200 singletons) stays O(K) fast
    m_empty = PairwiseMatrix(200)
    c_empty = bradley_terry(m_empty, prior=0.0, compute_cov=False)
    picks_empty = active_pairs(c_empty, [], n_pairs=40)
    assert len(picks_empty) == 40
    assert len(set(picks_empty)) == 40


def test_schedule_rejects_bool_and_float_integer_arguments():
    for bad in (True, 3.5, -1):
        with pytest.raises(ValueError, match="k"):
            round_robin(bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        random_pairs(True, 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        random_pairs(4, 1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        swiss_pairs([1.0, 2.0, 3.0], [], n_pairs=1.5)  # type: ignore[arg-type]

    m = PairwiseMatrix(4)
    m.add(0, 1, 0.7)
    m.add(1, 2, 0.6)
    m.add(2, 3, 0.8)
    c = bradley_terry(m)
    with pytest.raises(ValueError, match="n_pairs"):
        active_pairs(c, [], n_pairs=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_m"):
        active_pairs(c, [], 2, top_m=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="focus_top_k"):
        active_pairs(c, [], 2, focus_top_k=1.5)  # type: ignore[arg-type]
