"""Cycle 16 tests: flat-dimension Laplace covariance, prior=0 unobserved stderr, Luce k-way choices, calibration orientation/norm."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from pairsort.backends.mock import SyntheticJudge
from pairsort.blend import LinearBlend
from pairsort.calibrate import Profile, calibrate_profile, sigmoid
from pairsort.couple import bradley_terry, pkpd, wlw
from pairsort.pairwise import PairwiseMatrix
from pairsort.sorter import Dimension, Item, PairSorter


def test_flat_and_cyclic_dimensions_preserve_laplace_covariance():
    # Case 1: All 50/50 ties -> log_strength = [0, 0, 0, 0] (sd == 0)
    m_tie = PairwiseMatrix(4)
    for i in range(4):
        for j in range(i + 1, 4):
            m_tie.add(i, j, 0.5)
    bt_tie = bradley_terry(m_tie, prior=0.5)
    assert float(np.std(bt_tie.log_strength)) < 1e-12
    fused, _, _ = LinearBlend(norm="z").fuse({"q": bt_tie}, ["q"])
    assert fused.cov is not None
    assert np.all(fused.stderr > 0.1)
    assert fused.pair_stderr(0, 1) > 0.1

    # Case 2: Symmetric 3-cycle A>B>C>A inside PairSorter -> win_prob CI must bracket 0.5 honestly
    def _cycle(q, a, b):
        # A beats B, B beats C, C beats A
        cyc = {("A", "B"): 0.8, ("B", "C"): 0.8, ("C", "A"): 0.8}
        ka, kb = a.strip().split()[-1], b.strip().split()[-1]
        if (ka, kb) in cyc:
            return cyc[(ka, kb)]
        if (kb, ka) in cyc:
            return 1.0 - cyc[(kb, ka)]
        return 0.5

    res = PairSorter(_cycle, [Dimension("q", "Which?")], coupling="bt").sort([Item("A", "A"), Item("B", "B"), Item("C", "C")])
    p, lo, hi = res.win_prob("A", "B", ci=True)
    assert p == pytest.approx(0.5, abs=1e-6)
    assert lo < 0.35 and hi > 0.65  # honest uncertainty, NOT degenerate [0.5, 0.5]
    ri = res.rank_intervals(n_samples=1000, seed=0)
    assert ri["A"]["lo"] == 1 and ri["A"]["hi"] == 3


def test_bt_zero_prior_unobserved_items_have_infinite_stderr():
    # Empty matrix with prior=0.0 -> all stderr must be inf (zero Fisher info)
    m_empty = PairwiseMatrix(4)
    c_empty = bradley_terry(m_empty, prior=0.0)
    assert np.all(np.isinf(c_empty.stderr))

    # Partially observed: items 0 & 1 compared, item 2 isolated
    m_part = PairwiseMatrix(3)
    m_part.add(0, 1, 0.7)
    c_part = bradley_terry(m_part, prior=0.0)
    assert math.isfinite(float(c_part.stderr[0]))
    assert math.isfinite(float(c_part.stderr[1]))
    assert math.isinf(float(c_part.stderr[2]))

    # Large-K / compute_cov=False path also flags unobserved items as inf at prior=0.0
    c_nocov = bradley_terry(m_part, prior=0.0, compute_cov=False)
    assert math.isfinite(float(c_nocov.stderr[0]))
    assert math.isinf(float(c_nocov.stderr[2]))


def test_pairwise_add_choice_luce_exact_recovery_and_add_ranking():
    # 1) m=2 matches add() identically
    m1 = PairwiseMatrix(3)
    m2 = PairwiseMatrix(3)
    m1.add(0, 2, 0.75, weight=2.0)
    m2.add_choice([0, 2], [0.75, 0.25], weight=2.0)
    np.testing.assert_allclose(m1.wins, m2.wins)
    np.testing.assert_allclose(m1.n, m2.n)

    # 2) One-hot top-1 choice adds wins ONLY for winner vs losers, zero weight between losers
    m_top1 = PairwiseMatrix(4)
    m_top1.add_choice([0, 1, 2, 3], [0.0, 1.0, 0.0, 0.0], weight=1.5)
    assert m_top1.n[1, 0] == pytest.approx(1.5)
    assert m_top1.wins[1, 0] == pytest.approx(1.5)
    assert m_top1.n[0, 2] == pytest.approx(0.0)
    assert m_top1.n[2, 3] == pytest.approx(0.0)

    # 3) Exact Luce probabilities over 4-way subsets recover true theta under BT (prior=0), PKPD, and WLW
    theta = np.array([1.8, 0.6, -0.3, -0.9, -1.2], dtype=float)
    theta -= theta.mean()
    m_luce = PairwiseMatrix(5)
    for sub in ([0, 1, 2, 3], [1, 2, 3, 4], [0, 2, 4]):
        sub_t = theta[sub]
        q = np.exp(sub_t - sub_t.max())
        q /= q.sum()
        m_luce.add_choice(sub, q)
    assert m_luce.complete
    c_bt = bradley_terry(m_luce, prior=0.0)
    np.testing.assert_allclose(c_bt.log_strength, theta, atol=1e-5)
    c_pkpd = pkpd(m_luce)
    np.testing.assert_allclose(c_pkpd.log_strength, theta, atol=1e-4)
    c_wlw = wlw(m_luce)
    np.testing.assert_allclose(c_wlw.log_strength, theta, atol=1e-4)

    # 4) add_ranking records strict pairwise order
    m_rank = PairwiseMatrix(4)
    m_rank.add_ranking([3, 1, 0, 2], weight=1.0)
    assert m_rank.complete
    assert m_rank.P[3, 1] == pytest.approx(1.0)
    assert m_rank.P[1, 2] == pytest.approx(1.0)
    assert list(bradley_terry(m_rank).order) == [3, 1, 0, 2]

    with pytest.raises(ValueError, match="distinct"):
        m_rank.add_choice([0, 0], [0.5, 0.5])
    with pytest.raises(ValueError, match="distinct"):
        m_rank.add_ranking([1, 1])


def test_calibrate_profile_orientation_norm_and_profile_save(tmp_path):
    # Pre-sorted items (strictly ascending truth) with overconfident noisy judge
    K = 16
    vals = np.linspace(-1.0, 1.0, K)
    truth = {f"p{i}": {"d1": float(vals[i]), "d2": float(vals[i]) * 0.8} for i in range(K)}
    overall = {f"p{i}": float(vals[i]) for i in range(K)}
    items = [Item(f"p{i}", f"item {i}") for i in range(K)]
    j = SyntheticJudge(
        truth,
        questions={"d1": "q1?", "d2": "q2?"},
        beta=1.0,
        overconfidence=4.5,
        opinion_noise=2.0,
        position_bias=0.0,
        seed=42,
    )
    res = PairSorter(j, [Dimension("d1", "q1?"), Dimension("d2", "q2?")], pair_strategy="round_robin", norm="rankgauss").sort(items)

    prof, rep = calibrate_profile(
        res,
        {"d1": {k: v["d1"] for k, v in truth.items()}, "d2": {k: v["d2"] for k, v in truth.items()}},
        overall=overall,
        cv_folds=2,
        seed=0,
    )
    assert prof.meta["norm"] == "rankgauss"
    assert prof.temperature("d1") > 1.2
    assert rep["per_dim"]["d1"]["calibrated_cv"]["nll"] < rep["per_dim"]["d1"]["raw"]["nll"]

    # Profile.save creates nested parent dirs and emits strict RFC-8259 JSON even with NaN in meta
    prof.meta["extra_nan"] = float("nan")
    nested = tmp_path / "nested" / "sub" / "profile.json"
    prof.save(nested)
    raw = json.loads(nested.read_text(encoding="utf-8"))
    assert raw["meta"]["extra_nan"] is None
    loaded = Profile.load(nested)
    assert loaded.temperatures == prof.temperatures
