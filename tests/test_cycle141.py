"""Cycle 141 tests: Jacobi-scaled Bradley-Terry covariance, exact precision-space pairwise-meta covariance,
LinearBlend active-dim covariance & enum normalization, and calibrate/Profile input validation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pairsort import Item, LinearBlend, PairwiseMatrix, Profile, bradley_terry, calibrate_profile, couple, pkpd
from pairsort.backends.mock import SyntheticJudge
from pairsort.blend import _pairwise_meta_post, dimension_features
from pairsort.calibrate import reliability
from pairsort.couple import Coupled, _jacobi_laplacian_pinv
from pairsort.sorter import PairSorter


def test_bradley_terry_jacobi_cov_prevents_hard_win_and_scale_disparity_stderr_collapse() -> None:
    # 1. Realistic K=30 unit-weight graph with a single hard win (p=1.0) for item 0 under prior=0.0.
    pm30 = PairwiseMatrix(30)
    for i in range(1, 30):
        for j in range(i + 1, 30):
            pm30.add(i, j, 0.55)
    pm30.add(0, 1, 1.0)
    c30 = bradley_terry(pm30, prior=0.0, compute_cov=True)
    assert c30.stderr is not None and c30.cov is not None
    assert c30.stderr[0] > 1e3
    assert c30.pair_stderr(0, 1) > 1e3
    assert 0.05 < c30.pair_stderr(1, 2) < 1.0

    # 2. Disconnected components with extreme weight disparity under prior=0.0:
    # high-weight component {2, 3} must never wipe out independent component {0, 1}.
    pm_disc = PairwiseMatrix(4)
    pm_disc.add(0, 1, 1.0 - 1e-12, weight=1.0)
    pm_disc.add(2, 3, 0.6, weight=1e4)
    c_disc = bradley_terry(pm_disc, prior=0.0, compute_cov=True)
    assert c_disc.stderr is not None and c_disc.cov is not None
    assert c_disc.stderr[0] > 1e3 and c_disc.stderr[1] > 1e3
    assert c_disc.pair_stderr(0, 1) > 1e3
    assert math.isinf(c_disc.pair_stderr(0, 2))
    assert c_disc.pair_stderr(2, 3) == pytest.approx(1.0 / math.sqrt(0.24 * 1e4), rel=1e-4)

    # 3. Single connected component with 1e16 weight ratio under prior=0.0.
    pm_conn = PairwiseMatrix(3)
    pm_conn.add(0, 1, 0.6, weight=1e-12)
    pm_conn.add(1, 2, 0.6, weight=1e4)
    c_conn = bradley_terry(pm_conn, prior=0.0, compute_cov=True)
    assert c_conn.stderr is not None
    e01 = math.exp(-abs(float(c_conn.log_strength[0] - c_conn.log_strength[1])))
    w01 = 1e-12 * e01 / ((1.0 + e01) ** 2)
    assert c_conn.pair_stderr(0, 1) == pytest.approx(1.0 / math.sqrt(w01), rel=1e-10)

    # 4. prior > 0.0 with extreme vote weight alongside an unobserved item (cond ~ 1e14).
    pm_prior = PairwiseMatrix(3)
    pm_prior.add(0, 1, 0.6, weight=1e8)
    c_prior = bradley_terry(pm_prior, prior=1e-6, compute_cov=True)
    assert c_prior.stderr is not None
    # Exact analytic Var(theta_0 - theta_2) = 1/(4*w01) + 1/(2*p0) + 1/p2 ~= 3e6 => pair_se ~= 1735.
    e0 = math.exp(-abs(float(c_prior.log_strength[0])))
    p0 = 2.0 * 1e-6 * e0 / ((1.0 + e0) ** 2)
    p2 = 0.5 * 1e-6
    expected_se02 = math.sqrt(1.0 / (4.0 * 0.24 * 1e8) + 1.0 / (2.0 * p0) + 1.0 / p2)
    assert c_prior.pair_stderr(0, 2) == pytest.approx(expected_se02, rel=1e-3)
    assert c_prior.stderr[2] > 500.0

    # 5. Asymmetric dumbbell cut with Rayleigh polish resolves bridge variance exactly;
    # without edges (pure dense matrix below rcond) marks affected nodes inf (never fake 1e-6).
    wb = 1e-15
    H_db = np.array(
        [
            [10.0, -10.0, 0.0, 0.0],
            [-10.0, 10.0 + wb, -wb, 0.0],
            [0.0, -wb, 7.0 + wb, -7.0],
            [0.0, 0.0, -7.0, 7.0],
        ],
        dtype=float,
    )
    _, bad_no_edges = _jacobi_laplacian_pinv(H_db, rcond=1e-13)
    assert bool(np.all(bad_no_edges))
    cov_db, bad_edges = _jacobi_laplacian_pinv(
        H_db,
        rcond=1e-13,
        edges=(np.array([0, 1, 2]), np.array([1, 2, 3]), np.array([10.0, wb, 7.0])),
    )
    assert not bool(np.any(bad_edges))
    var12 = float(cov_db[1, 1] + cov_db[2, 2] - 2.0 * cov_db[1, 2])
    assert var12 == pytest.approx(1.0 / wb, rel=1e-6)

    # 6. Empty Coupled without log_strength emits zero RuntimeWarnings; couple() normalizes method.
    empty = Coupled(np.empty(0, dtype=float), "bt")
    assert empty.log_strength.shape == (0,)
    c_norm = couple(pm_prior, method="  BT  ")
    assert c_norm.method == "bt"
    with pytest.raises(ValueError, match="unknown coupling method"):
        couple(pm_prior, method=123)  # type: ignore[arg-type]


def test_pairwise_meta_precision_update_preserves_existing_uncertainty_and_exact_bridging() -> None:
    items3 = [Item(f"i{k}", f"item {k}") for k in range(3)]
    pm1 = PairwiseMatrix(3)
    pm1.add(0, 1, 0.6, weight=2.0)
    fused1 = bradley_terry(pm1, prior=0.0, compute_cov=True)
    se01_before = fused1.pair_stderr(0, 1)

    ans_tie = [{"ab": {"A": 0.5, "B": 0.5}, "ba": {"A": 0.5, "B": 0.5}}]
    new1, _, _ = _pairwise_meta_post(items3, fused1, [(1, 2)], ans_tie, meta_weight=3.0)
    assert new1.cov is not None and new1.stderr is not None
    # Comparing observed item 1 against unobserved stranger 2 must NOT shrink pair_stderr(0, 1).
    assert new1.pair_stderr(0, 1) == pytest.approx(se01_before, rel=1e-10)
    e12 = math.exp(-abs(float(new1.log_strength[1] - new1.log_strength[2])))
    w_curv12 = 3.0 * (e12 / ((1.0 + e12) ** 2))
    assert new1.pair_stderr(1, 2) == pytest.approx(1.0 / math.sqrt(w_curv12), rel=1e-10)
    assert new1.pair_stderr(0, 2) == pytest.approx(math.hypot(se01_before, 1.0 / math.sqrt(w_curv12)), rel=1e-10)
    assert float(np.min(np.linalg.eigvalsh(new1.cov))) >= -1e-10

    # Two disconnected components {0, 1} and {2, 3} bridged by pairwise_meta on (1, 2).
    items4 = [Item(f"i{k}", f"item {k}") for k in range(4)]
    pm2 = PairwiseMatrix(4)
    pm2.add(0, 1, 0.6, weight=2.0)
    pm2.add(2, 3, 0.6, weight=2.0)
    fused2 = bradley_terry(pm2, prior=0.0, compute_cov=True)
    se01_b = fused2.pair_stderr(0, 1)
    se23_b = fused2.pair_stderr(2, 3)

    new2, _, _ = _pairwise_meta_post(items4, fused2, [(1, 2)], ans_tie, meta_weight=3.0)
    assert new2.cov is not None and new2.component_ids is None
    assert new2.pair_stderr(0, 1) == pytest.approx(se01_b, rel=1e-10)
    assert new2.pair_stderr(2, 3) == pytest.approx(se23_b, rel=1e-10)
    e12_b = math.exp(-abs(float(new2.log_strength[1] - new2.log_strength[2])))
    w_curv_b = 3.0 * (e12_b / ((1.0 + e12_b) ** 2))
    assert new2.pair_stderr(1, 2) == pytest.approx(1.0 / math.sqrt(w_curv_b), rel=1e-10)
    assert new2.pair_stderr(0, 3) == pytest.approx(
        math.sqrt(se01_b ** 2 + se23_b ** 2 + 1.0 / w_curv_b), rel=1e-10
    )
    assert float(np.min(np.linalg.eigvalsh(new2.cov))) >= -1e-10


def test_linear_blend_active_cov_normalization_and_calibrate_profile_robustness() -> None:
    pm = PairwiseMatrix(3)
    pm.add(0, 1, 0.8)
    pm.add(1, 2, 0.7)
    pm.add(0, 2, 0.9)
    c_bt = bradley_terry(pm, compute_cov=True)
    c_pk = pkpd(pm)
    assert c_bt.cov is not None and c_pk.cov is None

    # Zero-weighted PKPD dimension must not discard Laplace covariance from active BT dimension.
    blend = LinearBlend(weights={"bt": 1.0, "pk": 0.0}, norm=" NONE ")
    assert blend.norm == "none"
    fused, _, _ = blend.fuse({"bt": c_bt, "pk": c_pk}, ["bt", "pk"])
    assert fused.cov is not None and fused.stderr is not None
    assert np.allclose(fused.cov, c_bt.cov)

    Z = dimension_features({"bt": c_bt}, ["bt"], norm="  RankGauss ")
    assert Z.shape == (3, 1)

    # calibrate_profile accepts blank/None sequence cells identically to dict labels, rejects str/bool.
    items = [Item(f"i{k}", f"item {k}") for k in range(4)]
    scores = {f"i{k}": {"q": float(4 - k)} for k in range(4)}
    judge = SyntheticJudge(scores, seed=0)
    res = PairSorter(judge, {"q": "Which is better?"}).sort(items)

    prof_seq, rep_seq = calibrate_profile(res, {"q": ["4.0", "", None, "1.0"]}, overall=["4.0", " ", None, "1.0"])
    prof_dict, rep_dict = calibrate_profile(
        res, {"q": {"i0": "4.0", "i1": "", "i2": None, "i3": "1.0"}}, overall={"i0": 4.0, "i3": 1.0}
    )
    assert prof_seq.temperature("q") == pytest.approx(prof_dict.temperature("q"))
    assert rep_seq["per_dim"]["q"]["n_pairs"] == rep_dict["per_dim"]["q"]["n_pairs"] == 1

    with pytest.raises(ValueError, match="1D sequence or dict"):
        calibrate_profile(res, {"q": "1234"})
    with pytest.raises(ValueError, match="not booleans"):
        calibrate_profile(res, {"q": [True, False, True, False]})

    # Profile raises clean ValueError (not TypeError) on None values.
    with pytest.raises(ValueError, match="temperature"):
        Profile(temperatures={"q": None})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="blend_weight"):
        Profile(blend_weights={"q": None})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="blend_bias"):
        Profile(blend_bias=None)  # type: ignore[arg-type]

    # reliability() normalizes strategy casing/whitespace.
    rel = reliability([0.2, 0.8, 0.6, 0.4], [0, 1, 1, 0], n_bins=2, strategy="  Quantile ")
    assert math.isfinite(rel.ece)
