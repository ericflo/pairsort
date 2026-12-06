import itertools

import numpy as np
import pytest

from pairsort import PairwiseMatrix, bradley_terry, couple, pkpd, symmetrize
from pairsort.calibrate import apply_temperature, ece, fit_temperature, sigmoid
from pairsort.couple import win_rate
from pairsort.metrics import kendall_tau, roc_auc, roc_curve, spearman
from pairsort.schedule import active_pairs, random_pairs, round_robin, swiss_pairs


def consistent(p):
    """P_ij = p_i / (p_i + p_j) — the case where Eq.7 is exact."""
    p = np.asarray(p, dtype=float)
    return p[:, None] / (p[:, None] + p[None, :])


# ---------------------------------------------------------------- PKPD Eq.7
def test_pkpd_recovers_posteriors_on_consistent_matrix():
    rng = np.random.default_rng(0)
    for K in (2, 3, 5, 8, 12):
        p = rng.dirichlet(np.ones(K))
        # keep entries inside the clip range so the recovery is exact
        p = np.clip(p, 0.02, None)
        p /= p.sum()
        c = pkpd(consistent(p))
        np.testing.assert_allclose(c.posterior, p, atol=1e-9)
        assert c.posterior[c.order[0]] == pytest.approx(p.max())


def test_pkpd_eq7_matches_formula_by_hand():
    P = np.array([[np.nan, 0.8, 0.6], [0.2, np.nan, 0.3], [0.4, 0.7, np.nan]])
    K = 3
    raw = [1 / (sum(1 / P[i, j] for j in range(K) if j != i) - (K - 2)) for i in range(K)]
    raw = np.array(raw) / sum(raw)
    np.testing.assert_allclose(pkpd(P).posterior, raw)


def test_pkpd_clips_and_stays_finite():
    P = np.array([[np.nan, 1.0, 1.0], [0.0, np.nan, 0.5], [0.0, 0.5, np.nan]])
    c = pkpd(P)
    assert np.isfinite(c.posterior).all() and abs(c.posterior.sum() - 1) < 1e-12
    assert c.order[0] == 0


def test_pkpd_requires_complete_matrix():
    m = PairwiseMatrix(3)
    m.add(0, 1, 0.7)
    with pytest.raises(ValueError):
        pkpd(m)


# ---------------------------------------------------------------- Bradley–Terry
def test_bt_converges_to_true_strengths():
    rng = np.random.default_rng(1)
    s = np.exp(rng.normal(size=10))
    P = s[:, None] / (s[:, None] + s[None, :])
    m = PairwiseMatrix.from_probabilities(P)
    c = bradley_terry(m, prior=0.0, tol=1e-12)
    true_ls = np.log(s) - np.log(s).mean()
    np.testing.assert_allclose(c.log_strength, true_ls, atol=1e-6)
    assert c.iterations < 2000


def test_bt_handles_sparse_and_undefeated():
    m = PairwiseMatrix(4)
    m.add(0, 1, 1.0)
    m.add(1, 2, 1.0)
    m.add(2, 3, 1.0)  # a chain, never 0 vs 3
    c = bradley_terry(m)
    assert np.isfinite(c.log_strength).all()
    assert list(c.order) == [0, 1, 2, 3]


def test_bt_handles_intransitive_cycle():
    m = PairwiseMatrix(3)
    m.add(0, 1, 0.9)
    m.add(1, 2, 0.9)
    m.add(2, 0, 0.9)
    c = bradley_terry(m)
    np.testing.assert_allclose(c.posterior, np.ones(3) / 3, atol=1e-6)


def test_bt_beats_winrate_on_uneven_schedule():
    # item 0 only ever plays the strongest item and loses narrowly; item 3 only beats the weakest
    s = np.array([2.0, 4.0, 1.0, 1.2, 0.2])
    P = s[:, None] / (s[:, None] + s[None, :])
    m = PairwiseMatrix(5)
    for i, j in [(0, 1), (1, 2), (2, 4), (3, 4), (1, 3), (0, 2)]:
        m.add(i, j, P[i, j])
    tau_bt = kendall_tau(bradley_terry(m, prior=0.1).log_strength, np.log(s))
    tau_wr = kendall_tau(win_rate(m).log_strength, np.log(s))
    assert tau_bt >= tau_wr


def test_couple_auto_picks_method():
    P = consistent([0.5, 0.3, 0.2])
    assert couple(P).method == "pkpd"
    m = PairwiseMatrix(3)
    m.add(0, 1, 0.6)
    assert couple(m).method == "bt"
    assert couple(consistent(np.ones(20) / 20)).method == "bt"  # K > 12


def test_implied_pairwise_is_consistent():
    c = pkpd(consistent([0.6, 0.3, 0.1]))
    M = c.implied()
    np.testing.assert_allclose(M + M.T, np.ones((3, 3)))
    np.testing.assert_allclose(M[0, 1], 0.6 / 0.9, atol=1e-9)


# ---------------------------------------------------------------- pairwise matrix
def test_symmetrize_cancels_constant_position_bias():
    p, bias = 0.7, 0.15
    q_ij = p + bias  # i shown first, judge leans toward first slot
    q_ji = (1 - p) + bias  # j shown first
    assert symmetrize(q_ij, q_ji) == pytest.approx(p)


def test_matrix_antisymmetric_and_averages_repeats():
    m = PairwiseMatrix(3)
    m.add(0, 1, 0.8)
    m.add(1, 0, 0.4)  # i.e. P(0 beats 1) = 0.6
    assert m.P[0, 1] == pytest.approx(0.7)
    assert m.P[1, 0] == pytest.approx(0.3)
    assert np.isnan(m.P[0, 2]) and not m.complete and m.n_pairs == 1
    assert m.add_both_orders(0, 2, 0.9, 0.3) == pytest.approx(0.8)


# ---------------------------------------------------------------- calibration
def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(2)
    z = rng.normal(0, 1.5, 20000)
    y = rng.random(20000) < sigmoid(z)  # calibrated truth
    p_over = sigmoid(3.0 * z)  # judge 3x overconfident
    T = fit_temperature(p_over, y)
    assert T == pytest.approx(3.0, rel=0.08)
    assert ece(apply_temperature(p_over, T), y) < ece(p_over, y) / 3


# ---------------------------------------------------------------- metrics
def test_auc_and_roc():
    assert roc_auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert roc_auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert roc_auc([0.5, 0.5], [1, 0]) == 0.5
    fpr, tpr, _ = roc_curve([0.9, 0.8, 0.2, 0.1], [1, 0, 1, 0])
    assert fpr[0] == 0 and tpr[-1] == 1 and fpr[-1] == 1


def test_kendall_spearman():
    assert kendall_tau([1, 2, 3], [1, 2, 3]) == 1.0
    assert kendall_tau([1, 2, 3], [3, 2, 1]) == -1.0
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)


# ---------------------------------------------------------------- schedules
def test_schedules():
    assert len(round_robin(6)) == 15
    pr = random_pairs(10, 20, seed=0)
    assert len(pr) == 20 and len(set(pr)) == 20 and all(i < j for i, j in pr)
    deg = np.bincount(np.array(pr).ravel(), minlength=10)
    assert deg.max() - deg.min() <= 2  # balanced
    sw = swiss_pairs(np.arange(8)[::-1], asked=set(), seed=0)
    assert sw[0] == (0, 1)
    c = bradley_terry(PairwiseMatrix.from_probabilities(consistent(np.arange(1, 7))))
    ap = active_pairs(c, asked={(0, 1)}, n_pairs=3)
    assert (0, 1) not in ap and len(ap) == 3


def test_every_pair_is_distinct():
    for k in (3, 7, 12):
        pairs = random_pairs(k, k * (k - 1) // 2, seed=1)
        assert sorted(pairs) == list(itertools.combinations(range(k), 2))


# ---------------------------------------------------------------- Cycle 1 mathematical & algorithmic tests
def test_pairwise_validation_bias_and_graph_diagnostics():
    from pairsort.pairwise import position_bias

    m = PairwiseMatrix(3)
    with pytest.raises(IndexError):
        m.add(-1, 0, 0.5)
    with pytest.raises(IndexError):
        m.add(0, 3, 0.5)
    with pytest.raises(ValueError):
        m.add(0, 1, float("nan"))
    with pytest.raises(ValueError):
        m.add(0, 1, 1.2)
    with pytest.raises(ValueError):
        m.add(0, 1, 0.5, weight=0.0)

    # Lower-triangle-only observed matrix is preserved
    P_lower = np.array([[np.nan, np.nan, np.nan], [0.8, np.nan, np.nan], [0.2, 0.6, np.nan]])
    m_low = PairwiseMatrix.from_probabilities(P_lower)
    assert m_low.complete
    assert m_low.P[0, 1] == pytest.approx(0.2)
    assert m_low.P[0, 2] == pytest.approx(0.8)
    assert m_low.P[1, 2] == pytest.approx(0.4)

    # Position bias estimation
    assert position_bias(0.7 + 0.12, 0.3 + 0.12) == pytest.approx(0.12)

    # Connected components & intransitivity
    m_disc = PairwiseMatrix(4)
    m_disc.add(0, 1, 0.8)
    m_disc.add(2, 3, 0.7)
    assert m_disc.connected_components() == 2
    assert np.isnan(m_disc.intransitivity_rate())

    m_cyc = PairwiseMatrix(3)
    m_cyc.add(0, 1, 0.9)
    m_cyc.add(1, 2, 0.9)
    m_cyc.add(2, 0, 0.9)
    assert m_cyc.connected_components() == 1
    assert m_cyc.intransitivity_rate() == pytest.approx(1.0)

    m_trans = PairwiseMatrix(3)
    m_trans.add(0, 1, 0.9)
    m_trans.add(1, 2, 0.9)
    m_trans.add(0, 2, 0.95)
    assert m_trans.intransitivity_rate() == pytest.approx(0.0)


def test_bt_exact_map_laplace_cov_and_implied_safety():
    from pairsort.couple import _bt_grad_hess, _center_cov

    # Skewed strengths where mid-loop geometric rescaling would drift from true MAP
    s = np.array([25.0, 1.0, 0.9, 0.8, 0.7, 0.6])
    P = s[:, None] / (s[:, None] + s[None, :])
    m = PairwiseMatrix.from_probabilities(P)
    c = bradley_terry(m, prior=0.5, tol=1e-11)
    assert c.iterations < 30
    assert c.cov is not None and c.cov.shape == (6, 6)
    # Check covariance symmetry and positive semi-definiteness
    np.testing.assert_allclose(c.cov, c.cov.T, atol=1e-12)
    assert np.linalg.eigvalsh(c.cov).min() >= -1e-10

    # Verify pair_stderr reflects graph distance on a chain 0-1-2-3-4
    chain = PairwiseMatrix(5)
    for i in range(4):
        chain.add(i, i + 1, 0.6)
    cc = bradley_terry(chain, prior=0.05)
    assert cc.pair_stderr(0, 1) < cc.pair_stderr(0, 4)

    # Confidence intervals & single-item edge case
    lo, hi = cc.ci(0.95)
    assert np.all(lo < cc.log_strength) and np.all(cc.log_strength < hi)
    c1 = bradley_terry(PairwiseMatrix(1))
    assert c1.posterior.tolist() == [1.0] and c1.stderr.tolist() == [0.0]

    # Scalar implied matches full matrix and handles extreme values without overflow
    M = c.implied()
    assert float(c.implied(0, 5)) == pytest.approx(float(M[0, 5]))
    extreme = bradley_terry(PairwiseMatrix(2))
    extreme.log_strength = np.array([1000.0, -1000.0])
    assert float(extreme.implied(0, 1)) == 1.0 and float(extreme.implied(1, 0)) == 0.0


def test_wlw_coupler_exact_and_robust():
    from pairsort import wlw

    rng = np.random.default_rng(7)
    p = rng.dirichlet(np.ones(6))
    p = np.clip(p, 0.03, None)
    p /= p.sum()
    # Complete consistent recovery
    c_full = wlw(consistent(p))
    np.testing.assert_allclose(c_full.posterior, p, atol=1e-11)
    assert couple(consistent(p), "wlw").method == "wlw"

    # Sparse connected consistent recovery (spanning tree + 1 chord)
    m = PairwiseMatrix(6)
    P = consistent(p)
    for i in range(5):
        m.add(i, i + 1, P[i, i + 1])
    m.add(0, 5, P[0, 5])
    c_sparse = wlw(m)
    np.testing.assert_allclose(c_sparse.posterior, p, atol=1e-11)

    # Intransitive cycle remains strictly positive and uniform
    cyc = PairwiseMatrix(3)
    cyc.add(0, 1, 0.9)
    cyc.add(1, 2, 0.9)
    cyc.add(2, 0, 0.9)
    c_cyc = wlw(cyc)
    np.testing.assert_allclose(c_cyc.posterior, np.ones(3) / 3, atol=1e-9)


def test_kendall_tau_matches_bruteforce_with_ties():
    def brute_tau_b(a, b):
        conc = disc = ta = tb = 0
        for i, j in itertools.combinations(range(len(a)), 2):
            da, db = np.sign(a[i] - a[j]), np.sign(b[i] - b[j])
            if da == 0 and db == 0:
                continue
            if da == 0:
                ta += 1
            elif db == 0:
                tb += 1
            elif da == db:
                conc += 1
            else:
                disc += 1
        d = np.sqrt((conc + disc + ta) * (conc + disc + tb))
        return float((conc - disc) / d) if d else float("nan")

    rng = np.random.default_rng(123)
    for _ in range(100):
        n = int(rng.integers(2, 35))
        # Discrete values force heavy ties and joint ties
        a = rng.integers(0, max(2, n // 3), size=n).astype(float)
        b = rng.integers(0, max(2, n // 3), size=n).astype(float)
        got = kendall_tau(a, b)
        exp = brute_tau_b(a, b)
        if np.isnan(exp):
            assert np.isnan(got)
        else:
            assert got == pytest.approx(exp, abs=1e-12)
    assert np.isnan(kendall_tau([1.0, float("nan")], [1.0, 2.0]))


def test_metrics_nan_safety_and_new_metrics():
    from pairsort.metrics import ndcg, pair_scores_labels, pairwise_accuracy, rbo, top_k_recall

    P = np.array([[np.nan, 0.9, 0.1], [0.1, np.nan, 0.9], [0.9, 0.1, np.nan]])
    truth = np.array([2.0, 1.0, np.nan])
    assert pairwise_accuracy(P, truth) == pytest.approx(1.0)
    s, y = pair_scores_labels(P, truth)
    assert len(s) == 1 and len(y) == 1

    fpr, tpr, thr = roc_curve([], [])
    assert len(fpr) == 1
    assert np.isnan(top_k_recall([1, 2], [1, 2], 0))
    assert top_k_recall([3, 2, 1, 0], [5, 5, 5, 1], 2) == pytest.approx(1.0)

    assert ndcg([3, 2, 1, 0], [10, 5, 2, 0]) == pytest.approx(1.0)
    assert ndcg([0, 1, 2, 3], [10, 5, 2, 0], k=2) < ndcg([3, 2, 1, 0], [10, 5, 2, 0], k=2)
    assert rbo(["a", "b", "c", "d"], ["a", "b", "c", "d"], p=0.8) == pytest.approx(1.0)
    assert rbo(["a", "b"], ["c", "d"], p=0.8) == pytest.approx(0.0)
    # Swapping top two hurts RBO more than swapping bottom two
    assert rbo(["b", "a", "c", "d"], ["a", "b", "c", "d"], p=0.7) < rbo(["a", "b", "d", "c"], ["a", "b", "c", "d"], p=0.7)


def test_calibrate_validation_adaptive_ece_and_profile_compat(tmp_path):
    from pairsort.calibrate import Profile, adaptive_ece, brier_skill_score

    with pytest.raises(ValueError):
        apply_temperature(0.7, 0.0)
    with pytest.raises(ValueError):
        apply_temperature(0.7, -1.0)
    with pytest.raises(ValueError):
        fit_temperature([0.8, 0.2], [1.0])

    # Adaptive ECE and Brier skill score
    rng = np.random.default_rng(9)
    z = rng.normal(0, 1.5, 5000)
    y = (rng.random(5000) < sigmoid(z)).astype(float)
    p_cal = sigmoid(z)
    p_over = sigmoid(3.0 * z)
    assert adaptive_ece(p_cal, y) < adaptive_ece(p_over, y) / 3
    assert brier_skill_score(p_cal, y) > 0.2

    # Forward-compatible Profile loading
    pf = tmp_path / "prof.json"
    pf.write_text('{"temperatures": {"a": 1.5}, "unknown_future_key": 42}\n', encoding="utf-8")
    loaded = Profile.load(pf)
    assert loaded.temperature("a") == 1.5


def test_active_pairs_sherman_morrison_bridges_and_focus_top_k():
    # Two disconnected components {0,1,2} and {3,4,5}: covariance-aware active_pairs should bridge them
    m = PairwiseMatrix(6)
    for a, b in [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]:
        m.add(a, b, 0.55)
    c = bradley_terry(m, prior=0.1)
    picks = active_pairs(c, asked={(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)}, n_pairs=3)
    assert len(picks) == 3
    # All picks bridge the two components and spread across distinct vertices
    assert all((i < 3) != (j < 3) for i, j in picks)
    assert len({x for p in picks for x in p}) >= 4

    # focus_top_k prioritizes items near top-2 over bottom items
    ls = np.array([3.0, 2.9, 2.8, -2.8, -2.9, -3.0])
    from pairsort.couple import Coupled

    post = np.exp(ls - ls.max())
    post /= post.sum()
    c_top = Coupled(post, "bt", log_strength=ls, stderr=np.full(6, 0.5), cov=0.25 * np.eye(6))
    top_picks = active_pairs(c_top, asked=set(), n_pairs=3, focus_top_k=2)
    # Every picked pair should involve the top cluster {0,1,2}, not the bottom cluster {3,4,5}
    assert all(i < 3 and j < 3 for i, j in top_picks)

    # Large-K fallback (>800) executes cleanly
    K_big = 820
    ls_big = np.linspace(2.0, -2.0, K_big)
    p_big = np.exp(ls_big - ls_big.max())
    p_big /= p_big.sum()
    c_big = Coupled(p_big, "bt", log_strength=ls_big, stderr=np.full(K_big, 0.4))
    big_picks = active_pairs(c_big, asked=set(), n_pairs=20)
    assert len(big_picks) == 20 and len(set(big_picks)) == 20
