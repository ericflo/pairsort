"""Cycle 92 tests: matrix-free sparse-edge BT Newton-PCG across all K (incl. K > 2048), disconnected/separable prior=0 & strict int guards."""

from __future__ import annotations

import time

import numpy as np
import pytest

from pairsort.couple import (
    _assemble_bt_hess,
    _bt_grad_diag_edges,
    _pcg_solve,
    _pcg_solve_edges,
    bradley_terry,
    couple,
)
from pairsort.metrics import kendall_tau
from pairsort.pairwise import PairwiseMatrix


def test_matrix_free_pcg_matches_dense_pcg_to_machine_precision():
    rng = np.random.default_rng(7)
    K = 90
    m = PairwiseMatrix(K)
    truth = np.linspace(-2.0, 2.0, K)
    for i in range(K):
        for step in (1, 2, 5, 13):
            j = (i + step) % K
            if i < j:
                p = 1.0 / (1.0 + np.exp(-(truth[i] - truth[j])))
                m.add(i, j, float(p))
    W, N = m.wins, m.n
    w_r, w_c = np.nonzero(W)
    w_v = W[w_r, w_c]
    n_r, n_c = np.nonzero(N)
    mask_u = n_r < n_c
    u_r, u_c = n_r[mask_u], n_c[mask_u]
    u_v = N[u_r, u_c]
    theta = rng.normal(0.0, 0.5, size=K)

    for prior in (0.5, 0.0):
        g, w_u, prior_diag, diag = _bt_grad_diag_edges(theta, w_r, w_c, w_v, u_r, u_c, u_v, prior)
        if prior == 0.0:
            g = g - g.mean()
        pin = 0.0 if prior > 0.0 else max(float(np.mean(diag)), 1e-6)
        H = _assemble_bt_hess(K, u_r, u_c, w_u, diag)
        if prior == 0.0:
            H = H + pin / K
        x_dense, ok_d = _pcg_solve(H, g, tol=1e-12, max_iter=K)
        x_sparse, ok_s = _pcg_solve_edges(
            u_r, u_c, w_u, prior_diag, diag + pin / K, g, pin=pin, tol=1e-12, max_iter=K
        )
        assert ok_d and ok_s
        np.testing.assert_allclose(x_sparse, x_dense, atol=1e-11, rtol=1e-11)


def test_matrix_free_bt_exact_recovery_disconnected_separable_and_empty_large_k():
    # 1. Exact recovery at K=80 with prior=0.0 on 2 disconnected components
    K = 80
    m = PairwiseMatrix(K)
    truth = np.linspace(-2.0, 2.0, K)
    for comp_start in (0, 40):
        for i in range(comp_start, comp_start + 40):
            for off in (1, 2, 7):
                j = comp_start + ((i - comp_start + off) % 40)
                if i < j:
                    p = 1.0 / (1.0 + np.exp(-(truth[i] - truth[j])))
                    m.add(i, j, float(p))
    c = bradley_terry(m, prior=0.0, compute_cov=True)
    assert c.component_ids is not None and int(c.component_ids.max()) == 1
    assert c.iterations <= 15
    # Within each component, relative log-strengths match truth exactly!
    for comp_start in (0, 40):
        sl = slice(comp_start, comp_start + 40)
        got = c.log_strength[sl] - c.log_strength[sl].mean()
        exp = truth[sl] - truth[sl].mean()
        np.testing.assert_allclose(got, exp, atol=1e-6)
    # Cross-component pair_stderr must be infinite, intra-component finite
    assert np.isinf(c.pair_stderr(0, 40))
    assert np.isfinite(c.pair_stderr(0, 1))

    # 2. Empty matrix at K=80
    c_empty = bradley_terry(PairwiseMatrix(80), prior=0.0, compute_cov=False)
    assert np.all(np.isinf(c_empty.stderr))
    np.testing.assert_allclose(c_empty.log_strength, np.zeros(80))

    # 3. Separable deterministic chain at K=70 (prior=0.5) stays finite and exact-ordered
    m_sep = PairwiseMatrix(70)
    for i in range(69):
        m_sep.add(i + 1, i, 1.0)
    c_sep = bradley_terry(m_sep, prior=0.5, compute_cov=False)
    assert np.all(np.isfinite(c_sep.log_strength))
    assert np.all(np.diff(c_sep.log_strength) > 0.0)


def test_matrix_free_bt_scales_past_k2048_fast_with_quadratic_convergence():
    # Previously K > 2048 fell back to dense O(K^2) MM iterations (~11s / ~930 iters at K=2500).
    rng = np.random.default_rng(123)
    K = 2500
    m = PairwiseMatrix(K)
    truth = np.linspace(-3.0, 3.0, K)
    n_edges = int(K * np.log2(K))
    a = rng.integers(0, K, size=n_edges * 2)
    b = rng.integers(0, K, size=n_edges * 2)
    keep = a != b
    a, b = a[keep][:n_edges], b[keep][:n_edges]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    pairs = np.unique(np.stack([lo, hi], axis=1), axis=0)
    p = 1.0 / (1.0 + np.exp(-(truth[pairs[:, 0]] - truth[pairs[:, 1]])))
    m.wins[pairs[:, 0], pairs[:, 1]] = p
    m.wins[pairs[:, 1], pairs[:, 0]] = 1.0 - p
    m.n[pairs[:, 0], pairs[:, 1]] = 1.0
    m.n[pairs[:, 1], pairs[:, 0]] = 1.0

    t0 = time.perf_counter()
    c = bradley_terry(m, prior=0.5, compute_cov=False)
    elapsed = time.perf_counter() - t0
    assert c.iterations <= 12
    assert elapsed < 2.0
    assert c.cov is None
    assert np.all(np.isfinite(c.stderr))
    assert kendall_tau(c.log_strength, truth) > 0.96


def test_couple_and_bt_reject_float_int_arguments():
    m = PairwiseMatrix(3)
    m.add(0, 1, 0.7)
    m.add(1, 2, 0.7)
    with pytest.raises(ValueError, match="max_iter"):
        bradley_terry(m, max_iter=10.5)  # type: ignore[arg-type]
    for bad_k in (True, 12.5, -1):
        with pytest.raises(ValueError, match="max_pkpd_k"):
            couple(m, max_pkpd_k=bad_k)  # type: ignore[arg-type]
