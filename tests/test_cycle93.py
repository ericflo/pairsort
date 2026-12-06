"""Cycle 93 tests: matrix-free sparse Wu-Lin-Weng Eq.14 PCG (connected, disconnected prior>0 & prior=0, K=1000 speed), tools & open_models guards."""

from __future__ import annotations

import time

import numpy as np
import pytest

from pairsort.backends.base import Choice
from pairsort.backends.open_models import InProcessSystemOne, fetch_decision_index
from pairsort.couple import _solve_wlw_kkt, wlw
from pairsort.metrics import kendall_tau
from pairsort.pairwise import EPS, PairwiseMatrix, clip
from pairsort.tools import dispatch_tool


def _dense_wlw_ref(m: PairwiseMatrix, prior: float) -> np.ndarray:
    K = m.k
    obs = m.observed
    R = np.where(obs, clip(np.nan_to_num(m.P, nan=0.5), EPS), 0.5)
    N = m.n.copy()
    cids = m.component_ids()
    n_comp = int(cids.max()) + 1
    if n_comp > 1 and prior > 0.0:
        N = N + prior * (~np.eye(K, dtype=bool))
        return _solve_wlw_kkt(R, N)
    if n_comp > 1:
        post = np.zeros(K, dtype=float)
        for cid in range(n_comp):
            idx = np.flatnonzero(cids == cid)
            post[idx] = _solve_wlw_kkt(R[np.ix_(idx, idx)], N[np.ix_(idx, idx)]) * (len(idx) / K)
        return post / post.sum()
    return _solve_wlw_kkt(R, N)


def test_sparse_wlw_matches_dense_kkt_connected_and_disconnected():
    K = 140
    truth = np.linspace(-2.0, 2.0, K)

    # 1. Connected sparse graph (K >= 64)
    m_conn = PairwiseMatrix(K)
    for i in range(K):
        for off in (1, 2, 5, 11):
            j = (i + off) % K
            if i < j:
                p = 1.0 / (1.0 + np.exp(-(truth[i] - truth[j])))
                m_conn.add(i, j, float(p))
    c_conn = wlw(m_conn)
    ref_conn = _dense_wlw_ref(m_conn, prior=1e-6)
    np.testing.assert_allclose(c_conn.posterior, ref_conn, atol=1e-11, rtol=1e-10)
    assert c_conn.component_ids is None

    # 2. Disconnected graph (two 70-node components) with BOTH prior > 0 AND prior == 0
    m_disc = PairwiseMatrix(K)
    for start in (0, 70):
        for i in range(start, start + 70):
            for off in (1, 2, 7):
                j = start + ((i - start + off) % 70)
                if i < j:
                    p = 1.0 / (1.0 + np.exp(-(truth[i] - truth[j])))
                    m_disc.add(i, j, float(p))
    c_dp = wlw(m_disc, prior=1e-3)
    ref_dp = _dense_wlw_ref(m_disc, prior=1e-3)
    np.testing.assert_allclose(c_dp.posterior, ref_dp, atol=1e-10, rtol=1e-9)
    assert c_dp.component_ids is None

    c_d0 = wlw(m_disc, prior=0.0)
    ref_d0 = _dense_wlw_ref(m_disc, prior=0.0)
    np.testing.assert_allclose(c_d0.posterior, ref_d0, atol=1e-11, rtol=1e-10)
    assert c_d0.component_ids is not None and int(c_d0.component_ids.max()) == 1


def test_sparse_wlw_k1000_fast_and_accurate():
    rng = np.random.default_rng(7)
    K = 1000
    m = PairwiseMatrix(K)
    truth = np.linspace(-2.5, 2.5, K)
    n_edges = int(K * np.log2(K))
    a = rng.integers(0, K, size=n_edges * 2)
    b = rng.integers(0, K, size=n_edges * 2)
    keep = a != b
    a, b = a[keep][:n_edges], b[keep][:n_edges]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    pairs = np.unique(np.stack([lo, hi], axis=1), axis=0)
    pp = 1.0 / (1.0 + np.exp(-(truth[pairs[:, 0]] - truth[pairs[:, 1]])))
    m.wins[pairs[:, 0], pairs[:, 1]] = pp
    m.wins[pairs[:, 1], pairs[:, 0]] = 1.0 - pp
    m.n[pairs[:, 0], pairs[:, 1]] = 1.0
    m.n[pairs[:, 1], pairs[:, 0]] = 1.0

    t0 = time.perf_counter()
    c = wlw(m)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert kendall_tau(c.log_strength, truth) > 0.97


def test_tools_whitespace_key_and_nonbool_both_orders(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    snap = dispatch_tool("pairsort_backends", {})
    assert snap["providers"]["openai"]["ready"] is False

    with pytest.raises(ValueError, match="both_orders"):
        dispatch_tool("pairsort_estimate", {"n_items": 10, "both_orders": "false"})


def test_open_models_per_question_label_mass_and_float_limit():
    def mock_fn(state, wire):
        return {
            "answers": {
                "q1": {"probabilities": {"A": 0.7, "B": 0.3}, "diagnostics": {"label_mass": 0.94}},
                "q2": {"probabilities": {"A": 0.4, "B": 0.6}, "label_mass": 0.86},
            }
        }

    j = InProcessSystemOne(mock_fn, "mock-local")
    j.system_one(
        "s",
        {
            "q1": Choice("Q1?", {"A": "a", "B": "b"}),
            "q2": Choice("Q2?", {"A": "b", "B": "a"}),
        },
    )
    assert j.mean_label_mass == pytest.approx(0.90)

    with pytest.raises(ValueError, match="limit"):
        fetch_decision_index(limit=2.5)  # type: ignore[arg-type]
