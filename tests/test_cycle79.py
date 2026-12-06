"""Cycle 79 tests: cancellation-free sparse BT, disconnected WLW prior=0, Laplace meta, cache stats parity."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from pairsort.blend import _laplace_pairwise_update, _pairwise_meta_post
from pairsort.cli import main as cli_main
from pairsort.couple import (
    Coupled,
    _bt_grad_hess,
    _bt_grad_hess_edges,
    _bt_loglik,
    _bt_loglik_edges,
    bradley_terry,
    wlw,
)
from pairsort.metrics import kendall_tau
from pairsort.pairwise import PairwiseMatrix
from pairsort.sorter import Item


def test_bt_edges_cancellation_free_and_matches_dense():
    rng = np.random.default_rng(79)
    m = PairwiseMatrix(12)
    for _ in range(30):
        i, j = rng.choice(12, 2, replace=False)
        m.add(int(i), int(j), float(rng.uniform(0.05, 0.95)), weight=float(rng.uniform(0.5, 2.5)))
    theta = rng.normal(0.0, 2.0, 12)
    W, N = m.wins, m.n
    Ws = W.sum(axis=1)
    w_r, w_c = np.nonzero(W)
    w_v = W[w_r, w_c]
    n_r, n_c = np.nonzero(N)
    n_v = N[n_r, n_c]

    for prior in (0.0, 0.5):
        ll_dense = _bt_loglik(theta, Ws, N, prior)
        ll_edges = _bt_loglik_edges(theta, w_r, w_c, w_v, prior)
        assert ll_edges == pytest.approx(ll_dense, abs=1e-11)
        g_d, H_d = _bt_grad_hess(theta, Ws, N, prior)
        g_e, H_e = _bt_grad_hess_edges(theta, w_r, w_c, w_v, n_r, n_c, n_v, prior)
        np.testing.assert_allclose(g_e, g_d, atol=1e-12)
        np.testing.assert_allclose(H_e, H_d, atol=1e-12)

    # Extreme separable spread: theta = [+35, -35] (exact -exp(-70), zero cancellation)
    m2 = PairwiseMatrix(2)
    m2.add(0, 1, 1.0)
    th = np.array([35.0, -35.0])
    w_r2, w_c2 = np.nonzero(m2.wins)
    w_v2 = m2.wins[w_r2, w_c2]
    n_r2, n_c2 = np.nonzero(m2.n)
    n_v2 = m2.n[n_r2, n_c2]

    exact_tail = math.exp(-70.0)
    ll_ext = _bt_loglik_edges(th, w_r2, w_c2, w_v2, prior=0.0)
    assert ll_ext == pytest.approx(-exact_tail, rel=1e-12)
    g_ext, H_ext = _bt_grad_hess_edges(th, w_r2, w_c2, w_v2, n_r2, n_c2, n_v2, prior=0.0)
    assert g_ext[0] == pytest.approx(exact_tail, rel=1e-12)
    assert g_ext[1] == pytest.approx(-exact_tail, rel=1e-12)
    assert float(g_ext.sum()) == 0.0
    assert H_ext[0, 0] == pytest.approx(exact_tail, rel=1e-12)

    # Empty graph handles gracefully
    c_empty = bradley_terry(PairwiseMatrix(3), prior=0.5)
    np.testing.assert_allclose(c_empty.posterior, np.full(3, 1.0 / 3.0))

    # Sparse K=250 convergence check
    K = 250
    truth = rng.normal(0.0, 1.5, K)
    ms = PairwiseMatrix(K)
    for i in range(K):
        for step in (1, 3, 7, 19, 43):
            j = (i + step) % K
            p = 1.0 / (1.0 + math.exp(-(truth[i] - truth[j])))
            ms.add(i, j, p)
    cs0 = bradley_terry(ms, prior=0.0)
    np.testing.assert_allclose(cs0.log_strength, truth - truth.mean(), atol=1e-6)
    cs = bradley_terry(ms, prior=0.5)
    assert cs.iterations <= 10
    assert kendall_tau(cs.log_strength, truth) > 0.95


def test_wlw_disconnected_zero_prior_solves_per_component_without_nullspace_blowup():
    m = PairwiseMatrix(5)
    m.add(0, 1, 0.8)
    m.add(2, 3, 0.7)
    # Item 4 is isolated (uncompared)

    c = wlw(m, prior=0.0)
    assert c.posterior.sum() == pytest.approx(1.0)
    assert c.implied(0, 1) == pytest.approx(0.8, abs=1e-12)
    assert c.implied(2, 3) == pytest.approx(0.7, abs=1e-12)
    assert (c.posterior[0] + c.posterior[1]) == pytest.approx(2.0 / 5.0, abs=1e-12)
    assert (c.posterior[2] + c.posterior[3]) == pytest.approx(2.0 / 5.0, abs=1e-12)
    assert c.posterior[4] == pytest.approx(1.0 / 5.0, abs=1e-12)
    assert c.component_ids is not None
    assert int(c.component_ids[0]) == int(c.component_ids[1])
    assert int(c.component_ids[2]) == int(c.component_ids[3])
    assert len(set(c.component_ids.tolist())) == 3
    assert math.isinf(c.pair_stderr(0, 2))
    assert math.isinf(c.pair_stderr(0, 4))

    # Empty graph with prior=0.0 also flags disconnected components and validates eps
    c_empty = wlw(PairwiseMatrix(3), prior=0.0)
    assert c_empty.component_ids is not None
    assert len(set(c_empty.component_ids.tolist())) == 3
    with pytest.raises(ValueError):
        wlw(PairwiseMatrix(3), eps=True)


def test_laplace_pairwise_update_extreme_precision_and_bool_meta_weight():
    # Extreme initial log-strengths with strong agreement: verify cancellation-free KKT optimality
    theta0 = np.array([35.0, -35.0, 0.0])
    w = 3.0
    p = 0.999
    updated = _laplace_pairwise_update(theta0, [(0, 1, p)], weight=w)
    assert np.all(np.isfinite(updated))
    # Uninvolved item shifts only by the centering mean; reconstruct uncentered shift
    delta = updated - theta0
    shift = delta - delta[2]
    # Exact stationary condition: -shift[0] + w * (p - sigmoid(d)) = 0
    d = float(updated[0] - updated[1])
    e = math.exp(-abs(d))
    p_minus_pr = (p * e - (1.0 - p)) / (1.0 + e)
    assert abs(-shift[0] + w * p_minus_pr) < 1e-10
    assert abs(-shift[1] - w * p_minus_pr) < 1e-10

    # _pairwise_meta_post rejects boolean meta_weight
    items = [Item("a", "alpha"), Item("b", "beta")]
    fused = Coupled(np.array([0.6, 0.4]), "bt", log_strength=np.array([0.2, -0.2]))
    with pytest.raises(ValueError, match="meta_weight"):
        _pairwise_meta_post(items, fused, [(0, 1)], [{"ab": {"A": 0.7}, "ba": {"A": 0.3}}], meta_weight=True)


def test_cli_cache_stats_matches_clear_scope_and_rejects_file(tmp_path, capsys):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    # Two genuine cache entries (<2-hex>/<4..64-hex>.json)
    b1 = cache_dir / "ab"
    b1.mkdir()
    e1 = b1 / ("ab" + "0" * 38 + ".json")
    e1.write_text('{"A": 0.7, "B": 0.3}', encoding="utf-8")
    e2 = b1 / ("ab" + "1" * 38 + ".json")
    e2.write_text('{"A": 0.4, "B": 0.6}', encoding="utf-8")
    # Leftover temp file in valid bucket (cleared by clear, not counted as an entry)
    tmp_f = b1 / ("ab" + "2" * 38 + ".json.123.456.tmp")
    tmp_f.write_text("{}", encoding="utf-8")
    # Unrelated JSON files that MUST NOT be counted or deleted
    (cache_dir / "package.json").write_text('{"name": "unrelated"}', encoding="utf-8")
    (b1 / "notes.json").write_text('{"note": true}', encoding="utf-8")
    (b1 / ("cd" + "0" * 38 + ".json")).write_text('{"wrong_prefix": true}', encoding="utf-8")
    other_dir = cache_dir / "nested"
    other_dir.mkdir()
    (other_dir / "result.json").write_text('{"x": 1}', encoding="utf-8")
    # Symlinked bucket & symlinked entry must both be ignored
    ext_bucket = tmp_path / "ext"
    ext_bucket.mkdir()
    ext_entry = ext_bucket / ("ef" + "0" * 38 + ".json")
    ext_entry.write_text('{"A": 0.5, "B": 0.5}', encoding="utf-8")
    (cache_dir / "ef").symlink_to(ext_bucket, target_is_directory=True)
    (b1 / ("ab" + "9" * 38 + ".json")).symlink_to(ext_entry)

    rc = cli_main(["cache", "stats", "--cache-dir", str(cache_dir), "--json"])
    assert rc == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["exists"] is True
    assert stats["entries"] == 2
    assert stats["bytes"] == e1.stat().st_size + e2.stat().st_size

    rc = cli_main(["cache", "clear", "--cache-dir", str(cache_dir)])
    assert rc == 0
    clear_out = capsys.readouterr().out
    assert "cleared 2 cached judgment(s)" in clear_out
    assert "preserved non-cache files" in clear_out
    assert not e1.exists() and not e2.exists() and not tmp_f.exists()
    assert (cache_dir / "package.json").exists()
    assert ext_entry.exists()

    rc = cli_main(["cache", "stats", "--cache-dir", str(cache_dir), "--json"])
    assert rc == 0
    stats_after = json.loads(capsys.readouterr().out)
    assert stats_after["entries"] == 0
    assert stats_after["bytes"] == 0

    # Passing a regular file to cache stats fails fast like cache clear
    reg_file = tmp_path / "not_a_dir.json"
    reg_file.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="is not a directory"):
        cli_main(["cache", "stats", "--cache-dir", str(reg_file)])
