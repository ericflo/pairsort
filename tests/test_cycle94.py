"""Cycle 94 tests: rank-1 shifted Cholesky rank_intervals() equivalence/fallback/seed guards, serve.py bool guards & strict MCP Content-Length."""

from __future__ import annotations

import io
import time

import numpy as np
import pytest

import pairsort
from pairsort import PairSorter
from pairsort.backends.base import JudgeBackend
from pairsort.mcp import _read_message
from pairsort.serve import handle_decisions, handle_estimate, handle_systemone


def test_rank_intervals_cholesky_equivalence_speed_fallback_and_seed_guard():
    items = [f"item_{i:03d}" for i in range(8)]
    res = pairsort.sort(items, "Which?", judge=lambda q, a, b: 0.72 if a > b else 0.28, coupling="bt", cache=False)
    # Reference eigh Monte Carlo with large sample size vs rank_intervals() (shifted Cholesky)
    ri = res.rank_intervals(level=0.95, n_samples=12000, seed=42)
    cov_sym = 0.5 * (res.fused.cov + res.fused.cov.T)
    ev, V = np.linalg.eigh(cov_sym)
    L_ref = V * np.sqrt(np.maximum(ev, 0.0))[None, :]
    draws = res.fused.log_strength[None, :] + np.random.default_rng(99).standard_normal((12000, 8)) @ L_ref.T
    ref_p_best = np.mean(np.argmax(draws, axis=1) == res.order[0])
    assert abs(ri[res.ids[0]]["p_best"] - float(ref_p_best)) < 0.025
    for iid, info in ri.items():
        assert 1 <= info["lo"] <= info["rank"] <= info["hi"] <= 8

    # Rank-deficient zero covariance gracefully falls back to eigh
    res_deg = res.from_dict(res.to_dict())
    res_deg.fused.cov = np.zeros((8, 8), dtype=float)
    ri_deg = res_deg.rank_intervals(n_samples=100, seed=0)
    assert ri_deg[res_deg.ids[0]]["lo"] == 1 and ri_deg[res_deg.ids[0]]["hi"] == 1

    # Seed validation
    for bad_seed in (True, 1.5, -1):
        with pytest.raises(ValueError, match="seed"):
            res.rank_intervals(n_samples=50, seed=bad_seed)  # type: ignore[arg-type]

    # Speed check at K=200 with full cov
    big_items = [f"x_{i:03d}" for i in range(200)]
    big_res = PairSorter(lambda q, a, b: 0.8 if a > b else 0.2, "Which?", pair_strategy="active", max_pairs=400).sort(big_items)
    assert big_res.fused.cov is not None
    t0 = time.perf_counter()
    ri_big = big_res.rank_intervals(n_samples=2000, seed=0)
    assert time.perf_counter() - t0 < 0.5
    assert len(ri_big) == 200


def test_serve_rejects_string_bool_both_orders_and_ignores_bool_label_mass():
    with pytest.raises(ValueError, match="both_orders"):
        handle_estimate({"n_items": 10, "both_orders": "false"})

    class _BoolMassJudge(JudgeBackend):
        name = "bool-mass"
        mean_label_mass = True  # type: ignore[assignment]

        def _answer(self, state, questions):
            return {k: {"A": 0.7, "B": 0.3} for k in questions}

    j = _BoolMassJudge()
    out_s1 = handle_systemone(j, {"state": "s", "questions": {"q": {"type": "choice", "criteria": {"A": "a", "B": "b"}}}})
    out_dec = handle_decisions(j, {"input": "s", "questions": {"q": {"type": "choice", "criteria": {"A": "a", "B": "b"}}}})
    assert "diagnostics" not in out_s1
    assert "diagnostics" not in out_dec


def test_mcp_rejects_non_digit_content_length_headers():
    for bad in (b"Content-Length: 1_0\r\n\r\n{}", b"Content-Length: +5\r\n\r\n{}", b"Content-Length: -5\r\n\r\n{}"):
        with pytest.raises(ValueError, match="Content-Length"):
            _read_message(io.BytesIO(bad))
