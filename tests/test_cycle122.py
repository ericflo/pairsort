"""Cycle 122 tests: vectorized disconnected bridging in _active_pairs_large(), valid-zero
complementary mass in jev.parse_answer(), and corrupt-audit resilience in calibrate_profile()."""

from __future__ import annotations

import math
import time

import numpy as np

import pairsort
from pairsort.backends.jev import parse_answer
from pairsort.calibrate import calibrate_profile
from pairsort.couple import Coupled
from pairsort.pairwise import PairwiseMatrix
from pairsort.schedule import active_pairs


def test_active_pairs_large_vectorized_disconnected_bridging():
    K = 400
    cids = np.arange(K) // 2  # 200 components of size 2
    c = Coupled(
        np.full(K, 1.0 / K),
        "bt",
        log_strength=np.zeros(K),
        stderr=np.ones(K),
        cov=None,
        component_ids=cids,
    )
    t0 = time.perf_counter()
    picks = active_pairs(c, set(), 199)
    elapsed = time.perf_counter() - t0
    assert len(picks) == 199
    assert elapsed < 1.0

    m = PairwiseMatrix(K)
    for k in range(0, K, 2):
        m.add(k, k + 1, 0.6)
    for a, b in picks:
        m.add(a, b, 0.5)
    assert m.connected_components() == 1


def test_jev_parse_answer_valid_zero_complement_vs_invalid_values():
    opts2 = {"A": "a", "B": "b"}
    assert parse_answer({"probabilities": {"A": 0.0}}, opts2) == {"A": 0.0, "B": 1.0}
    assert parse_answer({"probabilities": {"a": 0.0}}, opts2) == {"A": 0.0, "B": 1.0}
    assert parse_answer({"A": 0.0}, opts2) == {"A": 0.0, "B": 1.0}

    # Invalid single-key values must NOT award complementary mass to omitted keys.
    assert parse_answer({"probabilities": {"A": -0.5}}, opts2) == {"A": 0.5, "B": 0.5}
    assert parse_answer({"probabilities": {"A": True}}, opts2) == {"A": 0.5, "B": 0.5}
    assert parse_answer({"probabilities": {"A": float("nan")}}, opts2) == {"A": 0.5, "B": 0.5}

    # Present invalid keys alongside a valid key remain sanitized to 0.0 (no complement).
    opts3 = {"A": "a", "B": "b", "C": "c"}
    assert parse_answer({"probabilities": {"A": -0.5, "B": True, "C": 0.7}}, opts3) == {"A": 0.0, "B": 0.0, "C": 0.7}


def test_calibrate_profile_skips_malformed_audit_rows():
    items = ["a", "bb", "ccc", "dddd", "eeeee", "ffffff"]
    res = pairsort.sort(items, q="Longer?", judge=lambda q, a, b: 0.85 if len(a) > len(b) else 0.15, cache=False)
    valid_count = sum(1 for row in res.audit if row.get("stage") == "pair")
    # Inject corrupt rows: self-pair, non-numeric, NaN, out-of-range
    res.audit.extend([
        {"stage": "pair", "dim": "q", "a": "item1", "b": "item1", "p_sym": 0.5},
        {"stage": "pair", "dim": "q", "a": "item1", "b": "item2", "p_sym": "not_a_float"},
        {"stage": "pair", "dim": "q", "a": "item1", "b": "item2", "p_sym": float("nan")},
        {"stage": "pair", "dim": "q", "a": "item1", "b": "item2", "p_sym": 1.5},
        {"stage": "pair", "dim": "q", "a": "item1", "b": "item2", "p_sym": -0.2},
    ])
    truth = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    prof, report = calibrate_profile(res, {"q": truth}, overall=truth, cv_folds=2)
    assert math.isfinite(prof.temperature("q")) and prof.temperature("q") > 0.0
    assert report["per_dim"]["q"]["n_pairs"] == valid_count
