"""Cycle 105 regression tests: active_pairs K>128 disconnected shortlist anti-starvation,
default_budget strategy normalization/validation, vectorized sampled_outcomes,
calibrate shape/audit hardening, and eval.py guards."""

from __future__ import annotations

import numpy as np
import pytest

import pairsort
from pairsort.calibrate import calibrate_profile, fit_temperature, reliability
from pairsort.couple import Coupled
from pairsort.eval import audit_judge, real_suite, sampled_outcomes, synthetic_suite
from pairsort.schedule import active_pairs, default_budget


def test_active_pairs_large_disconnected_shortlist_includes_within_component_picks() -> None:
    """For K>128 with 2 disconnected components (4900 cross-comp pairs > 3072 shortlist),
    Pick 1 bridges the components and subsequent picks still find high-info within-component pairs."""
    k = 140
    # Two 70-item components: comp 0 (0..69) and comp 1 (70..139).
    # Items 0 and 1 inside comp 0 have high within-component uncertainty & identical log_strength (huge info!).
    ls = np.linspace(3.0, -3.0, k)
    ls[0] = 0.0
    ls[1] = 0.0
    cov = np.eye(k, dtype=float) * 0.05
    cov[0, 0] = 4.0
    cov[1, 1] = 4.0
    comp_ids = np.array([0] * 70 + [1] * 70, dtype=int)
    post = np.exp(ls - ls.max())
    post /= post.sum()
    coupled = Coupled(post, "bt", log_strength=ls, stderr=np.sqrt(np.diag(cov)), cov=cov, component_ids=comp_ids)

    picks = active_pairs(coupled, asked=set(), n_pairs=5)
    assert len(picks) == 5
    # Pick 1 must bridge component 0 and component 1
    a0, b0 = picks[0]
    assert comp_ids[a0] != comp_ids[b0]
    # Pick 2 must select the high-uncertainty within-component pair (0, 1) rather than being starved!
    assert (0, 1) in picks[1:]


def test_default_budget_normalizes_hyphen_and_validates_strategy() -> None:
    assert default_budget(10, "round-robin") == 45
    assert default_budget(10, "round_robin") == 45
    assert default_budget(10, "active") < 45
    with pytest.raises(ValueError, match="unknown pair strategy"):
        default_budget(10, "round-robbin")
    with pytest.raises(ValueError, match="unknown pair strategy"):
        default_budget(10, 123)  # type: ignore[arg-type]


def test_calibrate_shape_guards_and_malformed_audit_resilience() -> None:
    # Mismatched 2D shapes with equal total elements must raise ValueError before ravel
    p2 = np.full((2, 3), 0.7)
    y2 = np.ones((3, 2))
    with pytest.raises(ValueError, match="shape mismatch"):
        fit_temperature(p2, y2)
    with pytest.raises(ValueError, match="shape mismatch"):
        reliability(p2, y2)

    with pytest.raises(TypeError, match="expected SortResult"):
        calibrate_profile({"not": "SortResult"}, {})  # type: ignore[arg-type]
    res = pairsort.sort(["alpha", "beta", "gamma", "delta"], {"q": "Which?"}, judge=lambda q, a, b: 0.7)
    with pytest.raises(TypeError, match="labels_by_dim must be a dict"):
        calibrate_profile(res, [1.0, 2.0, 3.0, 4.0])  # type: ignore[arg-type]

    # Malformed audit entries should be skipped without crashing calibrate_profile
    res.audit.append("corrupt_row")  # type: ignore[arg-type]
    res.audit.append({"stage": "pair", "dim": "q", "a": res.items[0].id, "b": res.items[1].id, "p_sym": True})
    prof, rep = calibrate_profile(res, {"q": [4.0, 3.0, 2.0, 1.0]})
    assert np.isfinite(prof.temperature("q"))
    assert rep["per_dim"]["q"]["n_pairs"] > 0


def test_eval_vectorized_sampled_outcomes_and_guards() -> None:
    lat = np.array([[50.0, -50.0], [0.0, 0.0], [-50.0, 50.0]], dtype=float)
    Y = sampled_outcomes(lat, seed=42)
    assert Y.shape == (2, 3, 3)
    # Antisymmetric off-diagonal, False on diagonal, deterministic on extreme separation
    for c in range(2):
        assert not np.any(np.diag(Y[c]))
        for i in range(3):
            for j in range(i + 1, 3):
                assert Y[c, i, j] == (not Y[c, j, i])
    assert Y[0, 0, 2] and not Y[0, 2, 0]
    assert Y[1, 2, 0] and not Y[1, 0, 2]

    with pytest.raises(ValueError, match="2D array"):
        sampled_outcomes(np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="seed"):
        sampled_outcomes(lat, seed=-1)

    # audit_judge handles whitespace-only question cleanly and rejects non-str question
    rep = audit_judge(lambda q, a, b: 0.8 if len(a) > len(b) else 0.2, question="   ")
    assert rep["verdict"] in ("pass", "warn", "fail")
    with pytest.raises(ValueError, match="question must be a string"):
        audit_judge(lambda q, a, b: 0.5, question=123)  # type: ignore[arg-type]

    # Boolean guards on synthetic_suite & real_suite
    with pytest.raises(ValueError, match="quick must be a bool"):
        synthetic_suite(k=4, quick="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="meta must be a bool"):
        real_suite([], "", None, meta="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="referee must be a bool"):
        real_suite([], "", None, referee="no")  # type: ignore[arg-type]
