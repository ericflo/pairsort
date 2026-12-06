"""Cycle 106 regression tests: NaN-label filtering in roc_auc/roc_curve, 2D shape mismatch guards
across metrics.py, Coupled.pair_stderr negative/bool/float index handling, Coupled list-stderr
coercion, and bradley_terry compute_cov/2D-init guards."""

from __future__ import annotations

import numpy as np
import pytest

from pairsort.couple import Coupled, bradley_terry
from pairsort.metrics import kendall_tau, ndcg, roc_auc, roc_curve, spearman, top_k_recall
from pairsort.pairwise import PairwiseMatrix


def test_roc_auc_and_roc_curve_ignore_nan_numeric_labels_and_reject_shape_mismatch() -> None:
    # Missing NaN label must be ignored rather than silently coerced to True!
    scores = [0.9, 0.1, 0.05]
    labels_with_nan = [1.0, 0.0, float("nan")]
    assert roc_auc(scores, labels_with_nan) == pytest.approx(1.0)
    fpr, tpr, _ = roc_curve(scores, labels_with_nan)
    assert fpr.tolist() == [0.0, 0.0, 1.0]
    assert tpr.tolist() == [0.0, 1.0, 1.0]

    # All-NaN labels -> NaN AUC and trivial ROC curve
    assert np.isnan(roc_auc([0.9, 0.1], [float("nan"), float("nan")]))
    fpr0, tpr0, _ = roc_curve([0.9, 0.1], [float("nan"), float("nan")])
    assert len(fpr0) == 1 and len(tpr0) == 1

    # Mismatched 2D shapes with same element count must raise ValueError across all metrics
    a2 = np.arange(6, dtype=float).reshape(2, 3)
    b2 = np.arange(6, dtype=float).reshape(3, 2)
    for fn in (roc_auc, roc_curve, kendall_tau, spearman):
        with pytest.raises(ValueError, match="shape mismatch"):
            fn(a2, b2)
    with pytest.raises(ValueError, match="shape mismatch"):
        top_k_recall(a2, b2, 2)
    with pytest.raises(ValueError, match="shape mismatch"):
        ndcg(a2, b2)


def test_coupled_pair_stderr_negative_indices_list_stderr_and_bradley_terry_guards() -> None:
    # Negative index referring to same item must return 0.0 even when stderr is inf or cov is None
    c_no_cov = Coupled(
        posterior=np.array([0.5, 0.3, 0.2]),
        method="bt",
        log_strength=np.array([0.5, 0.0, -0.5]),
        stderr=[float("inf"), 0.4, 0.5],  # type: ignore[arg-type]
    )
    assert isinstance(c_no_cov.stderr, np.ndarray)
    assert c_no_cov.pair_stderr(0, -3) == 0.0
    assert c_no_cov.pair_stderr(1, -2) == 0.0

    # List stderr alongside cov is also coerced to ndarray
    c_with_cov = Coupled(
        posterior=np.array([0.6, 0.4]),
        method="bt",
        log_strength=np.array([0.2, -0.2]),
        cov=np.eye(2) * 0.25,
        stderr=[0.5, 0.5],  # type: ignore[arg-type]
    )
    assert isinstance(c_with_cov.stderr, np.ndarray)
    assert c_with_cov.pair_stderr(0, -2) == 0.0

    with pytest.raises(ValueError, match="pair indices must be integers"):
        c_with_cov.pair_stderr(True, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pair indices must be integers"):
        c_with_cov.pair_stderr(0.0, 1)  # type: ignore[arg-type]
    with pytest.raises(IndexError):
        c_with_cov.pair_stderr(0, -5)

    # bradley_terry rejects non-bool compute_cov and tolerates 2D init cleanly without crashing
    m = PairwiseMatrix(3)
    m.add(0, 1, 0.8)
    m.add(1, 2, 0.7)
    with pytest.raises(ValueError, match="compute_cov must be a bool"):
        bradley_terry(m, compute_cov="false")  # type: ignore[arg-type]
    res = bradley_terry(m, init=np.zeros((3, 1)))
    assert res.order.tolist() == [0, 1, 2]
