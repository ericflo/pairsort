"""Cycle 35 regression & property-based tests: PSD spectral Laplace covariance under extreme
weights, overflow-safe exponential NDCG, and NaN-safe roc_auc / roc_curve / top_k_recall."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from pairsort.couple import bradley_terry
from pairsort.metrics import ndcg, roc_auc, roc_curve, top_k_recall
from pairsort.pairwise import PairwiseMatrix


def test_bradley_terry_laplace_covariance_always_psd_across_extreme_weighted_graphs():
    """Spectral _psd_pinv guarantees exact PSD covariance even on ill-conditioned weighted graphs."""
    rng = np.random.default_rng(123)
    for trial in range(50):
        K = int(rng.integers(2, 24))
        m = PairwiseMatrix(K)
        pairs = list(zip(*np.triu_indices(K, 1)))
        n_edges = int(rng.integers(0, len(pairs) + 1))
        if n_edges > 0:
            chosen = rng.choice(len(pairs), size=n_edges, replace=False)
            for idx in chosen:
                a, b = pairs[idx]
                p = float(rng.choice([0.0, 0.5, 1.0, rng.uniform(0.01, 0.99)]))
                w = float(10.0 ** rng.uniform(-3, 3))
                m.add(a, b, p, weight=w)
        for prior in (0.0, 0.5):
            c = bradley_terry(m, prior=prior, compute_cov=True)
            assert np.all(np.isfinite(c.posterior))
            assert abs(float(c.posterior.sum()) - 1.0) < 1e-9
            assert abs(float(c.log_strength.mean())) < 1e-9
            assert c.cov is not None
            eigs = np.linalg.eigvalsh(c.cov)
            scale = max(1.0, float(eigs.max()))
            assert float(eigs.min()) >= -1e-11 * scale, f"non-PSD cov min_eig={eigs.min()} scale={scale} trial={trial} prior={prior}"


def test_ndcg_exponential_overflow_safe():
    """ndcg(..., exponential=True) must not emit RuntimeWarning or return NaN on huge relevance ranges."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        perfect = ndcg([1.0, 2.0, 3.0], [-1000.0, 0.0, 1000.0], exponential=True)
        reversed_v = ndcg([3.0, 2.0, 1.0], [-1000.0, 0.0, 1000.0], exponential=True)
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert perfect == pytest.approx(1.0)
    assert math.isfinite(reversed_v) and 0.0 < reversed_v < 1.0


def test_roc_auc_roc_curve_and_top_k_recall_filter_nans():
    """NaN scores or truth values must be ignored instead of ranking as +infinity."""
    # NaN score on a positive label must be dropped (remaining [0.1 -> True, 0.9 -> False] has AUC = 0.0!)
    assert roc_auc([np.nan, 0.1, 0.9], [True, True, False]) == pytest.approx(0.0)
    assert math.isnan(roc_auc([np.nan, np.nan], [True, False]))

    fpr, tpr, thr = roc_curve([np.nan, 0.9, 0.1], [True, True, False])
    assert np.all(np.isfinite(fpr)) and np.all(np.isfinite(tpr))
    assert not np.any(np.isnan(thr))

    # NaN in truth is ignored: remaining items are [pred=2.0 truth=2.0, pred=1.0 truth=1.0] -> perfect top-1 recall
    assert top_k_recall([3.0, 2.0, 1.0], [np.nan, 2.0, 1.0], 1) == pytest.approx(1.0)
    assert math.isnan(top_k_recall([np.nan], [np.nan], 1))
