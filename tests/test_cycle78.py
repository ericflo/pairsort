"""Cycle 78 regression tests: cancellation-free logistic loss in fit_temperature/_logreg & disconnected early-stop guard."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pairsort.blend import _logreg
from pairsort.calibrate import fit_temperature
from pairsort.couple import bradley_terry
from pairsort.pairwise import PairwiseMatrix
from pairsort.sorter import PairSorter


def test_fit_temperature_no_cancellation_on_high_confidence_separable_pairs():
    # For p=0.99, y=1.0, NLL(T) is strictly increasing in T -> exact minimum on [0.05, 20.0] is T = 0.05!
    # Previously logaddexp(0, zb) - zb cancelled to 0.0 around T=0.1367.
    t_opt = fit_temperature([0.99, 0.99], [1.0, 1.0], lo=0.05, hi=20.0)
    assert t_opt == pytest.approx(0.05, rel=1e-6)

    # Symmetric case: p=0.01, y=0.0 -> also strictly minimized at lo=0.05
    t_opt_neg = fit_temperature([0.01, 0.01], [0.0, 0.0], lo=0.05, hi=20.0)
    assert t_opt_neg == pytest.approx(0.05, rel=1e-6)

    # Completely wrong predictions -> strictly minimized at hi=20.0
    t_wrong = fit_temperature([0.99, 0.99], [0.0, 0.0], lo=0.05, hi=20.0)
    assert t_wrong == pytest.approx(20.0, rel=1e-6)


def test_logreg_cancellation_free_on_strongly_separable_features():
    X = np.array([[50.0], [-50.0], [60.0], [-60.0]])
    y = np.array([1.0, 0.0, 1.0, 0.0])
    w, b = _logreg(X, y, l2=1e-4)
    assert math.isfinite(float(w[0])) and w[0] > 0.0
    assert b == 0.0


def test_top_k_separation_confidence_returns_nan_on_disconnected_components():
    m = PairwiseMatrix(4)
    m.add(0, 1, 0.95)
    m.add(2, 3, 0.95)
    c0 = bradley_terry(m, prior=0.0)
    ps = PairSorter(lambda q, a, b: 0.5, "Which?", focus_top_k=1)
    assert math.isnan(ps._top_k_separation_confidence(c0))
