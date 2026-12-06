"""Cycle 115 regression tests: pairwise_meta unobserved touched-item variance, LinearBlend.__post_init__ & gap() guards, audit_judge objective & format_audit partial-report resilience."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pairsort import Item, LinearBlend, PairwiseMatrix, bradley_terry
from pairsort.blend import _pairwise_meta_post, gap
from pairsort.eval import audit_judge, format_audit


def test_pairwise_meta_post_gives_honest_positive_variance_to_newly_touched_unobserved_item():
    # Item 0 vs 1 observed; items 2 and 3 unobserved (cov row/col = 0, stderr = inf).
    m = PairwiseMatrix(4)
    m.add(0, 1, 0.7)
    c = bradley_terry(m, prior=0.0, compute_cov=True)
    fused, _, _ = LinearBlend().fuse({"q": c}, ["q"])
    assert fused.stderr is not None and math.isinf(fused.stderr[2]) and math.isinf(fused.stderr[3])

    items = [Item(f"i{k}", f"item {k}") for k in range(4)]
    # pairwise_meta directly compares (1, 2), leaving item 3 still untouched.
    answers = [{"ab": {"A": 0.6, "B": 0.4}, "ba": {"A": 0.4, "B": 0.6}}]
    new_fused, _, _ = _pairwise_meta_post(items, fused, [(1, 2)], answers, meta_weight=3.0)

    assert new_fused.stderr is not None and new_fused.cov is not None
    # Item 2 was previously unobserved and touched once: stderr must be finite and strictly positive (NOT 0.0!).
    assert math.isfinite(new_fused.stderr[2]) and new_fused.stderr[2] > 0.5
    assert new_fused.cov[2, 2] == pytest.approx(new_fused.stderr[2] ** 2)
    # Covariance must remain symmetric PSD.
    eigvals = np.linalg.eigvalsh(new_fused.cov)
    assert float(np.min(eigvals)) >= -1e-10
    # Untouched unobserved item 3 must still report inf uncertainty.
    assert math.isinf(new_fused.stderr[3])


def test_linear_blend_post_init_and_gap_validation():
    with pytest.raises(ValueError, match="normalizer"):
        LinearBlend(norm="bogus")
    with pytest.raises(ValueError, match="bias"):
        LinearBlend(bias=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bias"):
        LinearBlend(bias=float("nan"))
    with pytest.raises(TypeError, match="weights"):
        LinearBlend(weights=[1.0, 2.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weights"):
        LinearBlend(weights={"a": True})
    with pytest.raises(ValueError, match="relative"):
        LinearBlend(relative={"a": float("inf")})

    with pytest.raises(ValueError, match="1D"):
        gap(np.array([[0.7, 0.3], [0.6, 0.4]]))
    assert gap([0.7, 0.2, 0.1]) == pytest.approx(0.5)
    assert math.isinf(gap([1.0]))


def test_audit_judge_objective_validation_and_format_audit_partial_fields():
    def _ok_judge(q, a, b):
        return 0.8 if len(a) > len(b) else 0.2

    with pytest.raises(ValueError, match="objective"):
        audit_judge(_ok_judge, objective=123)  # type: ignore[arg-type]

    # None objective normalizes cleanly to "".
    rep = audit_judge(_ok_judge, objective=None)  # type: ignore[arg-type]
    assert rep["verdict"] in ("pass", "warn", "fail")

    # format_audit tolerates partial None subfields cleanly without TypeError.
    partial_report = {
        "backend": "mock",
        "verdict": "warn",
        "elapsed_ms": 12.0,
        "ms_per_question": 1.0,
        "n_pairs": 6,
        "position_bias": {"mean": 0.05, "std": None, "order_flip_rate": None},
        "confidence": {"mean_margin": 0.3, "extreme_rate": None, "mean_entropy_bits": None},
        "warnings": [],
    }
    txt = format_audit(partial_report)
    assert "std=n/a" in txt and "order-flip=n/a" in txt
    assert "extreme(>=0.99)=n/a" in txt and "entropy=n/a" in txt
