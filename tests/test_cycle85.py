"""Cycle 85 tests: honest infinite-SE CIs in win_prob/tiers, cov=None component rank_intervals, diagnostics audit safety, SortResult int guards."""

from __future__ import annotations

import numpy as np
import pytest

from pairsort.couple import bradley_terry, pkpd
from pairsort.pairwise import PairwiseMatrix
from pairsort.result import Item, SortResult


def _make_result(m: PairwiseMatrix, coupled, *, audit=None) -> SortResult:
    items = [Item(f"i{k}", f"item {k}") for k in range(m.k)]
    return SortResult(
        items=items,
        dims=["q"],
        order=[int(i) for i in coupled.order],
        fused=coupled,
        per_dim={"q": coupled},
        matrices={"q": m},
        features=coupled.log_strength[:, None],
        weights={"q": 1.0},
        abstained=False,
        reason="ok",
        audit=list(audit or []),
        usage={"pairs": m.n_pairs, "pairs_possible": m.k * (m.k - 1) // 2},
        config={"norm": "z", "coupling": coupled.method},
    )


def test_win_prob_and_tiers_preserve_infinite_se_on_disconnected_zero_prior():
    # Two disconnected components: {0, 1} with strong internal separation, {2, 3} with moderate separation
    m = PairwiseMatrix(4)
    m.add(0, 1, 0.9, weight=20.0)
    m.add(2, 3, 0.7, weight=20.0)
    c = bradley_terry(m, prior=0.0)
    res = _make_result(m, c)

    # Within-component pair gets a finite CI
    p01, lo01, hi01 = res.win_prob("i0", "i1", ci=True)
    assert p01 == pytest.approx(0.9, abs=1e-4)
    assert 0.5 < lo01 < p01 < hi01 < 1.0

    # Cross-component pair MUST get honest (p, 0.0, 1.0), NOT a fabricated finite prior=0.5 interval
    p02, lo02, hi02 = res.win_prob("i0", "i2", ci=True)
    assert lo02 == 0.0 and hi02 == 1.0
    assert 0.0 < p02 < 1.0

    # Connected PKPD (stderr=None -> NaN) still falls back to BT covariance for finite CI
    m_full = PairwiseMatrix(3)
    m_full.add(0, 1, 0.8, weight=10.0)
    m_full.add(1, 2, 0.8, weight=10.0)
    m_full.add(0, 2, 0.94, weight=10.0)
    res_pkpd = _make_result(m_full, pkpd(m_full))
    p_pk, lo_pk, hi_pk = res_pkpd.win_prob("i0", "i2", ci=True)
    assert 0.5 < lo_pk < p_pk < hi_pk < 1.0


def test_rank_intervals_without_cov_reflects_disconnected_component_uncertainty():
    # Two strong internally connected components with compute_cov=False -> cov=None, component_ids set
    m = PairwiseMatrix(4)
    m.add(0, 1, 0.95, weight=50.0)
    m.add(2, 3, 0.9, weight=50.0)
    c = bradley_terry(m, prior=0.0, compute_cov=False)
    assert c.cov is None and c.component_ids is not None
    res = _make_result(m, c)

    ri = res.rank_intervals(level=0.95, n_samples=2000, seed=85)
    # Because components {0,1} and {2,3} were never compared, neither component's leader can lock #1..#1
    assert ri["i0"]["hi"] >= 3
    assert ri["i2"]["lo"] == 1
    assert 0.35 < ri["i0"]["p_best"] < 0.65
    assert 0.35 < ri["i2"]["p_best"] < 0.65


def test_diagnostics_tolerates_malformed_audit_and_result_rejects_invalid_args():
    m = PairwiseMatrix(3)
    m.add(0, 1, 0.8)
    m.add(1, 2, 0.7)
    m.add(0, 2, 0.9)
    c = bradley_terry(m)
    bad_audit = [
        "stray-string",
        {"stage": "pair", "q_ab": True, "q_ba": 0.2, "dim": "q"},
        {"stage": "pair", "q_ab": "bad", "q_ba": 0.2, "dim": "q"},
        {"stage": "pair", "q_ab": 0.8, "q_ba": 0.3},  # missing dim
        {"stage": "pair", "q_ab": 0.8, "q_ba": 0.3, "dim": "q"},  # valid
    ]
    res = _make_result(m, c, audit=bad_audit)
    diag = res.diagnostics()
    assert diag["position_bias"]["n_pairs"] == 2
    assert diag["position_bias"]["per_dim"]["q"]["n_pairs"] == 1

    with pytest.raises(ValueError, match="integer"):
        res.top(1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer"):
        res.table(top=1.5)  # type: ignore[arg-type]
    for bad_w in (0, 3, -5, True, 20.5):
        with pytest.raises(ValueError, match="width"):
            res.table(width=bad_w)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer"):
        res.markdown(top=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_samples"):
        res.rank_intervals(n_samples=10.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_k"):
        res.explain(top_k=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_k"):
        res.compare_with(res, top_k=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="level"):
        res.to_records(level=2.0)
