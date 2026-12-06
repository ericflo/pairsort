"""Cycle 142 tests: lossless prior/meta-bridge round-trip in SortResult.from_dict/merge/_bt_fallback_fused,
gauge-unbiased rank_intervals across disconnected components, K==0 support, preview sanitization & config guards."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pairsort import Dimension, Item, LinearBlend, PairwiseMatrix, SortResult, bradley_terry, wlw
from pairsort.blend import MetaResult


def test_from_dict_merge_and_bt_fallback_preserve_prior_and_meta_bridges() -> None:
    items = [Item(f"i{k}", f"item {k}") for k in range(4)]
    pm = PairwiseMatrix(4)
    pm.add(0, 1, 0.8)
    pm.add(2, 3, 0.8)
    c0 = bradley_terry(pm, prior=0.0, compute_cov=True)
    fused, Z, w = LinearBlend(norm="none").fuse({"q": c0}, ["q"])
    res = SortResult(
        items=items,
        dims=["q"],
        order=list(fused.order),
        fused=fused,
        per_dim={"q": c0},
        matrices={"q": pm},
        features=Z,
        weights={"q": float(w[0])},
        abstained=False,
        reason="ok",
        audit=[],
        usage={"pairs": 2},
        config={"prior": 0.0, "coupling": " BT ", "norm": " NONE "},
    )
    assert res.fused.component_ids is not None
    assert res.win_prob("i0", "i2", ci=True)[1:] == (0.0, 1.0)

    # 1. to_dict() -> from_dict() preserves prior=0.0 disconnected component_ids and infinite cross-component CI.
    d = res.to_dict()
    loaded = SortResult.from_dict(d)
    assert loaded.fused.component_ids is not None
    assert loaded.win_prob("i0", "i2", ci=True)[1:] == (0.0, 1.0)
    assert loaded.per_dim["q"].method == "bt"

    # 2. from_dict() replays pairwise-meta bridging onto fused.component_ids.
    d_bridged = dict(d)
    d_bridged["meta"] = [MetaResult("pairwise-meta", candidates=[[1, 2]], probs=[0.5], changed=False).__dict__]
    loaded_bridged = SortResult.from_dict(d_bridged)
    assert loaded_bridged.fused.component_ids is None

    # 3. merge() preserves prior=0.0 so unbridged merged components stay disconnected.
    merged = res.merge(res, weight=1.0)
    assert merged.fused.component_ids is not None
    assert merged.win_prob("i0", "i2", ci=True)[1:] == (0.0, 1.0)

    # 4. _bt_fallback_fused() honors config["prior"]=0.0 for couplers lacking covariance (e.g. wlw).
    c_wlw = wlw(pm, prior=0.0)
    f_wlw, Z_wlw, w_wlw = LinearBlend(norm="none").fuse({"q": c_wlw}, ["q"])
    res_wlw = SortResult(
        items=items,
        dims=["q"],
        order=list(f_wlw.order),
        fused=f_wlw,
        per_dim={"q": c_wlw},
        matrices={"q": pm},
        features=Z_wlw,
        weights={"q": float(w_wlw[0])},
        abstained=False,
        reason="ok",
        audit=[],
        usage={},
        config={"prior": 0.0, "norm": " NONE "},
    )
    assert res_wlw.win_prob("i0", "i2", ci=True)[1:] == (0.0, 1.0)
    assert res_wlw._bt_fallback_fused().component_ids is not None


def test_rank_intervals_unbiased_across_uncompared_components_and_handles_unobs_with_comp_ids() -> None:
    items = [Item(f"i{k}", f"item {k}") for k in range(4)]
    # Two uncompared components with vastly different internal spreads:
    # comp 0: [+9.21, -9.21], comp 1: [+0.20, -0.20].
    pm = PairwiseMatrix(4)
    pm.add(0, 1, 1.0 - 1e-8, weight=1e7)
    pm.add(2, 3, 0.6, weight=100.0)
    c = bradley_terry(pm, prior=0.0, compute_cov=True)
    fused, Z, w = LinearBlend(norm="none").fuse({"q": c}, ["q"])
    res = SortResult(items, ["q"], list(fused.order), fused, {"q": c}, {"q": pm}, Z, {"q": 1.0}, False, "ok", [], {}, {"prior": 0.0})

    ri = res.rank_intervals(n_samples=3000, seed=0)
    # Neither component was ever compared to the other -> i0 and i2 must both be near 50/50 for #1!
    assert 0.35 <= ri["i0"]["p_best"] <= 0.65
    assert 0.35 <= ri["i2"]["p_best"] <= 0.65
    # Intra-component ordering must remain sharp (i1 never beats i0; i3 rarely beats i2).
    assert ri["i1"]["p_best"] < 0.01
    assert ri["i3"]["p_best"] < 0.05

    # Both comp_ids AND an unobserved item (stderr=inf) simultaneously:
    items5 = [Item(f"i{k}", f"item {k}") for k in range(5)]
    pm5 = PairwiseMatrix(5)
    pm5.add(0, 1, 0.9, weight=50.0)
    pm5.add(2, 3, 0.9, weight=50.0)
    # Item 4 is completely unobserved -> component 2, stderr=inf.
    c5 = bradley_terry(pm5, prior=0.0, compute_cov=True)
    f5, Z5, _ = LinearBlend(norm="none").fuse({"q": c5}, ["q"])
    res5 = SortResult(items5, ["q"], list(f5.order), f5, {"q": c5}, {"q": pm5}, Z5, {"q": 1.0}, False, "ok", [], {}, {"prior": 0.0})
    ri5 = res5.rank_intervals(n_samples=2000, seed=1)
    assert ri5["i4"]["lo"] == 1 and ri5["i4"]["hi"] == 5


def test_empty_from_dict_merge_diagnostics_preview_and_dimension_weight_guards() -> None:
    # 1. Empty K==0 round-trip in from_dict() and merge(); empty dimensions rejected cleanly.
    empty = SortResult.from_dict({"items": [], "dimensions": ["q"], "coupling": {"q": "bt"}})
    assert len(empty) == 0 and empty.dims == ["q"]
    merged_empty = empty.merge(empty)
    assert len(merged_empty) == 0 and merged_empty.reason == "empty"
    with pytest.raises(ValueError, match="dimensions"):
        SortResult.from_dict({"items": [], "dimensions": []})

    # 2. Dimension rejects None/non-numeric weight with ValueError (not TypeError).
    with pytest.raises(ValueError, match="weight"):
        Dimension("q", "Which?", weight=None)  # type: ignore[arg-type]

    # 3. diagnostics() ignores invalid/bool mean_label_mass and out-of-range audit probabilities;
    #    preview lines strip leading newlines & CR characters cleanly.
    items = [Item("a", "\nFirst real line\r\nsecond line"), Item("b", "Beta\r\nbody")]
    pm = PairwiseMatrix(2)
    pm.add(0, 1, 0.8)
    c = bradley_terry(pm, compute_cov=True)
    fused, Z, _ = LinearBlend().fuse({"q": c}, ["q"])
    res = SortResult(
        items=items,
        dims=["q"],
        order=list(fused.order),
        fused=fused,
        per_dim={"q": c},
        matrices={"q": pm},
        features=Z,
        weights={"q": 1.0},
        abstained=False,
        reason="ok",
        audit=[
            {"stage": "pair", "dim": "q", "q_ab": 1.5, "q_ba": -0.2},  # invalid -> ignored
            {"stage": "pair", "dim": "q", "q_ab": 0.8, "q_ba": 0.2},
        ],
        usage={"requests": True, "cost_usd": "bad"},  # corrupted JSON types -> safe in merge()
        config={"mean_label_mass": True, "tau": True, "delta": "bad"},
    )
    diag = res.diagnostics()
    assert "label_mass" not in diag
    assert diag["position_bias"]["n_pairs"] == 1
    assert "First real line" in res.table()
    assert "\r" not in res.table()
    assert "First real line" in res.explain_text("a")
    assert "\r" not in res.explain_text("a")
    assert res.explain("b")["toughest_losses"][0]["opponent_text"] == "First real line"
    assert res.compare_with(res)["biggest_rank_shifts"][0]["text"] in ("First real line", "Beta")

    # merge() handles corrupted bool/string config tau/delta and usage safely without crashing.
    m = res.merge(res)
    assert m.usage["requests"] == 0 and math.isfinite(m.usage["cost_usd"])
