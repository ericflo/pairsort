"""Cycle 121 regression tests: zero-prob / invalid-key / partial-percentage JSON parsing in
_parse_verbal_response & AnthropicJudge, resilient cli._summary() & SortResult.from_dict() meta
validation, and bt_fused.component_ids propagation in rank_intervals()."""

from __future__ import annotations

import numpy as np

from pairsort import cli
from pairsort.backends.providers import AnthropicJudge, _parse_verbal_response
from pairsort.couple import Coupled
from pairsort.pairwise import PairwiseMatrix
from pairsort.result import Item, SortResult


def test_verbal_and_anthropic_zero_invalid_and_partial_percent_json():
    # 1) Zero probability for A on binary A/B -> complementary mass 1.0 goes to B (never inverted to A=0.9!)
    d_zero_a = _parse_verbal_response('{"A": 0.0}', "AB")
    assert d_zero_a["B"] > 0.999 and d_zero_a["A"] < 0.001

    # 2) Explicit all-zero tie -> uniform 0.5/0.5 (never falls through to regex matching 'B' at 0.9!)
    d_zero_both = _parse_verbal_response('{"A": 0, "B": 0}', "AB")
    assert abs(d_zero_both["A"] - 0.5) < 1e-6 and abs(d_zero_both["B"] - 0.5) < 1e-6

    # 3) Present invalid keys (-0.5 / NaN / bool) must NOT receive complementary mass
    d_neg = _parse_verbal_response('{"A": -0.5, "B": 0.5}', "AB")
    assert d_neg["B"] > 0.999 and d_neg["A"] < 0.001
    d_nan = _parse_verbal_response('{"A": NaN, "B": 0.5}', "AB")
    assert d_nan["B"] > 0.999 and d_nan["A"] < 0.001
    d_bool = _parse_verbal_response('{"A": true, "B": 0.5}', "AB")
    assert d_bool["B"] > 0.999 and d_bool["A"] < 0.001

    # 4) Partial percentage-scale JSON (1 < sum <= 100) recovers complementary mass on 0..100 scale
    d_pct_bin = _parse_verbal_response('{"A": 75}', "AB")
    assert abs(d_pct_bin["A"] - 0.75) < 1e-3 and abs(d_pct_bin["B"] - 0.25) < 1e-3
    d_pct_tri = _parse_verbal_response('{"A": 60, "B": 30}', "ABC")
    assert abs(d_pct_tri["A"] - 0.60) < 1e-3
    assert abs(d_pct_tri["B"] - 0.30) < 1e-3
    assert abs(d_pct_tri["C"] - 0.10) < 1e-3

    # 5) Later valid JSON still supersedes an earlier all-zero JSON object
    d_rev = _parse_verbal_response('{"A": 0, "B": 0} revised: {"A": 0.8, "B": 0.2}', "AB")
    assert abs(d_rev["A"] - 0.8) < 1e-3 and abs(d_rev["B"] - 0.2) < 1e-3

    # 6) AnthropicJudge._record_and_parse shares identical behavior
    ant = AnthropicJudge(api_key="k", cache_dir=None)
    def _tool_resp(probs):
        return {"content": [{"type": "tool_use", "input": {"probabilities": probs}}], "usage": {}}

    a_zero = ant._record_and_parse(_tool_resp({"A": 0.0}), ["A", "B"], "AB")
    assert a_zero["B"] > 0.999
    a_tie = ant._record_and_parse(_tool_resp({"A": 0.0, "B": 0.0}), ["A", "B"], "AB")
    assert abs(a_tie["A"] - 0.5) < 1e-6
    a_neg = ant._record_and_parse(_tool_resp({"A": -0.5, "B": 0.5}), ["A", "B"], "AB")
    assert a_neg["B"] > 0.999
    a_pct = ant._record_and_parse(_tool_resp({"A": 75}), ["A", "B"], "AB")
    assert abs(a_pct["A"] - 0.75) < 1e-3 and abs(a_pct["B"] - 0.25) < 1e-3


def test_cli_summary_and_from_dict_resilient_to_minimal_and_malformed_meta(capsys):
    res_min = SortResult.from_dict({
        "items": [{"id": "a", "text": "alpha"}, {"id": "b", "text": "beta"}],
        "dimensions": ["q"],
    })
    cli._summary(res_min)
    out = capsys.readouterr().out
    assert "0/1 pairs" in out

    res_bad = SortResult.from_dict({
        "items": [{"id": "a", "text": "alpha"}, {"id": "b", "text": "beta"}],
        "dimensions": ["q"],
        "meta": [
            {"kind": "meta", "candidates": "not_a_list", "probs": "bad"},
            {"kind": "meta", "candidates": [999, True], "probs": [0.7, 0.3]},
            12345,
        ],
    })
    assert len(res_bad.meta) == 2
    assert res_bad.meta[0].candidates == []
    cli._summary(res_bad)
    out2 = capsys.readouterr().out
    assert "0/1 pairs" in out2


def test_rank_intervals_propagates_bt_fallback_component_ids():
    # Build a disconnected 4-item SortResult where fused has no cov/stderr/component_ids (e.g. winrate),
    # and _bt_cov_cache carries a prior=0.0 disconnected BT model with component_ids=[0, 0, 1, 1].
    items = [Item(f"i{k}", f"item {k}") for k in range(4)]
    m = PairwiseMatrix(4)
    m.add(0, 1, 0.9)
    m.add(2, 3, 0.9)
    fused_plain = Coupled(np.array([0.4, 0.1, 0.4, 0.1]), "winrate")
    res = SortResult(
        items=items,
        dims=["q"],
        order=[0, 2, 1, 3],
        fused=fused_plain,
        per_dim={"q": fused_plain},
        matrices={"q": m},
        features=np.zeros((4, 1)),
        weights={"q": 1.0},
        abstained=False,
        reason="ok",
        audit=[],
        usage={},
        config={},
    )
    # Inject a prior=0 disconnected BT fallback carrying component_ids
    from pairsort.couple import bradley_terry

    res._bt_cov_cache = bradley_terry(m, prior=0.0, compute_cov=True)
    assert res._bt_cov_cache.component_ids is not None
    intervals = res.rank_intervals(n_samples=1000, seed=0)
    # Because {i0, i1} and {i2, i3} are disconnected, i0 and i2 must each be able to rank #1 or #3 (hi >= 3)!
    assert intervals["i0"]["lo"] == 1 and intervals["i0"]["hi"] >= 3
    assert intervals["i2"]["lo"] == 1 and intervals["i2"]["hi"] >= 3
