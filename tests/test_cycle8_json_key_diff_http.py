"""Cycle 8 tests: strict RFC-8259 JSON (no NaN), Pythonic key=, order_flip_rate, compare_with/diff, shared _HTTPJudgeBase."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json

import numpy as np
import pytest

import pairsort
from pairsort import Dimension, Item, PairSorter, SortResult
from pairsort.backends._http import _HTTPJudgeBase
from pairsort.backends.jev import JevWireJudge
from pairsort.backends.mock import SyntheticJudge
from pairsort.backends.providers import AnthropicJudge, GeminiJudge, OpenAICompatJudge
from pairsort.cli import main as cli_main
from pairsort.mcp import handle_rpc_message


def _numeric_judge(q: str, a: str, b: str) -> float:
    va = float(a.split("=")[-1])
    vb = float(b.split("=")[-1])
    return float(1.0 / (1.0 + np.exp(-(va - vb) * 2.0)))


def _strict_loads(s: str):
    def _reject_const(c: str):
        raise ValueError(f"non-RFC8259 JSON constant: {c}")

    return json.loads(s, parse_constant=_reject_const)


def test_strict_rfc8259_json_no_nan_in_active_sort_and_mcp():
    items = [Item(f"x{i:02d}", f"val={i}") for i in range(16)]
    res = pairsort.sort(items, "Which is larger?", judge=_numeric_judge, pair_strategy="active", budget=40)
    raw = res.to_json()
    parsed = _strict_loads(raw)
    # Round 1 had tau_vs_prev=NaN in memory; serialized JSON must encode it as null, never bare NaN.
    assert parsed["config"]["history"][0]["tau_vs_prev"] is None
    assert "NaN" not in raw and "Infinity" not in raw

    # MCP tools/call output is also strictly valid RFC-8259 JSON.
    resp = handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "pairsort_sort",
                "arguments": {"items": [f"val={i}" for i in range(14)], "questions": "Which is larger?", "budget": 24},
            },
        },
        default_judge=_numeric_judge,
    )
    assert resp is not None and not resp["result"]["isError"]
    text_payload = resp["result"]["content"][0]["text"]
    _strict_loads(text_payload)


def test_pythonic_key_callback_on_sort_asort_insert_and_builder():
    @dataclass
    class PullRequest:
        id: str
        title: str
        urgency: int

    prs = [
        PullRequest("pr-1", "Typo in docs", 1),
        PullRequest("pr-2", "Prod memory leak", 9),
        PullRequest("pr-3", "Refactor helper", 4),
        PullRequest("pr-4", "Auth bypass CVE", 10),
    ]

    res = pairsort.sort(prs, "Which PR is more urgent?", key=lambda p: f"val={p.urgency}", judge=_numeric_judge)
    assert isinstance(res.best, PullRequest)
    assert res.best.id == "pr-4"
    assert [p.id for p in res.sorted] == ["pr-4", "pr-2", "pr-3", "pr-1"]
    assert res.ids == ["pr-4", "pr-2", "pr-3", "pr-1"]

    # Async sort with key=
    ares = asyncio.run(
        pairsort.asort(prs, "Which PR is more urgent?", key=lambda p: f"val={p.urgency}", judge=_numeric_judge)
    )
    assert isinstance(ares.best, PullRequest) and ares.best.id == "pr-4"

    # Incremental insert with key= preserves original PullRequest objects!
    new_pr = PullRequest("pr-5", "Data loss in billing", 12)
    upd = pairsort.insert(res, [new_pr], "Which PR is more urgent?", key=lambda p: f"val={p.urgency}", judge=_numeric_judge)
    assert isinstance(upd.best, PullRequest) and upd.best.id == "pr-5"
    assert len(upd.sorted) == 5 and all(isinstance(x, PullRequest) for x in upd.sorted)

    # Builder .key()
    bres = (
        pairsort.sorter()
        .by("Which PR is more urgent?")
        .key(lambda p: f"val={p.urgency}")
        .judge(_numeric_judge)
        .sort(prs)
    )
    assert isinstance(bres.best, PullRequest) and bres.best.id == "pr-4"


def test_order_flip_rate_in_diagnostics_and_explain():
    items = [Item(f"i{n}", f"val={n}") for n in range(6)]
    latent = {it.id: {"q": float(n) * 0.15} for n, it in enumerate(items)}

    biased_judge = SyntheticJudge(latent, {"q": "Which is higher?"}, beta=1.0, position_bias=2.5, call_noise=0.0, seed=1)
    res_biased = PairSorter(biased_judge, [Dimension("q", "Which is higher?")], pair_strategy="round_robin").sort(items)
    pb_b = res_biased.diagnostics()["position_bias"]
    assert pb_b["order_flip_rate"] is not None and pb_b["order_flip_rate"] > 0.7
    assert "order-flip=" in res_biased.explain_text()

    clean_judge = SyntheticJudge(
        {it.id: {"q": float(n) * 2.0} for n, it in enumerate(items)},
        {"q": "Which is higher?"},
        beta=1.5,
        position_bias=0.0,
        call_noise=0.0,
        seed=1,
    )
    res_clean = PairSorter(clean_judge, [Dimension("q", "Which is higher?")], pair_strategy="round_robin").sort(items)
    assert res_clean.diagnostics()["position_bias"]["order_flip_rate"] == pytest.approx(0.0)


def test_compare_with_and_cli_diff(tmp_path, capsys):
    items = [Item(f"x{i}", f"val={i}") for i in range(8)]
    res_a = pairsort.sort(items, "Which is larger?", judge=_numeric_judge)
    # Reverse judge disagrees completely
    res_b = pairsort.sort(items, "Which is smaller?", judge=lambda q, a, b: 1.0 - _numeric_judge(q, a, b))

    same = res_a.compare_with(res_a)
    assert same["shared_items"] == 8
    assert same["kendall_tau"] == pytest.approx(1.0)
    assert same["spearman"] == pytest.approx(1.0)
    assert same["rbo"] == pytest.approx(1.0)
    assert same["top_k_overlap"] == pytest.approx(1.0)
    assert same["pairwise_agreement"] == pytest.approx(1.0)
    assert same["mean_prob_diff"] == pytest.approx(0.0)

    opp = res_a.compare_with(res_b, top_k=3)
    assert opp["kendall_tau"] == pytest.approx(-1.0)
    assert opp["pairwise_agreement"] == pytest.approx(0.0)
    assert opp["biggest_rank_shifts"][0]["id"] in ("x0", "x7")
    assert abs(opp["biggest_rank_shifts"][0]["delta"]) == 7

    txt = res_a.compare_text(res_b, top_k=3)
    assert "Kendall tau=-1.000" in txt
    assert "biggest rank shifts" in txt

    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    res_a.save(pa)
    res_b.save(pb)
    assert cli_main(["diff", str(pa), str(pb), "--top-k", "3"]) == 0
    assert "Ranking comparison (8 shared items)" in capsys.readouterr().out

    assert cli_main(["diff", str(pa), str(pb), "--json"]) == 0
    diff_json = _strict_loads(capsys.readouterr().out)
    assert diff_json["kendall_tau"] == pytest.approx(-1.0)


def test_shared_http_base_used_by_jev_and_providers():
    for cls in (JevWireJudge, OpenAICompatJudge, AnthropicJudge, GeminiJudge):
        assert issubclass(cls, _HTTPJudgeBase)
    j = JevWireJudge("http://127.0.0.1:9999", cache_dir=None)
    j.close()
    asyncio.run(j.aclose())
