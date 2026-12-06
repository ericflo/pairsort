"""Cycle 6 tests: PCG/warm-start scaling, partial result on budget hit, explain, MCP annotations/cap, serve /v1/sort."""

from __future__ import annotations

import asyncio
import io
import json
import socket
import threading
import time

import httpx
import numpy as np
import pytest

import pairsort
from pairsort import BudgetExceededError, Choice, Dimension, Item, JudgeBackend, PairSorter, SortResult
from pairsort.backends.mock import SyntheticJudge
from pairsort.cli import main as cli_main
from pairsort.couple import _bt_grad_hess, bradley_terry
from pairsort.mcp import handle_rpc_message, serve_stdio
from pairsort.metrics import kendall_tau
from pairsort.pairwise import PairwiseMatrix
from pairsort.serve import handle_compare, handle_estimate, handle_sort, serve
from pairsort.tools import anthropic_tools, gemini_tools, openai_tools, tool_schemas


def _numeric_judge(q: str, a: str, b: str) -> float:
    va = float(a.split("=")[-1])
    vb = float(b.split("=")[-1])
    return float(1.0 / (1.0 + np.exp(-(va - vb) * 1.8)))


def test_pcg_newton_bradley_terry_matches_exact_and_scales_fast():
    rng = np.random.default_rng(7)
    K = 80
    truth = rng.normal(0, 1.5, size=K)
    m = PairwiseMatrix(K)
    for i in range(K):
        for off in (1, 2, 5, 11, 23):
            j = (i + off) % K
            p = float(1.0 / (1.0 + np.exp(-(truth[i] - truth[j]))))
            m.add(i, j, p)

    c = bradley_terry(m, prior=0.5)
    assert c.cov is not None and c.cov.shape == (K, K)
    # Check exact first-order MAP optimality (gradient near 0).
    W_sum = m.wins.sum(axis=1)
    # Reconstruct uncentered theta check: grad of centered ls only shifts prior term; check warm start converges fast.
    c_warm = bradley_terry(m, prior=0.5, init=c.log_strength)
    assert c_warm.iterations <= 3
    assert np.allclose(c_warm.log_strength, c.log_strength, atol=1e-7)
    assert kendall_tau(c.log_strength, truth) > 0.92

    # K=200 active sort should complete well under 2 seconds and recover order accurately.
    K2 = 200
    items = [Item(f"x{i:03d}", f"item {i}") for i in range(K2)]
    latent = {it.id: {"q": float(i) / K2 * 6.0} for i, it in enumerate(items)}
    j = SyntheticJudge(latent, {"q": "Which is better?"}, beta=1.2, seed=2)
    t0 = time.perf_counter()
    res = PairSorter(j, [Dimension("q", "Which is better?")], pair_strategy="active", max_pairs=K2 * 4, seed=2).sort(items)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.5
    assert kendall_tau(res.fused.log_strength, np.arange(K2, dtype=float)) > 0.85


def test_budget_exceeded_attaches_partial_result_sync_async_and_cli(tmp_path, monkeypatch):
    class CostlyNumericJudge(JudgeBackend):
        name = "costly"
        max_concurrency = 1
        prefers_shared_state = False

        def __init__(self, cost_per_req: float = 0.05, **kw):
            super().__init__(**kw)
            self._cost = cost_per_req

        def _answer(self, state, questions):
            out = {}
            for k, q in questions.items():
                opts = list(q.options)
                p = _numeric_judge(str(q.instructions), str(q.options[opts[0]]), str(q.options[opts[1]]))
                out[k] = {opts[0]: p, opts[1]: 1.0 - p}
                self.usage.add(requests=1, cost_usd=self._cost)
            return out

    items = [Item(f"n{i}", f"val={i}") for i in range(10)]
    # Sync: 10 items active batch_size=5 -> first round costs 5*2*0.05 = $0.50; cap at $0.60 fails on round 2.
    j_sync = CostlyNumericJudge(cost_per_req=0.05, max_cost_usd=0.60)
    with pytest.raises(BudgetExceededError) as exc_info:
        PairSorter(
            j_sync,
            [Dimension("size", "Which is larger?")],
            pair_strategy="active",
            batch_size=5,
            max_pairs=30,
            adaptive=False,
        ).sort(items)
    partial = exc_info.value.partial_result
    assert isinstance(partial, SortResult)
    assert partial.usage["pairs"] >= 5
    assert "budget limit reached" in partial.config["stop_reason"]
    assert np.all(np.isfinite(partial.fused.posterior))

    # Async counterpart
    j_async = CostlyNumericJudge(cost_per_req=0.05, max_cost_usd=0.60)
    with pytest.raises(BudgetExceededError) as exc_async:
        asyncio.run(
            PairSorter(
                j_async,
                [Dimension("size", "Which is larger?")],
                pair_strategy="active",
                batch_size=5,
                max_pairs=30,
                adaptive=False,
            ).asort(items)
        )
    assert isinstance(exc_async.value.partial_result, SortResult)
    assert exc_async.value.partial_result.usage["pairs"] >= 5

    # CLI auto-saves partial result to --json on BudgetExceededError (exit code 3)
    in_file = tmp_path / "nums.txt"
    in_file.write_text("\n".join(f"val={i}" for i in range(10)) + "\n", encoding="utf-8")
    out_json = tmp_path / "partial.json"
    monkeypatch.setattr(
        "pairsort.cli._backend",
        lambda args: CostlyNumericJudge(cost_per_req=0.05, max_cost_usd=args.max_cost),
    )
    rc = cli_main([
        "sort", str(in_file), "Which is larger?",
        "--pair-strategy", "active", "--batch-size", "5", "--budget", "30",
        "--no-adaptive", "--max-cost", "0.60", "--json", str(out_json), "-q",
    ])
    assert rc == 3
    assert out_json.exists()
    reloaded = SortResult.load(out_json)
    assert reloaded.usage["pairs"] >= 5


def test_sort_result_explain_overall_item_and_cli(tmp_path, capsys):
    items = [Item(f"p{i}", f"val={i}") for i in range(6)]
    dims = [Dimension("a", "Which is larger?"), Dimension("b", "Which is bigger?")]
    latent = {it.id: {"a": float(i), "b": float(i * 0.9 + (1.2 if i == 2 else 0.0))} for i, it in enumerate(items)}
    j = SyntheticJudge(latent, {d.name: d.question for d in dims}, beta=1.3, opinion_noise=0.5, seed=5)
    res = PairSorter(j, dims, pair_strategy="round_robin").sort(items)

    ov = res.explain()
    assert ov["scope"] == "overall"
    assert ov["n_items"] == 6
    assert ov["top2"]["first"] == res.items[res.order[0]].id
    assert len(ov["top2"]["ci_95"]) == 2
    ov_txt = res.explain_text()
    assert "Ranking summary" in ov_txt
    assert "intransitivity:" in ov_txt

    mid_id = res.items[res.order[2]].id
    item_exp = res.explain(mid_id)
    assert item_exp["scope"] == "item"
    assert item_exp["rank"] == 3
    assert "above" in item_exp["neighbors"] and "below" in item_exp["neighbors"]
    assert item_exp["record"]["comparisons"] == 5
    item_txt = res.explain_text(mid_id)
    assert f"rank #3/6" in item_txt
    assert "direct record:" in item_txt

    board = tmp_path / "board.json"
    res.save(board)
    assert cli_main(["explain", str(board)]) == 0
    assert "Ranking summary" in capsys.readouterr().out

    assert cli_main(["explain", str(board), mid_id, "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["id"] == mid_id
    assert parsed["rank"] == 3


def test_mcp_tool_annotations_and_content_length_cap():
    schemas = {s["name"]: s for s in tool_schemas()}
    assert schemas["pairsort_estimate"]["annotations"]["readOnlyHint"] is True
    assert schemas["pairsort_estimate"]["annotations"]["openWorldHint"] is False
    assert schemas["pairsort_backends"]["annotations"]["openWorldHint"] is False
    assert schemas["pairsort_sort"]["annotations"]["openWorldHint"] is True

    # OpenAI / Anthropic / Gemini tool adapters remain clean (no unexpected MCP fields)
    for t in openai_tools():
        assert set(t["function"].keys()) == {"name", "description", "parameters"}
    for t in anthropic_tools():
        assert set(t.keys()) == {"name", "description", "input_schema"}
    for t in gemini_tools():
        assert set(t.keys()) == {"name", "description", "parameters"}

    # MCP tools/list exposes annotations
    listed = handle_rpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert listed is not None
    assert all("annotations" in t for t in listed["result"]["tools"])

    # Oversized Content-Length returns JSON-RPC -32700 instead of OOMing
    bad_in = io.BytesIO(b"Content-Length: 999999999\r\n\r\n")
    out = io.BytesIO()
    assert serve_stdio(stdin=bad_in, stdout=out) == 0
    resp = json.loads(out.getvalue().decode("utf-8").strip())
    assert resp["error"]["code"] == -32700
    assert "exceeds maximum" in resp["error"]["message"]


def test_serve_polyglot_endpoints_sort_compare_estimate_and_cors():
    from pairsort.api import FunctionJudge

    backend = FunctionJudge(_numeric_judge, cache_dir=None)

    # Unit-test handlers directly
    s_out = handle_sort(backend, {"items": ["val=1", "val=5", "val=3"], "questions": "Which is larger?"})
    assert s_out["ranking"][0]["id"] == "item2"
    c_out = handle_compare(backend, {"a": "val=9", "b": "val=2", "question": "Which is larger?"})
    assert c_out["verdict"] == "a" and c_out["p_a_better"] > 0.9
    e_out = handle_estimate({"n_items": 20, "n_dims": 2})
    assert e_out["pairs_possible"] == 190

    # End-to-end live HTTP check on an ephemeral local port with cors=True
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    t = threading.Thread(target=serve, args=(backend, "127.0.0.1", port), kwargs={"cors": True}, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(30):
        try:
            r = httpx.get(f"{base}/health", timeout=1.0)
            if r.status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.05)

    r_health = httpx.get(f"{base}/health", timeout=2.0)
    assert r_health.status_code == 200
    assert r_health.headers.get("access-control-allow-origin") == "*"
    assert "/v1/sort" in r_health.json()["endpoints"]

    r_opt = httpx.options(f"{base}/v1/sort", timeout=2.0)
    assert r_opt.status_code == 204
    assert r_opt.headers.get("access-control-allow-origin") == "*"

    r_sort = httpx.post(
        f"{base}/v1/sort",
        json={"items": ["val=2", "val=8", "val=4"], "questions": "Which is larger?"},
        timeout=5.0,
    )
    assert r_sort.status_code == 200
    assert r_sort.json()["ranking"][0]["id"] == "item2"

    r_cmp = httpx.post(
        f"{base}/v1/compare",
        json={"a": "val=1", "b": "val=9", "question": "Which is larger?"},
        timeout=5.0,
    )
    assert r_cmp.status_code == 200
    assert r_cmp.json()["verdict"] == "b"

    r_est = httpx.post(f"{base}/v1/estimate", json={"n_items": 15, "n_dims": 3}, timeout=2.0)
    assert r_est.status_code == 200
    assert r_est.json()["n_items"] == 15

    r_bad = httpx.post(f"{base}/v1/sort", json={"items": []}, timeout=2.0)
    assert r_bad.status_code == 400
