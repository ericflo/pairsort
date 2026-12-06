"""Cycle 14 tests: tool/MCP cost-cap enforcement, partial results, PKPD tiers cache, Gemini schemas, insert events, to_records."""

from __future__ import annotations

import asyncio
import http.client
import io
import json
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

import pairsort
from pairsort.backends.base import Choice, JudgeBackend
from pairsort.backends.mock import SyntheticJudge
from pairsort.backends.providers import GeminiJudge
from pairsort.mcp import handle_rpc_message, serve_stdio
from pairsort.serve import serve as serve_http
from pairsort.sorter import Dimension, Item, PairSorter
from pairsort.tools import adispatch_tool, dispatch_tool, gemini_tools


class _MeteredJudge(JudgeBackend):
    """Offline judge that charges a fixed cost per request and ranks items by length/id."""

    name = "metered"
    prefers_shared_state = False
    max_questions_per_request = 1
    max_concurrency = 1

    def __init__(self, *, cost_per_req: float = 0.01, max_cost_usd: float | None = None, noisy_stdout: bool = False):
        super().__init__(cache_dir=None, max_cost_usd=max_cost_usd)
        self.cost_per_req = cost_per_req
        self.noisy_stdout = noisy_stdout

    def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        if self.noisy_stdout:
            print("NOISY DEBUG LINE THAT WOULD BREAK STDIO MCP")
        self.usage.add(requests=1, cost_usd=self.cost_per_req)
        out = {}
        for k, q in questions.items():
            opts = list(q.options.items())
            scores = np.array([len(str(v or kk)) for kk, v in opts], dtype=float)
            ex = np.exp((scores - scores.max()) * 0.5)
            probs = ex / ex.sum()
            out[k] = {kk: float(p) for (kk, _), p in zip(opts, probs)}
        return out


def test_tools_cost_cap_cannot_be_bypassed():
    # Operator sets default_max_cost_usd=0.02; untrusted agent tries to raise it to 9999.0 or null.
    items = ["a", "bb", "ccc", "dddd", "eeeee"]
    for attacker_val in (9999.0, None):
        j = _MeteredJudge(cost_per_req=0.01)
        with pytest.raises(pairsort.BudgetExceededError):
            dispatch_tool(
                "pairsort_sort",
                {"items": items, "questions": "Which is longer?", "max_cost_usd": attacker_val},
                default_judge=j,
                default_max_cost_usd=0.02,
            )
        assert j.usage.as_dict()["cost_usd"] <= 0.02001

    # Tightening cap below default_max_cost_usd works.
    j2 = _MeteredJudge(cost_per_req=0.01)
    with pytest.raises(pairsort.BudgetExceededError):
        dispatch_tool(
            "pairsort_sort",
            {"items": items, "questions": "Which is longer?", "max_cost_usd": 0.01},
            default_judge=j2,
            default_max_cost_usd=0.50,
        )
    assert j2.usage.as_dict()["requests"] == 1

    # Async path enforces the same monotonic cap and rejects negative/NaN values.
    j3 = _MeteredJudge(cost_per_req=0.01)
    with pytest.raises(pairsort.BudgetExceededError):
        asyncio.run(
            adispatch_tool(
                "pairsort_sort",
                {"items": items, "questions": "Which is longer?", "max_cost_usd": 500.0},
                default_judge=j3,
                default_max_cost_usd=0.02,
            )
        )
    assert j3.usage.as_dict()["cost_usd"] <= 0.02001

    with pytest.raises(ValueError, match="max_cost_usd"):
        dispatch_tool(
            "pairsort_sort",
            {"items": ["a", "b"], "questions": "q?", "max_cost_usd": -1.0},
            default_judge=_MeteredJudge(),
        )


def test_tools_top_slices_scores_and_gemini_schema_is_openapi3():
    j = _MeteredJudge(cost_per_req=0.0)
    out = dispatch_tool(
        "pairsort_sort",
        {"items": ["a", "bb", "ccc", "dddd", "eeeee"], "questions": "Which is longer?", "top": 2},
        default_judge=j,
    )
    assert len(out["ranking"]) == 2
    assert len(out["scores"]) == 2
    assert set(out["scores"].keys()) == {r["id"] for r in out["ranking"]}

    # Gemini FunctionDeclarations must not contain draft-07 exclusiveMinimum/exclusiveMaximum or untyped properties.
    gtools = gemini_tools()
    assert len(gtools) == 4

    def _walk(node):
        assert "exclusiveMinimum" not in node
        assert "exclusiveMaximum" not in node
        for k, v in node.items():
            if k == "properties" and isinstance(v, dict):
                for pk, pv in v.items():
                    assert "type" in pv, f"property {pk} missing 'type' for Gemini OpenAPI 3.0"
                    _walk(pv)
            elif k == "items" and isinstance(v, dict):
                assert "type" in v, "array items schema missing 'type' for Gemini OpenAPI 3.0"
                _walk(v)
            elif isinstance(v, dict):
                _walk(v)

    for decl in gtools:
        _walk(decl["parameters"])


def test_mcp_preserves_partial_result_on_budget_and_guards_stdout(monkeypatch):
    # 1) BudgetExceededError returns structured partial result in MCP tool response.
    j = _MeteredJudge(cost_per_req=0.01)
    msg = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {
            "name": "pairsort_sort",
            "arguments": {
                "items": ["x" * i for i in range(1, 10)],
                "questions": "Which is longer?",
                "budget": 20,
                "top": 3,
            },
        },
    }
    resp = handle_rpc_message(msg, default_judge=j, default_max_cost_usd=0.12)
    assert resp is not None
    assert resp["result"]["isError"] is True
    sc = resp["result"]["structuredContent"]
    assert sc["budget_exceeded"] is True
    assert sc["partial"] is True
    assert len(sc["result"]["ranking"]) == 3

    # 2) Real-stdio mode redirects stray print() from custom judge to stderr so stdout stays pure JSON-RPC.
    noisy_judge = _MeteredJudge(cost_per_req=0.0, noisy_stdout=True)
    req_line = json.dumps({
        "jsonrpc": "2.0",
        "id": 9,
        "method": "tools/call",
        "params": {"name": "pairsort_compare", "arguments": {"a": "short", "b": "much longer"}},
    }).encode("utf-8") + b"\n"
    fake_in = io.BytesIO(req_line)
    fake_out_buf = io.BytesIO()
    fake_out_text = io.TextIOWrapper(fake_out_buf, encoding="utf-8")
    fake_err = io.StringIO()
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=fake_in))
    monkeypatch.setattr(sys, "stdout", fake_out_text)
    monkeypatch.setattr(sys, "stderr", fake_err)

    rc = serve_stdio(default_judge=noisy_judge)
    fake_out_text.flush()
    assert rc == 0
    raw_lines = [ln for ln in fake_out_buf.getvalue().decode("utf-8").splitlines() if ln.strip()]
    assert len(raw_lines) == 1
    parsed = json.loads(raw_lines[0])
    assert parsed["id"] == 9
    assert parsed["result"]["isError"] is False
    assert "NOISY DEBUG LINE" in fake_err.getvalue()


def test_serve_http_402_partial_result_on_budget():
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()

    j = _MeteredJudge(cost_per_req=0.01, max_cost_usd=0.04)
    # Use ThreadingHTTPServer directly via serve() in a daemon thread
    t = threading.Thread(target=serve_http, args=(j, "127.0.0.1", port), daemon=True)
    t.start()
    # Wait briefly for server socket to bind
    for _ in range(40):
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", "/health")
            if conn.getresponse().status == 200:
                conn.close()
                break
        except OSError:
            time.sleep(0.05)

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    body = json.dumps({"items": ["a", "bb", "ccc", "dddd", "eeeee"], "questions": "Which is longer?", "batch_size": 2})
    # Note: batch_size is ignored by handle_sort, so use 5 items -> 10 pairs -> 20 requests; cap at $0.04 = 4 reqs
    conn.request("POST", "/v1/sort", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = json.loads(resp.read().decode("utf-8"))
    conn.close()
    assert resp.status == 402
    assert data["budget_exceeded"] is True
    # Since K=5 round-robin sends all 10 pairs in one chunk, partial_result may be absent if chunk fails mid-way
    # on request 5 before asked.update; test with 8 items active strategy where round 1 finishes before round 2 cap!
    j2 = _MeteredJudge(cost_per_req=0.01, max_cost_usd=0.12)
    s2 = socket.socket()
    s2.bind(("127.0.0.1", 0))
    port2 = s2.getsockname()[1]
    s2.close()
    t2 = threading.Thread(target=serve_http, args=(j2, "127.0.0.1", port2), daemon=True)
    t2.start()
    for _ in range(40):
        try:
            c2 = http.client.HTTPConnection("127.0.0.1", port2, timeout=2)
            c2.request("GET", "/health")
            if c2.getresponse().status == 200:
                c2.close()
                break
        except OSError:
            time.sleep(0.05)
    c2 = http.client.HTTPConnection("127.0.0.1", port2, timeout=5)
    body2 = json.dumps({
        "items": [f"x" * i for i in range(1, 10)],
        "questions": "Which is longer?",
        "pair_strategy": "active",
        "max_pairs": 20,
    })
    c2.request("POST", "/v1/sort", body=body2, headers={"Content-Type": "application/json"})
    r2 = c2.getresponse()
    d2 = json.loads(r2.read().decode("utf-8"))
    c2.close()
    assert r2.status == 402
    assert d2["budget_exceeded"] is True
    assert d2["partial"] is True
    assert len(d2["result"]["ranking"]) == 9


def test_pkpd_tiers_caches_bt_fallback_and_respects_norm(monkeypatch):
    truth = {f"i{k}": {"q": float(k)} for k in range(12)}
    items = [Item(f"i{k}", f"item {k}") for k in range(12)]
    j = SyntheticJudge(truth, opinion_noise=0.1, seed=0)
    res = PairSorter(j, [Dimension("q", "Which?")], coupling="pkpd", norm="rankgauss").sort(items)
    assert res.fused.cov is None

    result_mod = sys.modules["pairsort.result"]

    calls = 0
    orig_bt = result_mod.bradley_terry

    def counted_bt(*a, **kw):
        nonlocal calls
        calls += 1
        return orig_bt(*a, **kw)

    monkeypatch.setattr(result_mod, "bradley_terry", counted_bt)
    tiers = res.tiers(level=0.95)
    _ = res.rank_intervals(n_samples=200)
    _ = res.explain()
    assert len(tiers) >= 2
    # Must fit fallback BT exactly ONCE across tiers() + rank_intervals() + explain(), NOT (K-1)+ times!
    assert calls == 1


def test_insert_events_sorter_builder_and_to_records_dataframe(monkeypatch):
    truth = {f"x{k}": {"q": float(k)} for k in range(10)}
    j = SyntheticJudge(truth, opinion_noise=0.05, seed=1)
    base_items = [Item(f"x{k}", f"text {k}") for k in range(6)]
    new_items = [Item(f"x{k}", f"text {k}") for k in range(6, 10)]

    base = pairsort.sorter().by("Which?").judge(j).sort(base_items)

    events_sync: list[dict] = []
    updated = pairsort.sorter().by("Which?").judge(j).on_event(events_sync.append).insert(base, new_items, pairs_per_item=4)
    ev_types = [e["type"] for e in events_sync]
    assert ev_types[0] == "start"
    assert "round" in ev_types
    assert "stop" in ev_types
    assert ev_types[-1] == "done"
    assert len(updated) == 10

    events_async: list[dict] = []
    updated_a = asyncio.run(
        pairsort.sorter().by("Which?").judge(j).on_event(events_async.append).ainsert(base, new_items, pairs_per_item=4)
    )
    assert [e["type"] for e in events_async][0] == "start"
    assert "round" in [e["type"] for e in events_async]
    assert [e["type"] for e in events_async][-1] == "done"
    assert len(updated_a) == 10

    # to_records() + to_dataframe()
    recs = updated.to_records(include_ci=True)
    assert len(recs) == 10
    assert recs[0]["rank"] == 1
    assert {"id", "text", "posterior", "log_strength", "stderr", "rank_lo", "rank_hi", "p_best", "tier"} <= set(recs[0])

    # Mock pandas to test zero-dep to_dataframe without requiring pandas installed
    fake_pd = SimpleNamespace(DataFrame=lambda rows: {"_kind": "pandas", "rows": rows})
    monkeypatch.setitem(sys.modules, "pandas", fake_pd)
    df = updated.to_dataframe(library="pandas", include_ci=True)
    assert df["_kind"] == "pandas" and len(df["rows"]) == 10

    with pytest.raises(ValueError, match="library"):
        updated.to_dataframe(library="spark")


def test_gemini_25_thinking_config_safeguards():
    g_flash = GeminiJudge(model="gemini-2.5-flash-lite", api_key="test-key")
    lp_body = g_flash._lp_body("prompt", "AB")
    assert lp_body["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    vb_body = g_flash._verbal_body("prompt", 2, letters="AB")
    assert vb_body["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}

    g_pro = GeminiJudge(model="gemini-2.5-pro", api_key="test-key")
    assert "thinkingConfig" not in g_pro._lp_body("prompt", "AB")["generationConfig"]
    assert g_pro._verbal_body("prompt", 2, letters="AB")["generationConfig"]["maxOutputTokens"] >= 512

    g_old = GeminiJudge(model="gemini-2.0-flash", api_key="test-key")
    assert "thinkingConfig" not in g_old._lp_body("prompt", "AB")["generationConfig"]
