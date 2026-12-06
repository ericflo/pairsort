import asyncio
import io
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import pairsort
from pairsort import BackendUnavailable, Choice, OpenAICompatJudge, PairSorter, make_backend
from pairsort.backends.open_models import D3_VARIANTS, REGISTRY, fetch_decision_index
from pairsort.mcp import handle_rpc_message, serve_stdio
from pairsort.tools import adispatch_tool, anthropic_tools, dispatch_tool, gemini_tools, openai_tools, tool_schemas


def longer(question, a, b):
    return len(a) > len(b)


# ------------------------------------------------------------------ Cycle 4 self-audit provider fixes
def test_openai_compat_html_404_fails_fast_and_reasoning_params(monkeypatch):
    j = OpenAICompatJudge("o4-mini", base_url="https://api.openai.com/v1", api_key="sk-test", provider_name="openai", max_retries=5)
    body = j._logprobs_body("prompt", "AB", 1)
    assert "max_completion_tokens" in body and "max_tokens" not in body and "temperature" not in body

    attempts = []

    class Html404Client:
        def post(self, url, json):
            attempts.append(1)
            return SimpleNamespace(status_code=404, headers={}, text="<html>404 Not Found</html>",
                                   json=lambda: (_ for _ in ()).throw(ValueError("not json")))

    monkeypatch.setattr(j, "_http", lambda: Html404Client())
    with pytest.raises(BackendUnavailable, match="HTTP 404"):
        j.system_one("s", {"q": Choice("Q?", {"A": "a", "B": "b"})})
    assert len(attempts) == 1  # did NOT waste 5 retries!


def test_open_models_registry_and_leaderboard_mock(monkeypatch):
    keys = {m.key for m in REGISTRY}
    assert {"reax-1.4", "karpo-31b", "glide-27b", "d3-ultra", "meteor-9b", "d3-nano", "laya", "verdict"} <= keys
    assert D3_VARIANTS["ultra"] == "vllm-sr/d3-ultra"
    assert D3_VARIANTS["nano"] == "vllm-sr/d3.1-nano"

    # Mock fetch_decision_index so tests stay 100% offline
    fake_rows = {
        "rows": [
            {"row": {"rank": 1, "model": "REAX 1.4", "organization": None, "full_score": 74.78, "params_b": 88.6, "kind": "ensemble", "latency_median_ms": 155.0, "model_url": "https://huggingface.co/decisionmodels/REAX-1.4", "is_jev": False}},
            {"row": {"rank": 72, "model": "PKU-KCL-Meteor-9B", "organization": "PKU", "full_score": 63.55, "params_b": 8.4, "kind": "full fine-tune", "latency_median_ms": 40.0, "model_url": "https://huggingface.co/chiranko/PKU-KCL-Meteor-v1.5-9B", "is_jev": False}},
        ]
    }
    monkeypatch.setattr(
        "pairsort.backends.open_models.httpx.get",
        lambda url, timeout=15.0, follow_redirects=True: SimpleNamespace(
            status_code=200, raise_for_status=lambda: None, json=lambda: fake_rows
        ),
    )
    small = fetch_decision_index(limit=5, max_params_b=10.0)
    assert len(small) == 1 and small[0]["model"] == "PKU-KCL-Meteor-9B"


# ------------------------------------------------------------------ Statistical Scholar: win_prob, rank_intervals, markdown
def test_win_prob_rank_intervals_and_markdown():
    items = [f"{'x' * (n * 3 + 1)}" for n in range(6)]
    r = pairsort.sort(items, "Which is longer?", judge=longer)
    p, lo, hi = r.win_prob(r.ids[0], r.ids[-1], ci=True, level=0.95)
    assert 0.0 < lo < p < hi <= 1.0
    assert p > 0.85

    intervals = r.rank_intervals(level=0.95, n_samples=1500, seed=0)
    assert list(intervals.keys()) == r.ids
    best_iv = intervals[r.ids[0]]
    worst_iv = intervals[r.ids[-1]]
    assert best_iv["rank"] == 1 and best_iv["lo"] == 1 and best_iv["p_best"] > 0.5
    assert worst_iv["rank"] == 6 and worst_iv["hi"] == 6 and worst_iv["p_best"] < 0.05

    md = r.markdown(top=3)
    assert "| # | P(best) | item |" in md and len(md.splitlines()) == 5


# ------------------------------------------------------------------ Incremental O(log K) insertion
def test_incremental_insert_sync_and_async_reuses_old_pairs():
    base_items = ["a" * (i * 2 + 2) for i in range(10)]  # lengths 2, 4, ..., 20
    calls = []

    def tracking_longer(q, a, b):
        calls.append((len(a), len(b)))
        return len(a) > len(b)

    r0 = pairsort.sort(base_items, "Which is longer?", judge=tracking_longer)
    assert r0.usage["pairs"] == 45
    calls.clear()

    # Insert one new longest item (len 25) and one new shortest item (len 1)
    r1 = pairsort.insert(r0, ["x" * 25, "y"], "Which is longer?", judge=tracking_longer, pairs_per_item=6)
    assert len(r1) == 12
    assert r1.best == "x" * 25
    assert r1.sorted[-1] == "y"
    assert r1.usage["new_pairs"] <= 12  # O(M log K), NOT re-judging the 45 old pairs!
    assert len(calls) == r1.usage["new_pairs"] * 2  # zero old-vs-old pairs re-judged!

    # Async insertion works identically
    r2 = asyncio.run(pairsort.ainsert(r1, ["z" * 11], "Which is longer?", judge=longer, pairs_per_item=6))
    assert len(r2) == 13
    pos = r2.sorted.index("z" * 11)
    assert 4 <= pos <= 8  # placed cleanly in the middle


# ------------------------------------------------------------------ Agent tool schemas + MCP stdio server
def test_agent_tools_and_dispatcher():
    assert len(tool_schemas()) == 4
    assert all(t["type"] == "function" for t in openai_tools())
    assert all("input_schema" in t for t in anthropic_tools())
    assert all("parameters" in t for t in gemini_tools())

    est = dispatch_tool("pairsort_estimate", {"n_items": 40, "n_dims": 2})
    assert est["n_items"] == 40 and est["pair_strategy"] == "active"

    bk = dispatch_tool("pairsort_backends", {})
    assert "providers" in bk and "ollama" in bk["ready"]

    cmp_out = dispatch_tool("pairsort_compare", {"a": "longer string", "b": "hi", "question": "Which is longer?"}, default_judge=longer)
    assert cmp_out["verdict"] == "a" and cmp_out["p_a_better"] > 0.99

    sort_out = asyncio.run(
        adispatch_tool(
            "pairsort_sort",
            {"items": ["a", "bbbb", "cc"], "questions": {"len": ["Which is longer?", 2]}},
            default_judge=longer,
        )
    )
    assert sort_out["best"] == "bbbb" and len(sort_out["ranking"]) == 3


def test_mcp_stdio_both_framing_modes():
    # 1) Newline-delimited JSON-RPC 2.0 flow
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "pairsort_sort", "arguments": {"items": ["a", "ccc", "bb"], "questions": "Which is longer?"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "unknown_tool", "arguments": {}}},
    ]
    raw_in = ("\n".join(json.dumps(r) for r in reqs) + "\n").encode("utf-8")
    out_buf = io.BytesIO()
    rc = serve_stdio(stdin=io.BytesIO(raw_in), stdout=out_buf, default_judge=longer)
    assert rc == 0
    lines = [json.loads(ln) for ln in out_buf.getvalue().decode("utf-8").splitlines() if ln.strip()]
    assert len(lines) == 4  # notification emits no response
    assert lines[0]["result"]["serverInfo"]["name"] == "pairsort"
    assert len(lines[1]["result"]["tools"]) == 4
    assert lines[2]["result"]["isError"] is False and lines[2]["result"]["structuredContent"]["best"] == "ccc"
    assert lines[3]["result"]["isError"] is True

    # 2) Content-Length framed JSON-RPC 2.0
    ping = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}).encode("utf-8")
    framed_in = f"Content-Length: {len(ping)}\r\n\r\n".encode("ascii") + ping
    out_buf2 = io.BytesIO()
    serve_stdio(stdin=io.BytesIO(framed_in), stdout=out_buf2)
    resp_text = out_buf2.getvalue().decode("utf-8")
    assert resp_text.startswith("Content-Length:") and '"id":9' in resp_text


# ------------------------------------------------------------------ DataFrame integration + CLI cache & formats
def test_sort_dataframe_duck_typed_pandas_and_polars():
    # Plain list of dicts
    rows = [{"id": "x", "text": "short"}, {"id": "y", "text": "much longer text"}, {"id": "z", "text": "mid len"}]
    sorted_rows = pairsort.sort_dataframe(rows, "Which is longer?", judge=longer)
    assert [r["id"] for r in sorted_rows] == ["y", "z", "x"]
    assert sorted_rows[0]["pairsort_rank"] == 1 and sorted_rows[0]["pairsort_score"] > 0.4

    # Duck-typed Pandas-like DataFrame
    class FakePandasDF:
        def __init__(self, data):
            self._data = [dict(r) for r in data]

        def to_dict(self, orient="records"):
            return [dict(r) for r in self._data]

        @property
        def iloc(self):
            df = self

            class _ILoc:
                def __getitem__(self, idxs):
                    return FakePandasDF([df._data[i] for i in idxs])

            return _ILoc()

        def copy(self):
            return FakePandasDF(self._data)

        def __setitem__(self, col, vals):
            for r, v in zip(self._data, vals):
                r[col] = v

    pdf = FakePandasDF(rows)
    out_p, res_p = pairsort.sort_dataframe(pdf, "Which is longer?", text_col="text", id_col="id", judge=longer, return_result=True)
    assert [r["id"] for r in out_p._data] == ["y", "z", "x"] and res_p.best["id"] == "y"

    # Duck-typed Polars-like DataFrame
    class FakePolarsDF:
        def __init__(self, data):
            self._data = [dict(r) for r in data]

        def to_dicts(self):
            return [dict(r) for r in self._data]

        def __getitem__(self, idxs):
            return FakePolarsDF([self._data[i] for i in idxs])

        def with_columns(self, **cols):
            new = [dict(r) for r in self._data]
            for k, vals in cols.items():
                for r, v in zip(new, vals):
                    r[k] = v
            return FakePolarsDF(new)

    pldf = FakePolarsDF(rows)
    out_pl = pairsort.sort_dataframe(pldf, "Which is longer?", text_col="text", id_col="id", judge=longer)
    assert [r["id"] for r in out_pl._data] == ["y", "z", "x"] and out_pl._data[0]["pairsort_rank"] == 1


def test_cli_cache_and_new_formats(tmp_path):
    cache = tmp_path / "cache"
    (cache / "ab").mkdir(parents=True)
    (cache / "ab" / "ab123.json").write_text('{"A": 0.8, "B": 0.2}', encoding="utf-8")

    r1 = subprocess.run([sys.executable, "-m", "pairsort", "cache", "stats", "--cache-dir", str(cache), "--json"],
                        capture_output=True, text=True, check=True)
    info = json.loads(r1.stdout)
    assert info["entries"] == 1 and info["bytes"] > 0

    r2 = subprocess.run([sys.executable, "-m", "pairsort", "cache", "clear", "--cache-dir", str(cache)],
                        capture_output=True, text=True, check=True)
    assert "cleared 1" in r2.stdout and not cache.exists()
