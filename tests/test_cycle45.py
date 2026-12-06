"""Cycle 45 tests: LFI file-path blocking in serve & MCP/tools, null guard in serve compare, thread-safe local GPU/RNG inference."""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import pairsort
from pairsort.backends import Choice, InProcessSystemOne, SyntheticJudge
from pairsort.mcp import handle_rpc_message
from pairsort.serve import handle_compare, handle_insert, handle_sort
from pairsort.tools import adispatch_tool, dispatch_tool


def test_serve_and_agent_tools_block_file_path_lfi(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET_LINE_1\nTOP_SECRET_LINE_2\n", encoding="utf-8")
    b = pairsort.as_judge(lambda q, a, b: 0.8 if len(a) > len(b) else 0.2)

    # 1) POST /v1/sort must reject string file path (prevent arbitrary file read)
    with pytest.raises(ValueError, match="JSON array"):
        handle_sort(b, {"items": str(secret), "questions": "Which is longer?"})

    # 2) POST /v1/insert must reject string file path for new_items
    base = pairsort.sort(["alpha", "beta"], "Which is longer?", judge=b)
    with pytest.raises(ValueError, match="JSON array"):
        handle_insert(b, {"result": base.to_dict(), "new_items": str(secret)})

    # 3) POST /v1/compare must reject null a or b
    with pytest.raises(ValueError, match="'a' and 'b' are required"):
        handle_compare(b, {"a": None, "b": "hello"})

    # 4) Agent tool dispatch_tool / adispatch_tool / MCP pairsort_sort must reject string file path
    with pytest.raises(ValueError, match="JSON array"):
        dispatch_tool("pairsort_sort", {"items": str(secret), "questions": "Which?"}, default_judge=b)
    with pytest.raises(ValueError, match="JSON array"):
        asyncio.run(adispatch_tool("pairsort_sort", {"items": str(secret), "questions": "Which?"}, default_judge=b))

    mcp_resp = handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "pairsort_sort", "arguments": {"items": str(secret), "questions": "Which?"}},
        },
        default_judge=b,
    )
    assert mcp_resp is not None and mcp_resp["result"]["isError"] is True
    assert "TOP_SECRET" not in mcp_resp["result"]["content"][0]["text"]


def test_inprocess_and_synthetic_judges_serialize_concurrent_threads():
    # Verify InProcessSystemOne never invokes the underlying local model concurrently across threads
    active = 0
    max_active = 0
    guard = threading.Lock()

    def slow_gpu_model(state, wire):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.015)
        with guard:
            active -= 1
        return {
            "answers": {k: {"probabilities": {"A": 0.75, "B": 0.25}} for k in wire},
            "diagnostics": {"label_mass": 0.96},
        }

    ip = InProcessSystemOne(slow_gpu_model, "mock-gpu")
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [
            ex.submit(ip.system_one, f"state-{i}", {"q": Choice("Which?", {"A": "a", "B": "b"})})
            for i in range(6)
        ]
        results = [f.result() for f in futs]
    assert max_active == 1  # strictly serialized onto the local GPU model
    assert all(r["q"]["A"] == pytest.approx(0.75) for r in results)
    assert ip.mean_label_mass == pytest.approx(0.96)

    # Verify SyntheticJudge runs cleanly under multi-threaded concurrent calls
    sj = SyntheticJudge({"a": {"q": 1.0}, "b": {"q": 0.0}}, {"q": "Which?"}, seed=42)
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [
            ex.submit(sj.system_one, f"s-{i}", {"q": Choice("Which?", {"A": "[a] A", "B": "[b] B"})})
            for i in range(12)
        ]
        s_results = [f.result() for f in futs]
    assert len(s_results) == 12
    assert all(0.0 <= r["q"]["A"] <= 1.0 for r in s_results)
