"""Cycle 30 regression tests: JSON-RPC 2.0 notifications & batch requests in MCP,
truncated Content-Length EOF safety, self-hosted preset *_BASE_URL overrides, and
resilient fetch_decision_index params_b parsing."""

from __future__ import annotations

import io
import json

import httpx

from pairsort.backends import make_backend
from pairsort.backends.open_models import fetch_decision_index
from pairsort.mcp import handle_rpc_message, serve_stdio


def test_mcp_jsonrpc_notifications_and_batches():
    """Any message without 'id' is a notification (no reply); batch arrays return response arrays."""
    assert handle_rpc_message({"jsonrpc": "2.0", "method": "initialized"}) is None
    assert handle_rpc_message({"jsonrpc": "2.0", "method": "$/cancelRequest", "params": {"id": 9}}) is None

    batch_req = [
        {"jsonrpc": "2.0", "id": 1, "method": "ping"},
        {"jsonrpc": "2.0", "method": "initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    in_buf = io.BytesIO((json.dumps(batch_req) + "\n[]\n").encode("utf-8"))
    out_buf = io.BytesIO()
    rc = serve_stdio(stdin=in_buf, stdout=out_buf)
    assert rc == 0
    lines = [json.loads(ln) for ln in out_buf.getvalue().decode("utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    assert isinstance(lines[0], list) and len(lines[0]) == 2
    assert [r["id"] for r in lines[0]] == [1, 2]
    assert lines[1]["error"]["code"] == -32600


def test_mcp_truncated_content_length_exits_cleanly():
    """Truncated Content-Length payload at EOF must terminate serve_stdio cleanly without parse errors."""
    in_buf = io.BytesIO(b"Content-Length: 500\r\n\r\n{\"jsonrpc\":\"2.0\"")
    out_buf = io.BytesIO()
    rc = serve_stdio(stdin=in_buf, stdout=out_buf)
    assert rc == 0
    assert out_buf.getvalue() == b""


def test_local_preset_base_url_env_overrides(monkeypatch):
    """Self-hosted OpenAI-compatible presets honor LITELLM_BASE_URL, SGLANG_BASE_URL, LMSTUDIO_BASE_URL."""
    monkeypatch.setenv("LITELLM_BASE_URL", "http://proxy.internal:4000")
    j_lite = make_backend("litellm", cache_dir=None)
    assert j_lite.base_url == "http://proxy.internal:4000/v1"

    monkeypatch.setenv("SGLANG_BASE_URL", "gpu-box:30000")
    j_sg = make_backend("sglang", cache_dir=None)
    assert j_sg.base_url == "http://gpu-box:30000/v1"

    monkeypatch.setenv("LMSTUDIO_BASE_URL", "http://127.0.0.1:9999/v1")
    j_lm = make_backend("lmstudio", cache_dir=None)
    assert j_lm.base_url == "http://127.0.0.1:9999/v1"


def test_fetch_decision_index_skips_non_numeric_params_b(monkeypatch):
    """fetch_decision_index with max_params_b skips rows with non-numeric params_b instead of raising."""
    payload = {
        "rows": [
            {"row": {"rank": 1, "model": "Mystery", "params_b": "N/A", "full_score": 75.0}},
            {"row": {"rank": 2, "model": "SmallModel", "params_b": "8.4", "full_score": 64.0}},
            {"row": {"rank": 3, "model": "HugeModel", "params_b": 70.0, "full_score": 72.0}},
        ]
    }
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, timeout=15.0, follow_redirects=True: httpx.Response(200, json=payload, request=httpx.Request("GET", url)),
    )
    rows = fetch_decision_index(limit=10, max_params_b=10.0)
    assert [r["model"] for r in rows] == ["SmallModel"]
