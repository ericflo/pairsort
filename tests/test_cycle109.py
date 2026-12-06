"""Cycle 109 regression tests: MCP protocol framing/short-read/id compliance, tools validation & sync/async parity, BudgetedJudge/retry_after guards."""

from __future__ import annotations

import asyncio
import io
import json

import pytest

from pairsort.backends._http import _HTTPJudgeBase
from pairsort.backends.base import BudgetedJudge, parse_retry_after
from pairsort.mcp import handle_rpc_message, serve_stdio
from pairsort.tools import adispatch_tool, dispatch_tool


class _ChunkedStream:
    """Simulates a raw pipe/socket returning at most ``chunk_size`` bytes per read()."""

    def __init__(self, data: bytes, chunk_size: int = 3):
        self._buf = io.BytesIO(data)
        self._chunk = chunk_size

    def readline(self, limit: int = -1) -> bytes:
        return self._buf.readline(limit)

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            return self._buf.read()
        return self._buf.read(min(n, self._chunk))


def test_mcp_rejects_invalid_jsonrpc_id_types():
    for bad_id in (True, False, [1], {"k": "v"}):
        resp = handle_rpc_message({"jsonrpc": "2.0", "id": bad_id, "method": "ping"})
        assert resp is not None
        assert resp["id"] is None
        assert resp["error"]["code"] == -32600
    # String, int, float, and None remain valid JSON-RPC 2.0 ids.
    for ok_id in (0, 1, "req-1", None):
        resp = handle_rpc_message({"jsonrpc": "2.0", "id": ok_id, "method": "ping"})
        assert resp == {"jsonrpc": "2.0", "id": ok_id, "result": {}}


def test_mcp_duplicate_content_length_short_reads_and_framed_parse_error():
    # 1) Short reads on Content-Length framed payload succeed seamlessly via _read_exact.
    ping = json.dumps({"jsonrpc": "2.0", "id": 11, "method": "ping"}).encode("utf-8")
    framed = f"Content-Length: {len(ping)}\r\n\r\n".encode("ascii") + ping
    out = io.BytesIO()
    assert serve_stdio(stdin=_ChunkedStream(framed, chunk_size=2), stdout=out) == 0  # type: ignore[arg-type]
    text = out.getvalue().decode("utf-8")
    assert text.startswith("Content-Length:")
    assert '"id":11' in text

    # 2) Malformed JSON inside a valid Content-Length frame replies with Content-Length framing (no client desync).
    bad_body = b"{bad!"
    raw = (
        f"Content-Length: {len(bad_body)}\r\n\r\n".encode("ascii")
        + bad_body
        + f"Content-Length: {len(ping)}\r\n\r\n".encode("ascii")
        + ping
    )
    out2 = io.BytesIO()
    assert serve_stdio(stdin=io.BytesIO(raw), stdout=out2) == 0
    out2_bytes = out2.getvalue()
    # Both replies must be Content-Length framed.
    assert out2_bytes.count(b"Content-Length:") == 2
    assert b"-32700" in out2_bytes and b'"id":11' in out2_bytes

    # 3) Duplicate Content-Length headers are rejected cleanly.
    dup = b"Content-Length: 2\r\nContent-Length: 5\r\n\r\n{}"
    out3 = io.BytesIO()
    assert serve_stdio(stdin=io.BytesIO(dup), stdout=out3) == 0
    err = json.loads(out3.getvalue().decode("utf-8").splitlines()[0])
    assert err["error"]["code"] == -32700
    assert "duplicate Content-Length" in err["error"]["message"]

    # 4) Oversized framing header line drains cleanly so subsequent messages still parse.
    oversized_hdr = b"X-Big: " + (b"a" * 70000) + b"\r\n\r\n" + b'{"jsonrpc":"2.0","id":22,"method":"ping"}\n'
    out4 = io.BytesIO()
    assert serve_stdio(stdin=io.BytesIO(oversized_hdr), stdout=out4) == 0
    lines = [json.loads(line) for line in out4.getvalue().decode("utf-8").splitlines() if line.strip()]
    assert lines[0]["error"]["code"] == -32700
    assert lines[-1] == {"jsonrpc": "2.0", "id": 22, "result": {}}


def test_tools_validation_control_chars_and_sync_async_parity():
    def _len_judge(q, a, b):
        return 0.8 if len(a) > len(b) else (0.2 if len(a) < len(b) else 0.5)

    # Control chars blocked in tool judge spec (max_requests=0 ensures strictly offline execution).
    for bad_spec in ("openai\nX-Inject: 1", "openai\r", "openai\x00"):
        with pytest.raises(ValueError, match="control characters"):
            dispatch_tool("pairsort_compare", {"a": "x", "b": "yy", "judge": bad_spec, "max_requests": 0})

    # Non-string question/objective and boolean a/b rejected identically in sync and async dispatch.
    for bad_args, pat in [
        ({"a": True, "b": "yy"}, "booleans"),
        ({"a": "x", "b": False}, "booleans"),
        ({"a": "x", "b": "yy", "question": 123}, "question"),
        ({"a": "x", "b": "yy", "objective": True}, "objective"),
    ]:
        with pytest.raises(ValueError, match=pat):
            dispatch_tool("pairsort_compare", bad_args, default_judge=_len_judge)
        with pytest.raises(ValueError, match=pat):
            asyncio.run(adispatch_tool("pairsort_compare", bad_args, default_judge=_len_judge))

    with pytest.raises(ValueError, match="objective"):
        dispatch_tool("pairsort_sort", {"items": ["a", "bb"], "questions": "Longer?", "objective": 42}, default_judge=_len_judge)
    with pytest.raises(ValueError, match="objective"):
        asyncio.run(adispatch_tool("pairsort_sort", {"items": ["a", "bb"], "questions": "Longer?", "objective": 42}, default_judge=_len_judge))

    # Valid sync & async compare / sort remain identical.
    s_cmp = dispatch_tool("pairsort_compare", {"a": "short", "b": "much longer"}, default_judge=_len_judge)
    a_cmp = asyncio.run(adispatch_tool("pairsort_compare", {"a": "short", "b": "much longer"}, default_judge=_len_judge))
    assert s_cmp == a_cmp and s_cmp["verdict"] == "b"


def test_budgeted_judge_type_guard_and_retry_after_safety(monkeypatch):
    with pytest.raises(TypeError, match="JudgeBackend"):
        BudgetedJudge("not-a-backend", max_requests=5)  # type: ignore[arg-type]

    assert parse_retry_after(None) is None
    assert parse_retry_after(123) is None  # type: ignore[arg-type]
    assert parse_retry_after(True) is None  # type: ignore[arg-type]
    assert parse_retry_after("2.5") == 2.5

    # _HTTPJudgeBase clamps negative retry_after to 0.0 and ignores NaN retry_after instead of crashing sleep().
    class _DummyHTTP(_HTTPJudgeBase):
        name = "dummy-http"

        def _answer(self, state, questions):
            return {}

    sleeps: list[float] = []
    monkeypatch.setattr("pairsort.backends._http.time.sleep", lambda s: sleeps.append(s))

    class _FakeClient:
        is_closed = False

        def post(self, url, json=None):
            return object()

    j = _DummyHTTP(max_retries=3)
    j._client = _FakeClient()  # type: ignore[assignment]
    calls = {"n": 0}

    def handler(resp, body, attempt):
        calls["n"] += 1
        if calls["n"] == 1:
            return None, "neg-ra", -5.0
        if calls["n"] == 2:
            return None, "nan-ra", float("nan")
        return {"ok": True}, None, None

    res = j._post_with_retry("https://example.test", {}, "dummy", handler)
    assert res == {"ok": True}
    assert len(sleeps) == 2 and sleeps[0] == 0.0 and sleeps[1] > 0.0
