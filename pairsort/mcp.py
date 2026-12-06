"""Zero-dependency Model Context Protocol (MCP) stdio server for pairsort.

Run ``pairsort mcp`` (or configure it in Claude Code, Cursor, Codex, Windsurf,
or Antigravity) to expose ``pairsort_sort``, ``pairsort_compare``,
``pairsort_estimate``, and ``pairsort_backends`` as native MCP tools over stdio.

Supports both newline-delimited JSON-RPC 2.0 (MCP stdio spec) and
``Content-Length`` header framing automatically.
"""

from __future__ import annotations

import contextlib
import json
import math
import sys
from typing import Any, BinaryIO

from . import __version__
from .backends.base import BudgetExceededError
from .sorter import _sanitize_json
from .tools import _format_sort_output, dispatch_tool, tool_schemas

PROTOCOL_VERSION = "2025-03-26"
MAX_MESSAGE_BYTES = 16 * 1024 * 1024  # 16 MiB guard against malformed Content-Length headers


def handle_rpc_message(
    msg: dict[str, Any],
    *,
    default_judge=None,
    default_max_cost_usd: float | None = None,
    default_max_requests: int | None = None,
) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request/notification. Returns a response dict or ``None`` for notifications."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request"}}

    method = msg.get("method")
    # Per JSON-RPC 2.0 Section 4.1, any request omitting "id" is a notification and receives no response.
    if "id" not in msg:
        return None
    req_id = msg.get("id")
    if req_id is not None and (
        isinstance(req_id, bool)
        or not isinstance(req_id, (str, int, float))
        or (isinstance(req_id, float) and not math.isfinite(req_id))
    ):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: 'id' must be a string, finite number, or null"}}
    raw_params = msg.get("params")
    if req_id is None and isinstance(method, str) and method.startswith("notifications/"):
        return None

    def ok(result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    if not isinstance(method, str) or not method:
        return err(-32600, "Invalid Request: 'method' must be a non-empty string")
    if raw_params is None:
        params: dict[str, Any] = {}
    elif isinstance(raw_params, dict):
        params = raw_params
    else:
        return err(-32602, f"Invalid params: expected object, got {type(raw_params).__name__}")

    if method == "initialize":
        raw_ver = params.get("protocolVersion")
        if raw_ver is not None and (not isinstance(raw_ver, str) or not raw_ver.strip()):
            return err(-32602, "Invalid params: 'protocolVersion' must be a non-empty string")
        client_ver = raw_ver.strip() if isinstance(raw_ver, str) else PROTOCOL_VERSION
        return ok({
            "protocolVersion": client_ver,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "pairsort", "version": __version__},
            "instructions": (
                "Use pairsort_sort instead of asking an LLM for raw 1-10 scores: it compares candidates pairwise in both "
                "orders to cancel position bias and couples results into calibrated probabilities and 95% confidence tiers. "
                "For large candidate lists, pass focus_top_k (and optionally stop_confidence=0.95) plus top=N to keep "
                "responses compact and cheap; call pairsort_estimate first when ranking >50 items."
            ),
        })
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": tool_schemas()})
    if method == "tools/call":
        name = params.get("name")
        raw_args = params.get("arguments")
        if not isinstance(name, str) or not name:
            return err(-32602, "tools/call requires non-empty string 'name'")
        if raw_args is None:
            arguments: dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            arguments = raw_args
        else:
            return err(-32602, f"tools/call 'arguments' must be an object, got {type(raw_args).__name__}")
        try:
            result = _sanitize_json(
                dispatch_tool(
                    name,
                    arguments,
                    default_judge=default_judge,
                    default_max_cost_usd=default_max_cost_usd,
                    default_max_requests=default_max_requests,
                )
            )
            return ok({
                "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, allow_nan=False)}],
                "structuredContent": result,
                "isError": False,
            })
        except BudgetExceededError as exc:
            err_payload: dict[str, Any] = {"error": str(exc), "budget_exceeded": True}
            if exc.partial_result is not None:
                top_arg = arguments.get("top") if isinstance(arguments, dict) else None
                err_payload["partial"] = True
                err_payload["result"] = _sanitize_json(_format_sort_output(exc.partial_result, top_arg))
            return ok({
                "content": [{"type": "text", "text": json.dumps(err_payload, ensure_ascii=False, allow_nan=False)}],
                "structuredContent": err_payload,
                "isError": True,
            })
        except Exception as exc:  # noqa: BLE001 — surface cleanly as MCP tool error
            err_obj = {"error": str(exc)}
            return ok({
                "content": [{"type": "text", "text": json.dumps(err_obj, ensure_ascii=False, allow_nan=False)}],
                "structuredContent": err_obj,
                "isError": True,
            })
    return err(-32601, f"Method not found: {method!r}")


class _FrameParseError(ValueError):
    """Parse error carrying the framing mode detected for the malformed message."""

    def __init__(self, message: str, framing: str = "line"):
        super().__init__(message)
        self.framing = framing


def _read_exact(stream: BinaryIO, length: int) -> bytes | None:
    """Read exactly ``length`` bytes from ``stream``, tolerating short reads; returns ``None`` on premature EOF."""
    chunks: list[bytes] = []
    remaining = length
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_message(stream: BinaryIO) -> tuple[Any | None, str]:
    """Read one JSON-RPC message (object or batch array); auto-detects newline vs Content-Length framing."""
    while True:
        line = stream.readline(MAX_MESSAGE_BYTES + 1)
        if not line:
            return None, "line"
        if len(line) > MAX_MESSAGE_BYTES and not line.endswith(b"\n"):
            # Drain remainder of oversized line so subsequent newline-delimited frames stay synchronized.
            while True:
                extra = stream.readline(65536)
                if not extra or extra.endswith(b"\n"):
                    break
            raise ValueError(f"JSON-RPC line exceeds maximum allowed {MAX_MESSAGE_BYTES} bytes")
        if len(line) > MAX_MESSAGE_BYTES:
            raise ValueError(f"JSON-RPC line exceeds maximum allowed {MAX_MESSAGE_BYTES} bytes")
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(b"\xef\xbb\xbf"):
            stripped = stripped[3:].lstrip()
            if not stripped:
                continue
            if line.startswith(b"\xef\xbb\xbf"):
                line = line[3:]
            else:
                idx = line.find(b"\xef\xbb\xbf")
                if idx != -1:
                    line = line[idx + 3 :]
        if stripped.startswith((b"{", b"[")):
            return json.loads(stripped.decode("utf-8")), "line"
        if b":" not in line:
            raise ValueError("expected JSON-RPC message or Content-Length header")
        # Content-Length header framing (bounded header line length and count)
        headers: dict[str, str] = {}
        cur = line
        header_count = 0
        while cur and cur.strip():
            header_count += 1
            if header_count > 64:
                raise ValueError("too many JSON-RPC framing headers")
            if len(cur) > 65536 or (not cur.endswith(b"\n") and len(cur) == 65536):
                if not cur.endswith(b"\n"):
                    while True:
                        extra = stream.readline(65536)
                        if not extra or extra.endswith(b"\n"):
                            break
                raise ValueError("oversized JSON-RPC framing header line")
            decoded = cur.decode("ascii", errors="replace")
            if ":" in decoded:
                k, v = decoded.split(":", 1)
                kl = k.strip().lower()
                if kl == "content-length" and kl in headers:
                    raise ValueError("duplicate Content-Length header")
                headers[kl] = v.strip()
            cur = stream.readline(65536)
        if "content-length" not in headers:
            raise ValueError("missing Content-Length header")
        raw_len = headers["content-length"].strip()
        if not raw_len or not raw_len.isascii() or not raw_len.isdigit():
            raise ValueError(f"invalid Content-Length header: {headers['content-length']!r}")
        length = int(raw_len)
        if length == 0:
            continue
        if length > MAX_MESSAGE_BYTES:
            raise ValueError(f"Content-Length {length} exceeds maximum allowed {MAX_MESSAGE_BYTES} bytes")
        payload = _read_exact(stream, length)
        if payload is None:
            return None, "framed"
        try:
            return json.loads(payload.decode("utf-8-sig")), "framed"
        except (ValueError, json.JSONDecodeError) as exc:
            raise _FrameParseError(str(exc), framing="framed") from exc


def _write_message(stream: BinaryIO, obj: dict[str, Any] | list[dict[str, Any]], framing: str) -> None:
    raw = json.dumps(_sanitize_json(obj), ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if framing == "framed":
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        stream.write(header + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def serve_stdio(
    *,
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
    default_judge=None,
    default_max_cost_usd: float | None = None,
    default_max_requests: int | None = None,
) -> int:
    """Run the MCP server loop over stdio until EOF."""
    in_stream = stdin or sys.stdin.buffer
    out_stream = stdout or sys.stdout.buffer
    while True:
        try:
            msg, framing = _read_message(in_stream)
        except (ValueError, json.JSONDecodeError) as exc:
            err_framing = exc.framing if isinstance(exc, _FrameParseError) else "line"
            try:
                _write_message(
                    out_stream,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                    err_framing,
                )
            except (BrokenPipeError, ConnectionResetError):
                return 0
            continue
        if msg is None:
            return 0
        # Guard real stdio JSON-RPC framing from stray print() calls in custom judges/plugins.
        guard = contextlib.redirect_stdout(sys.stderr) if stdout is None else contextlib.nullcontext()
        with guard:
            if isinstance(msg, list):
                if not msg:
                    resp: Any = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32600, "message": "Invalid Request: empty batch"},
                    }
                else:
                    batch_out = [
                        r
                        for item in msg
                        if (
                            r := handle_rpc_message(
                                item,
                                default_judge=default_judge,
                                default_max_cost_usd=default_max_cost_usd,
                                default_max_requests=default_max_requests,
                            )
                        )
                        is not None
                    ]
                    resp = batch_out if batch_out else None
            else:
                resp = handle_rpc_message(
                    msg,
                    default_judge=default_judge,
                    default_max_cost_usd=default_max_cost_usd,
                    default_max_requests=default_max_requests,
                )
        if resp is not None:
            try:
                _write_message(out_stream, resp, framing)
            except (BrokenPipeError, ConnectionResetError):
                return 0
