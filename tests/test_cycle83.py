"""Cycle 83 tests: MCP bounded line/header framing, HTTP score_range precision, per-request systemone/decisions caps, float int guards."""

from __future__ import annotations

import io
import json

import pytest

from pairsort import mcp
from pairsort.backends.base import BudgetExceededError, Choice, JudgeBackend
from pairsort.serve import handle_decisions, handle_estimate, handle_systemone, serve
from pairsort.tools import dispatch_tool


class _CaptureJudge(JudgeBackend):
    name = "capture-mock"

    def __init__(self, *, pick_last: bool = False, **kw):
        super().__init__(**kw)
        self.pick_last = pick_last
        self.seen_options: list[dict] = []

    def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        self.usage.add(requests=1)
        out = {}
        for k, q in questions.items():
            self.seen_options.append(dict(q.options))
            opts = list(q.options)
            if self.pick_last:
                out[k] = {o: (0.9999 if i == len(opts) - 1 else 0.0001 / max(1, len(opts) - 1)) for i, o in enumerate(opts)}
            else:
                out[k] = {o: 1.0 / len(opts) for o in opts}
        return out


def test_mcp_read_message_bounds_oversized_lines_and_headers_and_resyncs(monkeypatch):
    monkeypatch.setattr(mcp, "MAX_MESSAGE_BYTES", 64)
    big_line = b'{"jsonrpc":"2.0","id":1,"method":"ping","pad":"' + (b"x" * 120) + b'"}\n'
    good_line = b'{"jsonrpc":"2.0","id":2,"method":"ping"}\n'
    stdin = io.BytesIO(big_line + good_line)
    stdout = io.BytesIO()

    rc = mcp.serve_stdio(stdin=stdin, stdout=stdout)
    assert rc == 0
    lines = [json.loads(ln) for ln in stdout.getvalue().splitlines() if ln.strip()]
    assert len(lines) == 2
    assert lines[0]["error"]["code"] == -32700
    assert "exceeds maximum" in lines[0]["error"]["message"]
    assert lines[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}

    # Excessive header count rejected cleanly
    many_headers = b"".join(f"X-Pad-{i}: a\r\n".encode() for i in range(70)) + b"Content-Length: 2\r\n\r\n{}"
    with pytest.raises(ValueError, match="too many JSON-RPC framing headers"):
        mcp._read_message(io.BytesIO(many_headers))


def test_serve_decisions_score_range_preserves_precision_on_offset_intervals():
    j = _CaptureJudge(pick_last=True)
    resp = handle_decisions(
        j,
        {
            "input": "rate this",
            "questions": {"s": {"type": "score", "instructions": "score?", "min": 10000.0, "max": 10001.0}},
        },
    )
    opts = list(j.seen_options[0].values())
    assert opts == ["10000", "10000.25", "10000.5", "10000.75", "10001"]
    assert len(set(opts)) == 5
    assert resp["results"]["s"]["score"] == pytest.approx(10001.0, abs=1e-3)


def test_serve_systemone_and_decisions_enforce_per_request_caps_and_cache_replay(tmp_path):
    j = _CaptureJudge(cache_dir=tmp_path)
    sys1_body = {"state": "doc", "questions": {"q": {"type": "choice", "instructions": "pick", "criteria": {"A": "a", "B": "b"}}}}
    dec_body = {"input": "doc2", "questions": {"q": {"type": "choice", "instructions": "pick", "criteria": {"A": "a", "B": "b"}}}}

    # Cold cache + max_requests=0 trips BudgetExceededError on both endpoints
    with pytest.raises(BudgetExceededError):
        handle_systemone(j, {**sys1_body, "max_requests": 0})
    with pytest.raises(BudgetExceededError):
        handle_decisions(j, {**dec_body, "max_requests": 0})
    assert j.usage.requests == 0

    # Warm cache with normal calls, then replay with max_requests=0 at zero cost
    handle_systemone(j, sys1_body)
    handle_decisions(j, dec_body)
    assert j.usage.requests == 2
    r1 = handle_systemone(j, {**sys1_body, "max_requests": 0})
    r2 = handle_decisions(j, {**dec_body, "max_requests": 0})
    assert "q" in r1["answers"] and "q" in r2["results"]
    assert j.usage.requests == 2

    # Operator cap cannot be raised by client body
    j_capped = _CaptureJudge(max_requests=0)
    with pytest.raises(BudgetExceededError):
        handle_systemone(j_capped, {**sys1_body, "max_requests": 99})
    with pytest.raises(BudgetExceededError):
        handle_decisions(j_capped, {**dec_body, "max_requests": 99})


def test_tools_and_serve_reject_float_for_integer_fields():
    with pytest.raises(ValueError, match="integer"):
        dispatch_tool("pairsort_estimate", {"n_items": 3.5})
    with pytest.raises(ValueError, match="integer"):
        dispatch_tool("pairsort_sort", {"items": ["a", "b"], "questions": "Q?", "top": 1.5})
    with pytest.raises(ValueError, match="integer"):
        handle_estimate({"n_items": 3.5})
    with pytest.raises(ValueError, match="integer"):
        handle_estimate({"n_items": 5, "avg_item_chars": 100.5})

    j = _CaptureJudge()
    for bad_port in (True, 8765.5, -1, 70000):
        with pytest.raises(ValueError, match="port"):
            serve(j, port=bad_port)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_body_bytes"):
        serve(j, max_body_bytes=1024.5)  # type: ignore[arg-type]
