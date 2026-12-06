"""Cycle 64 regression tests: MCP stdio robustness, HTTP body framing & case handling, and provider logprob guards."""

from __future__ import annotations

import io
import json

import pytest

from pairsort.api import FunctionJudge
from pairsort.backends.providers import (
    GeminiJudge,
    OpenAICompatJudge,
    _extract_gemini_logprob_mass_with_total,
    _extract_logprob_mass_with_total,
)
from pairsort.mcp import handle_rpc_message, serve_stdio
from pairsort.serve import _read_request_body, handle_systemone


def test_mcp_broken_pipe_stray_line_and_protocol_version():
    # 1) BrokenPipeError on stdout exits cleanly with code 0
    class _BrokenOut(io.BytesIO):
        def write(self, b):
            raise BrokenPipeError("client disconnected")

    ping_in = io.BytesIO(b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n')
    assert serve_stdio(stdin=ping_in, stdout=_BrokenOut()) == 0

    bad_in = io.BytesIO(b"not-json\n")
    assert serve_stdio(stdin=bad_in, stdout=_BrokenOut()) == 0

    # 2) Stray non-JSON line emits -32700 without swallowing the following valid request
    stream = io.BytesIO(b'stray garbage\n{"jsonrpc":"2.0","id":7,"method":"ping"}\n')
    out = io.BytesIO()
    assert serve_stdio(stdin=stream, stdout=out) == 0
    replies = [json.loads(line) for line in out.getvalue().decode("utf-8").splitlines() if line.strip()]
    assert len(replies) == 2
    assert replies[0]["error"]["code"] == -32700
    assert replies[1] == {"jsonrpc": "2.0", "id": 7, "result": {}}

    # 3) Header block missing Content-Length emits -32700 cleanly
    hdr_only = io.BytesIO(b"Content-Type: application/json\r\n\r\n")
    out2 = io.BytesIO()
    assert serve_stdio(stdin=hdr_only, stdout=out2) == 0
    r2 = json.loads(out2.getvalue().decode("utf-8").strip())
    assert r2["error"]["code"] == -32700
    assert "missing Content-Length" in r2["error"]["message"]

    # 4) initialize rejects non-string protocolVersion with -32602
    bad_init = handle_rpc_message({"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"protocolVersion": 123}})
    assert bad_init is not None and bad_init["error"]["code"] == -32602
    ok_init = handle_rpc_message({"jsonrpc": "2.0", "id": 3, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
    assert ok_init is not None and ok_init["result"]["protocolVersion"] == "2024-11-05"


def test_serve_body_framing_security_and_systemone_case():
    # 1) Reject ambiguous Transfer-Encoding + Content-Length (RFC 9112 §6.3)
    with pytest.raises(ValueError, match="ambiguous request"):
        _read_request_body(
            io.BytesIO(b"2\r\nhi\r\n0\r\n\r\n"),
            {"Transfer-Encoding": "chunked", "Content-Length": "2"},
            max_body_bytes=1024,
        )

    # 2) Reject unsupported Transfer-Encoding
    with pytest.raises(ValueError, match="unsupported Transfer-Encoding"):
        _read_request_body(io.BytesIO(b"abc"), {"Transfer-Encoding": "gzip"}, max_body_bytes=1024)

    # 3) Reject truncated fixed-length body
    with pytest.raises(ValueError, match="truncated request body"):
        _read_request_body(io.BytesIO(b"hi"), {"Content-Length": "10"}, max_body_bytes=1024)

    # 4) Reject excessive chunked trailer lines
    trailers = b"0\r\n" + (b"X-Trailer: a\r\n" * 70) + b"\r\n"
    with pytest.raises(ValueError, match="too many chunked trailer lines"):
        _read_request_body(io.BytesIO(trailers), {"Transfer-Encoding": "chunked"}, max_body_bytes=1024)

    # 5) handle_systemone formats mixed-case NOUL and Score types consistently
    judge = FunctionJudge(lambda q, a, b: 0.75, cache_dir=None)
    res = handle_systemone(
        judge,
        {
            "state": "test",
            "questions": {
                "flag": {"type": "NOUL", "instructions": "Is it true?"},
                "rating": {"type": "Score", "instructions": "Rate it", "criteria": ["low", "high"]},
            },
        },
    )
    assert res["answers"]["flag"]["type"] == "noul"
    assert res["answers"]["flag"]["noul"] == pytest.approx(0.75)
    assert res["answers"]["rating"]["type"] == "score"
    assert res["answers"]["rating"]["score"] == pytest.approx(0.25)


def test_provider_logprob_extractors_tolerate_malformed_proxy_payloads():
    # OpenAI logprob extractor: non-list content, non-dict entries, non-list/non-dict top_logprobs
    for bad in ("not-a-list", {}, [None, "bad", {"top_logprobs": "bad"}, {"top_logprobs": [None, 42]}]):
        dist, ws, mass = _extract_logprob_mass_with_total(bad, "AB")  # type: ignore[arg-type]
        assert dist is None and ws is False and mass is None

    # OpenAI chat text extractor rejects non-list choices cleanly with RuntimeError
    oa = OpenAICompatJudge("gpt-4o-mini", api_key="k", cache_dir=None)
    with pytest.raises(RuntimeError, match="no choices"):
        oa._extract_chat_text({"choices": "malformed"})

    # Gemini logprob extractor tolerates non-dict / non-list nested structures
    for bad_cand in (
        None,
        "bad",
        {"logprobsResult": "bad"},
        {"logprobsResult": {"topCandidates": "bad"}},
        {"logprobsResult": {"topCandidates": [None, {"candidates": "bad"}, {"candidates": [None, 7]}]}},
    ):
        dist, mass = _extract_gemini_logprob_mass_with_total(bad_cand, "AB")  # type: ignore[arg-type]
        assert dist is None and mass is None

    # Gemini _try_lp_sync tolerates non-dict candidate[0] cleanly without crashing
    gem = GeminiJudge("gemini-2.5-flash", api_key="k", cache_dir=None)
    gem._post = lambda body: {"candidates": ["malformed"]}  # type: ignore[method-assign]
    assert gem._try_lp_sync("prompt", "AB") is None
