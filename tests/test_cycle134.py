"""Cycle 134 tests: multi-dim dict with 'question' key, gemini_tools deep-copy isolation, BOM-safe tools/MCP framing, and ConnectionResetError handling."""

from __future__ import annotations

import io
import json

import pytest

import pairsort
from pairsort import api, mcp
from pairsort.backends.mock import SyntheticJudge
from pairsort.tools import _format_sort_output, dispatch_tool, gemini_tools, openai_tools, tool_schemas


def test_as_dimensions_and_tools_preserve_multi_dim_dict_with_question_key() -> None:
    # 1. Single Dimension-spec dict still works cleanly (including null guidance/weight)
    single = api.as_dimensions({"question": "Which is clearer?", "guidance": None, "weight": None})
    assert len(single) == 1
    assert single[0].question == "Which is clearer?"
    assert single[0].guidance == ""
    assert single[0].weight == 1.0

    # 2. Multi-dim dict containing a dimension named "question" preserves ALL sibling dimensions
    dims_plain = api.as_dimensions({
        "question": "Which answers the user's question?",
        "style": "Which is better written?",
    })
    assert [d.name for d in dims_plain] == ["question", "style"]
    assert dims_plain[0].question == "Which answers the user's question?"
    assert dims_plain[1].question == "Which is better written?"

    # 3. Weighted tuple form with a "question" key works in api.as_dimensions()
    dims_weighted = api.as_dimensions({
        "question": ("Which answers the user's question?", 2.5),
        "style": ("Which is better written?", 1.0),
    })
    assert [(d.name, d.weight) for d in dims_weighted] == [("question", 2.5), ("style", 1.0)]

    # 4. Weighted JSON [question, weight] form works via dispatch_tool("pairsort_sort", ...)
    judge = SyntheticJudge(
        {"a": {"question": 2.0, "style": 0.0}, "b": {"question": 0.0, "style": 1.0}},
        questions={"question": "answers the user's question", "style": "better written"},
        seed=0,
    )
    out = dispatch_tool(
        "pairsort_sort",
        "\ufeff" + json.dumps({
            "items": [{"id": "a", "text": "Direct answer"}, {"id": "b", "text": "Flowery non-answer"}],
            "questions": {
                "question": ["Which answers the user's question?", 3.0],
                "style": ["Which is better written?", 1.0],
            },
        }),
        default_judge=judge,
    )
    assert out["best"]["id"] == "a"
    assert out["ranking"][0]["id"] == "a"
    assert set(out["ranking"][0]["ranks"]) == {"question", "style"}


def test_gemini_tools_does_not_alias_global_tool_specs_and_format_sort_rejects_bad_top() -> None:
    gtools = gemini_tools()
    sort_schema = next(t for t in gtools if t["name"] == "pairsort_sort")["parameters"]
    orig_req = list(sort_schema["required"])
    orig_enum = list(sort_schema["properties"]["coupling"]["enum"])

    # Mutate returned Gemini schema lists aggressively
    sort_schema["required"].append("MUTATED")
    sort_schema["properties"]["coupling"]["enum"].append("MUTATED")

    # Global _TOOL_SPECS (openai_tools, tool_schemas, fresh gemini_tools) must be untouched
    o_sort = next(t for t in openai_tools() if t["function"]["name"] == "pairsort_sort")["function"]["parameters"]
    m_sort = next(t for t in tool_schemas() if t["name"] == "pairsort_sort")["inputSchema"]
    g_sort2 = next(t for t in gemini_tools() if t["name"] == "pairsort_sort")["parameters"]
    assert o_sort["required"] == orig_req
    assert m_sort["required"] == orig_req
    assert g_sort2["required"] == orig_req
    assert o_sort["properties"]["coupling"]["enum"] == orig_enum
    assert g_sort2["properties"]["coupling"]["enum"] == orig_enum

    # Direct _format_sort_output rejects bool/float top
    res = pairsort.sort({"a": "A", "b": "B"}, "Better?", judge=SyntheticJudge({"a": 1.0, "b": 0.0}, seed=0), cache=False)
    for bad_top in (True, False, 1.5):
        with pytest.raises(ValueError, match="top must be an integer"):
            _format_sort_output(res, bad_top)  # type: ignore[arg-type]


def test_mcp_reads_utf8_bom_line_and_framed_messages_and_handles_connection_reset() -> None:
    # 1. BOM-prefixed newline-delimited JSON-RPC must NOT be misclassified as Content-Length header
    ping_line = b'\xef\xbb\xbf{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
    msg1, framing1 = mcp._read_message(io.BytesIO(ping_line))
    assert framing1 == "line"
    assert msg1 == {"jsonrpc": "2.0", "id": 1, "method": "ping"}

    # 2. BOM-prefixed Content-Length framed payload
    body = b'\xef\xbb\xbf{"jsonrpc":"2.0","id":2,"method":"ping"}'
    framed = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
    msg2, framing2 = mcp._read_message(io.BytesIO(framed))
    assert framing2 == "framed"
    assert msg2 == {"jsonrpc": "2.0", "id": 2, "method": "ping"}

    # 3. serve_stdio handles ConnectionResetError cleanly on write (returns 0 without traceback)
    class _ResettingStream(io.BytesIO):
        def write(self, b):
            raise ConnectionResetError("peer reset")

    rc = mcp.serve_stdio(stdin=io.BytesIO(ping_line), stdout=_ResettingStream())
    assert rc == 0
