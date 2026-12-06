"""Cycle 71 regression tests: monotonic max_requests circuit breaker across tools.py, mcp.py, and CLI mcp."""

from __future__ import annotations

import asyncio

import pytest

from pairsort.backends.base import BudgetExceededError
from pairsort.cli import _validate_run_args, build_parser
from pairsort.mcp import handle_rpc_message
from pairsort.tools import (
    _effective_max_requests,
    adispatch_tool,
    anthropic_tools,
    dispatch_tool,
    gemini_tools,
    openai_tools,
    tool_schemas,
)


def test_effective_max_requests_is_monotonic_and_strict():
    assert _effective_max_requests(None, None) is None
    assert _effective_max_requests(None, 10) == 10
    assert _effective_max_requests(5, None) == 5
    # Tool arg can tighten cap (including 0 for cache-only), never raise or bypass it
    assert _effective_max_requests(3, 10) == 3
    assert _effective_max_requests(0, 10) == 0
    assert _effective_max_requests(999, 10) == 10

    for bad in (True, False, 1.5, -1):
        with pytest.raises(ValueError, match="max_requests"):
            _effective_max_requests(bad, None)
        with pytest.raises(ValueError, match="default_max_requests"):
            _effective_max_requests(None, bad)  # type: ignore[arg-type]


def test_tool_schemas_expose_max_requests_across_all_providers():
    for specs, key in (
        (tool_schemas(), "inputSchema"),
        (anthropic_tools(), "input_schema"),
        (gemini_tools(), "parameters"),
    ):
        by_name = {s["name"]: s[key]["properties"] for s in specs}
        assert "max_requests" in by_name["pairsort_sort"]
        assert "max_requests" in by_name["pairsort_compare"]

    oa = {s["function"]["name"]: s["function"]["parameters"]["properties"] for s in openai_tools()}
    assert "max_requests" in oa["pairsort_sort"]
    assert "max_requests" in oa["pairsort_compare"]


def test_dispatch_and_mcp_enforce_monotonic_max_requests():
    judge = lambda q, a, b: 0.8 if len(a) >= len(b) else 0.2

    # Adversarial tool argument trying to raise default_max_requests=0 to 9999 MUST still abort
    with pytest.raises(BudgetExceededError):
        dispatch_tool(
            "pairsort_sort",
            {"items": ["a", "bb"], "questions": "Which?", "max_requests": 9999},
            default_judge=judge,
            default_max_requests=0,
        )

    with pytest.raises(BudgetExceededError):
        asyncio.run(
            adispatch_tool(
                "pairsort_compare",
                {"a": "a", "b": "bb", "max_requests": 100},
                default_judge=judge,
                default_max_requests=0,
            )
        )

    # MCP tools/call surfaces BudgetExceededError cleanly with budget_exceeded=True
    resp = handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "pairsort_sort",
                "arguments": {"items": ["a", "bb", "ccc"], "questions": "Which?", "max_requests": 99},
            },
        },
        default_judge=judge,
        default_max_requests=0,
    )
    assert resp is not None
    assert resp["result"]["isError"] is True
    assert resp["result"]["structuredContent"]["budget_exceeded"] is True

    # CLI `pairsort mcp --max-requests` parses and validates cleanly
    p = build_parser()
    ok_args = p.parse_args(["mcp", "--max-requests", "0"])
    assert ok_args.max_requests == 0
    _validate_run_args(ok_args)
    bad_args = p.parse_args(["mcp", "--max-requests", "-5"])
    with pytest.raises(SystemExit, match="--max-requests"):
        _validate_run_args(bad_args)
