"""Cycle 46 tests: tool/MCP judge SSRF & trust_remote_code RCE blocking, schedule exclude sanitization."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from pairsort.couple import Coupled
from pairsort.mcp import handle_rpc_message
from pairsort.schedule import active_pairs, random_pairs, swiss_pairs
from pairsort.tools import _validate_tool_judge_spec, adispatch_tool, dispatch_tool


def test_tool_judge_validation_blocks_ssrf_urls_and_code_loading_specs():
    # Safe named specs pass validation
    for ok_spec in (
        "openrouter",
        "openai:gpt-4o-mini",
        "anthropic",
        "gemini",
        "fastino",
        "cloudflare:clef-omni",
        "vllm",
        "ollama:qwen3:8b",
        "jury:openai+anthropic+gemini",
    ):
        assert _validate_tool_judge_spec(ok_spec) == ok_spec

    # Unsafe SSRF URLs, trust_remote_code=True RCE specs, and jury smuggling are blocked!
    unsafe_specs = [
        "jev-wire:http://169.254.169.254/latest/meta-data/#m",
        "openai-compat:https://attacker.example.com/exfil#m",
        "decisions:http://127.0.0.1:9000#m",
        "vllm:http://internal-service:8000#m",
        "ollama:http://169.254.169.254:11434#m",
        "d3:attacker/malicious-repo",
        "hf-systemone:attacker/malicious-repo",
        "hf:attacker/model",
        "karpo:attacker/model",
        "strands:attacker/model",
        "decider:attacker/model",
        "jury:openai+d3:attacker/malicious-repo",
        "jury:openai+jev-wire:http://169.254.169.254/#x",
    ]
    for bad in unsafe_specs:
        with pytest.raises(ValueError, match="not allowed"):
            dispatch_tool("pairsort_sort", {"items": ["a", "b"], "questions": "Which?", "judge": bad})
        with pytest.raises(ValueError, match="not allowed"):
            dispatch_tool("pairsort_compare", {"a": "x", "b": "y", "judge": bad})
        with pytest.raises(ValueError, match="not allowed"):
            asyncio.run(adispatch_tool("pairsort_sort", {"items": ["a", "b"], "questions": "Which?", "judge": bad}))

    # MCP surfaces blocked judge cleanly as isError=True
    resp = handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 42,
            "method": "tools/call",
            "params": {
                "name": "pairsort_sort",
                "arguments": {"items": ["a", "b"], "questions": "Which?", "judge": "d3:evil/repo"},
            },
        }
    )
    assert resp is not None and resp["result"]["isError"] is True
    assert "not allowed" in resp["result"]["structuredContent"]["error"]

    # List-typed judge argument in JSON also validated
    with pytest.raises(ValueError, match="not allowed"):
        dispatch_tool("pairsort_sort", {"items": ["a", "b"], "questions": "Which?", "judge": ["openai", "d3:evil/repo"]})


def test_schedule_ignores_out_of_range_and_self_pairs_in_exclude():
    # k=4 has 6 total valid pairs; bogus excludes must NOT shrink available pair count!
    bogus = [(0, 0), (1, 1), (-1, 2), (0, 99), (50, 60)]
    got = random_pairs(4, 6, seed=0, exclude=bogus)
    assert len(got) == 6
    assert len(set(got)) == 6

    sw = swiss_pairs(np.array([3.0, 2.0, 1.0, 0.0]), asked=bogus, n_pairs=2, seed=0)
    assert len(sw) == 2

    ls = np.array([1.0, 0.5, -0.5, -1.0])
    ex = np.exp(ls - ls.max())
    c = Coupled(ex / ex.sum(), "bt", log_strength=ls, stderr=np.ones(4))
    act = active_pairs(c, asked=bogus, n_pairs=6)
    assert len(act) == 6
