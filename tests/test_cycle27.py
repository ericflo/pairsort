"""Cycle 27 regression tests: deep-copied tool schemas, fail-fast agent top validation,
pairsort_estimate model forwarding, sort_dataframe typo & NaN guards, CLI --norm profile
inheritance, friendly explain unknown-id errors, and per-dimension audit labels."""

from __future__ import annotations

import asyncio
import json

import pytest

import pairsort
from pairsort.calibrate import Profile
from pairsort.cli import main as cli_main
from pairsort.tools import (
    adispatch_tool,
    anthropic_tools,
    dispatch_tool,
    openai_tools,
    tool_schemas,
)


def test_tool_schemas_are_deep_copied_and_immutable_across_calls():
    """Mutating returned tool schemas in-place must never corrupt subsequent calls."""
    oa = openai_tools()
    oa[0]["function"]["parameters"]["additionalProperties"] = False
    oa[0]["function"]["parameters"]["properties"]["injected"] = {"type": "string"}

    an = anthropic_tools()
    an[0]["input_schema"]["properties"]["also_injected"] = {"type": "number"}

    fresh_mcp = tool_schemas()
    assert "additionalProperties" not in fresh_mcp[0]["inputSchema"]
    assert "injected" not in fresh_mcp[0]["inputSchema"]["properties"]
    assert "also_injected" not in fresh_mcp[0]["inputSchema"]["properties"]


def test_dispatch_tool_fails_fast_on_invalid_top_and_forwards_estimate_model():
    """pairsort_sort must reject top < 1 before calling the judge; pairsort_estimate forwards model."""
    calls = []

    def spy_judge(q, a, b):
        calls.append((q, a, b))
        return 0.7

    with pytest.raises(ValueError, match="top must be >= 1"):
        dispatch_tool(
            "pairsort_sort",
            {"items": ["a", "b"], "questions": "Better?", "top": 0},
            default_judge=spy_judge,
        )
    assert len(calls) == 0

    async def run_async():
        with pytest.raises(ValueError, match="top must be >= 1"):
            await adispatch_tool(
                "pairsort_sort",
                {"items": ["a", "b"], "questions": "Better?", "top": -2},
                default_judge=spy_judge,
            )

    asyncio.run(run_async())
    assert len(calls) == 0

    est_llm = dispatch_tool("pairsort_estimate", {"n_items": 10, "model": "gpt-4o-mini"})
    est_clef = dispatch_tool("pairsort_estimate", {"n_items": 10, "model": "@cf/cloudflare/clef-omni"})
    assert est_llm["model"] == "gpt-4o-mini"
    assert est_llm["estimated_output_tokens"] > 0
    assert est_clef["model"] == "@cf/cloudflare/clef-omni"
    assert est_clef["estimated_output_tokens"] == 0


def test_sort_dataframe_validates_columns_and_sanitizes_nan():
    """sort_dataframe fails fast on missing text_col/id_col and never turns float NaN into 'nan'."""
    rows = [{"id": "r1", "summary": "great"}, {"id": "r2", "summary": float("nan")}]
    calls = []

    def spy(q, a, b):
        calls.append((a, b))
        return 0.8 if len(a) > len(b) else 0.2

    with pytest.raises(KeyError, match="sumary"):
        pairsort.sort_dataframe(rows, "Better?", text_col="sumary", judge=spy, cache=False)
    assert len(calls) == 0

    with pytest.raises(KeyError, match="missing_id"):
        pairsort.sort_dataframe(rows, "Better?", text_col="summary", id_col="missing_id", judge=spy, cache=False)
    assert len(calls) == 0

    out = pairsort.sort_dataframe(rows, "Better?", text_col="summary", id_col="id", judge=spy, cache=False)
    assert out[0]["id"] == "r1"
    # None of the judge inputs should contain literal "nan" from the NaN summary cell
    assert all("nan" not in a.lower() and "nan" not in b.lower() for a, b in calls)


def test_cli_sort_inherits_calibrated_profile_norm(tmp_path, monkeypatch):
    """CLI `pairsort sort --profile` inherits profile.meta['norm'] when --norm is omitted."""
    items_p = tmp_path / "items.txt"
    items_p.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    prof_p = tmp_path / "prof.json"
    Profile(temperatures={"q": 1.5}, blend_weights={"q": 1.0}, meta={"norm": "rankgauss"}).save(prof_p)
    out_p = tmp_path / "out.json"

    class _MockCliJudge(pairsort.backends.JudgeBackend):
        name = "mock-cli"

        def _answer(self, state, questions):
            return {k: {"A": 0.75, "B": 0.25} for k in questions}

    monkeypatch.setattr("pairsort.cli._backend", lambda args: _MockCliJudge(cache_dir=None))
    rc = cli_main([
        "sort", str(items_p), 'q="Which is better?"',
        "--profile", str(prof_p), "--json", str(out_p), "--quiet",
    ])
    assert rc == 0
    saved = json.loads(out_p.read_text(encoding="utf-8"))
    assert saved["config"]["norm"] == "rankgauss"


def test_cli_explain_unknown_id_and_audit_per_dim_labels(tmp_path, monkeypatch, capsys):
    """pairsort explain exits cleanly on unknown id; pairsort audit extracts per-dim labels."""
    res = pairsort.sort(["alpha", "beta"], "Better?", judge=lambda q, a, b: 0.8 if a < b else 0.2, cache=False)
    board = tmp_path / "board.json"
    res.save(board)
    with pytest.raises(SystemExit) as exc:
        cli_main(["explain", str(board), "NO_SUCH_ID"])
    assert "available ids" in str(exc.value)
    assert "item1" in str(exc.value)

    # Dataset with per-dim labels only (no explicit 'overall' key) -> cmd_audit still computes tau/accuracy
    data_p = tmp_path / "labeled.json"
    data_p.write_text(
        json.dumps([
            {"id": "a", "text": "strong item", "labels": {"d1": 5, "d2": 5}},
            {"id": "b", "text": "medium item", "labels": {"d1": 3, "d2": 3}},
            {"id": "c", "text": "weak item", "labels": {"d1": 1, "d2": 1}},
        ]),
        encoding="utf-8",
    )

    class _OrderedJudge(pairsort.backends.JudgeBackend):
        name = "ordered"

        def _answer(self, state, questions):
            out = {}
            for k, q in questions.items():
                opts = list(q.options)
                a, b = str(q.options[opts[0]]), str(q.options[opts[1]])
                rank = lambda s: 3 if "strong" in s else (2 if "medium" in s else 1)
                p = 0.85 if rank(a) > rank(b) else 0.15
                out[k] = {opts[0]: p, opts[1]: 1.0 - p}
            return out

    monkeypatch.setattr("pairsort.cli._backend", lambda args: _OrderedJudge(cache_dir=None))
    rc = cli_main(["audit", "--items", str(data_p), "--question", "Better?", "--json", "--no-cache"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["pairwise_accuracy"] == pytest.approx(1.0)
    assert rep["kendall_tau"] == pytest.approx(1.0)
