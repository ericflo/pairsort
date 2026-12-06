"""Cycle 89 tests: PairSorter lifecycle/validation/fixed-stop + CLI error handling, pre-flight validation, audit recovery & parity."""

from __future__ import annotations

import asyncio
import json

import pytest

import pairsort
from pairsort import PairSorter
from pairsort.backends.base import BudgetExceededError
from pairsort.cli import main as cli_main


def _len_judge(q: str, a: str, b: str) -> float:
    return 0.85 if len(a) > len(b) else (0.15 if len(a) < len(b) else 0.5)


def test_sorter_event_lifecycle_parity_and_fixed_stop_reason():
    # K == 1 emits balanced start -> stop -> done lifecycle
    ev1: list[dict] = []
    r1 = pairsort.sort(["only"], "Which?", judge=_len_judge, on_event=ev1.append, cache=False)
    assert [e["type"] for e in ev1] == ["start", "stop", "done"]
    assert ev1[0]["k"] == 1
    assert ev1[1]["reason"] == "single item"
    assert r1.best == "only"

    # Explicit pairs= reports accurate fixed-pairs stop_reason (both subset and empty pairs=[])
    s = PairSorter(_len_judge, "Which?", seed=0)
    r_sub = s.sort(["a", "bb", "ccc", "dddd"], pairs=[(0, 1), (2, 3)])
    assert r_sub.config["stop_reason"] == "fixed pairs (2) judged"
    r_empty = s.sort(["a", "bb", "ccc"], pairs=[])
    assert r_empty.config["stop_reason"] == "fixed pairs (0) judged"

    # Mid-loop BudgetExceededError emits "stop" before "done" in both sync sort() and async asort()
    ev_sync: list[dict] = []
    with pytest.raises(BudgetExceededError) as exc_s:
        pairsort.sort(
            ["a", "bb", "ccc", "dddd", "eeeee"],
            "Which?",
            judge=_len_judge,
            pair_strategy="active",
            batch_size=2,
            max_requests=4,
            on_event=ev_sync.append,
            cache=False,
        )
    assert exc_s.value.partial_result is not None
    types_s = [e["type"] for e in ev_sync]
    assert types_s[0] == "start" and types_s[-2:] == ["stop", "done"]
    assert "budget limit reached" in ev_sync[-2]["reason"]

    ev_async: list[dict] = []
    with pytest.raises(BudgetExceededError) as exc_a:
        asyncio.run(
            pairsort.asort(
                ["a", "bb", "ccc", "dddd", "eeeee"],
                "Which?",
                judge=_len_judge,
                pair_strategy="active",
                batch_size=2,
                max_requests=4,
                on_event=ev_async.append,
                cache=False,
            )
        )
    assert exc_a.value.partial_result is not None
    types_a = [e["type"] for e in ev_async]
    assert types_a[0] == "start" and types_a[-2:] == ["stop", "done"]
    assert "budget limit reached" in ev_async[-2]["reason"]


def test_sorter_constructor_guards_for_seed_bools_and_callbacks():
    for bad_seed in (True, -1, 1.5):
        with pytest.raises(ValueError, match="seed"):
            PairSorter(_len_judge, "Which?", seed=bad_seed)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="both_orders"):
        PairSorter(_len_judge, "Which?", both_orders="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="adaptive"):
        PairSorter(_len_judge, "Which?", adaptive="false")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="progress"):
        PairSorter(_len_judge, "Which?", progress=True)
    with pytest.raises(TypeError, match="on_round"):
        PairSorter(_len_judge, "Which?", on_round="nope")
    with pytest.raises(TypeError, match="on_event"):
        PairSorter(_len_judge, "Which?", on_event=123)  # type: ignore[arg-type]


def test_cli_preflight_validation_clean_errors_and_strategy_parity(tmp_path, monkeypatch, capsys):
    items = tmp_path / "items.txt"
    items.write_text("alpha\nbeta\ngamma\ndelta\n", encoding="utf-8")

    # --dry-run rejects invalid numeric/fusion flags BEFORE returning 0
    for bad_argv in (
        ["sort", str(items), "Which?", "--dry-run", "--focus-top-k", "0"],
        ["sort", str(items), "Which?", "--dry-run", "--stop-confidence", "0.3"],
        ["sort", str(items), "Which?", "--dry-run", "--tau-threshold", "1.5"],
        ["sort", str(items), "Which?", "--dry-run", "--patience", "0"],
        ["sort", str(items), "Which?", "--dry-run", "--batch-size", "0"],
        ["sort", str(items), "Which?", "--dry-run", "--top-m", "0"],
        ["sort", str(items), "Which?", "--dry-run", "--tau", "2.0"],
        ["sort", str(items), "Which?", "--dry-run", "--delta", "-0.1"],
        ["sort", str(items), "Which?", "--dry-run", "--seed", "-1"],
        ["sort", str(items), "Which?", "--dry-run", "--fusion", "bogus"],
    ):
        with pytest.raises(SystemExit, match="error:"):
            cli_main(bad_argv)

    # Both hyphenated and underscored round_robin work on sort & estimate & demo
    assert cli_main(["sort", str(items), "Which?", "--pair-strategy", "round_robin", "--dry-run"]) == 0
    assert cli_main(["estimate", "10", "--pair-strategy", "round_robin"]) == 0
    assert cli_main(["demo", "--offline", "--pair-strategy", "active", "--budget", "20", "-q"]) == 0
    capsys.readouterr()

    # Corrupt JSON returns clean exit code 1 (no raw traceback)
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    rc = cli_main(["explain", str(corrupt)])
    assert rc == 1
    assert "error:" in capsys.readouterr().err

    # Whitespace-only API keys never report available/ready or trigger network probes, and fallback cleanly
    monkeypatch.setenv("OPENROUTER_API_KEY", "   ")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "   ")
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    monkeypatch.setenv("GOOGLE_API_KEY", "valid-google-key")
    from pairsort.backends import GeminiJudge, OpenRouterJevJudge

    orj = OpenRouterJevJudge()
    assert not orj.available()
    assert orj.base_url == "https://openrouter.ai/api"
    gem = GeminiJudge()
    assert gem.available() and gem._key == "valid-google-key"

    rc_be = cli_main(["backends"])
    assert rc_be == 0
    be_out = capsys.readouterr().out
    or_line = next(ln for ln in be_out.splitlines() if ln.startswith("openrouter (default)"))
    assert "no key" in or_line
    openai_line = next(ln for ln in be_out.splitlines() if ln.startswith("openai[:MODEL]"))
    assert "no key" in openai_line
    rc_demo = cli_main(["demo", "--budget", "20", "-q"])
    assert rc_demo == 0


def test_cli_saves_partial_audit_log_on_budget_exceeded(tmp_path, monkeypatch):
    from pairsort.api import FunctionJudge

    items = tmp_path / "items.txt"
    items.write_text("a\nbb\nccc\ndddd\neeeee\n", encoding="utf-8")
    out_json = tmp_path / "partial.json"
    out_audit = tmp_path / "partial.audit.jsonl"

    monkeypatch.setattr(
        "pairsort.cli._backend",
        lambda args: FunctionJudge(_len_judge, max_requests=args.max_requests),
    )
    rc = cli_main([
        "sort",
        str(items),
        "Which is longer?",
        "--pair-strategy", "active",
        "--batch-size", "2",
        "--max-requests", "4",
        "--json", str(out_json),
        "--audit", str(out_audit),
        "-q",
    ])
    assert rc == 3
    assert out_json.exists()
    assert out_audit.exists()
    rows = [json.loads(ln) for ln in out_audit.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(r.get("stage") == "pair" for r in rows)
    assert any(r.get("stage") == "stop" for r in rows)
