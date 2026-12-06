"""Cycle 22 tests: CLI fail-fast validation, strict RFC-8259 --audit JSONL, structured Dimension.context, overflow-safe SyntheticJudge."""

from __future__ import annotations

import json
import warnings

import pytest

import pairsort
from pairsort.backends.base import Choice, JudgeBackend
from pairsort.backends.mock import SyntheticJudge
from pairsort.cli import build_parser
from pairsort.sorter import Dimension, Item, PairSorter


def test_cli_fail_fast_validation_runs_before_backend_or_api_calls(tmp_path, monkeypatch):
    items_path = tmp_path / "items.txt"
    items_path.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

    import pairsort.cli as cli_mod

    backend_called = False

    def fail_if_called(args):
        nonlocal backend_called
        backend_called = True
        raise AssertionError("_backend() must NOT be called when CLI flags are invalid!")

    monkeypatch.setattr(cli_mod, "_backend", fail_if_called)
    parser = build_parser()

    for bad_argv in (
        ["sort", str(items_path), "Which?", "--top", "0"],
        ["sort", str(items_path), "Which?", "--budget", "0"],
        ["sort", str(items_path), "Which?", "--max-cost", "-0.5"],
        ["audit", "--max-cost", "-1"],
    ):
        args = parser.parse_args(bad_argv)
        with pytest.raises(SystemExit, match="error:"):
            args.fn(args)
    assert backend_called is False


def test_cli_audit_jsonl_creates_parent_dir_and_sanitizes_nan(tmp_path, monkeypatch):
    items_path = tmp_path / "items.txt"
    items_path.write_text("\n".join(f"item {i}" for i in range(15)) + "\n", encoding="utf-8")
    audit_path = tmp_path / "nested" / "logs" / "audit.jsonl"

    import pairsort.cli as cli_mod

    monkeypatch.setattr(cli_mod, "_backend", lambda args: pairsort.as_judge(lambda q, a, b: 0.7 if a > b else 0.3))
    parser = build_parser()
    args = parser.parse_args([
        "sort", str(items_path), "Which?",
        "--pair-strategy", "active", "--budget", "25",
        "--audit", str(audit_path), "-q",
    ])
    assert args.fn(args) == 0
    assert audit_path.exists()
    raw = audit_path.read_text(encoding="utf-8")
    # Strict RFC-8259: NO bare NaN / Infinity tokens anywhere in audit JSONL!
    assert "NaN" not in raw and "Infinity" not in raw
    lines = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    round_rows = [r for r in lines if r.get("stage") == "round"]
    assert round_rows and round_rows[0]["tau_vs_prev"] is None


def test_pair_mode_preserves_structured_dict_dimension_context():
    seen_states: list[object] = []

    class _SpyJudge(JudgeBackend):
        name = "spy"
        prefers_shared_state = False

        def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
            seen_states.append(state)
            return {k: {o: 0.5 for o in q.options} for k, q in questions.items()}

    dim = Dimension("acc", "Which is more accurate?", context={"source": "RCT", "max_errors": 0})
    PairSorter(_SpyJudge(), [dim], objective="Grade summaries", state_mode="pair").sort([Item("a", "A"), Item("b", "B")])
    assert seen_states
    assert isinstance(seen_states[0], dict)
    assert seen_states[0] == {"objective": "Grade summaries", "context": {"source": "RCT", "max_errors": 0}}


def test_synthetic_judge_extreme_overconfidence_no_overflow_warning():
    truth = {"a": {"q": 100.0}, "b": {"q": -100.0}}
    j = SyntheticJudge(truth, overconfidence=500.0, opinion_noise=0.0, call_noise=0.0, position_bias=0.0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = PairSorter(j, [Dimension("q", "Which?")]).sort([Item("a", "A"), Item("b", "B")])
    assert not [x for x in w if issubclass(x.category, RuntimeWarning)]
    assert res.ids == ["a", "b"]
