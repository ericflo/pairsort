"""Cycle 42 tests: _HTTPJudgeBase parameter validation, BudgetedJudge nested diagnostics forwarding, CLI audit partial CSV labels & serve cleanup."""

from __future__ import annotations

import json

import pytest

import pairsort
from pairsort.backends import Choice, JudgeBackend, JuryJudge, OpenAICompatJudge
from pairsort.backends.base import BudgetedJudge
from pairsort.cli import build_parser


def test_http_judge_base_validates_concurrency_retries_and_timeout():
    with pytest.raises(ValueError, match="max_concurrency"):
        OpenAICompatJudge("m", api_key="k", max_concurrency=0)
    with pytest.raises(ValueError, match="max_retries"):
        OpenAICompatJudge("m", api_key="k", max_retries=0)
    with pytest.raises(ValueError, match="timeout"):
        OpenAICompatJudge("m", api_key="k", timeout=0.0)
    with pytest.raises(ValueError, match="timeout"):
        OpenAICompatJudge("m", api_key="k", timeout=float("nan"))


def test_budgeted_judge_forwards_mean_label_mass_and_nested_jury_diagnostics():
    class _DiagJudge(JudgeBackend):
        name = "diag"

        def __init__(self, mass: float):
            super().__init__()
            self._mass = mass

        @property
        def mean_label_mass(self) -> float:
            return self._mass

        def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
            return {k: {"A": 0.85, "B": 0.15} for k in questions}

    jury = JuryJudge([_DiagJudge(0.92), _DiagJudge(0.96)])
    nested = BudgetedJudge(BudgetedJudge(jury, max_requests=100), max_cost_usd=5.0)
    assert nested.mean_label_mass == pytest.approx(0.94)

    res = pairsort.sort(["short", "longer item", "longest item"], "Which?", judge=nested)
    diag = res.diagnostics()
    assert diag["label_mass"] == pytest.approx(0.94)
    assert "jury_disagreement" in diag


def test_cli_audit_uses_partial_csv_labels_and_rejects_empty_file(tmp_path, capsys, monkeypatch):
    import pairsort.cli as cli_mod

    monkeypatch.setattr(cli_mod, "_backend", lambda args: pairsort.as_judge(lambda q, a, b: 0.85 if len(a) > len(b) else 0.15))
    parser = build_parser()

    # 1) CSV with 3 items where 1 row has blank overall label -> still computes Kendall tau & pairwise_accuracy on the 2 labeled rows!
    cal_csv = tmp_path / "partial.csv"
    cal_csv.write_text(
        "id,text,overall\n"
        "a,short,1.0\n"
        "b,medium text,\n"
        "c,much longer text,3.0\n",
        encoding="utf-8",
    )
    args = parser.parse_args(["audit", "--items", str(cal_csv), "--json"])
    assert args.fn(args) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["kendall_tau"] == pytest.approx(1.0)
    assert rep["pairwise_accuracy"] == pytest.approx(1.0)

    # 2) Empty items file fails fast before constructing backend
    called = False

    def _boom(args):
        nonlocal called
        called = True
        raise AssertionError("should not initialize backend for empty items")

    monkeypatch.setattr(cli_mod, "_backend", _boom)
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("\n", encoding="utf-8")
    args_empty = parser.parse_args(["audit", "--items", str(empty_file)])
    with pytest.raises(SystemExit, match="no items found"):
        args_empty.fn(args_empty)
    assert called is False


def test_cli_serve_closes_backend_and_mcp_validates_max_cost(monkeypatch):
    import pairsort.cli as cli_mod
    import pairsort.serve as serve_mod

    closed = False

    class _TrackedBackend(JudgeBackend):
        name = "tracked"

        def _answer(self, state, questions):
            return {k: {"A": 0.5, "B": 0.5} for k in questions}

        def close(self) -> None:
            nonlocal closed
            closed = True

    monkeypatch.setattr(cli_mod, "_backend", lambda args: _TrackedBackend())
    monkeypatch.setattr(serve_mod, "serve", lambda backend, host, port, cors: None)

    parser = build_parser()
    args = parser.parse_args(["serve", "--port", "9999"])
    assert args.fn(args) == 0
    assert closed is True

    args_bad_mcp = parser.parse_args(["mcp", "--max-cost", "-1"])
    with pytest.raises(SystemExit, match="--max-cost"):
        args_bad_mcp.fn(args_bad_mcp)
