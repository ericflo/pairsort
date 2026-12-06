"""Cycle 139 tests: CLI empty named-dimension rejection, estimate --items empty-text clamp, JSON null objective coalescing, agreement OSError/ValueError exit parity, and unavailable backend cleanup."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pairsort import cli
from pairsort.backends.base import JudgeBackend
from pairsort.backends.mock import SyntheticJudge


def test_cli_dims_rejects_empty_named_dimension_and_estimate_handles_empty_text(tmp_path: Path, capsys) -> None:
    items_path = tmp_path / "empty_text.json"
    items_path.write_text(
        json.dumps({"objective": None, "items": [{"id": "a", "text": ""}, {"id": "b", "text": ""}]}),
        encoding="utf-8",
    )

    # Empty named dimension (useful= or useful="   ") fails fast instead of sending literal "useful=" as a question
    for bad_q in ("useful=", "useful=   ", 'useful=""'):
        with pytest.raises(SystemExit, match="empty question for dimension 'useful'"):
            cli.main(["sort", str(items_path), bad_q, "--dry-run"])

    # estimate --items on empty-text items clamps avg_chars >= 1 cleanly
    rc = cli.main(["estimate", "--items", str(items_path), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_items"] == 2
    assert out["estimated_input_tokens"] > 0


def test_cli_null_objective_agreement_oserror_and_unavailable_backend_close(tmp_path: Path, monkeypatch, capsys) -> None:
    # 1. JSON with explicit "objective": null works cleanly in sort --dry-run and real sort
    data_path = tmp_path / "null_obj.json"
    data_path.write_text(
        json.dumps({"objective": None, "items": [{"id": "a", "text": "Alpha"}, {"id": "b", "text": "Beta"}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "_backend", lambda args: SyntheticJudge({"a": 1.0, "b": 0.0}, seed=0))
    rc_sort = cli.main(["sort", str(data_path), "Which is better?", "--format", "ids"])
    assert rc_sort == 0
    assert capsys.readouterr().out.strip().splitlines()[0] == "a"

    # 2. pairsort agreement catches OSError cleanly (exit 1 with stderr error:, no raw traceback)
    judges_path = tmp_path / "judges.json"
    judges_path.write_text(json.dumps({"judges": {"j1": {"log_strength": {"d": {"a": 1.0, "b": 0.0}}}}}), encoding="utf-8")
    out_dir = tmp_path / "is_a_dir"
    out_dir.mkdir()
    rc_ag = cli.main(["agreement", "--judges", str(judges_path), "--out", str(out_dir)])
    assert rc_ag == 1
    assert "error:" in capsys.readouterr().err


def test_cli_backend_closes_when_unavailable(monkeypatch) -> None:
    closed = {"flag": False}

    class _UnavailableClosable(JudgeBackend):
        name = "unavail-test"

        def available(self) -> bool:
            return False

        def close(self) -> None:
            closed["flag"] = True

        def _answer(self, state, questions):
            return {}

    monkeypatch.setattr(cli, "make_backend", lambda *a, **kw: _UnavailableClosable())
    p = cli.build_parser()
    args = p.parse_args(["compare", "a", "b", "--judge", "openai"])
    with pytest.raises(cli.BackendUnavailable):
        cli._backend(args)
    assert closed["flag"] is True
