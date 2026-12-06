"""Cycle 132 tests: agreement BOM/binary/GitHub payload/vote-field/optional-matplotlib hardening & SyntheticJudge._referee resilience."""

from __future__ import annotations

import builtins
import json
import math
import subprocess
from pathlib import Path

import pytest

from pairsort import agreement
from pairsort.backends.base import Choice
from pairsort.backends.mock import SyntheticJudge


def test_agreement_main_handles_bom_binary_empty_figure_and_missing_matplotlib(tmp_path: Path, monkeypatch, capsys) -> None:
    judges_payload = {
        "judges": {
            "j1": {"log_strength": {"clarity": {"a": 1.0, "b": -1.0}}},
        },
        "summaries": [{"id": "a"}, {"id": "b"}],
        "dimensions": [{"name": "clarity"}],
    }
    bom_judges = tmp_path / "judges_bom.json"
    bom_judges.write_text("\ufeff" + json.dumps(judges_payload), encoding="utf-8")

    ballot_path = tmp_path / "b1.json"
    ballot_path.write_text(
        json.dumps({"ballot_id": "b1", "votes": [{"a": "a", "b": "b", "dim": "clarity", "pick": "A"}]}),
        encoding="utf-8",
    )

    # 1. UTF-8 BOM judges file + --figure "" skips plotting cleanly
    out1 = tmp_path / "out1.json"
    rc = agreement.main([
        "--judges", str(bom_judges),
        "--ballots", str(ballot_path),
        "--out", str(out1),
        "--figure", "",
    ])
    assert rc == 0
    rep1 = json.loads(out1.read_text(encoding="utf-8"))
    assert rep1["n_votes"] == 1
    assert rep1["judges"]["j1"]["agreement"] == pytest.approx(1.0)

    # 2. Missing optional matplotlib degrades gracefully in CLI while plot_agreement raises actionable ImportError
    real_import = builtins.__import__

    def _no_matplotlib(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ModuleNotFoundError("No module named 'matplotlib'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _no_matplotlib)
    with pytest.raises(ImportError, match=r"pairsort\[plots\]"):
        agreement.plot_agreement(rep1, tmp_path / "fig.png")

    out2 = tmp_path / "out2.json"
    fig2 = tmp_path / "fig2.png"
    capsys.readouterr()
    rc2 = agreement.main([
        "--judges", str(bom_judges),
        "--ballots", str(ballot_path),
        "--out", str(out2),
        "--figure", str(fig2),
    ])
    assert rc2 == 0
    assert out2.exists()
    assert not fig2.exists()
    captured = capsys.readouterr()
    assert "pairsort[plots]" in captured.err
    assert "wrote" in captured.out

    # 3. Binary / invalid UTF-8 judges file exits cleanly via SystemExit("error: ...")
    bad_utf8 = tmp_path / "binary.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(SystemExit, match="error: could not read judges file"):
        agreement.main(["--judges", str(bad_utf8), "--out", str(tmp_path / "out3.json")])


def test_agreement_ballots_from_github_payload_and_votes_field_validation(monkeypatch) -> None:
    def _mock_run(stdout_text: str):
        def _run(*args, **kwargs):
            return subprocess.CompletedProcess(args[0], 0, stdout=stdout_text, stderr="")
        return _run

    # Non-list JSON from gh CLI raises clean ValueError (caught by agreement.main)
    monkeypatch.setattr(subprocess, "run", _mock_run('{"error": "unexpected"}'))
    with pytest.raises(ValueError, match="expected JSON list"):
        agreement.ballots_from_github("owner/repo")

    # Invalid JSON from gh CLI raises clean ValueError
    monkeypatch.setattr(subprocess, "run", _mock_run("not-json"))
    with pytest.raises(ValueError, match="invalid JSON"):
        agreement.ballots_from_github("owner/repo")

    # Mixed/malformed issue items (non-dict, missing number, non-string body) handled safely
    valid_ballot = json.dumps({"votes": [{"a": "x", "b": "y", "dim": "d", "pick": "A"}]})
    gh_payload = json.dumps([
        "not-a-dict",
        {"body": 123, "number": 1},
        {"body": valid_ballot},  # missing "number"
        {"body": valid_ballot, "number": 42},
    ])
    monkeypatch.setattr(subprocess, "run", _mock_run(gh_payload))
    ballots = agreement.ballots_from_github("owner/repo")
    assert len(ballots) == 2
    assert ballots[0]["ballot_id"] == "issue-idx-2"
    assert ballots[0]["source"] == "owner/repo"
    assert ballots[1]["ballot_id"] == "issue-42"
    assert ballots[1]["source"] == "owner/repo#42"

    # votes_from_ballots rejects booleans, dicts/lists, non-string picks, and whitespace-only ids/dims
    votes = agreement.votes_from_ballots([
        {
            "ballot_id": "  b_clean  ",
            "votes": [
                {"a": True, "b": "y", "dim": "d", "pick": "A"},
                {"a": ["x"], "b": "y", "dim": "d", "pick": "A"},
                {"a": {"id": "x"}, "b": "y", "dim": "d", "pick": "A"},
                {"a": "   ", "b": "y", "dim": "d", "pick": "A"},
                {"a": "x", "b": "y", "dim": "  ", "pick": "A"},
                {"a": "x", "b": "y", "dim": "d", "pick": ["A"]},
                {"a": " x ", "b": " y ", "dim": " d ", "pick": " b "},
            ],
        }
    ])
    assert len(votes) == 1
    assert votes[0].ballot == "b_clean"
    assert votes[0].a == "x" and votes[0].b == "y" and votes[0].dim == "d" and votes[0].a_wins is False


def test_synthetic_judge_referee_handles_bad_stability_and_malformed_info() -> None:
    judge = SyntheticJudge({"a": 1.0, "b": 0.0}, seed=0)
    q = Choice(
        instructions="pick next pair or stop",
        options={
            "p1": "a vs b (info=+)",          # matches regex but invalid float
            "p2": "a vs b (info=1.2.3)",      # matches regex but invalid float
            "p3": "a vs b (info=0.75)",       # valid float
            "STOP": "stop refining",
        },
    )

    # Non-list stability (int) and bool/NaN/str tau entries must not crash or falsely trigger STOP
    for bad_state in [
        {"stability": 42},
        {"stability": [{"kendall_tau_vs_previous": True}, {"kendall_tau_vs_previous": True}]},
        {"stability": [{"kendall_tau_vs_previous": float("nan")}, {"kendall_tau_vs_previous": "bad"}]},
        {"stability": [{"kendall_tau_vs_previous": float("inf")}, {"kendall_tau_vs_previous": 0.99}]},
    ]:
        ans = judge.system_one(bad_state, {"ref": q})["ref"]
        assert ans["STOP"] == pytest.approx(0.05, abs=1e-4)
        assert ans["p3"] == pytest.approx(0.95, abs=1e-4)
        assert ans["p1"] < 1e-5
        assert ans["p2"] < 1e-5
        assert math.isclose(sum(ans.values()), 1.0)

    # Two valid finite taus >= 0.97 trigger STOP (p_stop = 0.9)
    good_state = {
        "stability": [
            {"kendall_tau_vs_previous": True},
            {"kendall_tau_vs_previous": 0.98},
            {"kendall_tau_vs_previous": 0.99},
        ]
    }
    ans_stop = judge.system_one(good_state, {"ref": q})["ref"]
    assert ans_stop["STOP"] == pytest.approx(0.9, abs=1e-4)
    assert ans_stop["p3"] == pytest.approx(0.1, abs=1e-4)
