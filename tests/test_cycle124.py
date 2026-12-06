"""Cycle 124 regression tests: compare/acompare validation, insert config inheritance & None-config resilience."""
from __future__ import annotations

import asyncio
import json

import pytest

import pairsort
from pairsort.backends.base import JudgeBackend
from pairsort.cli import main as cli_main


class _RecordingJudge(JudgeBackend):
    name = "rec"
    max_batch = 8

    def __init__(self):
        super().__init__(cache_dir=None)
        self.questions: list[str] = []
        self.states: list[str] = []

    def _answer(self, state, choices):
        self.states.append(str(state))
        out = {}
        for k, ch in choices.items():
            self.questions.append(ch.instructions)
            a, b = ch.options["A"], ch.options["B"]
            p = 0.8 if len(a) > len(b) else (0.2 if len(a) < len(b) else 0.5)
            out[k] = {"A": p, "B": 1.0 - p}
        return out


def test_compare_and_acompare_reject_blank_or_nonstring_question_and_objective():
    j = _RecordingJudge()
    for bad_q in ("", "   ", "\n\t", 123, None):
        with pytest.raises(ValueError, match="question"):
            pairsort.compare("alpha", "beta", bad_q, judge=j)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="question"):
            asyncio.run(pairsort.acompare("alpha", "beta", bad_q, judge=j))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="objective"):
        pairsort.compare("alpha", "beta", "Which is better?", objective=123, judge=j)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="objective"):
        asyncio.run(pairsort.acompare("alpha", "beta", "Which is better?", objective=123, judge=j))  # type: ignore[arg-type]
    # No judge calls made on invalid input.
    assert j.questions == []

    # Valid whitespace-padded question/objective are stripped cleanly.
    p = pairsort.compare("longer text", "short", "  Which is clearer?  ", objective="   ", judge=j)
    assert p > 0.5
    assert j.questions == ["Which is clearer?", "Which is clearer?"]
    assert j.states and set(j.states) == {"Compare the two options."}

    j2 = _RecordingJudge()
    p2 = asyncio.run(pairsort.acompare("longer text", "short", "  Which is clearer? ", objective=None, judge=j2))  # type: ignore[arg-type]
    assert p2 > 0.5
    assert j2.questions == ["Which is clearer?", "Which is clearer?"]
    assert j2.states and set(j2.states) == {"Compare the two options."}


def test_cli_compare_strips_whitespace_question_fallback(capsys, monkeypatch):
    rec = _RecordingJudge()
    monkeypatch.setattr("pairsort.cli._backend", lambda args: rec)
    rc = cli_main(["compare", "aaa", "b", "   ", "--no-cache", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["question"] == "Which is better?"
    assert rec.questions == ["Which is better?", "Which is better?"]


def test_insert_and_ainsert_inherit_tau_delta_and_survive_none_config():
    items = ["a", "bb", "ccc", "dddd"]
    base = pairsort.sort(
        items,
        "Which is longer?",
        judge=lambda q, a, b: 0.9 if len(a) > len(b) else 0.1,
        tau=0.72,
        delta=0.18,
    )
    assert base.config["tau"] == pytest.approx(0.72)
    assert base.config["delta_explicit"] == pytest.approx(0.18)

    # Sync insert inherits tau and delta_explicit automatically.
    ins = pairsort.insert(base, ["eeeee"], judge=lambda q, a, b: 0.9 if len(a) > len(b) else 0.1)
    assert ins.config["tau"] == pytest.approx(0.72)
    assert ins.config["delta_explicit"] == pytest.approx(0.18)
    assert ins.config["delta"] == pytest.approx(0.18)

    # Explicit override beats inherited config.
    ins_override = pairsort.insert(
        base,
        ["eeeee"],
        judge=lambda q, a, b: 0.9 if len(a) > len(b) else 0.1,
        tau=0.5,
        delta=0.05,
    )
    assert ins_override.config["tau"] == pytest.approx(0.5)
    assert ins_override.config["delta_explicit"] == pytest.approx(0.05)

    # Async insert also inherits tau and delta_explicit.
    ains = asyncio.run(pairsort.ainsert(base, ["eeeee"], judge=lambda q, a, b: 0.9 if len(a) > len(b) else 0.1))
    assert ains.config["tau"] == pytest.approx(0.72)
    assert ains.config["delta_explicit"] == pytest.approx(0.18)

    # Hand-edited/partial config with explicit None entries must not crash insert or ainsert.
    base_none = pairsort.SortResult.from_dict(base.to_dict())
    base_none.config.update({
        "coupling": None,
        "norm": None,
        "both_orders": None,
        "tau": None,
        "delta_explicit": None,
        "objective": None,
    })
    ins_none = pairsort.insert(base_none, ["eeeee"], judge=lambda q, a, b: 0.9 if len(a) > len(b) else 0.1)
    assert ins_none.config["coupling"] == "auto"
    assert ins_none.config["norm"] == "z"
    assert ins_none.config["both_orders"] is True
    assert ins_none.config["tau"] == pytest.approx(0.0)
    assert ins_none.config["delta_explicit"] is None

    ains_none = asyncio.run(pairsort.ainsert(base_none, ["eeeee"], judge=lambda q, a, b: 0.9 if len(a) > len(b) else 0.1))
    assert ains_none.config["coupling"] == "auto"
    assert ains_none.config["both_orders"] is True
    assert ains_none.config["tau"] == pytest.approx(0.0)


def test_cli_insert_inherits_tau_delta_and_survives_none_config(tmp_path, monkeypatch):
    monkeypatch.setattr("pairsort.cli._backend", lambda args: _RecordingJudge())
    base = pairsort.sort(
        ["a", "bb", "ccc", "dddd"],
        "Which is longer?",
        judge=lambda q, a, b: 0.9 if len(a) > len(b) else 0.1,
        tau=0.65,
        delta=0.14,
    )
    base_path = tmp_path / "base.json"
    base.save(base_path)
    new_path = tmp_path / "new.json"
    new_path.write_text(json.dumps(["eeeee"]), encoding="utf-8")
    out_path = tmp_path / "updated.json"

    rc = cli_main(["insert", str(base_path), str(new_path), "--no-cache", "--out", str(out_path), "-q"])
    assert rc == 0
    loaded = pairsort.SortResult.load(out_path)
    assert loaded.config["tau"] == pytest.approx(0.65)
    assert loaded.config["delta_explicit"] == pytest.approx(0.14)

    # Also test None-valued config entries via CLI insert.
    d = base.to_dict()
    d["config"].update({"coupling": None, "norm": None, "both_orders": None, "tau": None, "delta_explicit": None, "objective": None})
    none_path = tmp_path / "base_none.json"
    none_path.write_text(json.dumps(d), encoding="utf-8")
    out_none = tmp_path / "updated_none.json"
    rc2 = cli_main(["insert", str(none_path), str(new_path), "--no-cache", "--out", str(out_none), "-q"])
    assert rc2 == 0
    loaded2 = pairsort.SortResult.load(out_none)
    assert loaded2.config["coupling"] == "auto"
    assert loaded2.config["norm"] == "z"
    assert loaded2.config["both_orders"] is True
    assert loaded2.config["tau"] == pytest.approx(0.0)
