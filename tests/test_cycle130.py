"""Cycle 130 regression tests: Profile.load null fields, fit_temperature y bounds, race-safe cache stats/clear, stdin BOM & cmd_judge."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from pairsort.calibrate import Profile, fit_temperature
from pairsort.cli import _read_items
from pairsort.cli import main as cli_main


def test_profile_load_handles_explicit_null_fields_and_fit_temperature_checks_y_bounds(tmp_path):
    p = tmp_path / "profile_nulls.json"
    p.write_text(
        json.dumps({
            "temperatures": {"q": 1.5},
            "blend_weights": None,
            "blend_bias": None,
            "meta": None,
        }),
        encoding="utf-8",
    )
    prof = Profile.load(p)
    assert prof.temperatures == {"q": pytest.approx(1.5)}
    assert prof.blend_weights == {}
    assert prof.blend_bias == 0.0
    assert prof.meta == {}

    # fit_temperature rejects targets outside [0, 1].
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fit_temperature([0.8, 0.2], [2.0, 0.0])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fit_temperature([0.8, 0.2], [-1.0, 1.0])
    # Valid targets in [0, 1] still fit cleanly.
    t = fit_temperature([0.99, 0.01, 0.99, 0.01], [1.0, 0.0, 0.0, 1.0])
    assert t > 1.0


def test_cli_stdin_strips_utf8_bom_and_judge_rejects_blank_question(monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("\ufefffirst idea\nsecond idea\n"))
    items, _ = _read_items("-")
    assert [it.text for it in items] == ["first idea", "second idea"]

    # Blank --question fails fast before constructing a backend.
    called = []
    monkeypatch.setattr("pairsort.cli._backend", lambda args: called.append(True))
    with pytest.raises(SystemExit, match="question"):
        cli_main(["judge", "--a", "x", "--b", "y", "--question", "   "])
    assert called == []


def test_cli_cache_stats_tolerates_concurrent_entry_vanish(tmp_path, monkeypatch, capsys):
    bucket = tmp_path / "ab"
    bucket.mkdir()
    f1 = bucket / ("ab" + "0" * 62 + ".json")
    f2 = bucket / ("ab" + "1" * 62 + ".json")
    f1.write_text('{"A":0.5,"B":0.5}', encoding="utf-8")
    f2.write_text('{"A":0.5,"B":0.5}', encoding="utf-8")

    # Simulate f2 disappearing between directory iteration and stat().
    real_stat = Path.stat

    def _vanishing_stat(self, *a, **kw):
        if self == f2:
            raise FileNotFoundError(str(self))
        return real_stat(self, *a, **kw)

    monkeypatch.setattr(Path, "stat", _vanishing_stat)
    rc = cli_main(["cache", "stats", "--cache-dir", str(tmp_path), "--json"])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["entries"] == 1
    assert info["bytes"] == len('{"A":0.5,"B":0.5}')
