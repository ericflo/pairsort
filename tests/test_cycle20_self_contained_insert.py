"""Cycle 20 tests: self-contained SortResult dimension_specs, zero-repetition insert (Python/async/CLI/HTTP), temperature preservation."""

from __future__ import annotations

import asyncio
import json

import pytest

import pairsort
from pairsort.calibrate import Profile, apply_temperature
from pairsort.cli import _summary, build_parser
from pairsort.serve import handle_insert, handle_sort
from pairsort.sorter import Dimension, Item, PairSorter, SortResult


def _len_judge(q, a, b):
    return 0.85 if len(a) > len(b) else (0.15 if len(a) < len(b) else 0.5)


def test_self_contained_insert_preserves_questions_guidance_and_signed_weights(tmp_path):
    dims = [
        Dimension("useful", "Which is longer?", guidance="Count characters carefully.", weight=2.0),
        Dimension("bloat", "Which is longer?", guidance="Penalize verbosity.", weight=-1.0),
    ]
    base = pairsort.sort(["a", "bb", "ccc", "dddd"], dims, judge=_len_judge)
    specs = base.config["dimension_specs"]
    assert len(specs) == 2
    assert specs[0]["guidance"] == "Count characters carefully."
    assert specs[1]["weight"] == pytest.approx(-1.0)

    # Save -> load -> insert WITHOUT passing questions at all!
    p = tmp_path / "board.json"
    base.save(p)
    loaded = SortResult.load(p)

    # Sync zero-repetition insert
    updated = pairsort.insert(loaded, ["eeeee"], judge=_len_judge)
    assert len(updated) == 5
    assert updated.dims == ["useful", "bloat"]
    assert updated.config["dimension_specs"][1]["weight"] == pytest.approx(-1.0)
    assert updated.weights["useful"] > 0 and updated.weights["bloat"] < 0
    assert updated.best == "eeeee"

    # Async zero-repetition insert
    updated_async = asyncio.run(pairsort.ainsert(loaded, ["ffffff"], judge=_len_judge))
    assert len(updated_async) == 5
    assert updated_async.best == "ffffff"

    # Merged board also stays self-contained for zero-repetition insert
    merged = base.merge(loaded)
    updated_merged = pairsort.insert(merged, ["ggggggg"], judge=_len_judge)
    assert len(updated_merged) == 5
    assert updated_merged.best == "ggggggg"


def test_http_and_cli_insert_work_without_repeating_questions(tmp_path, monkeypatch):
    b = pairsort.as_judge(_len_judge)
    s_out = handle_sort(b, {"items": ["a", "bb", "ccc"], "questions": "Which is longer?"})
    # Omit 'questions' completely on POST /v1/insert!
    i_out = handle_insert(b, {"result": s_out, "new_items": ["dddddddd"]})
    assert len(i_out["ranking"]) == 4
    assert i_out["ranking"][0]["id"] == "item4"

    # CLI `pairsort insert board.json new.txt --out out.json` with NO positional QUESTION
    board_path = tmp_path / "board.json"
    board_path.write_text(json.dumps(s_out), encoding="utf-8")
    new_path = tmp_path / "new.txt"
    new_path.write_text("dddddddd\n", encoding="utf-8")
    out_path = tmp_path / "updated.json"

    import pairsort.cli as cli_mod

    monkeypatch.setattr(cli_mod, "_backend", lambda args: pairsort.as_judge(_len_judge))
    parser = build_parser()
    args = parser.parse_args(["insert", str(board_path), str(new_path), "--out", str(out_path), "-q"])
    rc = args.fn(args)
    assert rc == 0
    saved = SortResult.load(out_path)
    assert len(saved) == 4
    assert saved.best == "dddddddd"


def test_insert_preserves_calibration_temperatures_without_repassing_profile():
    prof = Profile(temperatures={"longer": 2.5})
    base = pairsort.sort(["a", "bb", "ccc", "dddd"], longer="Which is longer?", judge=_len_judge, profile=prof)
    assert base.config["temperatures"]["longer"] == pytest.approx(2.5)

    # Insert WITHOUT passing profile= -> must automatically keep T=2.5 so old & new pairs stay calibrated together!
    updated = pairsort.insert(base, ["eeeee"], judge=_len_judge)
    assert updated.config["temperatures"]["longer"] == pytest.approx(2.5)
    new_pair_rows = [a for a in updated.audit if a.get("stage") == "pair" and (a["a"] == "item5" or a["b"] == "item5")]
    assert new_pair_rows
    for row in new_pair_rows:
        expected_cal = float(apply_temperature(row["p_sym"], 2.5))
        assert row["T"] == pytest.approx(2.5)
        assert row["p"] == pytest.approx(expected_cal, abs=1e-6)


def test_cli_summary_handles_single_item_abstain(capsys):
    res = PairSorter(_len_judge, [Dimension("q", "Which?")], tau=1.5).sort([Item("only", "solo")])
    res.abstained = True
    res.reason = "top posterior 1.000 < tau 1.5"
    _summary(res)  # must not crash with IndexError on p[1]
    out = capsys.readouterr().out
    assert "too close to call" in out
