"""Cycle 50 regression tests: estimate/compare_with/CLI validation, atomic audit/out writes, agreement robustness."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

import pairsort
from pairsort.agreement import Vote, agreement_report, ballots_from_files, parse_ballot
from pairsort.cli import main as cli_main


def _len_judge(q, a, b):
    return 0.85 if len(a) > len(b) else (0.15 if len(a) < len(b) else 0.5)


def test_estimate_validates_bounds_and_strategy():
    # Zero items or zero max_pairs are valid degenerate inputs
    z = pairsort.estimate(0, 1)
    assert z["pairs_max"] == 0 and z["judgments_max"] == 0
    z2 = pairsort.estimate(5, 1, max_pairs=0)
    assert z2["pairs_max"] == 0 and z2["estimated_input_tokens"] == 0

    with pytest.raises(ValueError, match="n_items"):
        pairsort.estimate(-1, 1)
    with pytest.raises(ValueError, match="n_dims"):
        pairsort.estimate(5, 0)
    with pytest.raises(ValueError, match="max_pairs"):
        pairsort.estimate(10, 1, max_pairs=-5)
    with pytest.raises(ValueError, match="avg_item_chars"):
        pairsort.estimate(10, 1, avg_item_chars=-10)
    with pytest.raises(ValueError, match="context_chars"):
        pairsort.estimate(10, 1, context_chars=-1)
    with pytest.raises(ValueError, match="pair_strategy"):
        pairsort.estimate(10, 1, pair_strategy="bogus")


def test_compare_with_rejects_non_positive_top_k():
    r1 = pairsort.sort(["a", "bb", "ccc"], "Longer?", judge=_len_judge, cache=False)
    r2 = pairsort.sort(["a", "bb", "ccc"], "Longer?", judge=_len_judge, cache=False)
    with pytest.raises(ValueError, match="top_k"):
        r1.compare_with(r2, top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        r1.compare_with(r2, top_k=-2)


def test_cli_flag_validation_for_nan_cost_eval_explain_diff_merge_serve_backends(tmp_path: Path):
    items_file = tmp_path / "items.txt"
    items_file.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("\n", encoding="utf-8")

    # --max-cost nan must fail fast before creating backend
    with pytest.raises(SystemExit, match="max-cost"):
        cli_main(["sort", str(items_file), "Which?", "--max-cost", "nan"])

    # eval --k < 2 and empty --data
    with pytest.raises(SystemExit, match="--k"):
        cli_main(["eval", "--synthetic", "--k", "1"])
    with pytest.raises(SystemExit, match="no items"):
        cli_main(["eval", "--data", str(empty_file)])

    # explain / diff --top-k < 1
    res_file = tmp_path / "r.json"
    pairsort.sort(["a", "bb", "ccc"], "Longer?", judge=_len_judge, cache=False).save(res_file)
    with pytest.raises(SystemExit, match="--top-k"):
        cli_main(["explain", str(res_file), "--top-k", "0"])
    with pytest.raises(SystemExit, match="--top-k"):
        cli_main(["diff", str(res_file), str(res_file), "--top-k", "-1"])

    # merge --weight <= 0 or NaN
    with pytest.raises(SystemExit, match="--weight"):
        cli_main(["merge", str(res_file), str(res_file), "--weight", "0"])
    with pytest.raises(SystemExit, match="--weight"):
        cli_main(["merge", str(res_file), str(res_file), "--weight", "nan"])

    # serve invalid port
    with pytest.raises(SystemExit, match="--port"):
        cli_main(["serve", "--port", "70000"])
    with pytest.raises(SystemExit, match="--port"):
        cli_main(["serve", "--port", "-1"])

    # backends --leaderboard invalid limit / max-params
    with pytest.raises(SystemExit, match="--limit"):
        cli_main(["backends", "--leaderboard", "--limit", "0"])
    with pytest.raises(SystemExit, match="--max-params"):
        cli_main(["backends", "--leaderboard", "--max-params", "-2"])


def test_agreement_prose_ballot_directory_glob_and_none_log_strength(tmp_path: Path):
    # Prose-embedded ballot without code fences
    raw = 'Thanks for running this! Here is my ballot: {"v": 1, "ballot_id": "b1", "votes": [{"a": "x", "b": "y", "dim": "d", "pick": "A"}]} cheers.'
    parsed = parse_ballot(raw)
    assert parsed is not None and parsed["ballot_id"] == "b1"

    # ballots_from_files must skip directories matching a glob without crashing
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    bfile = tmp_path / "ballot1.json"
    bfile.write_text(json.dumps({"v": 1, "votes": [{"a": "x", "b": "y", "dim": "d", "pick": "A"}]}), encoding="utf-8")
    loaded = ballots_from_files([str(tmp_path / "*")])
    assert len(loaded) == 1 and loaded[0]["ballot_id"] == "ballot1"

    # agreement_report must filter None/NaN log_strength entries instead of crashing or poisoning tau
    votes = [
        Vote("b1", "i1", "i2", "d", True),
        Vote("b1", "i2", "i3", "d", True),
        Vote("b1", "i1", "i3", "d", True),
        Vote("b2", "i1", "i4", "d", True),
        Vote("b2", "i2", "i4", "d", True),
        Vote("b2", "i3", "i4", "d", True),
    ]
    judges = {
        "j1": {"log_strength": {"d": {"i1": 2.0, "i2": 1.0, "i3": 0.0, "i4": None}}},
        "j2": {"log_strength": {"d": {"i1": 2.0, "i2": 1.0, "i3": 0.0, "i4": float("nan")}}},
    }
    rep = agreement_report(judges, votes, min_votes_for_rank=2)
    for name in ("j1", "j2"):
        rc = rep["judges"][name]["rank_correlation"]["d"]
        assert rc["items"] == 3
        assert math.isfinite(rc["kendall_tau"]) and rc["kendall_tau"] == pytest.approx(1.0)
