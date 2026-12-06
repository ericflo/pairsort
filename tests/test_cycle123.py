"""Cycle 123 tests: CSV/TSV padded-header normalization (no label leakage), agreement ballot
resilience & GitHub CLI error handling, and SyntheticJudge non-dict referee / empty-option guards."""

from __future__ import annotations

import json
import subprocess

import pytest

from pairsort import agreement
from pairsort.backends import Choice, SyntheticJudge
from pairsort.io import labels_of, load_items


def test_csv_tsv_padded_headers_prevent_label_leakage(tmp_path):
    csv_path = tmp_path / "spaced.csv"
    csv_path.write_text("id, text, overall\np1, Alpha summary, 5\np2, Beta summary, 2\n", encoding="utf-8")
    items, _ = load_items(csv_path)
    assert [it.id for it in items] == ["p1", "p2"]
    assert "overall" not in items[0].text
    assert "Alpha summary" in items[0].text
    assert labels_of(items, "overall").tolist() == [5.0, 2.0]

    # Trailing empty column still strips non-colliding headers cleanly
    tsv_path = tmp_path / "spaced.tsv"
    tsv_path.write_text("id\t text \t overall \t\np1\tFirst\t4\t\np2\tSecond\t1\t\n", encoding="utf-8")
    items_t, _ = load_items(tsv_path)
    assert "overall" not in items_t[0].text
    assert labels_of(items_t, "overall").tolist() == [4.0, 1.0]


def test_agreement_ballots_bom_binary_skip_padded_picks_and_github_error(tmp_path, monkeypatch):
    # UTF-8 BOM ballot + binary noise file in same directory matched by wildcard glob
    bom_file = tmp_path / "b1.json"
    ballot_data = {
        "v": 1,
        "ballot_id": "bom1",
        "votes": [
            {"a": "m1", "b": "m2", "dim": "q", "pick": " A "},
            {"a": "m2", "b": "m3", "dim": "q", "pick": " b\n"},
        ],
    }
    bom_file.write_bytes(b"\xef\xbb\xbf" + json.dumps(ballot_data).encode("utf-8"))
    (tmp_path / "binary.dat").write_bytes(b"\xff\xfe\x00\x80not utf-8")

    ballots = agreement.ballots_from_files(str(tmp_path / "*"))
    assert len(ballots) == 1
    votes = agreement.votes_from_ballots(ballots)
    assert len(votes) == 2
    assert votes[0].a_wins is True and votes[1].a_wins is False

    # agreement.main surfaces ballots_from_github failures cleanly via SystemExit("error: ...")
    judges_path = tmp_path / "judges.json"
    judges_path.write_text(json.dumps({"judges": {"j1": {"log_strength": {"overall": {"m1": 1.0, "m2": 0.0}}}}}), encoding="utf-8")

    def _boom(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "gh")

    monkeypatch.setattr(agreement, "ballots_from_github", _boom)
    with pytest.raises(SystemExit, match="failed to load ballots from GitHub"):
        agreement.main(["--judges", str(judges_path), "--github", "owner/repo", "--out", str(tmp_path / "out.json")])


def test_synthetic_judge_non_dict_referee_state_and_empty_options():
    sj = SyntheticJudge({"i1": 1.0, "i2": 0.0}, {"q": "Q?"}, seed=0)
    ans = sj.system_one("plain string state", {
        "ref": Choice("Pick next?", {"pair_1": "compare [i1] vs [i2]; info=0.5", "STOP": "stop"}),
        "empty": Choice("Empty?", {}),
    })
    assert "STOP" in ans["ref"] and "pair_1" in ans["ref"]
    assert abs(sum(ans["ref"].values()) - 1.0) < 1e-6
    assert ans["empty"] == {}
