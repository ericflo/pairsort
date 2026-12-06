"""Cycle 98 tests: balanced eval._cal_pairs, negative seed guards, agreement wilson/cohen_kappa guards & minimal/malformed --judges CLI."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pairsort.agreement import cohen_kappa, main as agreement_main, wilson
from pairsort.eval import _cal_pairs, synthetic_suite, synthetic_world


def test_eval_cal_pairs_alternates_orientation_on_presorted_truth_and_seed_guards():
    # Pre-sorted ascending truth: without alternation every truth[i] > truth[j] for i < j is False!
    truth = np.array([1.0, 2.0, 3.0, 4.0])
    records = [
        (0, 1, 0.2, 0.8, 0.2),
        (0, 2, 0.1, 0.9, 0.1),
        (0, 3, 0.1, 0.9, 0.1),
        (1, 2, 0.2, 0.8, 0.2),
        (1, 3, 0.1, 0.9, 0.1),
        (2, 3, 0.2, 0.8, 0.2),
    ]
    p, y = _cal_pairs(records, truth)
    assert len(p) == 6
    assert int(y.sum()) == 3  # exact 50/50 balance
    assert np.all(p[y == 1.0] > 0.5)
    assert np.all(p[y == 0.0] < 0.5)

    with pytest.raises(ValueError, match="seed"):
        synthetic_world(4, seed=-1)
    with pytest.raises(ValueError, match="seed"):
        synthetic_suite(4, seed=-1, quick=True)


def test_agreement_wilson_kappa_and_cli_minimal_or_malformed_judges(tmp_path):
    with pytest.raises(ValueError, match="wilson"):
        wilson(2.5, 10)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="wilson"):
        wilson(2, 10.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1D"):
        cohen_kappa([[True, False]], [[True, False]])

    # Minimal judges-only JSON (omitting optional summaries/dimensions) works cleanly
    minimal = tmp_path / "judges_minimal.json"
    minimal.write_text(
        json.dumps({"judges": {"j1": {"log_strength": {"overall": {"a": 1.0, "b": -1.0}}}}}),
        encoding="utf-8",
    )
    ballot = tmp_path / "b1.json"
    ballot.write_text(
        json.dumps({"v": 1, "ballot_id": "b1", "votes": [{"a": "a", "b": "b", "dim": "overall", "pick": "A"}]}),
        encoding="utf-8",
    )
    out_p = tmp_path / "agreement.json"
    fig_p = tmp_path / "agreement.png"
    assert agreement_main(["--judges", str(minimal), "--ballots", str(ballot), "--out", str(out_p), "--figure", str(fig_p)]) == 0
    rep = json.loads(out_p.read_text(encoding="utf-8"))
    assert rep["n_votes"] == 1 and rep["judges"]["j1"]["agreement"] == pytest.approx(1.0)

    # Malformed summaries raises clean SystemExit (no raw KeyError/TypeError)
    bad = tmp_path / "bad_judges.json"
    bad.write_text(json.dumps({"judges": {}, "summaries": ["not-a-dict"]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="summaries"):
        agreement_main(["--judges", str(bad), "--out", str(out_p)])
