"""Cycle 97 tests: Profile.__post_init__ validation, calibrate_profile dirty/2D label guards, Sorter/sort_dataframe fail-fast checks & io whitespace."""

from __future__ import annotations

import pytest

import pairsort
from pairsort.calibrate import Profile, calibrate_profile
from pairsort.io import _item_from


def test_profile_post_init_and_calibrate_profile_label_guards():
    with pytest.raises(ValueError, match="temperature"):
        Profile(temperatures={"q": -1.0})
    with pytest.raises(ValueError, match="temperature"):
        Profile(temperatures={"q": True})
    with pytest.raises(ValueError, match="blend_weight"):
        Profile(blend_weights={"q": float("nan")})
    with pytest.raises(ValueError, match="blend_bias"):
        Profile(blend_bias=True)  # type: ignore[arg-type]

    res = pairsort.sort(["a", "bb", "ccc", "dddd"], {"score": "Which?"}, judge=lambda q, a, b: 0.8 if len(a) > len(b) else 0.2, cache=False)
    # Dirty/blank/bool dict entries tolerated cleanly as NaN instead of crashing or coercing True->1.0
    prof, rep = calibrate_profile(
        res,
        {"score": {"item1": 1, "item2": "   ", "item3": "N/A", "item4": 4}},
        overall={"item1": 1, "item2": True, "item3": 3, "item4": 4},
    )
    assert rep["per_dim"]["score"]["n_pairs"] == 1
    assert prof.temperature("score") > 0.0

    with pytest.raises(ValueError, match="1D"):
        calibrate_profile(res, {"score": [[1, 2], [3, 4]]})
    with pytest.raises(ValueError, match="booleans"):
        calibrate_profile(res, {"score": [True, False, True, False]})
    with pytest.raises(ValueError, match="seed"):
        calibrate_profile(res, {"score": [1, 2, 3, 4]}, seed=1.5)  # type: ignore[arg-type]


def test_sorter_builder_and_sort_dataframe_fail_fast_guards():
    s = pairsort.sorter()
    with pytest.raises(TypeError, match="key"):
        s.key(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="on_event"):
        s.on_event("log")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="adaptive"):
        s.adaptive("false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pairwise"):
        s.meta("false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="verbose"):
        s.verbose("false")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="profile"):
        s.calibrated(123)

    rows = [{"id": "a", "text": "alpha"}, {"id": "b", "text": "beta"}]
    with pytest.raises(ValueError, match="return_result"):
        pairsort.sort_dataframe(rows, "Which?", judge=lambda q, a, b: 0.5, return_result="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="score_col"):
        pairsort.sort_dataframe(rows, "Which?", judge=lambda q, a, b: 0.5, score_col="")
    with pytest.raises(ValueError, match="rank_col"):
        pairsort.sort_dataframe(rows, "Which?", judge=lambda q, a, b: 0.5, rank_col="")


def test_io_whitespace_text_and_id_fallback():
    it = _item_from({"id": "   ", "text": "   ", "title": "Paper Title", "abstract": "Summary text"}, 0)
    assert it.id == "item1"
    assert it.text == "Paper Title\nSummary text"
