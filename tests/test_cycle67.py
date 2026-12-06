"""Cycle 67 regression tests: _active_pairs_large band widening, focus_top_k/bool validation, Profile/wilson/judge_prob/_normalize."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pairsort.agreement import judge_prob, wilson
from pairsort.backends.base import _normalize
from pairsort.calibrate import Profile, calibrate_profile
from pairsort.couple import Coupled
from pairsort.schedule import _active_pairs_large, active_pairs


def test_active_pairs_large_widens_window_instead_of_premature_exhaustion():
    # K=40, mark all pairs within offset <= 20 and all anchor pairs as asked, leaving distant pairs unasked.
    k = 40
    ls = np.linspace(4.0, 0.0, k)
    se = np.ones(k)
    pool = list(range(k))
    asked: set[tuple[int, int]] = set()
    anchors = set(pool[:: max(1, k // 16)])
    for i in range(k):
        for j in range(i + 1, k):
            if (j - i) <= 20 or i in anchors or j in anchors:
                asked.add((i, j))

    # Distant unasked pairs still exist (e.g. (1, 35)); _active_pairs_large must find them.
    picked = _active_pairs_large(ls, se, asked, n_pairs=10, pool=pool, focus_top_k=None)
    assert len(picked) == 10
    assert all((min(a, b), max(a, b)) not in asked for a, b in picked)


def test_active_pairs_rejects_invalid_focus_top_k_and_booleans():
    c = Coupled(method="bt", posterior=np.array([0.5, 0.3, 0.2]), log_strength=np.array([0.5, 0.0, -0.5]))
    with pytest.raises(ValueError, match="focus_top_k"):
        active_pairs(c, set(), 2, focus_top_k=0)
    with pytest.raises(ValueError, match="focus_top_k"):
        active_pairs(c, set(), 2, focus_top_k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_pairs"):
        active_pairs(c, set(), True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_m"):
        active_pairs(c, set(), 2, top_m=True)  # type: ignore[arg-type]


def test_profile_load_calibrate_profile_wilson_judge_prob_and_normalize(tmp_path):
    p_bad_w = tmp_path / "bad_w.json"
    p_bad_w.write_text(json.dumps({"blend_weights": {"q": True}}), encoding="utf-8")
    with pytest.raises(ValueError, match="blend_weight"):
        Profile.load(p_bad_w)

    p_bad_b = tmp_path / "bad_b.json"
    p_bad_b.write_text(json.dumps({"blend_bias": False}), encoding="utf-8")
    with pytest.raises(ValueError, match="blend_bias"):
        Profile.load(p_bad_b)

    with pytest.raises(ValueError, match="cv_folds"):
        calibrate_profile(None, {}, cv_folds=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="booleans"):
        wilson(True, 5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="booleans"):
        wilson(1, True)  # type: ignore[arg-type]

    j_malformed = {"log_strength": {"d": {"a": "not-a-float", "b": 1.0, "c": True}}}
    assert judge_prob(j_malformed, "d", "a", "b") is None
    assert judge_prob(j_malformed, "d", "c", "b") is None

    assert _normalize({"A": 1.0}, {}) == {}
    assert _normalize(None, {"A": "x", "B": "y"}) == {"A": pytest.approx(0.5), "B": pytest.approx(0.5)}  # type: ignore[arg-type]
    assert _normalize({"A": True, "B": 0.0}, {"A": "x", "B": "y"}) == {"A": pytest.approx(0.5), "B": pytest.approx(0.5)}
