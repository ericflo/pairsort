"""Cycle 104 regression tests: LinearBlend & pairwise_meta unobserved inf-stderr propagation,
log-exact meta_judge alpha=0 identity, blend integer guards, PairSorter objective/profile/bool
mean_label_mass guards, and io._item_from whitespace/bool-id handling."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pairsort.backends.base import Choice, JudgeBackend
from pairsort.blend import (
    LinearBlend,
    _meta_judge_post,
    _pairwise_meta_post,
    _referee_post,
    close_pairs,
    meta_judge,
)
from pairsort.calibrate import Profile
from pairsort.couple import Coupled, bradley_terry
from pairsort.io import _item_from
from pairsort.pairwise import PairwiseMatrix
from pairsort.result import Item
from pairsort.sorter import PairSorter


def test_linear_blend_and_pairwise_meta_preserve_inf_stderr_for_unobserved_items() -> None:
    m = PairwiseMatrix(4)
    m.add(0, 1, 0.8)
    m.add(1, 2, 0.7)
    # Item 3 is completely unobserved -> cov[3, 3] == 0.0 while stderr[3] == inf
    c = bradley_terry(m, prior=0.0, compute_cov=True)
    assert math.isinf(c.stderr[3])

    fused, _, _ = LinearBlend().fuse({"q": c}, ["q"])
    assert fused.stderr is not None
    assert math.isinf(fused.stderr[3])
    assert np.all(np.isfinite(fused.stderr[:3]))

    # pairwise_meta on (0, 1) must still preserve inf stderr on untouched unobserved item 3
    items = [Item(f"i{k}", f"item {k}") for k in range(4)]
    new_c, _, _ = _pairwise_meta_post(
        items,
        fused,
        [(0, 1)],
        [{"ab": {"A": 0.7, "B": 0.3}, "ba": {"A": 0.3, "B": 0.7}}],
        meta_weight=2.0,
    )
    assert new_c.stderr is not None
    assert math.isinf(new_c.stderr[3])
    assert np.all(np.isfinite(new_c.stderr[:3]))


def test_meta_judge_alpha_zero_is_machine_exact_under_wide_spread_and_int_guards() -> None:
    ls = np.array([40.0, 20.0, 0.0, -20.0, -40.0], dtype=float)
    post = np.exp(ls - ls.max())
    post /= post.sum()
    c_wide = Coupled(post, "linear", log_strength=ls)
    items = [Item(f"i{k}", f"item {k}") for k in range(5)]
    ans = {"meta_fwd": {f"i{k}": 0.2 for k in range(5)}, "meta_rev": {f"i{k}": 0.2 for k in range(5)}}

    new_c, mres = _meta_judge_post([0, 1, 2, 3, 4], items, c_wide, ans, alpha=0.0, meta_temperature=2.0)
    assert float(np.max(np.abs(new_c.log_strength - ls))) < 1e-12
    assert mres.changed is False

    # Strict integer guards in blend.py
    with pytest.raises(ValueError, match="top_m must be an integer"):
        meta_judge(None, "", items, {"q": c_wide}, ["q"], c_wide, top_m=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_m must be an integer"):
        meta_judge(None, "", items, {"q": c_wide}, ["q"], c_wide, top_m=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_n must be an integer"):
        close_pairs(c_wide, top_n=2.5, margin=0.1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_pick must be an integer"):
        _referee_post(items, {"STOP": 0.1, "pair_1": 0.9}, {"pair_1": (0, 1)}, n_pick=1.5)  # type: ignore[arg-type]


def test_pairsorter_objective_none_profile_path_bool_label_mass_and_io_whitespace_fields(tmp_path) -> None:
    # PairSorter accepts objective=None and Profile path, rejects invalid profile type, ignores bool mean_label_mass
    prof_path = tmp_path / "prof.json"
    Profile(temperatures={"q": 1.5}).save(prof_path)

    class _BoolMassJudge(JudgeBackend):
        name = "bool-mass"
        mean_label_mass = True  # type: ignore[assignment]

        def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
            return {k: {"A": 0.7, "B": 0.3} for k in questions}

    ps = PairSorter(_BoolMassJudge(cache_dir=None), {"q": "Which?"}, objective=None, profile=prof_path)  # type: ignore[arg-type]
    assert ps.objective == ""
    assert ps.profile.temperature("q") == pytest.approx(1.5)
    res = ps.sort(["alpha", "beta"])
    assert "mean_label_mass" not in res.config

    with pytest.raises(TypeError, match="profile must be"):
        PairSorter(lambda q, a, b: 0.5, "Which?", profile=123)  # type: ignore[arg-type]

    # io._item_from ignores bool/container ids and whitespace-only title/abstract/name cells
    it1 = _item_from({"id": True, "title": "   ", "abstract": "   ", "body": "real body"}, 0)
    assert it1.id == "item1"
    assert it1.text == "real body"

    it2 = _item_from({"id": {"bad": 1}, "key": "k2", "title": "   ", "name": "   ", "extra": "val"}, 1)
    assert it2.id == "k2"
    assert "val" in it2.text
