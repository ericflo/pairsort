"""Cycle 29 regression tests: byte-identical fast _cache_key pre-serialization,
fail-fast PairSorter/insert/clip parameter validation, and SortResult.from_dict validation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import pairsort
from pairsort.backends.base import Choice, JudgeBackend, _stable
from pairsort.pairwise import clip
from pairsort.result import SortResult
from pairsort.sorter import PairSorter


def test_fast_cache_key_matches_canonical_sha256_byte_for_byte():
    """Pre-serialized cache keys in system_one/asystem_one must match legacy _stable(payload) exactly."""

    class _Dummy(JudgeBackend):
        name = "dummy:v1"

        def _answer(self, state, questions):
            return {k: {o: 1.0 / len(q.options) for o in q.options} for k, q in questions.items()}

    j = _Dummy(cache_dir=None)
    states = [
        "plain string with üñîçødé",
        {"objective": "Rank", "items": {"b": "two", "a": "one"}, "path": Path("/tmp/x")},
        [1, 2, {"nested": True}],
    ]
    choices = [
        Choice("Which?", {"A": "first", "B": "second"}),  # sorted keys
        Choice("Which?", {"B": "second", "A": "first"}),  # reversed keys -> includes "order"
        Choice("Meta?", {"p3": "c", "p1": "a", "p2": "b"}),
    ]
    for st in states:
        b_json = _stable(j.cache_id)
        s_json = _stable(st)
        for q in choices:
            opt_order = list(q.options.keys())
            payload = {"b": j.cache_id, "s": st, "q": q.to_wire()}
            if opt_order != sorted(opt_order):
                payload["order"] = opt_order
            expected = hashlib.sha256(_stable(payload).encode("utf-8")).hexdigest()
            assert j._cache_key(st, q) == expected
            assert j._cache_key_pre(b_json, s_json, q) == expected


@pytest.mark.parametrize(
    "kw",
    [
        {"max_pairs": 0},
        {"max_pairs": -3},
        {"batch_size": 0},
        {"batch_size": -2},
        {"patience": 0},
        {"refine_rounds": -1},
        {"min_pairs": -1},
        {"referee_candidates": 0},
        {"meta_top_m": 0},
        {"meta_alpha": -0.1},
        {"meta_alpha": 1.2},
        {"close_margin": -0.05},
        {"close_margin": 0.6},
        {"tau": -0.1},
        {"tau": 1.1},
        {"delta": -0.1},
        {"delta": 1.5},
        {"tau_threshold": 1.5},
        {"eps": 0.0},
        {"eps": 0.5},
        {"eps": 0.6},
        {"max_round_robin": -1},
    ],
)
def test_pairsort_rejects_invalid_numeric_hyperparameters(kw):
    with pytest.raises(ValueError):
        PairSorter(lambda q, a, b: 0.7, "Better?", **kw)


def test_pairsort_accepts_valid_boundary_hyperparameters_and_validates_insert_and_clip():
    fn = lambda q, a, b: 0.8 if a < b else 0.2
    # Valid boundary settings must still work cleanly
    r = pairsort.sort(
        ["a", "b", "c"],
        "Better?",
        judge=fn,
        max_round_robin=0,
        refine_rounds=0,
        min_pairs=0,
        tau=0.0,
        delta=0.0,
        cache=False,
    )
    assert len(r.items) == 3

    # insert rejects pairs_per_item < 1
    with pytest.raises(ValueError, match="pairs_per_item"):
        pairsort.insert(r, ["d"], judge=fn, pairs_per_item=0, cache=False)
    with pytest.raises(ValueError, match="pairs_per_item"):
        pairsort.insert(r, ["d"], judge=fn, pairs_per_item=-2, cache=False)

    # pairwise.clip rejects inverted or negative eps
    assert float(clip(0.5, eps=0.0)) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="eps"):
        clip(0.5, eps=0.6)
    with pytest.raises(ValueError, match="eps"):
        clip(0.5, eps=-0.1)


def test_sort_result_from_dict_validates_structure():
    with pytest.raises(ValueError, match="JSON object"):
        SortResult.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="items"):
        SortResult.from_dict({"dimensions": ["q"]})
    with pytest.raises(ValueError, match="dimensions"):
        SortResult.from_dict({"items": []})
