"""Cycle 54 regression tests: tools/PairSorter boolean & type guards, empty items fail-fast, profile reconstruction validation."""

from __future__ import annotations

import asyncio

import pytest

import pairsort
from pairsort.sorter import PairSorter
from pairsort.tools import adispatch_tool, dispatch_tool


def _len_judge(q, a, b):
    return 0.85 if len(a) > len(b) else (0.15 if len(a) < len(b) else 0.5)


def test_tools_reject_boolean_numeric_args_and_empty_items():
    with pytest.raises(ValueError, match="n_items"):
        dispatch_tool("pairsort_estimate", {"n_items": True})
    with pytest.raises(ValueError, match="n_dims"):
        dispatch_tool("pairsort_estimate", {"n_items": 5, "n_dims": True})
    with pytest.raises(ValueError, match="max_cost_usd"):
        dispatch_tool("pairsort_compare", {"a": "x", "b": "yy", "max_cost_usd": True}, default_judge=_len_judge)
    with pytest.raises(ValueError, match="top"):
        dispatch_tool("pairsort_sort", {"items": ["a", "bb"], "questions": "Longer?", "top": True}, default_judge=_len_judge)
    with pytest.raises(ValueError, match="non-empty JSON array"):
        dispatch_tool("pairsort_sort", {"items": [], "questions": "Longer?"}, default_judge=_len_judge)
    with pytest.raises(ValueError, match="non-empty JSON array"):
        asyncio.run(adispatch_tool("pairsort_sort", {"items": [], "questions": "Longer?"}, default_judge=_len_judge))
    with pytest.raises(TypeError):
        dispatch_tool(
            "pairsort_sort",
            {"items": ["a", "bb"], "questions": {"q": ["Longer?", True]}},
            default_judge=_len_judge,
        )


def test_pair_sorter_rejects_bool_float_and_non_string_options():
    with pytest.raises(ValueError, match="max_pairs"):
        PairSorter(_len_judge, "Longer?", max_pairs=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="focus_top_k"):
        PairSorter(_len_judge, "Longer?", focus_top_k=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pair strategy"):
        PairSorter(_len_judge, "Longer?", pair_strategy=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fusion"):
        PairSorter(_len_judge, "Longer?", fusion=42)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tau"):
        PairSorter(_len_judge, "Longer?", tau=True)  # type: ignore[arg-type]

    r = pairsort.sort(["a", "bb", "ccc"], "Longer?", judge=_len_judge, cache=False)
    with pytest.raises(ValueError, match="pairs_per_item"):
        pairsort.insert(r, ["dddd"], judge=_len_judge, pairs_per_item=True, cache=False)  # type: ignore[arg-type]


def test_reconstruct_profile_for_insert_validates_corrupt_saved_config():
    r = pairsort.sort(["a", "bb", "ccc"], "Longer?", judge=_len_judge, cache=False)
    r.config["temperatures"] = {r.dims[0]: -2.0}
    with pytest.raises(ValueError, match="temperature"):
        pairsort.insert(r, ["dddd"], judge=_len_judge, cache=False)

    r2 = pairsort.sort(["a", "bb", "ccc"], "Longer?", judge=_len_judge, cache=False)
    r2.config["profile_blend_weights"] = {r2.dims[0]: float("nan")}
    with pytest.raises(ValueError, match="profile_blend_weights"):
        pairsort.insert(r2, ["dddd"], judge=_len_judge, cache=False)
