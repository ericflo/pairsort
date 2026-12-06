"""Cycle 62 regression tests: adversarial SortResult.from_dict hardening & handle_decisions boolean score bounds."""

from __future__ import annotations

import pytest

import pairsort
from pairsort.result import SortResult
from pairsort.serve import handle_decisions


def _len_judge(q, a, b):
    return 0.85 if len(a) > len(b) else (0.15 if len(a) < len(b) else 0.5)


def test_sort_result_from_dict_rejects_malformed_containers_and_weights_with_value_error():
    base = pairsort.sort(["a", "bb", "ccc"], "Longer?", judge=_len_judge, cache=False).to_dict()
    d0 = base["dimensions"][0]

    for field_name, bad_val in (
        ("coupling", ["bt"]),
        ("pairwise", []),
        ("pairwise_counts", "bad"),
        ("blend_weights", [1.0]),
        ("config", ["bad"]),
        ("usage", "bad"),
        ("ranking", {"not": "list"}),
        ("audit", "bad"),
        ("meta", "bad"),
    ):
        with pytest.raises(ValueError, match=field_name):
            SortResult.from_dict({**base, field_name: bad_val})

    for bad_w in (None, float("nan"), float("inf"), True, "abc"):
        with pytest.raises(ValueError, match="blend_weights"):
            SortResult.from_dict({**base, "blend_weights": {d0: bad_w}})


def test_sort_result_from_dict_handles_bad_ranking_duplicate_ids_and_extra_meta_fields():
    base = pairsort.sort(["a", "bb", "ccc"], "Longer?", judge=_len_judge, cache=False).to_dict()

    # Non-dict ranking elements must NOT raise AttributeError; fall back cleanly to coupled order
    r_bad_rk = SortResult.from_dict({**base, "ranking": ["bad", "bad", "bad"]})
    assert sorted(r_bad_rk.order) == [0, 1, 2]

    # Duplicate IDs in ranking must NOT corrupt order to [0, 0, 0]
    first_id = base["items"][0]["id"]
    r_dup_rk = SortResult.from_dict({**base, "ranking": [{"id": first_id}, {"id": first_id}, {"id": first_id}]})
    assert sorted(r_dup_rk.order) == [0, 1, 2]

    # Forward-compatible extra keys in meta entries must NOT crash MetaResult(**m)
    r_meta = SortResult.from_dict({
        **base,
        "meta": [{"kind": "meta", "candidates": [0, 1], "probs": [0.7, 0.3], "future_field": "ignored"}],
    })
    assert len(r_meta.meta) == 1 and r_meta.meta[0].kind == "meta"


def test_serve_handle_decisions_rejects_boolean_score_min_max():
    backend = pairsort.as_judge(_len_judge, cache=False)
    out = handle_decisions(
        backend,
        {
            "input": "sample",
            "questions": {"q": {"type": "score", "instructions": "Rate", "min": True, "max": 5}},
        },
    )
    assert "errors" in out and "q" in out["errors"]
    assert out["results"] == {}
