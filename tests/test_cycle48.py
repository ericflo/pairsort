"""Cycle 48 regression tests: atomic save, strict from_dict, list content blocks, serve & sort_dataframe guards."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

import pairsort
from pairsort.backends.providers import OpenAICompatJudge
from pairsort.calibrate import Profile
from pairsort.result import SortResult
from pairsort.serve import handle_decisions, handle_sort, handle_systemone


def _len_judge(q, a, b):
    return 0.85 if len(a) > len(b) else (0.15 if len(a) < len(b) else 0.5)


def test_sort_result_and_profile_save_atomic_preserves_existing_on_failure(tmp_path: Path):
    res = pairsort.sort(["alpha", "beta", "gamma"], "Which is longer?", judge=_len_judge, cache=False)
    target = tmp_path / "board.json"
    res.save(target)
    original = target.read_text(encoding="utf-8")

    # Simulate crash during os.replace: original file must remain completely intact and no temp file leaked.
    with patch("pairsort.result.os.replace", side_effect=OSError("simulated disk full")):
        with pytest.raises(OSError, match="simulated disk full"):
            res.save(target)
    assert target.read_text(encoding="utf-8") == original
    assert [p.name for p in tmp_path.iterdir()] == ["board.json"]

    # Same atomic guarantee for Profile.save()
    prof_path = tmp_path / "profile.json"
    prof = Profile(temperatures={"q": 1.25}, blend_weights={"q": 1.0})
    prof.save(prof_path)
    orig_prof = prof_path.read_text(encoding="utf-8")
    with patch("pairsort.result.os.replace", side_effect=OSError("simulated crash")):
        with pytest.raises(OSError, match="simulated crash"):
            prof.save(prof_path)
    assert prof_path.read_text(encoding="utf-8") == orig_prof
    assert sorted(p.name for p in tmp_path.iterdir()) == ["board.json", "profile.json"]


def test_sort_result_from_dict_validates_items_and_fused_log_strength():
    res = pairsort.sort(["a", "bb", "ccc"], "Which is longer?", judge=_len_judge, cache=False)
    base = res.to_dict()

    # Non-finite fused_log_strength must fail fast instead of poisoning posterior with NaN
    bad_nan = dict(base, fused_log_strength=[0.0, None, 1.0])
    with pytest.raises(ValueError, match="fused_log_strength"):
        SortResult.from_dict(bad_nan)

    bad_len = dict(base, fused_log_strength=[0.0, 1.0])
    with pytest.raises(ValueError, match="fused_log_strength"):
        SortResult.from_dict(bad_len)

    # Duplicate item IDs must raise ValueError
    dup_items = dict(base, items=[{"id": "x", "text": "a"}, {"id": "x", "text": "bb"}, {"id": "y", "text": "ccc"}])
    with pytest.raises(ValueError, match="duplicate item id"):
        SortResult.from_dict(dup_items)

    # Non-dict item entry must raise ValueError
    bad_item = dict(base, items=["not-a-dict", {"id": "b", "text": "bb"}, {"id": "c", "text": "ccc"}])
    with pytest.raises(ValueError, match="items\\[0\\]"):
        SortResult.from_dict(bad_item)


def test_openai_compat_extract_chat_text_handles_structured_content_blocks():
    j = OpenAICompatJudge("test-model", base_url="http://127.0.0.1:9999/v1", api_key="k", cache_dir=None)
    # List-shaped response with thinking + text blocks (e.g. Mistral Magistral / OpenRouter)
    data = {
        "choices": [
            {
                "message": {
                    "content": [
                        {"type": "thinking", "text": "Maybe A? Actually B is much better."},
                        {"type": "reasoning", "text": "Double checking..."},
                        {"type": "text", "text": '{"A": 0.15, "B": 0.85}'},
                    ]
                }
            }
        ]
    }
    text = j._extract_chat_text(data)
    assert text == '{"A": 0.15, "B": 0.85}'

    # Nested OpenAI-style text.value blocks + raw strings
    nested = {
        "choices": [
            {
                "message": {
                    "content": [
                        {"type": "output_text", "text": {"value": '{"A": 0.9, "B": 0.1}'}},
                    ]
                }
            }
        ]
    }
    assert j._extract_chat_text(nested) == '{"A": 0.9, "B": 0.1}'


def test_serve_validation_score_criteria_duplicate_decisions_and_zero_max_requests():
    backend = pairsort.as_judge(_len_judge, cache=False)

    # handle_systemone: non-list criteria on score question must return error, not iterate characters
    out = handle_systemone(
        backend,
        {
            "state": "sample",
            "questions": {"q": {"type": "score", "instructions": "Rate", "criteria": "abc"}},
        },
    )
    assert "errors" in out and "q" in out["errors"]
    assert out["answers"] == {}

    # handle_decisions: duplicate names in list-shaped questions must raise ValueError
    with pytest.raises(ValueError, match="duplicate question name"):
        handle_decisions(
            backend,
            {
                "input": "sample",
                "questions": [
                    {"name": "dup", "type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}},
                    {"name": "dup", "type": "choice", "instructions": "Pick again", "criteria": {"a": "A", "b": "B"}},
                ],
            },
        )

    # _per_request_caps via handle_sort: max_requests=0 allowed (cache-only), negative & bool rejected
    with pytest.raises(ValueError, match="max_requests"):
        handle_sort(backend, {"items": ["a", "bb"], "questions": "Longer?", "max_requests": -1})
    with pytest.raises(ValueError, match="max_requests"):
        handle_sort(backend, {"items": ["a", "bb"], "questions": "Longer?", "max_requests": True})
    # max_requests=0 with uncached backend hits BudgetExceededError instead of ValueError
    with pytest.raises(pairsort.BudgetExceededError):
        handle_sort(backend, {"items": ["a", "bb"], "questions": "Longer?", "max_requests": 0})


def test_sort_dataframe_supports_sparse_list_of_dicts():
    rows = [
        {"id": "a", "title": "short"},
        {"id": "b", "title": "medium title", "notes": "extra detailed context here"},
        {"id": "c", "title": "tiny", "notes": ""},
    ]
    out = pairsort.sort_dataframe(
        rows,
        "Which is longer?",
        id_col="id",
        text_col=["title", "notes"],
        judge=_len_judge,
        cache=False,
    )
    assert out[0]["id"] == "b"
    assert out[0]["pairsort_rank"] == 1

    # Non-existent column still fails fast with KeyError
    with pytest.raises(KeyError, match="nonexistent"):
        pairsort.sort_dataframe(rows, "Longer?", text_col="nonexistent", judge=_len_judge, cache=False)

    # Non-dict elements in list fail fast with TypeError
    with pytest.raises(TypeError, match="dicts"):
        pairsort.sort_dataframe(["not", "dicts"], "Longer?", judge=_len_judge, cache=False)
