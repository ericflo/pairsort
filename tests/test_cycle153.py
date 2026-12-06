"""Cycle 153 regression tests: AnthropicJudge tool_use list/choice parsing and SortResult.merge permutation parity."""

from __future__ import annotations

import httpx
import pytest

import pairsort
from pairsort import Item
from pairsort.backends.base import Choice
from pairsort.backends.providers import AnthropicJudge


def test_anthropic_tool_use_parses_list_and_choice_payloads(tmp_path):
    payloads = [
        {"content": [{"type": "tool_use", "name": "submit_judgment", "input": {"probabilities": [0.2, 0.8]}}]},
        {"content": [{"type": "tool_use", "name": "submit_judgment", "input": {"probabilities": '["30%", "70%"]'}}]},
        {"content": [{"type": "tool_use", "name": "submit_judgment", "input": {"probabilities": [0, 0]}}]},
        {"content": [{"type": "tool_use", "name": "submit_judgment", "input": {"choice": "Option B", "confidence": "85%"}}]},
    ]
    idx = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = payloads[idx["n"]]
        idx["n"] += 1
        return httpx.Response(200, json=body)

    j = AnthropicJudge(api_key="test-key", cache_dir=tmp_path / "ant")
    j._client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        q1 = Choice("Pick 1?", {"A": "x", "B": "y"})
        r1 = j.system_one("s1", {"q": q1})["q"]
        assert r1["B"] == pytest.approx(0.8, abs=1e-3)
        assert j._lookup_cache_item("s1", q1) is not None

        q2 = Choice("Pick 2?", {"A": "x", "B": "y"})
        r2 = j.system_one("s2", {"q": q2})["q"]
        assert r2["B"] == pytest.approx(0.7, abs=1e-3)
        assert j._lookup_cache_item("s2", q2) is not None

        q3 = Choice("Pick 3?", {"A": "x", "B": "y"})
        r3 = j.system_one("s3", {"q": q3})["q"]
        assert abs(r3["A"] - 0.5) < 1e-6
        assert j._lookup_cache_item("s3", q3) is not None

        q4 = Choice("Pick 4?", {"A": "x", "B": "y"})
        r4 = j.system_one("s4", {"q": q4})["q"]
        assert r4["B"] == pytest.approx(0.85, abs=1e-3)
        assert j._lookup_cache_item("s4", q4) is not None
    finally:
        j.close()


def test_sort_result_merge_reversed_items_dims_and_partial_overlap():
    fn = lambda q, a, b: 0.85 if len(a) > len(b) else 0.15
    ra = pairsort.sort(
        [Item("x1", "short"), Item("x2", "medium text"), Item("x3", "very long text here")],
        q1="Longer 1?",
        q2="Longer 2?",
        judge=fn,
    )
    rb = pairsort.sort(
        [Item("x3", "very long text here"), Item("x1", "short"), Item("x2", "medium text")],
        q2="Longer 2?",
        q1="Longer 1?",
        judge=fn,
    )
    mab = ra.merge(rb)
    assert mab.ids == ["x3", "x2", "x1"]
    assert mab.dims == ["q1", "q2"]
    assert mab.matrices["q1"].n.sum() == pytest.approx(ra.matrices["q1"].n.sum() + rb.matrices["q1"].n.sum())

    rc = pairsort.sort(
        [Item("x2", "medium text"), Item("x3", "very long text here"), Item("x4", "super duper extra long text")],
        q1="Longer 1?",
        q2="Longer 2?",
        judge=fn,
    )
    mac = ra.merge(rc)
    assert mac.ids == ["x4", "x3", "x2", "x1"]
