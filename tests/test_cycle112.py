"""Cycle 112 regression tests: <thinking> stripping & partial-JSON complement mass, as_dimensions collision/validation, Item.id & FunctionJudge async-lambda/None guards."""

from __future__ import annotations

import asyncio

import pytest

import pairsort
from pairsort import Dimension, Item
from pairsort.api import FunctionJudge, as_dimensions, as_items
from pairsort.backends.providers import _parse_verbal_response


def test_parse_verbal_response_strips_thinking_tag_and_recovers_complementary_mass():
    # Closed, orphan-close, and unclosed <thinking> blocks must not leak into parsing.
    d1 = _parse_verbal_response(
        '<thinking>Initially I thought {"A": 0.9, "B": 0.1}, wait actually B is right.</thinking>\n{"A": 0.2, "B": 0.8}',
        "AB",
    )
    assert d1["B"] == pytest.approx(0.8) and d1["A"] == pytest.approx(0.2)

    d_orphan = _parse_verbal_response('Option A looks good.</thinking>\nAnswer: B', "AB")
    assert d_orphan["B"] > 0.85

    d_unclosed = _parse_verbal_response('<thinking>Drafting thoughts about A', "AB")
    assert d_unclosed["A"] == pytest.approx(0.5) and d_unclosed["B"] == pytest.approx(0.5)

    # Partial probability JSON recovers exact complementary mass instead of collapsing to 0.9999.
    d_bin = _parse_verbal_response('{"A": 0.75}', "AB")
    assert d_bin["A"] == pytest.approx(0.75, abs=1e-4)
    assert d_bin["B"] == pytest.approx(0.25, abs=1e-4)

    d_tri = _parse_verbal_response('{"A": 0.6, "B": 0.3}', "ABC")
    assert d_tri["A"] == pytest.approx(0.6, abs=1e-4)
    assert d_tri["B"] == pytest.approx(0.3, abs=1e-4)
    assert d_tri["C"] == pytest.approx(0.1, abs=1e-4)

    # Full JSON and unnormalized scores > 1 still normalize cleanly as before.
    d_scores = _parse_verbal_response('{"A": 80, "B": 20}', "AB")
    assert d_scores["A"] == pytest.approx(0.8, abs=1e-4)
    d_full_zero = _parse_verbal_response('{"A": 0.0, "B": 0.8}', "AB")
    assert d_full_zero["B"] > 0.999


def test_as_dimensions_collision_free_dedup_and_blank_guards():
    # ["q", "q_2", "q"] must produce 3 unique names ["q", "q_2", "q_3"], NOT collide on "q_2".
    dims = as_dimensions([
        Dimension("q", "First question?"),
        Dimension("q_2", "Second question?"),
        Dimension("q", "Third question?"),
    ])
    names = [d.name for d in dims]
    assert names == ["q", "q_2", "q_3"]
    assert len(set(names)) == 3

    for empty_by in ([], {}):
        with pytest.raises(ValueError, match="at least one question"):
            as_dimensions(empty_by)

    with pytest.raises(ValueError, match="dimension name"):
        as_dimensions([Dimension("   ", "Valid question?")])


def test_as_items_rejects_blank_item_id():
    with pytest.raises(ValueError, match="Item.id"):
        as_items([Item("", "hello"), Item("ok", "world")])
    with pytest.raises(ValueError, match="Item.id"):
        as_items([Item("   ", "hello")])


def test_function_judge_validation_none_error_and_async_lambda_wrapper():
    with pytest.raises(TypeError, match="callable"):
        FunctionJudge("not-a-fn")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="returned None"):
        pairsort.sort(["a", "bb"], "Longer?", judge=lambda q, a, b: None, cache=False)

    async def _real_async_judge(q: str, a: str, b: str) -> float:
        await asyncio.sleep(0)
        return 0.85 if len(a) > len(b) else (0.15 if len(a) < len(b) else 0.5)

    # A sync lambda returning a coroutine must work seamlessly under asort / acompare.
    res = asyncio.run(
        pairsort.asort(
            ["a", "bb", "ccc"],
            "Longer?",
            judge=lambda q, a, b: _real_async_judge(q, a, b),
            cache=False,
        )
    )
    assert res.best == "ccc"
    p = asyncio.run(
        pairsort.acompare(
            "longer text",
            "hi",
            "Longer?",
            judge=lambda q, a, b: _real_async_judge(q, a, b),
            cache=False,
        )
    )
    assert p == pytest.approx(0.85)
