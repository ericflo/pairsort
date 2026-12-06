"""Cycle 53 regression tests: async FunctionJudge, as_dimensions/as_items guards, PairwiseMatrix range checks, estimate/serve bool guards."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

import pairsort
from pairsort.pairwise import PairwiseMatrix
from pairsort.serve import handle_estimate, serve


def test_async_function_judge_works_in_asort_and_acompare_and_fails_cleanly_in_sync():
    async def async_len_judge(q, a, b, context=None):
        await asyncio.sleep(0)
        assert context is not None
        return 0.9 if len(a) > len(b) else (0.1 if len(a) < len(b) else 0.5)

    res = asyncio.run(
        pairsort.asort(["a", "bbb", "cc"], "Which is longer?", judge=async_len_judge, cache=False)
    )
    assert res.best == "bbb"
    assert res.sorted == ["bbb", "cc", "a"]

    p = asyncio.run(pairsort.acompare("long text", "hi", "Which is longer?", judge=async_len_judge, cache=False))
    assert p > 0.8

    # Calling an async judge synchronously raises a helpful TypeError without leaking unawaited coroutine warnings
    with pytest.raises(TypeError, match="async judge function.*asort"):
        pairsort.sort(["a", "bbb"], "Which is longer?", judge=async_len_judge, cache=False)

    # Callable class with async __call__ also works
    class _AsyncCallable:
        async def __call__(self, q, a, b):
            await asyncio.sleep(0)
            return "A" if len(a) > len(b) else "B"

    res2 = asyncio.run(pairsort.asort(["x", "yyyy"], "Longer?", judge=_AsyncCallable(), cache=False))
    assert res2.best == "yyyy"


def test_as_dimensions_and_as_items_validation(tmp_path: Path):
    with pytest.raises(ValueError, match="non-empty string"):
        pairsort.as_dimensions("")
    with pytest.raises(ValueError, match="non-empty string"):
        pairsort.as_dimensions(["   "])
    with pytest.raises(TypeError, match="can't turn"):
        pairsort.as_dimensions({"useful": ("Which?", True)})
    with pytest.raises(ValueError, match="weight"):
        pairsort.as_dimensions([{"name": "u", "question": "Which?", "weight": False}])

    # Directory passed as Path or str fails fast cleanly
    with pytest.raises(IsADirectoryError):
        pairsort.as_items(tmp_path)
    with pytest.raises(ValueError, match="not a file"):
        pairsort.as_items(str(tmp_path))


def test_pairwise_matrix_rejects_out_of_range_values_before_averaging():
    # Previously (1.5 + (1 - 0.8)) / 2 == 0.85 silently passed!
    P = np.array([[np.nan, 1.5], [0.8, np.nan]])
    with pytest.raises(ValueError, match="probabilities must lie in"):
        PairwiseMatrix.from_probabilities(P)

    # Previously symmetrize(5.0, 5.0) == 0.5 silently passed!
    m = PairwiseMatrix(2)
    with pytest.raises(ValueError, match="q_ij and q_ji"):
        m.add_both_orders(0, 1, 5.0, 5.0)
    with pytest.raises(ValueError, match="q_ij and q_ji"):
        m.add_both_orders(0, 1, -0.2, 0.5)


def test_estimate_and_serve_reject_booleans_and_bad_max_body_bytes():
    with pytest.raises(ValueError, match="n_items"):
        pairsort.estimate(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_pairs"):
        pairsort.estimate(5, max_pairs=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_items"):
        handle_estimate({"n_items": True})
    with pytest.raises(ValueError, match="max_body_bytes"):
        serve(pairsort.as_judge(lambda q, a, b: 0.5, cache=False), max_body_bytes=0)
