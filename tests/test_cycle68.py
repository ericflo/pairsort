"""Cycle 68 regression tests: Coupled.order underflow ordering, sort_dataframe NA/tuple/id_col, Sorter fail-fast & PairwiseMatrix bools."""

from __future__ import annotations

import numpy as np
import pytest

import pairsort
from pairsort.couple import Coupled
from pairsort.pairwise import PairwiseMatrix, clip


def test_coupled_order_and_ranks_resist_softmax_underflow():
    # Posterior underflows both index 1 and 2 to 0.0, while log_strength clearly orders 0 > 2 > 1.
    ls = np.array([50.0, -750.0, -720.0])
    post = np.exp(ls - ls.max())
    post /= post.sum()
    assert post[1] == 0.0 and post[2] == 0.0

    c = Coupled(posterior=post, method="bt", log_strength=ls, stderr=np.ones(3))
    assert c.order.tolist() == [0, 2, 1]
    assert c.ranks.tolist() == [0, 2, 1]

    with pytest.raises(ValueError, match="level"):
        c.ci(level=True)  # type: ignore[arg-type]


def test_sort_dataframe_tuple_text_col_blank_id_and_pandas_na():
    class NAType:
        def __bool__(self):
            raise TypeError("boolean value of NA is ambiguous")

        def __str__(self):
            return "<NA>"

    na = NAType()
    rows = [
        {"id": "", "title": "short", "body": na},
        {"id": "custom2", "title": "much longer item title", "body": "extra detail"},
    ]
    ranked, res = pairsort.sort_dataframe(
        rows,
        "Which is longer?",
        text_col=("title", "body"),
        id_col="id",
        judge=lambda q, a, b: 0.9 if len(a) > len(b) else 0.1,
        return_result=True,
    )
    assert ranked[0]["id"] == "custom2"
    assert res.items[0].id == "row0"
    assert "<NA>" not in res.items[0].text

    with pytest.raises(ValueError, match="text_col"):
        pairsort.sort_dataframe(rows, "Which?", text_col=[], judge=lambda q, a, b: 0.5)
    with pytest.raises(TypeError, match="text_col"):
        pairsort.sort_dataframe(rows, "Which?", text_col=123, judge=lambda q, a, b: 0.5)  # type: ignore[arg-type]


def test_sorter_builder_fail_fast_validation():
    s = pairsort.sorter()
    with pytest.raises(ValueError, match="non-empty"):
        s.ask("   ")
    with pytest.raises(ValueError, match="weight"):
        s.ask("Which?", weight=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_pairs"):
        s.budget(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_pairs"):
        s.budget(0)
    with pytest.raises(ValueError, match="max_cost_usd"):
        s.max_cost(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_cost_usd"):
        s.max_cost(-0.1)
    with pytest.raises(ValueError, match="max_requests"):
        s.max_requests(False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_requests"):
        s.max_requests(-1)
    with pytest.raises(ValueError, match="focus_top_k"):
        s.focus_top_k(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="focus_top_k"):
        s.focus_top_k(0)
    with pytest.raises(ValueError, match="stop_confidence"):
        s.stop_confidence(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stop_confidence"):
        s.stop_confidence(0.5)


def test_pairwise_matrix_and_clip_reject_booleans():
    with pytest.raises(ValueError, match="eps"):
        clip(0.5, eps=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="k must be"):
        PairwiseMatrix(True)  # type: ignore[arg-type]

    m = PairwiseMatrix(3)
    with pytest.raises(ValueError, match="indices"):
        m.add(True, 0, 0.7)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="p_ij"):
        m.add(0, 1, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight"):
        m.add(0, 1, 0.7, weight=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="q_ij"):
        m.add_both_orders(0, 1, True, 0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="booleans"):
        m.add_choice([True, 0], [0.6, 0.4])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="weight"):
        m.add_choice([0, 1], [0.6, 0.4], weight=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="booleans"):
        m.add_ranking([True, 0])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="weight"):
        m.add_ranking([0, 1], weight=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight"):
        m.merge(PairwiseMatrix(3), weight=True)  # type: ignore[arg-type]
