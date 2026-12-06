"""Cycle 87 tests: io blank-text/overall precedence, balanced eval orientation, audit_judge truth guards, insert curvature."""

from __future__ import annotations

import numpy as np
import pytest

from pairsort.couple import Coupled
from pairsort.eval import _oriented, audit_judge, synthetic_suite, synthetic_world
from pairsort.io import _item_from, labels_of, load_items
from pairsort.sorter import Dimension, Item, PairSorter


def test_io_blank_text_falls_back_to_title_abstract_and_overall_precedence(tmp_path):
    csv_path = tmp_path / "items.csv"
    csv_path.write_text(
        "id,text,title,abstract,overall\n"
        "p1,,Paper One,Strong trial,4.5\n"
        "p2,Explicit text,Ignored Title,Ignored Abs,3.0\n",
        encoding="utf-8",
    )
    items, _ = load_items(csv_path)
    assert items[0].text == "Paper One\nStrong trial"
    assert items[1].text == "Explicit text"
    assert _item_from({"id": "only_blank", "text": ""}, 0).text == ""

    # labels_of("overall"): labels["overall"] > meta["overall"] > mean(labels.values())
    its = [
        Item("a", "a", meta={"overall": 9.0, "labels": {"overall": 7.0, "d1": 1.0, "d2": 3.0}}),
        Item("b", "b", meta={"overall": 9.0, "labels": {"d1": 1.0, "d2": 3.0}}),
        Item("c", "c", meta={"labels": {"d1": 1.0, "d2": 3.0}}),
    ]
    np.testing.assert_allclose(labels_of(its, "overall"), [7.0, 9.0, 2.0])


def test_eval_oriented_class_balance_and_validation_guards(tmp_path):
    # Strided tied pairs at odd indices must NOT skew class balance away from 50/50
    truth = np.array([5.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    # Even indices are decisive (i < j => truth[i] > truth[j]); odd indices are tied (0 vs 1)
    records = [
        (0, 2, 0.8, 0.2, 0.8),
        (0, 1, 0.5, 0.5, 0.5),  # tied -> skipped
        (0, 3, 0.9, 0.1, 0.9),
        (0, 1, 0.5, 0.5, 0.5),  # tied -> skipped
        (2, 4, 0.8, 0.2, 0.8),
        (0, 1, 0.5, 0.5, 0.5),  # tied -> skipped
        (3, 5, 0.7, 0.3, 0.7),
    ]
    _, y = _oriented(records, truth, "sym")
    assert len(y) == 4
    assert int(y.sum()) == 2  # exact 50/50 balance (previously 4/4 = 100% True!)

    # audit_judge rejects 2D truth and tolerates dirty dict values + Path cache
    fn = lambda q, a, b: 0.8 if len(a) > len(b) else 0.2
    with pytest.raises(ValueError, match="1D"):
        audit_judge(fn, items=["a", "bb"], truth=[[1.0, 2.0], [3.0, 4.0]])
    rep = audit_judge(
        fn,
        items=[Item("x", "short"), Item("y", "much longer"), Item("z", "medium")],
        truth={"x": 0.0, "y": 2.0, "z": "N/A"},
        cache=tmp_path,
    )
    assert rep["verdict"] in ("pass", "warn")
    assert rep["kendall_tau"] == pytest.approx(1.0)

    # synthetic_world / synthetic_suite reject float ints and bool w_true
    with pytest.raises(ValueError, match="integer"):
        synthetic_world(4.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer"):
        synthetic_world(4, seed=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="booleans"):
        synthetic_world(4, w_true=(True, 0.3, 0.2))
    with pytest.raises(ValueError, match="integer"):
        synthetic_suite(k=4.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer"):
        synthetic_suite(k=4, n_seeds=1.5)  # type: ignore[arg-type]


def test_insert_active_pairs_prioritizes_unobserved_new_item_and_handles_wide_spread():
    fn = lambda q, a, b: 0.5
    sorter = PairSorter(fn, [Dimension("q", "Which?")])
    # 3 existing items (0, 1, 2) + 2 inserted items (3 already compared once, 4 completely unobserved -> se=inf)
    ls = np.array([25.0, 0.0, -25.0, 0.5, 0.0])
    se = np.array([0.3, 0.3, 0.3, 0.6, float("inf")])
    ex = np.exp(ls - ls.max())
    fused = Coupled(ex / ex.sum(), "bt", log_strength=ls, stderr=se, cov=None)
    picks = sorter._insert_active_pairs(fused, asked={(1, 3)}, k0=3, k=5, n_pick=2)
    assert len(picks) == 2
    # Unobserved new item 4 (se=inf -> var=100^2) must be picked first
    assert 4 in picks[0]
