"""Cycle 135 tests: audit_judge explicit truth on default items & sequence parsing, format_audit/_fmt_num NaN/bool resilience, 1D truth guards in metrics, and blank JSON dict keys in io.load_items."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pairsort.eval import _fmt_num, audit_judge, format_audit, pair_records
from pairsort.io import load_items
from pairsort.metrics import pair_scores_labels, pairwise_accuracy
from pairsort.sorter import Item


def test_audit_judge_honors_explicit_truth_on_default_items_and_parses_sequence_truth() -> None:
    # Judge that ranks strictly by text length (reverse of accuracy if truth is reversed)
    def _rev_judge(q, a, b):
        # D_wrong is reversed to top
        order = {"O(n^2)": 3, "number two": 2, "splits the list": 1, "O(log n)": 0}
        sa = next((v for k, v in order.items() if k in a), 0)
        sb = next((v for k, v in order.items() if k in b), 0)
        return 0.85 if sa > sb else 0.15

    # Explicit reversed truth on default items (items=None) must be honored!
    rep = audit_judge(
        _rev_judge,
        question="Which is wrong?",
        truth={"A_best": 0.0, "B_good": 1.0, "C_weak": 2.0, "D_wrong": 3.0},
    )
    assert rep["kendall_tau"] == pytest.approx(1.0)
    assert rep["pairwise_accuracy"] == pytest.approx(1.0)

    # Sequence truth with numeric strings & blank cells parses cleanly (matching dict truth)
    rep_seq = audit_judge(
        lambda q, a, b: 0.85 if len(a) > len(b) else 0.15,
        items=["long text here", "medium txt", "x"],
        truth=["3.0", "", "1.0"],
    )
    assert rep_seq["kendall_tau"] == pytest.approx(1.0)
    assert rep_seq["pairwise_accuracy"] == pytest.approx(1.0)

    # Bare string truth and invalid non-numeric truth raise clean ValueError
    with pytest.raises(ValueError, match="1D sequence"):
        audit_judge(lambda q, a, b: 0.5, items=["a", "b"], truth="ab")
    with pytest.raises(ValueError, match="non-numeric"):
        audit_judge(lambda q, a, b: 0.5, items=["a", "b"], truth=["1.0", "nope"])


def test_format_audit_fmt_num_and_pair_records_handle_nan_bool_and_missing_fields() -> None:
    assert _fmt_num(True) == "n/a"
    assert _fmt_num(False) == "n/a"
    assert _fmt_num("bad") == "n/a"
    assert _fmt_num(float("nan")) == "n/a"
    assert _fmt_num(0.5, ".2f") == "0.50"

    dirty_report = {
        "backend": "dummy",
        "verdict": "warn",
        "elapsed_ms": None,
        "ms_per_question": float("nan"),
        "n_pairs": 6,
        "kendall_tau": float("nan"),
        "pairwise_accuracy": True,
        "position_bias": {"mean": float("nan"), "std": True, "order_flip_rate": None},
        "confidence": {"mean_margin": float("nan")},
        "intransitivity_rate": float("nan"),
        "coupling_agreement": 0.8,
        "label_mass": float("nan"),
        "usage": {"cost_usd": True, "requests": 1},
        "warnings": ["check"],
    }
    rendered = format_audit(dirty_report)
    assert "Judge audit: dummy  [WARN]" in rendered
    assert "n/a ms total" in rendered
    assert "coupling agreement=80.0%" in rendered
    assert "nan" not in rendered.lower()

    # pair_records safely ignores malformed / non-dict / unknown / bool p_sym rows
    class _FakeRes:
        items = [Item("a", "A"), Item("b", "B")]
        audit = [
            "not-a-dict",
            {"stage": "pair", "dim": "d", "a": "a", "b": "missing", "p_sym": 0.7},
            {"stage": "pair", "dim": "d", "a": "a", "b": "b", "p_sym": True},
            {"stage": "pair", "dim": "d", "a": "a", "b": "b", "p_sym": 0.8},
        ]

    recs = pair_records(_FakeRes(), "d")
    assert recs == [(0, 1, None, None, 0.8)]


def test_metrics_reject_2d_truth_and_io_rejects_blank_json_mapping_keys(tmp_path: Path) -> None:
    P = np.full((4, 4), 0.5)
    np.fill_diagonal(P, np.nan)
    truth_2d = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="truth must be 1D"):
        pairwise_accuracy(P, truth_2d)
    with pytest.raises(ValueError, match="truth must be 1D"):
        pair_scores_labels(P, truth_2d)

    blank_map = tmp_path / "blank.json"
    blank_map.write_text(json.dumps({"   ": "hello", "b": "world"}), encoding="utf-8")
    with pytest.raises(ValueError, match="blank item id key"):
        load_items(blank_map)
