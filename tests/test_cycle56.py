"""Cycle 56 regression tests: metrics shape/upper-triangular checks, active_pairs negative top_m, result markdown escaping & bool index guard."""

from __future__ import annotations

import numpy as np
import pytest

import pairsort
from pairsort.couple import Coupled
from pairsort.metrics import ndcg, pair_scores_labels, pairwise_accuracy, top_k_recall
from pairsort.schedule import active_pairs


def _len_judge(q, a, b):
    return 0.85 if len(a) > len(b) else (0.15 if len(a) < len(b) else 0.5)


def test_metrics_shape_mismatch_upper_triangular_and_bool_k():
    # Shape mismatch must raise ValueError instead of silently truncating
    P4 = np.full((4, 4), 0.7)
    with pytest.raises(ValueError, match="shape mismatch"):
        pairwise_accuracy(P4, [3.0, 2.0, 1.0])
    with pytest.raises(ValueError, match="shape mismatch"):
        pair_scores_labels(P4, [3.0, 2.0, 1.0])

    # Upper-triangular matrix with NaN in lower triangle must NOT emit NaN on odd pairs
    P_tri = np.array([
        [np.nan, 0.9, 0.8],
        [np.nan, np.nan, 0.7],
        [np.nan, np.nan, np.nan],
    ])
    scores, labels = pair_scores_labels(P_tri, [3.0, 2.0, 1.0])
    assert len(scores) == 3
    assert np.all(np.isfinite(scores))
    # Pair 0 (0,1): P[0,1]=0.9, True; Pair 1 (0,2) flipped -> 1-0.8=0.2, False; Pair 2 (1,2): P[1,2]=0.7, True
    assert scores[0] == pytest.approx(0.9) and bool(labels[0]) is True
    assert scores[1] == pytest.approx(0.2) and bool(labels[1]) is False
    assert scores[2] == pytest.approx(0.7) and bool(labels[2]) is True

    # Boolean k rejected
    with pytest.raises(ValueError, match="k must be"):
        top_k_recall([3.0, 2.0, 1.0], [3.0, 2.0, 1.0], True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="k must be"):
        ndcg([3.0, 2.0, 1.0], [3.0, 2.0, 1.0], k=True)  # type: ignore[arg-type]


def test_active_pairs_negative_or_tiny_top_m_returns_empty():
    c = Coupled(np.array([0.4, 0.3, 0.2, 0.1]), "bt", stderr=np.array([0.2, 0.2, 0.2, 0.2]))
    assert active_pairs(c, set(), 4, top_m=-2) == []
    assert active_pairs(c, set(), 4, top_m=0) == []
    assert active_pairs(c, set(), 4, top_m=1) == []
    assert len(active_pairs(c, set(), 4, top_m=2)) == 1


def test_result_table_markdown_negative_top_escaping_and_bool_index():
    items = [
        {"id": "a|1", "text": "short"},
        {"id": "b\n2", "text": "medium|len"},
        {"id": "c3", "text": "the longest item here"},
    ]
    res = pairsort.sort(items, {"q|1": "Which is longer?", "q|2": "Which has more chars?"}, judge=_len_judge, cache=False)

    md = res.markdown()
    # Every table row must have the exact same number of unescaped column pipes
    for line in md.splitlines():
        unescaped_pipes = len(line.replace("\\|", "")) - len(line.replace("\\|", "").replace("|", ""))
        assert unescaped_pipes == 7  # 6 columns: #, id, P(best), q|1, q|2, item -> 7 pipes

    with pytest.raises(ValueError, match="top must be"):
        res.table(top=-1)
    with pytest.raises(ValueError, match="top must be"):
        res.markdown(top=-2)
    with pytest.raises(ValueError, match="top must be"):
        res.table(top=True)  # type: ignore[arg-type]

    # Boolean item reference must not silently index item 0/1
    with pytest.raises(TypeError, match="item reference"):
        res.explain(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="item reference"):
        res.win_prob(True, False)  # type: ignore[arg-type]
