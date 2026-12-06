"""Cycle 140 tests: disconnected-component bridging under gauge offsets & focus_top_k across all active schedulers, PairSorter enum normalization, and non-cascading insert auto-IDs."""

from __future__ import annotations

import numpy as np
import pytest

import pairsort
from pairsort.backends.mock import SyntheticJudge
from pairsort.couple import Coupled
from pairsort.schedule import active_pairs
from pairsort.sorter import PairSorter


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def test_active_pairs_bridges_disconnected_components_under_large_offset_and_focus_top_k() -> None:
    # 1. Small-K full-cov (K=10, 2 components with huge gauge offset +8 vs -8, focus_top_k=3)
    K = 10
    ls = np.array([8.0, 7.9, 7.8, 7.7, 7.6, -8.0, -8.1, -8.2, -8.3, -8.4])
    se = np.full(K, 0.3)
    cov = np.diag(se ** 2)
    comp = np.array([0] * 5 + [1] * 5)
    c_small = Coupled(posterior=_softmax(ls), log_strength=ls, cov=cov, stderr=se, method="bt", component_ids=comp)

    picks_small = active_pairs(c_small, asked=set(), n_pairs=3, focus_top_k=3)
    cross_small = [p for p in picks_small if comp[p[0]] != comp[p[1]]]
    assert len(cross_small) == 1  # bridges C=2 components in exact C-1=1 pick (no wasted redundant bridges)
    assert comp[picks_small[0][0]] != comp[picks_small[0][1]]

    # 2. Medium-K shortlist (K=140, full cov, 3 components with large offsets, focus_top_k=5)
    K_med = 140
    ls_med = np.concatenate([
        np.linspace(8.0, 7.0, 50),
        np.linspace(0.0, -1.0, 50),
        np.linspace(-8.0, -9.0, 40),
    ])
    se_med = np.full(K_med, 0.3)
    cov_med = np.diag(se_med ** 2)
    comp_med = np.array([0] * 50 + [1] * 50 + [2] * 40)
    c_med = Coupled(
        posterior=_softmax(ls_med), log_strength=ls_med, cov=cov_med, stderr=se_med, method="bt", component_ids=comp_med
    )
    picks_med = active_pairs(c_med, asked=set(), n_pairs=4, focus_top_k=5)
    # First 2 picks must bridge all 3 components into 1 connected graph
    uf = {i: i for i in range(3)}

    def _find(x: int) -> int:
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    for a, b in picks_med[:2]:
        ra, rb = _find(int(comp_med[a])), _find(int(comp_med[b]))
        assert ra != rb
        uf[rb] = ra
    assert len({_find(c) for c in range(3)}) == 1

    # 3. Large-K (K=150, cov=None, 2 components with large offsets, focus_top_k=3)
    K_lg = 150
    ls_lg = np.concatenate([np.linspace(8.0, 7.0, 75), np.linspace(-7.0, -8.0, 75)])
    se_lg = np.full(K_lg, 0.3)
    comp_lg = np.array([0] * 75 + [1] * 75)
    c_lg = Coupled(
        posterior=_softmax(ls_lg), log_strength=ls_lg, cov=None, stderr=se_lg, method="bt", component_ids=comp_lg
    )
    picks_lg = active_pairs(c_lg, asked=set(), n_pairs=3, focus_top_k=3)
    cross_lg = [p for p in picks_lg if comp_lg[p[0]] != comp_lg[p[1]]]
    assert len(cross_lg) == 1
    assert comp_lg[picks_lg[0][0]] != comp_lg[picks_lg[0][1]]


def test_insert_active_pairs_bridges_disconnected_new_item_under_large_offset_and_focus_top_k() -> None:
    sorter = PairSorter(
        SyntheticJudge({"a": 1.0, "b": 0.0}, seed=0),
        "Which is better?",
        focus_top_k=2,
    )
    K0, M = 6, 2
    K = K0 + M
    ls = np.array([8.0, 7.8, 7.6, 7.4, 7.2, 7.0, -8.0, -8.5])
    se = np.full(K, 0.3)
    cov = np.diag(se ** 2)
    comp = np.array([0, 0, 0, 0, 0, 0, 1, 2])
    fused = Coupled(posterior=_softmax(ls), log_strength=ls, cov=cov, stderr=se, method="bt", component_ids=comp)
    picks = sorter._insert_active_pairs(fused, asked=set(), k0=K0, k=K, n_pick=3)
    # First 2 picks must bridge all 3 components (old comp 0 + new comps 1 & 2)
    uf = {0: 0, 1: 1, 2: 2}

    def _find(x: int) -> int:
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    for a, b in picks[:2]:
        ra, rb = _find(int(comp[a])), _find(int(comp[b]))
        assert ra != rb
        uf[rb] = ra
    assert len({_find(c) for c in range(3)}) == 1


def test_pairsort_enum_normalization_and_non_cascading_insert_ids() -> None:
    j = SyntheticJudge({"item1": 1.0, "item2": 2.0, "item3": 3.0, "item4": 0.5}, seed=0)
    ps = PairSorter(
        j,
        "Which is better?",
        coupling=" BT ",
        pair_strategy=" ROUND-ROBIN ",
        state_mode=" PAIR ",
        norm=" RankGauss ",
    )
    assert ps.coupling == "bt"
    assert ps.pair_strategy == "round_robin"
    assert ps.state_mode == "pair"
    assert ps.norm == "rankgauss"

    # Non-cascading auto-ID renumbering: existing has item1, item2; new has item1 (collides) & item3 (free)
    base = pairsort.sort(["First", "Second"], "Which is better?", judge=lambda q, a, b: 0.7, cache=False)
    assert set(base.ids) == {"item1", "item2"}
    updated = pairsort.insert(
        base,
        [{"id": "item1", "text": "Colliding new"}, {"id": "item3", "text": "Explicit item3"}],
        judge=lambda q, a, b: 0.7,
        cache=False,
    )
    by_text = {it.text: it.id for it in updated.items}
    assert by_text["Explicit item3"] == "item3"
    assert by_text["Colliding new"] == "item4"
