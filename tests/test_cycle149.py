"""Cycle 149 regression tests: K>128 shortlist starvation fix, K>800 island bridging, and ValueError parity."""

from __future__ import annotations

import numpy as np
import pytest

from pairsort.agreement import agreement_report, ballots_from_github, wilson
from pairsort.backends.mock import SyntheticJudge
from pairsort.couple import Coupled, bradley_terry
from pairsort.eval import sampled_outcomes, synthetic_suite, synthetic_world
from pairsort.pairwise import PairwiseMatrix
from pairsort.schedule import active_pairs, default_budget, random_pairs, round_robin, swiss_pairs


def _count_components(k: int, edges: list[tuple[int, int]]) -> int:
    parent = list(range(k))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        parent[find(a)] = find(b)
    return len({find(i) for i in range(k)})


def test_active_pairs_medium_scale_no_starvation_or_fragmentation():
    # K=200 hits the k>128 shortlist Sherman-Morrison path.
    for prior in (0.0, 1e-4):
        # 1. Empty graph, n=100: must pick a perfect matching covering ALL 200/200 items (was 114/200).
        m = PairwiseMatrix(200)
        c = bradley_terry(m, prior=prior, compute_cov=True)
        ps100 = active_pairs(c, [], 100)
        assert len(ps100) == 100
        covered = {idx for a, b in ps100 for idx in (a, b)}
        assert len(covered) == 200

        # 2. Empty graph, n=199: must yield 1 single connected component.
        ps199 = active_pairs(c, [], 199)
        assert len(ps199) == 199
        assert _count_components(200, ps199) == 1

        # 3. 1 observed component of 50 items + 150 isolated items, n=150: must connect into 1 component (was 59!).
        m2 = PairwiseMatrix(200)
        base_edges = [(i, i + 1) for i in range(49)]
        for a, b in base_edges:
            m2.add(a, b, 0.6)
        c2 = bradley_terry(m2, prior=prior, compute_cov=True)
        ps150 = active_pairs(c2, base_edges, 150)
        assert len(ps150) == 150
        assert _count_components(200, base_edges + ps150) == 1


def test_active_pairs_large_bridges_floating_islands_under_default_prior():
    # K=900 hits _active_pairs_large; under default prior > 0, comp_ids is None.
    ls = np.zeros(900)
    se = np.full(900, 100.0)
    c_empty = Coupled(posterior=np.full(900, 1.0 / 900.0), log_strength=ls, method="bt", stderr=se, component_ids=None)
    ps450 = active_pairs(c_empty, [], 450)
    assert len(ps450) == 450
    assert len({idx for a, b in ps450 for idx in (a, b)}) == 900

    # 50 observed + 850 isolated with comp_ids=None, n=850: must connect into 1 component (was 213!).
    se2 = np.full(900, 100.0)
    se2[:50] = 0.5
    base_edges = [(i, i + 1) for i in range(49)]
    c_part = Coupled(posterior=np.full(900, 1.0 / 900.0), log_strength=ls, method="bt", stderr=se2, component_ids=None)
    ps850 = active_pairs(c_part, base_edges, 850)
    assert len(ps850) == 850
    assert _count_components(900, base_edges + ps850) == 1


def test_schedule_agreement_eval_mock_clean_value_errors():
    c = Coupled(posterior=np.array([0.6, 0.4]), log_strength=np.array([0.2, -0.2]), method="bt")

    # schedule.py
    with pytest.raises(ValueError):
        round_robin(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        random_pairs(None, 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        random_pairs(4, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        swiss_pairs([1.0, 0.0], [], n_pairs=[])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        active_pairs(c, [], None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        active_pairs(c, [], 1, top_m=[])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        active_pairs(c, [], 1, focus_top_k=[])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        default_budget(None, "active")  # type: ignore[arg-type]

    # agreement.py
    with pytest.raises(ValueError):
        ballots_from_github("a/b", limit=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        wilson(None, 5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        wilson(1, 5, z=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        agreement_report({}, [], min_votes_for_rank=None)  # type: ignore[arg-type]

    # eval.py
    with pytest.raises(ValueError):
        synthetic_world(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        synthetic_world(4, rho=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sampled_outcomes(np.zeros((4, 3)), seed=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        synthetic_suite(k=None)  # type: ignore[arg-type]

    # backends/mock.py
    with pytest.raises(ValueError):
        SyntheticJudge({"a": 1.0}, beta=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SyntheticJudge({"a": 1.0}, seed=None)  # type: ignore[arg-type]
    sj = SyntheticJudge({"a": None, "b": 1.0})
    with pytest.raises(ValueError):
        sj._value("a", None)
