"""Cycle 61 regression tests: sparse coupling='pkpd' fallback in sort/asort, refinement BudgetExceededError re-fusion, K=1 pairs validation."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

import pairsort
from pairsort.backends.base import BudgetExceededError, Choice, JudgeBackend
from pairsort.sorter import Dimension, PairSorter


def _len_judge(q, a, b):
    return 0.85 if len(a) > len(b) else (0.15 if len(a) < len(b) else 0.5)


def test_sparse_pkpd_in_sort_and_asort_falls_back_to_bt_without_losing_paid_work():
    items = ["a", "bb", "ccc", "dddd", "eeeee", "ffffff"]
    # 6 items -> 15 total pairs; budget=6 is strictly incomplete
    r_sync = pairsort.sort(items, "Longer?", judge=_len_judge, coupling="pkpd", budget=6, cache=False)
    assert r_sync.usage["pairs"] == 6
    assert r_sync.per_dim[r_sync.dims[0]].method == "bt"

    r_async = asyncio.run(
        pairsort.asort(items, "Longer?", judge=_len_judge, coupling="pkpd", budget=6, cache=False)
    )
    assert r_async.usage["pairs"] == 6
    assert r_async.per_dim[r_async.dims[0]].method == "bt"

    # Complete round-robin with explicit coupling="pkpd" still uses PKPD Eq.7
    r_full = pairsort.sort(["a", "bb", "ccc"], "Longer?", judge=_len_judge, coupling="pkpd", cache=False)
    assert r_full.per_dim[r_full.dims[0]].method == "pkpd"


def test_single_item_sort_and_asort_validate_explicit_pairs():
    s = PairSorter(_len_judge, "Which?")
    with pytest.raises(IndexError, match="out of range"):
        s.sort(["only"], pairs=[(0, 5)])
    with pytest.raises(ValueError, match="itself"):
        s.sort(["only"], pairs=[(0, 0)])
    with pytest.raises(IndexError, match="out of range"):
        asyncio.run(s.asort(["only"], pairs=[(0, 1)]))

    # Empty pairs=[] is valid for K=1
    r = s.sort(["only"], pairs=[])
    assert r.best == "only"


def test_refinement_budget_exceeded_refuses_fresh_pairs_even_when_meta_already_ran():
    class _MetaThenCapJudge(JudgeBackend):
        name = "meta-then-cap"
        max_concurrency = 1

        def __init__(self, max_requests: int):
            super().__init__(max_requests=max_requests)

        def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
            self.usage.add(requests=1)
            out = {}
            for k, q in questions.items():
                opts = list(q.options.keys())
                if len(opts) > 2:
                    # Meta call: return near-uniform so abstain triggers refinement!
                    out[k] = {o: 1.0 / len(opts) for o in opts}
                else:
                    # Pair call: make items strongly ordered on fresh refinement pair
                    a_txt, b_txt = str(q.options[opts[0]]), str(q.options[opts[1]])
                    p = 0.9 if len(a_txt) > len(b_txt) else (0.1 if len(a_txt) < len(b_txt) else 0.5)
                    out[k] = {opts[0]: p, opts[1]: 1.0 - p}
            return out

    # 4 items (6 possible pairs):
    # - Main loop stops early via adaptive? Let's use batch_size=2, max_pairs=5, min_pairs=2, tau_threshold=-1, patience=1
    #   Wait: Round 1 judges 2 pairs (4 reqs), Round 2 judges 2 pairs -> let's trigger stop after Round 1 (2 pairs = 4 reqs)
    #   then meta_judge runs (2 reqs -> total 6 reqs), then abstain triggers refinement fetching 2 fresh pairs (1 pair = 2 reqs -> 8 reqs, 2nd pair hits cap at 8!)
    items = ["a", "bb", "ccc", "dddd"]
    j = _MetaThenCapJudge(max_requests=7)  # 2 initial pairs (2 reqs with both_orders=False) + 1 meta_fwd + 1 meta_rev (4) + 1 refine pair (5) -> let's use exact math!
    # With both_orders=False, 1 req per pair, 2 reqs for meta (fwd+rev):
    # Round 1: 2 pairs (2 reqs); Round 2: 2 pairs (4 reqs, stops with patience=1, tau_threshold=-1.0)
    # Meta: 2 reqs (6 reqs total), returns uniform -> abstains because delta=0.99!
    # Refinement: fresh has 1 unasked pair (since max_pairs=5, asked=4 -> 1 fresh pair, wait: need >=2 fresh so 1st succeeds and 2nd trips cap!)
    # So use K=5 (10 possible pairs), batch_size=1, max_pairs=8, min_pairs=1, adaptive=True, tau_threshold=-1.0, patience=1:
    # Actually batch_size=1 -> Round 1 does warm-start max(1, 5//2)=2 pairs (2 reqs), Round 2 does 1 pair (3 reqs, tau_threshold=-1 -> stops!),
    # Meta does 2 reqs (5 reqs total), Refinement fetches up to 5 fresh pairs in chunks of step=batch=1:
    # 1st fresh pair succeeds (6 reqs, asked becomes 4), 2nd fresh pair trips max_requests=6!
    items5 = ["a", "bb", "ccc", "dddd", "eeeee"]
    j2 = _MetaThenCapJudge(max_requests=6)
    sorter = PairSorter(
        j2,
        [Dimension("q", "Longer?")],
        pair_strategy="active",
        max_pairs=8,
        batch_size=1,
        min_pairs=1,
        adaptive=True,
        tau_threshold=-1.0,
        patience=1,
        both_orders=False,
        fusion="linear+meta",
        delta=0.99,  # force abstain so refinement runs
        refine_rounds=1,
    )
    with pytest.raises(BudgetExceededError) as exc_info:
        sorter.sort(items5)
    pr = exc_info.value.partial_result
    assert pr is not None
    # Partial result must have 4 pairs (3 initial + 1 fresh refinement pair) AND fused must match newly re-coupled per_dim!
    assert pr.usage["pairs"] == 4
    expected_ls = pr.per_dim["q"].log_strength
    # Since single dimension, re-fused log_strength must be strictly proportional/aligned with updated per_dim (not stale pre-refinement meta)!
    assert np.allclose(pr.fused.log_strength, expected_ls, atol=1e-6)
