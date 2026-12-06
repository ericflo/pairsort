"""Cycle 12 tests: O(M*K) active insert + budget partial results, referee cap/truncation, Gemini responseSchema & verbal wrappers."""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest

import pairsort
from pairsort import BudgetExceededError, Choice, Dimension, Item, JudgeBackend, PairSorter, SortResult
from pairsort.backends.providers import GeminiJudge, _parse_verbal_response, render_prompt_parts
from pairsort.blend import REFEREE_QUESTION, _referee_prep
from pairsort.couple import Coupled


def _numeric_judge(q: str, a: str, b: str) -> float:
    va = float(a.split("=")[-1])
    vb = float(b.split("=")[-1])
    return float(1.0 / (1.0 + np.exp(-(va - vb) * 2.0)))


def test_insert_active_pairs_scales_and_ranks_new_vs_new_and_budget_partial():
    # 1. Fast O(M * K) _insert_active_pairs on K0=300, M=1 (never builds O(K0^2) skip set)
    K0 = 300
    ls = np.linspace(-3.0, 3.0, K0 + 1)
    ls[-1] = 0.0
    ex = np.exp(ls - ls.max())
    fused = Coupled(ex / ex.sum(), "bt", log_strength=ls, stderr=np.full(K0 + 1, 0.4))
    s = PairSorter(pairsort.as_judge(_numeric_judge), [Dimension("q", "Which?")])
    t0 = time.perf_counter()
    picks = s._insert_active_pairs(fused, {(0, K0), (150, K0)}, K0, K0 + 1, 8)
    dt = time.perf_counter() - t0
    assert dt < 0.2
    assert len(picks) == 8
    assert all(b == K0 and a < K0 for a, b in picks)
    assert (0, K0) not in picks and (150, K0) not in picks

    # 2. Inserting M=5 strong new items into K0=3 weak items must also rank new items against each other
    base = pairsort.sort(["val=1", "val=2", "val=3"], "Which is larger?", judge=_numeric_judge)
    upd = pairsort.insert(
        base,
        ["val=10", "val=20", "val=30", "val=40", "val=50"],
        "Which is larger?",
        judge=_numeric_judge,
        pairs_per_item=6,
    )
    assert [it.text for it in upd.ranked[:5]] == ["val=50", "val=40", "val=30", "val=20", "val=10"]

    # 3. BudgetExceededError during insert() and ainsert() attaches partial_result
    class LimitedJudge(JudgeBackend):
        name = "lim"
        max_concurrency = 1

        def _answer(self, state, questions):
            out = {}
            for k, q in questions.items():
                opts = list(q.options)
                p = _numeric_judge(str(q.instructions), str(q.options[opts[0]]), str(q.options[opts[1]]))
                out[k] = {opts[0]: p, opts[1]: 1.0 - p}
                self.usage.add(requests=1)
            return out

    # Round 1 uses 3 pairs * 2 orders = 6 requests; cap at 8 triggers during round 2!
    lim_s = LimitedJudge(max_requests=8)
    with pytest.raises(BudgetExceededError) as exc_s:
        PairSorter(lim_s, [Dimension("larger", "Which is larger?")], batch_size=3).insert(
            base, ["val=10", "val=20"], pairs_per_item=6
        )
    assert isinstance(exc_s.value.partial_result, SortResult)
    assert exc_s.value.partial_result.usage["new_pairs"] > 0

    lim_a = LimitedJudge(max_requests=8)
    with pytest.raises(BudgetExceededError) as exc_a:
        asyncio.run(
            PairSorter(lim_a, [Dimension("larger", "Which is larger?")], batch_size=3).ainsert(
                base, ["val=10", "val=20"], pairs_per_item=6
            )
        )
    assert isinstance(exc_a.value.partial_result, SortResult)
    assert exc_a.value.partial_result.usage["new_pairs"] > 0


def test_referee_caps_at_25_candidates_and_truncates_large_k_ranking():
    K = 80
    items = [Item(f"i{n:02d}", f"candidate item {n}") for n in range(K)]
    ls = np.linspace(3.0, -3.0, K)
    ex = np.exp(ls - ls.max())
    fused = Coupled(ex / ex.sum(), "bt", log_strength=ls, stderr=np.full(K, 0.3))
    # Pass 40 candidate pairs (would exceed 26 letters if uncapped!)
    cands = [(n, n + 1) for n in range(40)]
    state, options, info = _referee_prep("Pick best", items, fused, cands, set(), K * (K - 1) // 2, [])

    assert len(info) == 25
    assert len(options) == 26  # 25 pairs + STOP
    assert "STOP" in options
    assert len(state["ranking"]) < K
    assert "ranking_note" in state
    # Must render cleanly for LLM judges without hitting the >26 options limit!
    prefix, opts_block, keys = render_prompt_parts(state, Choice(REFEREE_QUESTION, options))
    assert len(keys) == 26


def test_gemini_response_schema_and_verbal_json_wrappers():
    gem = GeminiJudge(api_key="k", cache_dir=None)
    body = gem._verbal_body("prompt", n_options=3, letters="ABC")
    schema = body["generationConfig"]["responseSchema"]
    assert schema["type"] == "OBJECT"
    assert set(schema["properties"].keys()) == {"A", "B", "C"}
    assert schema["required"] == ["A", "B", "C"]

    d1 = _parse_verbal_response('{"scores": {"A": 80, "B": 20}}', "AB")
    assert d1["A"] == pytest.approx(0.8, abs=1e-3)

    d2 = _parse_verbal_response('```json\n{"distribution": {"A": 0.15, "B": 0.85}}\n```', "AB")
    assert d2["B"] == pytest.approx(0.85, abs=1e-3)

    d3 = _parse_verbal_response('{"choice": "B", "confidence": 0.9}', "AB")
    assert d3["B"] == pytest.approx(0.9, abs=1e-3)
