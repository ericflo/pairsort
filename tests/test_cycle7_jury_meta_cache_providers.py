"""Cycle 7 tests: Jury concurrent usage race fix, immediate chunk caching, Bayesian meta_judge, dynamic max_tokens."""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest

import pairsort
from pairsort import BudgetExceededError, Choice, Dimension, Item, JudgeBackend, JuryJudge, PairSorter, SortResult
from pairsort.backends.providers import AnthropicJudge, GeminiJudge, OpenAICompatJudge, render_prompt_parts
from pairsort.blend import meta_judge
from pairsort.couple import Coupled


def test_jury_concurrent_usage_has_zero_double_counting_and_exposes_diagnostics(tmp_path):
    class SlowCountingJudge(JudgeBackend):
        max_concurrency = 8
        prefers_shared_state = False

        def __init__(self, label: str, bias: float, cost: float = 0.01):
            super().__init__(cache_dir=None)
            self.name = label
            self._bias = bias
            self._cost = cost

        def _answer(self, state, questions):
            time.sleep(0.01)
            out = {}
            for k, q in questions.items():
                opts = list(q.options)
                p = float(np.clip(0.5 + self._bias, 0.05, 0.95))
                out[k] = {opts[0]: p, opts[1]: 1.0 - p}
                self.usage.add(requests=1, input_tokens=100, output_tokens=5, cost_usd=self._cost)
            return out

        async def _aanswer(self, state, questions):
            await asyncio.sleep(0.01)
            out = {}
            for k, q in questions.items():
                opts = list(q.options)
                p = float(np.clip(0.5 + self._bias, 0.05, 0.95))
                out[k] = {opts[0]: p, opts[1]: 1.0 - p}
                self.usage.add(requests=1, input_tokens=100, output_tokens=5, cost_usd=self._cost)
            return out

    # Sync concurrent stress test (12 concurrent requests x 2 judges = exactly 24 member requests)
    j1, j2 = SlowCountingJudge("m1", +0.3, 0.01), SlowCountingJudge("m2", -0.2, 0.02)
    jury = JuryJudge([j1, j2], cache_dir=None)
    reqs = [(f"state-{i}", {f"q{i}": Choice("Which?", {"A": f"a{i}", "B": f"b{i}"})}) for i in range(12)]
    jury.system_one_many(reqs)

    assert j1.usage.requests == 12
    assert j2.usage.requests == 12
    assert jury.usage.requests == 24
    assert jury.usage.input_tokens == 2400
    assert jury.usage.output_tokens == 120
    assert jury.usage.cost_usd == pytest.approx(12 * (0.01 + 0.02), abs=1e-9)

    pju = jury.per_judge_usage()
    assert pju["m1"]["requests"] == 12 and pju["m2"]["requests"] == 12
    ds = jury.disagreement_summary()
    assert ds["n_questions"] == 12
    assert ds["mean_jsd"] is not None and ds["mean_jsd"] > 0.05

    # Async concurrent stress test
    a1, a2 = SlowCountingJudge("a1", +0.35, 0.01), SlowCountingJudge("a2", +0.35, 0.03)
    ajury = JuryJudge([a1, a2], cache_dir=None)
    asyncio.run(ajury.asystem_one_many(reqs))
    assert ajury.usage.requests == 24
    assert ajury.usage.cost_usd == pytest.approx(12 * (0.01 + 0.03), abs=1e-9)
    assert ajury.disagreement_summary()["mean_jsd"] == pytest.approx(0.0, abs=1e-5)

    # SortResult diagnostics carries jury_disagreement and survives save/load
    items = [Item(f"i{n}", f"item {n}") for n in range(4)]
    res = PairSorter(jury, [Dimension("q", "Which?")], pair_strategy="round_robin").sort(items)
    assert "jury_disagreement" in res.diagnostics()
    assert res.diagnostics()["jury_disagreement"]["n_questions"] >= 12
    p = tmp_path / "jury_res.json"
    res.save(p)
    reloaded = SortResult.load(p)
    assert reloaded.diagnostics()["jury_disagreement"] == res.diagnostics()["jury_disagreement"]


def test_completed_chunk_cached_immediately_before_sibling_chunk_fails(tmp_path):
    class FlakyChunkJudge(JudgeBackend):
        name = "flaky-chunk"
        max_questions_per_request = 2
        max_concurrency = 1

        def __init__(self, fail_on_call: int | None, cache_dir):
            super().__init__(cache_dir=cache_dir)
            self.fail_on_call = fail_on_call
            self.calls = 0

        def _answer(self, state, questions):
            self.calls += 1
            if self.fail_on_call is not None and self.calls == self.fail_on_call:
                raise BudgetExceededError("simulated cap on chunk 2")
            self.usage.add(requests=1)
            return {k: {"A": 0.8, "B": 0.2} for k in questions}

        async def _aanswer(self, state, questions):
            return self._answer(state, questions)

    qs = {f"q{i}": Choice(f"Question {i}?", {"A": f"optA{i}", "B": f"optB{i}"}) for i in range(4)}

    # Sync: chunk 1 (q0, q1) succeeds and caches; chunk 2 (q2, q3) fails.
    sync_dir = tmp_path / "sync_cache"
    b1 = FlakyChunkJudge(fail_on_call=2, cache_dir=sync_dir)
    with pytest.raises(BudgetExceededError):
        b1.system_one("shared", qs)
    assert b1.calls == 2

    # Fresh backend reuses chunk 1 from disk cache and only pays for chunk 2!
    b2 = FlakyChunkJudge(fail_on_call=None, cache_dir=sync_dir)
    ans = b2.system_one("shared", qs)
    assert len(ans) == 4
    assert b2.usage.cache_hits == 2
    assert b2.calls == 1

    # Async: same durability guarantee
    async_dir = tmp_path / "async_cache"
    a1 = FlakyChunkJudge(fail_on_call=2, cache_dir=async_dir)
    with pytest.raises(BudgetExceededError):
        asyncio.run(a1.asystem_one("shared", qs))

    a2 = FlakyChunkJudge(fail_on_call=None, cache_dir=async_dir)
    ans_a = asyncio.run(a2.asystem_one("shared", qs))
    assert len(ans_a) == 4
    assert a2.usage.cache_hits == 2
    assert a2.calls == 1


def test_meta_judge_bayesian_pooling_resolves_ties_and_preserves_mass():
    items = [Item(f"i{n}", f"candidate {n}") for n in range(4)]
    # Near-tie between i0 (0.40) and i1 (0.39), with i2 (0.11) and i3 (0.10)
    base_post = np.array([0.40, 0.39, 0.11, 0.10], dtype=float)
    base_ls = np.log(base_post)
    base_ls -= base_ls.mean()
    fused = Coupled(base_post, "linear", log_strength=base_ls)
    per_dim = {"d": fused}

    class DecisiveMeta(JudgeBackend):
        name = "decisive-meta"

        def _answer(self, state, questions):
            return {
                k: {o: (0.98 if o == "i0" else 0.01) for o in q.options}
                for k, q in questions.items()
            }

    # Decisive meta-judge widens the gap between #1 and #2 instead of leaving it at 0.01!
    new_fused, mres = meta_judge(DecisiveMeta(), "pick best", items, per_dim, ["d"], fused, top_m=3, alpha=0.5, meta_temperature=1.0)
    assert new_fused.posterior.sum() == pytest.approx(1.0)
    assert new_fused.posterior[3] == pytest.approx(0.10, abs=1e-6)  # outside top_m unchanged
    assert new_fused.posterior[:3].sum() == pytest.approx(0.90, abs=1e-6)  # subset mass preserved
    assert (new_fused.posterior[0] - new_fused.posterior[1]) > 0.35

    # alpha=0 is an exact identity on posteriors
    id_fused, _ = meta_judge(DecisiveMeta(), "pick best", items, per_dim, ["d"], fused, top_m=3, alpha=0.0, meta_temperature=1.0)
    assert np.allclose(id_fused.posterior, fused.posterior, atol=1e-6)


def test_dynamic_max_tokens_for_multi_option_and_option_count_validation():
    opts20 = {f"opt{i}": f"choice {i}" for i in range(20)}
    q20 = Choice("Pick best", opts20)

    oai = OpenAICompatJudge("gpt-4.1-mini", api_key="k", cache_dir=None)
    assert oai._verbal_body("prompt", n_options=20)["max_tokens"] >= 500

    ant = AnthropicJudge(api_key="k", cache_dir=None)
    ant_body, _, _ = ant._build_body("state", q20)
    assert ant_body["max_tokens"] >= 500

    gem = GeminiJudge(api_key="k", cache_dir=None)
    assert gem._verbal_body("prompt", n_options=20)["generationConfig"]["maxOutputTokens"] >= 500

    # Validation for 0 and >26 options
    with pytest.raises(ValueError, match="at least one option"):
        render_prompt_parts("state", Choice("q", {}))
    with pytest.raises(ValueError, match="at most 26"):
        render_prompt_parts("state", Choice("q", {f"k{i}": str(i) for i in range(27)}))

    j = pairsort.as_judge(lambda q, a, b: 0.5)
    with pytest.raises(ValueError, match="between 1 and 26"):
        j.judge("state", "q", [])
    with pytest.raises(ValueError, match="between 1 and 26"):
        j.judge("state", "q", [f"c{i}" for i in range(27)])
    with pytest.raises(ValueError, match="between 1 and 26"):
        asyncio.run(j.ajudge("state", "q", [f"c{i}" for i in range(27)]))
