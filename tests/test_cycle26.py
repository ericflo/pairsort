"""Cycle 26 regression tests: BudgetExceededError partial_result during meta/refinement,
PKPD-safe insert and partial recovery, per-chunk usage.questions accounting, live
BudgetedJudge capability properties, degraded-jury cache protection, and jury shared-state
unpacking + label_mass forwarding."""

from __future__ import annotations

import asyncio

import pytest

import pairsort
from pairsort.backends import JuryJudge
from pairsort.backends.base import BudgetedJudge, BudgetExceededError, Choice, JudgeBackend


class _CountingBackend(JudgeBackend):
    name = "counting"
    max_questions_per_request = 1
    max_concurrency = 1

    def __init__(self, *, max_requests=None, cost_per_req=0.0, max_cost_usd=None, label_mass=None, **kw):
        super().__init__(cache_dir=None, max_requests=max_requests, max_cost_usd=max_cost_usd, **kw)
        self._cost = cost_per_req
        self._lm = label_mass

    @property
    def mean_label_mass(self):
        return self._lm

    def _answer(self, state, questions):
        self.usage.add(requests=1, cost_usd=self._cost)
        out = {}
        for k, q in questions.items():
            opts = list(q.options)
            # Deterministically favor option with lexicographically smaller text
            if len(opts) == 2:
                va, vb = str(q.options[opts[0]]), str(q.options[opts[1]])
                p = 0.8 if va < vb else 0.2
                out[k] = {opts[0]: p, opts[1]: 1.0 - p}
            else:
                out[k] = {o: 1.0 / len(opts) for o in opts}
        return out


def test_budget_exceeded_during_meta_preserves_partial_result_sync_and_async():
    """Hitting max_requests during Option B meta_judge must still attach partial_result."""
    items = ["alpha", "beta", "gamma"]  # 3 pairs * 2 orders = 6 requests; meta needs 2 more -> cap at 6!
    j_sync = _CountingBackend(max_requests=6)
    with pytest.raises(BudgetExceededError) as exc_info:
        pairsort.sort(items, "Better?", judge=j_sync, fusion="linear+meta", cache=False)
    part = exc_info.value.partial_result
    assert part is not None
    assert len(part.items) == 3
    assert part.usage["pairs"] == 3
    assert set(part.sorted) == set(items)

    async def run_async():
        j_async = _CountingBackend(max_requests=6)
        with pytest.raises(BudgetExceededError) as aexc:
            await pairsort.asort(items, "Better?", judge=j_async, fusion="linear+meta", cache=False)
        return aexc.value.partial_result

    apart = asyncio.run(run_async())
    assert apart is not None
    assert apart.usage["pairs"] == 3
    assert set(apart.sorted) == set(items)


def test_pkpd_insert_and_partial_budget_recovery_do_not_crash():
    """Explicit coupling='pkpd' must fall back safely to BT during sparse insert and mid-sort budget hits."""
    items = ["a", "b", "c", "d"]  # 6 pairs
    j1 = _CountingBackend()
    base = pairsort.sort(items, "Better?", judge=j1, coupling="pkpd", cache=False)
    assert base.per_dim[base.dims[0]].method == "pkpd"

    # Incremental insert adds only a sparse subset of pairs -> must NOT crash PKPD
    updated = pairsort.insert(base, ["e", "f"], judge=j1, coupling="pkpd", pairs_per_item=2, cache=False)
    assert len(updated.items) == 6
    assert updated.per_dim[updated.dims[0]].method == "bt"

    # Mid-round-robin BudgetExceededError under coupling="pkpd" must attach partial_result cleanly
    j_cap = _CountingBackend(max_requests=4)  # only 2 pairs complete out of 6
    with pytest.raises(BudgetExceededError) as exc_info:
        pairsort.sort(items, "Better?", judge=j_cap, coupling="pkpd", batch_size=2, cache=False)
    assert exc_info.value.partial_result is not None
    assert exc_info.value.partial_result.usage["pairs"] == 2


def test_mid_batch_budget_error_counts_completed_questions():
    """usage.questions must reflect every chunk completed before BudgetExceededError."""
    j = _CountingBackend(max_requests=2)
    qs = {f"q{i}": Choice("Better?", {"A": f"a{i}", "B": f"b{i}"}) for i in range(4)}
    with pytest.raises(BudgetExceededError):
        j.system_one("state", qs)
    assert j.usage.requests == 2
    assert j.usage.questions == 2

    async def run_async():
        ja = _CountingBackend(max_requests=2)
        with pytest.raises(BudgetExceededError):
            await ja.asystem_one("state", qs)
        return ja.usage.as_dict()

    u = asyncio.run(run_async())
    assert u["requests"] == 2
    assert u["questions"] == 2


def test_budgeted_judge_forwards_dynamic_capabilities():
    """BudgetedJudge must reflect live capability changes on wrapped FallbackJudge/VLLMJudge."""
    inner = _CountingBackend()
    inner.prefers_shared_state = True
    inner.max_questions_per_request = 64
    proxy = BudgetedJudge(inner, max_requests=10)
    assert proxy.prefers_shared_state is True
    assert proxy.max_questions_per_request == 64

    # Simulate protocol fallback from shared SystemOne to pair-based chat completions
    inner.prefers_shared_state = False
    inner.max_questions_per_request = 1
    assert proxy.prefers_shared_state is False
    assert proxy.max_questions_per_request == 1


def test_degraded_jury_does_not_poison_full_jury_cache(tmp_path):
    """When a fault-tolerant jury degrades to fewer members, the degraded answer must not be cached."""
    state = {"fail_b": True}

    class _MemberA(JudgeBackend):
        name = "mA"

        def _answer(self, s, qs):
            self.usage.add(requests=1)
            return {k: {"A": 0.9, "B": 0.1} for k in qs}

    class _MemberB(JudgeBackend):
        name = "mB"

        def _answer(self, s, qs):
            if state["fail_b"]:
                raise RuntimeError("transient outage")
            self.usage.add(requests=1)
            return {k: {"A": 0.1, "B": 0.9} for k in qs}

    jury = JuryJudge([_MemberA(cache_dir=None), _MemberB(cache_dir=None)], min_judges=1, cache_dir=tmp_path)
    q = {"q1": Choice("Better?", {"A": "x", "B": "y"})}

    # Call 1: Member B fails -> returns degraded Member A answer (0.9), MUST NOT poison cache
    r1 = jury.system_one("ctx", q)
    assert r1["q1"]["A"] == pytest.approx(0.9, abs=1e-3)

    # Member B recovers -> Call 2 must query BOTH members (pooled ~0.5) and NOW cache the healthy answer
    state["fail_b"] = False
    r2 = jury.system_one("ctx", q)
    assert r2["q1"]["A"] == pytest.approx(0.5, abs=1e-2)

    # Call 3: full healthy answer is served from cache
    hits_before = jury.usage.cache_hits
    r3 = jury.system_one("ctx", q)
    assert r3["q1"]["A"] == pytest.approx(0.5, abs=1e-2)
    assert jury.usage.cache_hits == hits_before + 1


def test_jury_unpacks_shared_state_for_pair_members_and_forwards_label_mass():
    """Mixed JuryJudge unpacks shared state placeholders for pair-only members and forwards mean_label_mass."""
    seen_pair_opts: list[dict] = []

    class _SharedMember(JudgeBackend):
        name = "shared_m"
        prefers_shared_state = True
        max_questions_per_request = 64

        @property
        def mean_label_mass(self):
            return 0.96

        def _answer(self, state, questions):
            return {k: {"A": 0.7, "B": 0.3} for k in questions}

    class _PairMember(JudgeBackend):
        name = "pair_m"
        prefers_shared_state = False

        def _answer(self, state, questions):
            for q in questions.values():
                seen_pair_opts.append(dict(q.options))
            return {k: {"A": 0.7, "B": 0.3} for k in questions}

    jury = JuryJudge([_SharedMember(cache_dir=None), _PairMember(cache_dir=None)], cache_dir=None)
    assert jury.mean_label_mass == pytest.approx(0.96)
    res = pairsort.sort(["alpha text", "beta text"], "Better?", judge=jury, state_mode="shared", cache=False)
    assert seen_pair_opts
    # Pair member must see expanded item text, never raw `the item at items.item1`
    assert all("items." not in str(v) for d in seen_pair_opts for v in d.values())
    assert any("alpha text" in str(v) for d in seen_pair_opts for v in d.values())
    assert res.diagnostics().get("label_mass") == pytest.approx(0.96)
