"""Cycle 119 tests: JuryJudge/BudgetedJudge max_requests slot accounting, VLLMJudge concurrent model
discovery lock & warm batching, FallbackJudge warm parallel fan-out, open-model factory budget kwargs
& VerdictJudge parsing."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from pairsort.backends import (
    BackendUnavailable,
    BudgetExceededError,
    Choice,
    FallbackJudge,
    HFCausalChoiceJudge,
    InProcessSystemOne,
    JudgeBackend,
    JuryJudge,
    VerdictJudge,
    VLLMJudge,
    d3_judge,
    hf_systemone_judge,
    karpo_judge,
    meteor_judge,
    strands_judge,
)
from pairsort.backends.base import BudgetedJudge
from pairsort.backends.open_models import decider_judge, laya_judge, nanojev_judge


class _CountingSlowJudge(JudgeBackend):
    max_concurrency = 8

    def __init__(self, name: str, p_a: float = 0.7, delay: float = 0.03, *, fail: bool = False, **kw):
        super().__init__(cache_dir=None, **kw)
        self.name = name
        self.p_a = p_a
        self.delay = delay
        self.fail = fail
        self.calls = 0
        self.active_now = 0
        self.peak_active = 0
        self._cnt_lock = threading.Lock()

    def _answer(self, state, questions):
        with self._cnt_lock:
            self.active_now += 1
            self.peak_active = max(self.peak_active, self.active_now)
        try:
            if self.delay:
                time.sleep(self.delay)
            if self.fail:
                raise BackendUnavailable(f"{self.name} down")
            with self._cnt_lock:
                self.calls += 1
            self.usage.add(requests=1)
            return {k: {"A": self.p_a, "B": 1.0 - self.p_a} for k in questions}
        finally:
            with self._cnt_lock:
                self.active_now -= 1

    async def _aanswer(self, state, questions):
        self.active_now += 1
        self.peak_active = max(self.peak_active, self.active_now)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.fail:
                raise BackendUnavailable(f"{self.name} down")
            self.calls += 1
            self.usage.add(requests=1)
            return {k: {"A": self.p_a, "B": 1.0 - self.p_a} for k in questions}
        finally:
            self.active_now -= 1


def test_jury_and_budgeted_jury_max_requests_never_overshoot():
    q = Choice("Which?", {"A": "x", "B": "y"})

    # 3-member jury with max_requests=2 must reject BEFORE firing 3 member requests.
    m = [_CountingSlowJudge(f"m{i}", delay=0.0) for i in range(3)]
    j_small = JuryJudge(m, max_requests=2)
    with pytest.raises(BudgetExceededError, match="max_requests=2"):
        j_small.system_one("s", {"q": q})
    assert sum(x.calls for x in m) == 0
    assert j_small.usage._unrecorded_inflight == 0

    # Concurrent sync fan-out with max_requests=4 on 3-member jury must fire at most 3 requests (never 12!).
    m_sync = [_CountingSlowJudge(f"s{i}", delay=0.04) for i in range(3)]
    j_sync = JuryJudge(m_sync, max_requests=4)
    reqs = [(f"s{k}", {f"q{k}": q}) for k in range(4)]
    with pytest.raises(BudgetExceededError):
        j_sync.system_one_many(reqs)
    assert sum(x.calls for x in m_sync) == 3
    assert j_sync.usage.requests == 3
    assert j_sync.usage._unrecorded_inflight == 0

    # Exact-fit 2 concurrent calls on 3-member jury with max_requests=6 must succeed cleanly.
    m_fit = [_CountingSlowJudge(f"f{i}", delay=0.02) for i in range(3)]
    j_fit = JuryJudge(m_fit, max_requests=6)
    res_fit = j_fit.system_one_many(reqs[:2])
    assert len(res_fit) == 2
    assert j_fit.usage.requests == 6
    assert j_fit.usage._unrecorded_inflight == 0

    # BudgetedJudge wrapping a JuryJudge must also enforce member-slot accounting with zero overshoot.
    m_bj = [_CountingSlowJudge(f"b{i}", delay=0.04) for i in range(3)]
    bj = BudgetedJudge(JuryJudge(m_bj), max_requests=4)
    with pytest.raises(BudgetExceededError):
        bj.system_one_many(reqs)
    assert sum(x.calls for x in m_bj) == 3
    assert bj.usage.requests == 3
    assert bj.usage._unrecorded_inflight == 0

    # Async concurrent fan-out on both JuryJudge and BudgetedJudge(JuryJudge).
    async def _run_async():
        ma = [_CountingSlowJudge(f"a{i}", delay=0.04) for i in range(3)]
        ja = JuryJudge(ma, max_requests=4)
        with pytest.raises(BudgetExceededError):
            await ja.asystem_one_many(reqs)
        # Task 0's 3-slot call may be cancelled mid-sleep when Task 1 trips max_requests=4; NEVER overshoots (> 3)!
        assert sum(x.calls for x in ma) <= 3
        assert ja.usage.requests == sum(x.calls for x in ma)
        assert ja.usage._unrecorded_inflight == 0

        # Exact-fit async 2 concurrent calls on 3-member jury with max_requests=6 must succeed cleanly.
        m_afit = [_CountingSlowJudge(f"af{i}", delay=0.02) for i in range(3)]
        j_afit = JuryJudge(m_afit, max_requests=6)
        res_afit = await j_afit.asystem_one_many(reqs[:2])
        assert len(res_afit) == 2
        assert j_afit.usage.requests == 6
        assert j_afit.usage._unrecorded_inflight == 0

        mb = [_CountingSlowJudge(f"ab{i}", delay=0.04) for i in range(3)]
        bja = BudgetedJudge(JuryJudge(mb), max_requests=4)
        with pytest.raises(BudgetExceededError):
            await bja.asystem_one_many(reqs)
        assert sum(x.calls for x in mb) <= 3
        assert bja.usage.requests == sum(x.calls for x in mb)
        assert bja.usage._unrecorded_inflight == 0

    asyncio.run(_run_async())


def test_vllm_concurrent_model_discovery_race_and_warm_parallel_batch():
    q = Choice("Which?", {"A": "x", "B": "y"})
    models_calls = 0
    seen_models_sync: list[str] = []
    lock = threading.Lock()
    active_posts = 0
    peak_posts = 0

    def sync_handler(request: httpx.Request) -> httpx.Response:
        nonlocal models_calls, active_posts, peak_posts
        if request.url.path == "/v1/models":
            with lock:
                models_calls += 1
            time.sleep(0.05)
            return httpx.Response(200, json={"data": [{"id": "vllm-sr/d3-ultra"}]})
        if request.url.path == "/v1/systemone":
            body = json.loads(request.content.decode("utf-8"))
            with lock:
                seen_models_sync.append(body["model"])
                active_posts += 1
                peak_posts = max(peak_posts, active_posts)
            try:
                time.sleep(0.04)
                answers = {k: {"probabilities": {"A": 0.75, "B": 0.25}} for k in body["questions"]}
                return httpx.Response(200, json={"answers": answers, "usage": {"input_tokens": 10, "output_tokens": 0}})
            finally:
                with lock:
                    active_posts -= 1
        return httpx.Response(404)

    vj = VLLMJudge(base_url="http://127.0.0.1:8000", protocol="systemone", cache_dir=None, max_concurrency=4)
    vj._sys1._client = httpx.Client(transport=httpx.MockTransport(sync_handler))
    try:
        # 4 concurrent threads during cold discovery: ZERO "default" model races and only 1 GET /v1/models!
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(vj.system_one, f"s{i}", {f"q{i}": q}) for i in range(4)]
            for f in futs:
                assert abs(f.result()[next(iter(f.result()))]["A"] - 0.75) < 1e-6
        assert models_calls == 1
        assert seen_models_sync == ["vllm-sr/d3-ultra"] * 4

        # Warm batch via system_one_many fans out all 4 concurrently (peak_posts >= 2).
        peak_posts = 0
        out_many = vj.system_one_many([(f"w{i}", {f"wq{i}": q}) for i in range(4)])
        assert len(out_many) == 4
        assert peak_posts >= 2
        assert vj.usage.requests == 8
    finally:
        vj.close()

    # Async counterpart: 4 concurrent tasks during cold discovery + warm parallel batch.
    async def _run_async():
        a_models_calls = 0
        seen_models_async: list[str] = []
        a_active = 0
        a_peak = 0

        async def async_handler(request: httpx.Request) -> httpx.Response:
            nonlocal a_models_calls, a_active, a_peak
            if request.url.path == "/v1/models":
                a_models_calls += 1
                await asyncio.sleep(0.05)
                return httpx.Response(200, json={"data": [{"id": "vllm-sr/d3-ultra"}]})
            if request.url.path == "/v1/systemone":
                body = json.loads(request.content.decode("utf-8"))
                seen_models_async.append(body["model"])
                a_active += 1
                a_peak = max(a_peak, a_active)
                try:
                    await asyncio.sleep(0.04)
                    answers = {k: {"probabilities": {"A": 0.8, "B": 0.2}} for k in body["questions"]}
                    return httpx.Response(200, json={"answers": answers, "usage": {"input_tokens": 10, "output_tokens": 0}})
                finally:
                    a_active -= 1
            return httpx.Response(404)

        vja = VLLMJudge(base_url="http://127.0.0.1:8000", protocol="systemone", cache_dir=None, max_concurrency=4)
        vja._sys1._aclient = httpx.AsyncClient(transport=httpx.MockTransport(async_handler))
        vja._sys1._aclient_loop = asyncio.get_running_loop()
        try:
            res = await asyncio.gather(*(vja.asystem_one(f"s{i}", {f"q{i}": q}) for i in range(4)))
            assert len(res) == 4
            assert a_models_calls == 1
            assert seen_models_async == ["vllm-sr/d3-ultra"] * 4

            a_peak = 0
            res_many = await vja.asystem_one_many([(f"w{i}", {f"wq{i}": q}) for i in range(4)])
            assert len(res_many) == 4
            assert a_peak == 4
            assert vja.usage.requests == 8
        finally:
            await vja.aclose()

    asyncio.run(_run_async())


def test_fallback_judge_warm_parallel_batch_and_midrun_failover():
    q = Choice("Which?", {"A": "x", "B": "y"})
    primary = _CountingSlowJudge("primary", p_a=0.8, delay=0.04)
    backup = _CountingSlowJudge("backup", p_a=0.3, delay=0.01)
    warns: list[str] = []
    fb = FallbackJudge(primary, backup, warn=warns.append)  # type: ignore[arg-type]

    # Warm up primary with 1 call.
    r0 = fb.system_one("s0", {"q0": q})
    assert abs(r0["q0"]["A"] - 0.8) < 1e-6

    # Warm batch fans out ALL 4 requests concurrently (peak_active >= 2).
    primary.peak_active = 0
    reqs = [(f"s{i}", {f"q{i}": q}) for i in range(1, 5)]
    out = fb.system_one_many(reqs)
    assert len(out) == 4
    assert primary.peak_active >= 2

    # If primary goes down mid-run, warm batch still fails over cleanly to backup.
    primary.fail = True
    out_fb = fb.system_one_many(reqs)
    assert len(out_fb) == 4
    assert all(abs(r[next(iter(r))]["A"] - 0.3) < 1e-6 for r in out_fb)
    assert fb.active is backup
    assert len(warns) == 1

    # Async warm parallel batch + mid-run failover.
    async def _run_async():
        ap = _CountingSlowJudge("aprimary", p_a=0.85, delay=0.04)
        ab = _CountingSlowJudge("abackup", p_a=0.25, delay=0.01)
        afb = FallbackJudge(ap, ab)  # type: ignore[arg-type]
        await afb.asystem_one("s0", {"q0": q})
        ap.peak_active = 0
        out_a = await afb.asystem_one_many(reqs)
        assert len(out_a) == 4
        assert ap.peak_active == 4

        ap.fail = True
        out_afb = await afb.asystem_one_many(reqs)
        assert len(out_afb) == 4
        assert all(abs(r[next(iter(r))]["A"] - 0.25) < 1e-6 for r in out_afb)
        assert afb.active is ab

    asyncio.run(_run_async())


def test_open_models_factory_budget_kwargs_validation_and_verdict_parsing(monkeypatch):
    # Fail-fast validation on InProcessSystemOne, hf_systemone_judge, HFCausalChoiceJudge
    with pytest.raises(TypeError, match="callable"):
        InProcessSystemOne("not_callable", "m")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        InProcessSystemOne(lambda s, q: {}, "   ")
    with pytest.raises(ValueError, match="non-empty"):
        hf_systemone_judge("   ")
    with pytest.raises(ValueError, match="non-empty"):
        HFCausalChoiceJudge("")

    # d3_judge / hf_systemone_judge must consume max_requests/max_cost_usd instead of leaking into AutoModel.from_pretrained
    seen_kwargs: dict = {}

    class _FakeModel:
        def eval(self):
            return self

        def system_one(self, *, state, questions):
            return {"answers": {k: {"probabilities": {"A": 0.7, "B": 0.3}} for k in questions}}

    fake_tf = types.SimpleNamespace(
        AutoModel=types.SimpleNamespace(
            from_pretrained=lambda repo, **kw: (seen_kwargs.update(kw), _FakeModel())[1]
        )
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    dj = d3_judge("nano", max_requests=1, max_cost_usd=0.5)
    assert "max_requests" not in seen_kwargs and "max_cost_usd" not in seen_kwargs
    assert dj.max_requests == 1 and dj.max_cost_usd == 0.5
    q = Choice("Which?", {"A": "x", "B": "y"})
    assert abs(dj.system_one("s1", {"q1": q})["q1"]["A"] - 0.7) < 1e-6
    with pytest.raises(BudgetExceededError):
        dj.system_one("s2", {"q2": q})

    # Other open-model factories accept max_requests / max_cost_usd cleanly
    fake_meteor = types.SimpleNamespace(Meteor=lambda **kw: types.SimpleNamespace(decide=lambda s, qs: {k: {"A": 0.6, "B": 0.4} for k in qs}))
    monkeypatch.setitem(sys.modules, "meteor", fake_meteor)
    assert meteor_judge(max_requests=3, max_cost_usd=0.2).max_requests == 3

    fake_laya = types.SimpleNamespace(Router=lambda preload=False: types.SimpleNamespace(predict=lambda s, qs, **kw: {}))
    monkeypatch.setitem(sys.modules, "laya", fake_laya)
    assert laya_judge(max_requests=4, max_cost_usd=0.1).max_requests == 4

    fake_decider = types.ModuleType("decider")
    fake_decider_infer = types.ModuleType("decider.infer")
    fake_decider_infer.Decider = lambda repo: types.SimpleNamespace(system_one=lambda s, qs: {})  # type: ignore[attr-defined]
    fake_decider.infer = fake_decider_infer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "decider", fake_decider)
    monkeypatch.setitem(sys.modules, "decider.infer", fake_decider_infer)
    assert decider_judge(max_requests=5, max_cost_usd=0.3).max_requests == 5

    fake_karpo = types.ModuleType("karpo_decision")
    fake_karpo_dec = types.ModuleType("karpo_decision.decider")
    fake_karpo_dec.Decider = types.SimpleNamespace(from_pretrained=lambda p, device="cuda": types.SimpleNamespace(decide=lambda x: {}))  # type: ignore[attr-defined]
    fake_karpo.decider = fake_karpo_dec  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "karpo_decision", fake_karpo)
    monkeypatch.setitem(sys.modules, "karpo_decision.decider", fake_karpo_dec)
    assert karpo_judge(repo=".", max_requests=6).max_requests == 6

    fake_strands = types.ModuleType("strands_decider")
    fake_strands_core = types.ModuleType("strands_decider.core")
    fake_strands_core.Request = types.SimpleNamespace(model_validate=lambda x: x)  # type: ignore[attr-defined]
    fake_strands_dec = types.ModuleType("strands_decider.decision")
    fake_strands_dec.load_decision_engine = lambda repo, device="cuda": types.SimpleNamespace(evaluate=lambda r: {})  # type: ignore[attr-defined]
    fake_strands.core = fake_strands_core  # type: ignore[attr-defined]
    fake_strands.decision = fake_strands_dec  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "strands_decider", fake_strands)
    monkeypatch.setitem(sys.modules, "strands_decider.core", fake_strands_core)
    monkeypatch.setitem(sys.modules, "strands_decider.decision", fake_strands_dec)
    assert strands_judge(max_requests=7).max_requests == 7

    fake_nano = types.SimpleNamespace(DecisionPredictor=lambda p, **kw: types.SimpleNamespace(predict=lambda x: {}))
    monkeypatch.setitem(sys.modules, "predict_toy_decisions", fake_nano)
    assert nanojev_judge(path=".", max_requests=8).max_requests == 8

    # VerdictJudge routes probabilities through parse_answer (case-insensitive + complementary mass + choice fallback)
    class _FakeRes:
        def __init__(self, probs, sel="B", conf=0.8):
            self.probabilities = probs
            self.selected_option_id = sel
            self.confidence = conf

    class _FakeEngine:
        def evaluate(self, *, context, queries):
            return types.SimpleNamespace(
                results=[
                    _FakeRes({"a": 0.75}),            # lowercase + omitted B -> 0.75 / 0.25
                    _FakeRes({}, sel="B", conf=0.85),  # empty dict -> falls back to choice + confidence
                ]
            )

    fake_rlcd = types.SimpleNamespace(
        DecisionEngine=_FakeEngine,
        Option=lambda id, description: (id, description),
        Choice=lambda question, options: (question, options),
    )
    monkeypatch.setitem(sys.modules, "rlcd", fake_rlcd)
    vj = VerdictJudge(cache_dir=None)
    ans = vj.system_one("ctx", {"q1": q, "q2": Choice("Other?", {"A": "1", "B": "2"})})
    assert abs(ans["q1"]["A"] - 0.75) < 1e-4 and abs(ans["q1"]["B"] - 0.25) < 1e-4
    assert abs(ans["q2"]["B"] - 0.85) < 1e-4 and abs(ans["q2"]["A"] - 0.15) < 1e-4
