"""Cycle 80 tests: atomic concurrent max_requests, FallbackJudge cap preservation, OpenRouterJevJudge URL normalization, cross-loop aclose."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from pairsort.backends.base import BackendUnavailable, BudgetedJudge, BudgetExceededError, Choice, JudgeBackend
from pairsort.backends.jev import JevWireJudge, TypeSafeJevJudge
from pairsort.backends.openrouter import FallbackJudge, OpenRouterJevJudge


class _SlowJudge(JudgeBackend):
    name = "slow-mock"

    def __init__(self, delay: float = 0.03, *, fail_once: bool = False, **kw):
        super().__init__(**kw)
        self.delay = delay
        self.fail_once = fail_once
        self.calls = 0
        self._lock = threading.Lock()
        self.max_concurrency = 8

    def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        with self._lock:
            self.calls += 1
            call_num = self.calls
        if self.delay > 0:
            time.sleep(self.delay)
        if self.fail_once and call_num == 1:
            raise RuntimeError("transient upstream failure before accounting")
        self.usage.add(requests=1)
        return {k: {opt: 1.0 / len(q.options) for opt in q.options} for k, q in questions.items()}

    async def _aanswer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        with self._lock:
            self.calls += 1
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        self.usage.add(requests=1)
        return {k: {opt: 1.0 / len(q.options) for opt in q.options} for k, q in questions.items()}


def _reqs(n: int) -> list[tuple[str, dict[str, Choice]]]:
    return [(f"s{i}", {"q": Choice(f"Q{i}?", {"A": f"a{i}", "B": f"b{i}"})}) for i in range(n)]


def test_sync_concurrent_max_requests_never_overshoots_and_no_false_trigger():
    # Hard overshoot guard: 8 concurrent requests with max_requests=2 must fire at most 2 calls
    j = _SlowJudge(delay=0.04, max_requests=2)
    with pytest.raises(BudgetExceededError):
        j.system_one_many(_reqs(8))
    assert j.calls <= 2
    assert j.usage.requests == j.calls
    assert j.usage._unrecorded_inflight == 0

    # Exact-fit concurrent test: 3 requests with max_concurrency=2, max_requests=3 must all succeed
    j_fit = _SlowJudge(delay=0.02, max_requests=3)
    j_fit.max_concurrency = 2
    res = j_fit.system_one_many(_reqs(3))
    assert len(res) == 3
    assert j_fit.calls == 3
    assert j_fit.usage.requests == 3
    assert j_fit.usage._unrecorded_inflight == 0

    # Transient failure before usage accounting must release the reserved slot
    j_err = _SlowJudge(delay=0.0, fail_once=True, max_requests=1)
    with pytest.raises(RuntimeError, match="transient"):
        j_err.system_one(*_reqs(1)[0])
    assert j_err.usage._unrecorded_inflight == 0
    assert j_err.usage.requests == 0
    out = j_err.system_one(*_reqs(1)[0])
    assert "q" in out and j_err.usage.requests == 1

    # Nested BudgetedJudge under concurrent fan-out also enforces max_requests strictly
    inner = _SlowJudge(delay=0.04)
    bj = BudgetedJudge(inner, max_requests=2)
    with pytest.raises(BudgetExceededError):
        bj.system_one_many(_reqs(8))
    assert inner.calls <= 2
    assert bj.usage._unrecorded_inflight == 0


def test_async_concurrent_max_requests_and_cancellation_releases_slot():
    async def _run():
        # Slow sibling tasks are cancelled and drained on fail-fast BudgetExceededError (zero orphans / zero leaked slots)
        j = _SlowJudge(delay=0.05, max_requests=2)
        with pytest.raises(BudgetExceededError):
            await j.asystem_one_many(_reqs(8))
        assert j.calls <= 2
        assert j.usage.requests <= 2
        assert j.usage._unrecorded_inflight == 0
        # Confirm no orphaned background task finishes later and mutates usage
        await asyncio.sleep(0.08)
        assert j.usage.requests <= 2
        assert j.usage._unrecorded_inflight == 0

        # Exact-fit async concurrency
        j_fit = _SlowJudge(delay=0.02, max_requests=3)
        j_fit.max_concurrency = 2
        out = await j_fit.asystem_one_many(_reqs(3))
        assert len(out) == 3
        assert j_fit.calls == 3
        assert j_fit.usage._unrecorded_inflight == 0

        # Cancelled async task must release its budget slot cleanly
        j_cancel = _SlowJudge(delay=0.5, max_requests=1)
        task = asyncio.create_task(j_cancel.asystem_one(*_reqs(1)[0]))
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert j_cancel.usage._unrecorded_inflight == 0
        j_cancel.delay = 0.0
        res = await j_cancel.asystem_one(*_reqs(1)[0])
        assert "q" in res and j_cancel.usage.requests == 1

    asyncio.run(_run())


def test_fallback_judge_preserves_caps_and_reports_accurate_reason(monkeypatch):
    class _FailingPrimary(JudgeBackend):
        name = "custom-primary"

        def _answer(self, state, questions):
            raise BackendUnavailable("provider disabled")

    primary = _FailingPrimary(max_requests=2, max_cost_usd=0.05)
    backup = _SlowJudge(delay=0.0)
    assert backup.max_requests is None and backup.max_cost_usd is None

    fb = FallbackJudge(primary, backup)
    fb.system_one(*_reqs(1)[0])
    assert fb.active is backup
    assert fb.max_requests == 2
    assert backup.max_requests == 2
    assert fb.max_cost_usd == pytest.approx(0.05)
    assert backup.max_cost_usd == pytest.approx(0.05)

    # Second call succeeds (usage.requests == 2), third trips max_requests=2
    fb.system_one(*_reqs(2)[1])
    with pytest.raises(BudgetExceededError):
        fb.system_one(*_reqs(3)[2])

    # Non-OpenRouter unavailable primary reports its own backend name, not OPENROUTER_API_KEY
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    fb_ts = FallbackJudge(TypeSafeJevJudge(api_key=None), _SlowJudge(delay=0.0))
    assert fb_ts.fallback_reason == "typesafe-jev is unavailable"
    fb_or = FallbackJudge(OpenRouterJevJudge(api_key=None), _SlowJudge(delay=0.0))
    assert fb_or.fallback_reason == "OPENROUTER_API_KEY is not set"


def test_openrouter_jev_base_url_normalization_and_jev_wire_validation(monkeypatch):
    monkeypatch.setenv("OPENROUTER_BASE_URL", "  https://proxy.example.com/api/v1/chat/completions  ")
    j = OpenRouterJevJudge(api_key="test-key")
    assert j.base_url == "https://proxy.example.com/api"
    assert f"{j.base_url}{j.path}" == "https://proxy.example.com/api/alpha/decisions"

    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://proxy.example.com/api/v1/systemone/")
    j2 = OpenRouterJevJudge(api_key="test-key", surface="systemone")
    assert j2.base_url == "https://proxy.example.com/api"
    assert f"{j2.base_url}{j2.path}" == "https://proxy.example.com/api/v1/systemone"

    for bad in (0, -3, True, 1.5):
        with pytest.raises(ValueError, match="max_questions_per_request"):
            JevWireJudge("http://127.0.0.1:8000", max_questions_per_request=bad)  # type: ignore[arg-type]


def test_http_aclose_skips_foreign_open_loop():
    class _FakeAsyncClient:
        def __init__(self):
            self.is_closed = False
            self.closed_calls = 0

        async def aclose(self):
            self.closed_calls += 1
            self.is_closed = True

    class _ForeignOpenLoop:
        def is_closed(self):
            return False

    async def _run():
        j = JevWireJudge("http://127.0.0.1:8000")
        # Foreign open loop: must NOT call client.aclose() from wrong loop, still clears refs
        foreign_client = _FakeAsyncClient()
        j._aclient = foreign_client  # type: ignore[assignment]
        j._aclient_loop = _ForeignOpenLoop()
        await j.aclose()
        assert foreign_client.closed_calls == 0
        assert j._aclient is None and j._aclient_loop is None

        # Same running loop: MUST await client.aclose()
        same_client = _FakeAsyncClient()
        j._aclient = same_client  # type: ignore[assignment]
        j._aclient_loop = asyncio.get_running_loop()
        await j.aclose()
        assert same_client.closed_calls == 1
        assert j._aclient is None and j._aclient_loop is None

    asyncio.run(_run())
