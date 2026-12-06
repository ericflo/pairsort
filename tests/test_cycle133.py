"""Cycle 133 tests: BudgetedJudge cache-only replay across VLLMJudge/FallbackJudge, IPv6/subdomain-safe is_local, Usage.add integer guards, retry_after cap, and FallbackJudge->JuryJudge unwrapping."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

import pairsort
from pairsort.backends import make_backend
from pairsort.backends._http import _HTTPJudgeBase, _is_local_http_url
from pairsort.backends.base import BackendUnavailable, BudgetedJudge, Choice, JudgeBackend, Usage
from pairsort.backends.jev import VLLMJudge
from pairsort.backends.jury import JuryJudge
from pairsort.backends.mock import SyntheticJudge
from pairsort.backends.openrouter import FallbackJudge


def test_budgeted_judge_cache_only_replay_vllm_auto_and_fallback_unpacked(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    shared_state = {
        "objective": "Pick the clearer sentence.",
        "items": {"a": "Clear text", "b": "Muddy text"},
    }
    shared_q = Choice(
        instructions="Which is clearer?",
        options={"A": "the item at `items.a`", "B": "the item at `items.b`"},
    )

    # 1. VLLMJudge(protocol="auto") with cache populated via the "chat" delegate (unpacked shared state)
    vj_writer = VLLMJudge(model="qwen-test", base_url="http://127.0.0.1:8000", protocol="chat", cache_dir=cache_dir)
    unpacked_s, unpacked_qs = vj_writer._prepare_for_chat(shared_state, {"q1": shared_q})
    ck_chat = vj_writer._chat._cache_key(unpacked_s, unpacked_qs["q1"])
    vj_writer._chat._cache_put(ck_chat, {"A": 0.85, "B": 0.15})

    vj_auto = VLLMJudge(model="qwen-test", base_url="http://127.0.0.1:8000", protocol="auto", cache_dir=cache_dir)
    budgeted_vllm = BudgetedJudge(vj_auto, max_requests=0)
    res_sync = budgeted_vllm.system_one(shared_state, {"q1": shared_q})
    assert res_sync["q1"]["A"] == pytest.approx(0.85)
    assert budgeted_vllm.usage.requests == 0
    assert budgeted_vllm.usage.cache_hits == 1

    res_async = asyncio.run(budgeted_vllm.asystem_one(shared_state, {"q1": shared_q}))
    assert res_async["q1"]["A"] == pytest.approx(0.85)
    assert budgeted_vllm.usage.requests == 0
    assert budgeted_vllm.usage.cache_hits == 2

    # 2. FallbackJudge after failover to a pair-mode fallback (prefers_shared_state=False) wrapped in BudgetedJudge(max_requests=0)
    class _UnavailablePrimary(JudgeBackend):
        name = "unavailable-primary"
        prefers_shared_state = True

        def available(self) -> bool:
            return False

        def _answer(self, state, questions):
            raise BackendUnavailable("down")

    pair_fallback = SyntheticJudge({"a": 2.0, "b": 0.0}, seed=0, cache_dir=cache_dir)
    fb = FallbackJudge(_UnavailablePrimary(), pair_fallback)  # type: ignore[arg-type]
    assert fb.active is pair_fallback
    # Populate fallback cache through FallbackJudge (which unpacks shared_state -> pair_state)
    warm = fb.system_one(shared_state, {"q1": shared_q})
    assert pair_fallback.usage.requests == 1

    budgeted_fb = BudgetedJudge(fb, max_requests=0)
    replayed = budgeted_fb.system_one(shared_state, {"q1": shared_q})
    assert replayed["q1"]["A"] == pytest.approx(warm["q1"]["A"])
    assert budgeted_fb.usage.requests == 0
    assert budgeted_fb.usage.cache_hits == 1
    assert pair_fallback.usage.requests == 1


def test_is_local_http_url_ipv6_and_no_subdomain_spoofing() -> None:
    assert _is_local_http_url("http://127.0.0.1:8000/v1") is True
    assert _is_local_http_url("http://localhost:8000/v1") is True
    assert _is_local_http_url("http://0.0.0.0:8000/v1") is True
    assert _is_local_http_url("http://[::1]:8000/v1") is True
    assert _is_local_http_url("http://[::]:8000/v1") is True
    assert _is_local_http_url("https://127.0.0.1:8443/v1") is True

    # Spoofed lookalike hostnames must NOT be classified as local
    assert _is_local_http_url("http://localhost.evil.com/v1") is False
    assert _is_local_http_url("http://127.0.0.1.attacker.com/v1") is False
    assert _is_local_http_url("ftp://127.0.0.1/v1") is False

    vj_v6 = VLLMJudge(model="m", base_url="http://[::1]:8000")
    assert vj_v6._chat._is_local is True
    vj_spoof = VLLMJudge(model="m", base_url="http://localhost.evil.com:8000")
    assert vj_spoof._chat._is_local is False

    compat_v6 = make_backend("openai-compat:http://[::1]:8000/v1#m", cache_dir=None)
    assert compat_v6._is_local is True  # type: ignore[attr-defined]
    compat_spoof = make_backend("openai-compat:http://localhost.evil.com/v1#m", cache_dir=None)
    assert compat_spoof._is_local is False  # type: ignore[attr-defined]


def test_usage_add_ignores_negative_none_bool_and_nonfinite_ints() -> None:
    u = Usage()
    u.add(requests=2, questions=4, cache_hits=1, input_tokens=100, output_tokens=20, cost_usd=0.05)
    u.add(
        requests=-10,
        questions=float("nan"),
        cache_hits=None,
        input_tokens=float("inf"),
        output_tokens=True,
        cost_usd=-1.0,
    )
    u.add(requests="bad", input_tokens=-50, output_tokens="12")
    assert u.requests == 2
    assert u.questions == 4
    assert u.cache_hits == 1
    assert u.input_tokens == 100
    assert u.output_tokens == 32
    assert u.cost_usd == pytest.approx(0.05)


def test_http_retry_caps_retry_after_and_ignores_bool(monkeypatch) -> None:
    class _DummyHTTP(_HTTPJudgeBase):
        name = "dummy-http"

        def _answer(self, state, questions):
            return {}

    sleeps_sync: list[float] = []
    sleeps_async: list[float] = []
    monkeypatch.setattr("pairsort.backends._http.time.sleep", lambda s: sleeps_sync.append(s))

    async def _fake_asleep(s: float) -> None:
        sleeps_async.append(s)

    monkeypatch.setattr("pairsort.backends._http.asyncio.sleep", _fake_asleep)

    dummy = _DummyHTTP(max_retries=3)

    class _FakeSyncClient:
        def post(self, endpoint, json=None):
            return httpx.Response(429, request=httpx.Request("POST", endpoint))

    class _FakeAsyncClient:
        async def post(self, endpoint, json=None):
            return httpx.Response(429, request=httpx.Request("POST", endpoint))

    monkeypatch.setattr(dummy, "_http", lambda: _FakeSyncClient())
    monkeypatch.setattr(dummy, "_ahttp", lambda: _FakeAsyncClient())

    # Huge retry_after (86400s) capped at 60s; boolean retry_after ignored (falls back to exponential jitter <= 4s)
    def _handler(r, body, attempt):
        if attempt == 0:
            return None, "rate limited", 86400.0
        if attempt == 1:
            return None, "rate limited", True
        return {"ok": True}, None, None

    assert dummy._post_with_retry("https://example.test/v1", {}, "dummy", _handler) == {"ok": True}
    assert sleeps_sync[0] == pytest.approx(60.0)
    assert 0.0 <= sleeps_sync[1] <= 4.0

    res_a = asyncio.run(dummy._apost_with_retry("https://example.test/v1", {}, "dummy", _handler))
    assert res_a == {"ok": True}
    assert sleeps_async[0] == pytest.approx(60.0)
    assert 0.0 <= sleeps_async[1] <= 4.0


def test_sorter_unwraps_budgeted_fallback_to_jury_disagreement() -> None:
    class _DownPrimary(JudgeBackend):
        name = "down-primary"

        def available(self) -> bool:
            return False

        def _answer(self, state, questions):
            raise BackendUnavailable("down")

    latent1 = {"a": 2.0, "b": 1.0, "c": 0.0}
    latent2 = {"a": 0.0, "b": 1.0, "c": 2.0}
    jury = JuryJudge([SyntheticJudge(latent1, seed=0), SyntheticJudge(latent2, seed=1)])
    fb = FallbackJudge(_DownPrimary(), jury)  # type: ignore[arg-type]

    res = pairsort.sort(
        {"a": "Alpha", "b": "Beta", "c": "Gamma"},
        "Which is better?",
        judge=fb,
        max_requests=50,
        cache=False,
        seed=0,
    )
    diag = res.diagnostics()
    assert "jury_disagreement" in diag
    assert diag["jury_disagreement"]["n_questions"] >= 1
    assert diag["jury_disagreement"]["mean_jsd"] > 0.1
