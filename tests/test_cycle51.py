"""Cycle 51 regression tests: BudgetedJudge cache-only replay, corrupt disk cache recovery, OpenRouter /v1 URL, Jury cancellation & resilient close, MCP arguments validation."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

import pairsort
from pairsort.backends.base import BudgetedJudge, BudgetExceededError, Choice, JudgeBackend
from pairsort.backends.jury import JuryJudge
from pairsort.backends.openrouter import FallbackJudge, OpenRouterJevJudge
from pairsort.mcp import handle_rpc_message


class _CountingJudge(JudgeBackend):
    name = "counting"

    def __init__(self, *, cache_dir=None, fail_close: bool = False):
        super().__init__(cache_dir=cache_dir)
        self.calls = 0
        self.closed = False
        self.fail_close = fail_close

    def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        self.calls += 1
        self.usage.add(requests=1, cost_usd=0.01)
        out = {}
        for k, q in questions.items():
            opts = list(q.options.keys())
            if len(opts) == 2:
                a_txt = str(q.options[opts[0]])
                b_txt = str(q.options[opts[1]])
                p = 0.85 if len(a_txt) > len(b_txt) else (0.15 if len(a_txt) < len(b_txt) else 0.5)
                out[k] = {opts[0]: p, opts[1]: 1.0 - p}
            else:
                out[k] = {o: 1.0 / len(opts) for o in opts}
        return out

    def close(self) -> None:
        self.closed = True
        if self.fail_close:
            raise RuntimeError("close failure")


def test_budgeted_judge_allows_cache_only_replay_on_warm_inner_cache(tmp_path: Path):
    inner = _CountingJudge(cache_dir=tmp_path)
    items = ["a", "bb", "ccc"]
    # Warm the inner disk cache
    r1 = pairsort.sort(items, "Longer?", judge=inner, cache=False)
    assert r1.best == "ccc"
    calls_after_warm = inner.calls
    assert calls_after_warm > 0

    # Replay through BudgetedJudge with max_requests=0 and max_cost_usd=0.0 — must succeed with ZERO new calls!
    capped = BudgetedJudge(inner, max_requests=0, max_cost_usd=0.0)
    r2 = pairsort.sort(items, "Longer?", judge=capped, cache=False)
    assert r2.best == "ccc"
    assert inner.calls == calls_after_warm
    assert capped.usage.requests == 0
    assert capped.usage.cache_hits > 0

    # Cold item under max_requests=0 must still fail with BudgetExceededError
    with pytest.raises(BudgetExceededError):
        pairsort.sort(["x", "yyyy"], "Longer?", judge=capped, cache=False)


def test_corrupt_disk_cache_entries_are_ignored_and_recomputed(tmp_path: Path):
    j = _CountingJudge(cache_dir=tmp_path)
    q = Choice("Longer?", {"A": "short", "B": "much longer"})
    ck = j._cache_key("state", q)
    cache_path = j._cache_path(ck)
    assert cache_path is not None
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    # Corrupt entries: non-numeric value, missing option key, negative prob, bool value, all zeros
    for bad in (
        {"A": "not-a-number", "B": 0.5},
        {"A": 1.0},  # missing B
        {"A": -0.5, "B": 1.5},
        {"A": True, "B": False},
        {"A": 0.0, "B": 0.0},
    ):
        j._mem_cache.clear()
        cache_path.write_text(json.dumps(bad), encoding="utf-8")
        assert j._cache_get(ck, expected_options=q.options) is None

    # Now calling system_one recomputes cleanly and heals the cache
    ans = j.system_one("state", {"q0": q})
    assert j.calls == 1
    assert ans["q0"]["B"] > ans["q0"]["A"]
    # Next call hits healed cache
    ans2 = j.system_one("state", {"q0": q})
    assert j.calls == 1
    assert ans2["q0"]["B"] > ans2["q0"]["A"]


def test_openrouter_jev_strips_trailing_v1_env_url(monkeypatch):
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    j_dec = OpenRouterJevJudge(api_key="k", surface="decisions", cache_dir=None)
    assert f"{j_dec.base_url}{j_dec.path}" == "https://openrouter.ai/api/alpha/decisions"

    j_s1 = OpenRouterJevJudge(api_key="k", surface="systemone", cache_dir=None)
    assert f"{j_s1.base_url}{j_s1.path}" == "https://openrouter.ai/api/v1/systemone"


def test_jury_and_fallback_close_all_children_and_propagate_cancelled_error():
    j1 = _CountingJudge(fail_close=True)
    j2 = _CountingJudge(fail_close=False)
    jury = JuryJudge([j1, j2])
    with pytest.raises(RuntimeError, match="close failure"):
        jury.close()
    assert j1.closed and j2.closed

    f1 = _CountingJudge(fail_close=True)
    f2 = _CountingJudge(fail_close=False)
    fb = FallbackJudge(f1, f2)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="close failure"):
        fb.close()
    assert f1.closed and f2.closed

    # Async CancelledError in one member must NOT be swallowed even when min_judges=1
    class _CancelJudge(_CountingJudge):
        async def _aanswer(self, state, questions):
            raise asyncio.CancelledError()

    jury_cancel = JuryJudge([_CancelJudge(), _CountingJudge()], min_judges=1)
    q = {"q0": Choice("Pick", {"A": "one", "B": "two"})}
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(jury_cancel.asystem_one("s", q))


def test_mcp_tools_call_rejects_non_dict_arguments():
    resp = handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "pairsort_estimate", "arguments": ["not", "an", "object"]},
        }
    )
    assert resp is not None
    assert resp["error"]["code"] == -32602
    assert "arguments" in resp["error"]["message"]
