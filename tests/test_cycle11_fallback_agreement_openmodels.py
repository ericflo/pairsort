"""Cycle 11 tests: FallbackJudge mid-batch fallback & usage rollover, open_models hardening, coupling_agreement, agent tiers/top2."""

from __future__ import annotations

import asyncio
import sys
import types

import httpx
import numpy as np
import pytest

import pairsort
from pairsort import BackendUnavailable, BudgetExceededError, Choice, Dimension, Item, JudgeBackend, PairSorter
from pairsort.backends.open_models import InProcessSystemOne, fetch_decision_index, hf_systemone_judge
from pairsort.backends.openrouter import FallbackJudge
from pairsort.cli import main as cli_main
from pairsort.tools import dispatch_tool


def test_fallback_judge_mid_batch_fallback_and_non_negative_usage_sync_and_async(tmp_path):
    class PrimaryPartialCache(JudgeBackend):
        name = "primary-jev"
        prefers_shared_state = True
        max_questions_per_request = 64

        def _answer(self, state, questions):
            raise BackendUnavailable("provider disabled mid-batch")

    class FallbackPair(JudgeBackend):
        name = "fallback-llm"
        prefers_shared_state = False

        def _answer(self, state, questions):
            self.usage.add(requests=1, input_tokens=50)
            return {k: {"A": 0.75, "B": 0.25} for k in questions}

    shared_state = {"objective": "pick best", "items": {"i1": "one", "i2": "two", "i3": "three"}}
    q0 = {"p0": Choice("Which?", {"A": "the item at `items.i1`", "B": "the item at `items.i2`"})}
    q1 = {"p1": Choice("Which?", {"A": "the item at `items.i2`", "B": "the item at `items.i3`"})}
    q2 = {"p2": Choice("Which?", {"A": "the item at `items.i1`", "B": "the item at `items.i3`"})}

    # Pre-seed q0 into primary's cache so req[0] succeeds on primary (cache_hits=1) and req[1] triggers mid-batch fallback!
    p_sync = PrimaryPartialCache(cache_dir=tmp_path / "c1")
    ck0 = p_sync._cache_key(shared_state, q0["p0"])
    p_sync._cache_put(ck0, {"A": 0.9, "B": 0.1})

    f_sync = FallbackPair(cache_dir=tmp_path / "f1")
    warns = []
    fb = FallbackJudge(p_sync, f_sync, warn=warns.append)
    u_before = fb.usage.as_dict()
    res = fb.system_one_many([(shared_state, q0), (shared_state, q1), (shared_state, q2)])
    u_after = fb.usage.as_dict()

    assert len(res) == 3
    assert res[0]["p0"]["A"] == pytest.approx(0.9)
    assert res[1]["p1"]["A"] == pytest.approx(0.75)
    assert res[2]["p2"]["A"] == pytest.approx(0.75)
    assert len(warns) == 1
    assert fb.active is f_sync
    # Monotonic rollover: delta usage must be non-negative even after primary had cache_hits before falling back!
    assert (u_after["cache_hits"] - u_before["cache_hits"]) >= 1
    assert (u_after["requests"] - u_before["requests"]) >= 2

    # Same mid-batch test for async asystem_one_many
    p_async = PrimaryPartialCache(cache_dir=tmp_path / "c2")
    p_async._cache_put(p_async._cache_key(shared_state, q0["p0"]), {"A": 0.85, "B": 0.15})
    f_async = FallbackPair(cache_dir=tmp_path / "f2")
    fb_a = FallbackJudge(p_async, f_async)
    ares = asyncio.run(fb_a.asystem_one_many([(shared_state, q0), (shared_state, q1), (shared_state, q2)]))
    assert len(ares) == 3
    assert ares[0]["p0"]["A"] == pytest.approx(0.85)
    assert ares[1]["p1"]["A"] == pytest.approx(0.75)
    assert fb_a.usage.cache_hits >= 1 and fb_a.usage.requests >= 2


def test_open_models_eval_mode_offline_leaderboard_error_and_inprocess_budget(monkeypatch):
    # 1. hf_systemone_judge calls model.eval()
    eval_called = []

    class FakeModel:
        def eval(self):
            eval_called.append(True)
            return self

        def system_one(self, state, questions):
            return {"answers": {k: {"A": 0.8, "B": 0.2} for k in questions}}

    fake_tf = types.ModuleType("transformers")
    fake_am = types.SimpleNamespace(from_pretrained=lambda repo, **kw: FakeModel())
    fake_tf.AutoModel = fake_am
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    j = hf_systemone_judge("vllm-sr/d3-ultra", cache_dir=None)
    assert eval_called == [True]
    ans = j.system_one("s", {"q": Choice("?", {"A": "1", "B": "2"})})
    assert ans["q"]["A"] == pytest.approx(0.8)

    # 2. InProcessSystemOne forwards budget kwargs
    limited = InProcessSystemOne(lambda s, q: {k: {"A": 0.6, "B": 0.4} for k in q}, "test", max_requests=1)
    limited.system_one("s", {"q1": Choice("?", {"A": "1", "B": "2"})})
    with pytest.raises(BudgetExceededError):
        limited.system_one("s", {"q2": Choice("?", {"A": "3", "B": "4"})})

    # 3. fetch_decision_index wraps network errors cleanly into BackendUnavailable (CLI exit code 2)
    def fail_get(*a, **kw):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr("pairsort.backends.open_models.httpx.get", fail_get)
    with pytest.raises(BackendUnavailable, match="failed to fetch Jev Decision Index"):
        fetch_decision_index(limit=5)
    assert cli_main(["backends", "--leaderboard"]) == 2


def test_coupling_agreement_in_diagnostics_and_tools_tiers_top2():
    # Transitive clean ranking -> coupling_agreement == 1.0
    items = [Item(f"n{i}", f"val={i}") for i in range(6)]
    clean = pairsort.sort(
        items,
        "Which is larger?",
        judge=lambda q, a, b: 0.9 if int(a.split("=")[1]) > int(b.split("=")[1]) else 0.1,
    )
    diag = clean.diagnostics()
    assert diag["coupling_agreement"]["larger"] == pytest.approx(1.0)
    assert "coupling agreement:" in clean.explain_text()

    # Pure rock-paper-scissors 3-cycle -> at least 1 of 3 pairs disagrees with any linear order (agreement <= 2/3)
    def rps(q, a, b):
        beats = {("rock", "scissors"), ("scissors", "paper"), ("paper", "rock")}
        if (a, b) in beats:
            return 0.9
        if (b, a) in beats:
            return 0.1
        return 0.5

    r_cyc = pairsort.sort(["rock", "paper", "scissors"], "Which wins?", judge=rps)
    ag = r_cyc.diagnostics()["coupling_agreement"]["wins"]
    assert ag is not None and ag <= 0.7

    # Agent tool output surfaces top2 and tiers_95 directly
    out = dispatch_tool(
        "pairsort_sort",
        {"items": [f"val={i}" for i in range(6)], "questions": "Which is larger?"},
        default_judge=lambda q, a, b: 0.9 if int(a.split("=")[1]) > int(b.split("=")[1]) else 0.1,
    )
    assert out["top2"]["first"] == "item6"
    assert isinstance(out["tiers_95"], list) and len(out["tiers_95"]) >= 1
