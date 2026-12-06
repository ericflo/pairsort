"""Cycle 15 tests: JevWireJudge cache scoping & envelopes, FallbackJudge post-switch unpack, JuryJudge budget/cache_hits, audit_judge."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

import pairsort
from pairsort.agreement import _finite
from pairsort.backends.base import BackendUnavailable, BudgetExceededError, Choice, JudgeBackend
from pairsort.backends.jev import JevWireJudge, TypeSafeJevJudge
from pairsort.backends.jury import JuryJudge
from pairsort.backends.openrouter import FallbackJudge, OpenRouterJevJudge
from pairsort.eval import audit_judge, format_audit


class _FakeLLM(JudgeBackend):
    """Non-shared pair backend recording every received (state, options) pair."""

    name = "fake-llm"
    prefers_shared_state = False

    def __init__(self, *, score_fn=None, cache_dir=None, max_requests: int | None = None):
        super().__init__(cache_dir=cache_dir, max_requests=max_requests)
        self.seen: list[tuple[object, dict[str, object]]] = []
        self._score_fn = score_fn

    def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        self.usage.add(requests=1)
        out = {}
        for k, q in questions.items():
            self.seen.append((state, dict(q.options)))
            opts = list(q.options.keys())
            if self._score_fn is not None:
                p = float(self._score_fn(q.instructions, str(q.options[opts[0]]), str(q.options[opts[1]])))
                out[k] = {opts[0]: p, opts[1]: 1.0 - p}
            else:
                out[k] = {o: 1.0 / len(opts) for o in opts}
        return out


class _AlwaysDownJev(OpenRouterJevJudge):
    def __init__(self):
        super().__init__(api_key=None)

    def available(self) -> bool:
        return False


def test_jev_wire_cache_scoping_and_envelopes(tmp_path):
    s1 = JevWireJudge("http://127.0.0.1:8001", model="jev-latest", cache_dir=tmp_path)
    s2 = JevWireJudge("http://127.0.0.1:8002", model="jev-latest", cache_dir=tmp_path)
    assert s1.cache_id != s2.cache_id
    assert "8001" in s1.cache_id and "8002" in s2.cache_id

    # Hosted Jev surfaces still share model-scoped cache_id.
    ts = TypeSafeJevJudge(model="typesafe/jev-1.13", api_key="k")
    orr = OpenRouterJevJudge(model="typesafe/jev-1.13", api_key="k")
    assert ts.cache_id == orr.cache_id == "jev-wire:typesafe/jev-1.13"

    # Envelopes: "decisions" and "results" both parse cleanly; missing key surfaces server error detail.
    qs = {"q1": Choice("Which?", {"A": "x", "B": "y"})}
    out_dec = s1._record_and_parse({"decisions": {"q1": {"A": 0.8, "B": 0.2}}}, qs)
    assert out_dec["q1"]["A"] == pytest.approx(0.8)
    out_res = s1._record_and_parse({"results": {"q1": {"probabilities": {"A": 0.3, "B": 0.7}}}}, qs)
    assert out_res["q1"]["B"] == pytest.approx(0.7)

    with pytest.raises(RuntimeError, match="missing answer for question 'q1'.*rate limit"):
        s1._record_and_parse({"answers": {}, "errors": {"q1": "rate limit"}}, qs)


def test_fallback_judge_unpacks_shared_state_even_when_already_on_fallback():
    primary = _AlwaysDownJev()
    fb = _FakeLLM()
    fj = FallbackJudge(primary, fb)
    assert fj.active is fb

    shared_state = {"objective": "Pick best", "items": {"P1": "Alpha text", "P2": "Beta text"}}
    q = Choice("Which?", {"A": "the item at `items.P1`", "B": "the item at `items.P2`"})

    fj.system_one(shared_state, {"k1": q})
    fj.system_one_many([(shared_state, {"k2": q}), (shared_state, {"k3": q})])
    asyncio.run(fj.asystem_one(shared_state, {"k4": q}))
    asyncio.run(fj.asystem_one_many([(shared_state, {"k5": q}), (shared_state, {"k6": q})]))

    assert len(fb.seen) == 6
    for st, opts in fb.seen:
        assert st == "Pick best"
        assert opts["A"] == "[P1] Alpha text"
        assert opts["B"] == "[P2] Beta text"


def test_jury_propagates_budget_error_and_syncs_cache_hits(tmp_path):
    # Even with min_judges=1, a member's BudgetExceededError must NOT be silently swallowed.
    m1 = _FakeLLM(max_requests=0)
    m2 = _FakeLLM()
    jury = JuryJudge([m1, m2], min_judges=1)
    q = {"q": Choice("Which?", {"A": "a", "B": "b"})}
    with pytest.raises(BudgetExceededError):
        jury.system_one("s", q)
    with pytest.raises(BudgetExceededError):
        asyncio.run(jury.asystem_one("s", q))

    # Member cache hits fold into jury usage.
    c1 = _FakeLLM(cache_dir=tmp_path)
    c1.system_one("s", q)  # warm member cache
    c2 = _FakeLLM(cache_dir=tmp_path)
    j_cached = JuryJudge([c1, c2])
    j_cached.system_one("s", q)
    assert j_cached.usage.as_dict()["cache_hits"] >= 1


def test_audit_judge_pass_bias_overconfident_and_custom():
    # 1) Well-calibrated accurate judge -> PASS
    rank_map = {"O(log n)": 3.0, "splits the list": 2.0, "number two": 1.0, "O(n^2)": 0.0}

    def _good_score(q, a, b):
        sa = next((v for k, v in rank_map.items() if k in a), 0.0)
        sb = next((v for k, v in rank_map.items() if k in b), 0.0)
        return float(1.0 / (1.0 + np.exp(-1.2 * (sa - sb))))

    rep_good = audit_judge(_FakeLLM(score_fn=_good_score))
    assert rep_good["verdict"] == "pass"
    assert rep_good["kendall_tau"] == pytest.approx(1.0)
    assert rep_good["pairwise_accuracy"] == pytest.approx(1.0)
    assert rep_good["position_bias"]["order_flip_rate"] == pytest.approx(0.0)
    assert rep_good["warnings"] == []
    json.dumps(rep_good, allow_nan=False)  # strict RFC-8259
    txt = format_audit(rep_good)
    assert "[PASS]" in txt and "Kendall tau=1.000" in txt

    # 2) Heavily position-biased judge (always favors slot A with p=0.90) -> FAIL with flip warning
    rep_biased = audit_judge(_FakeLLM(score_fn=lambda q, a, b: 0.90))
    assert rep_biased["verdict"] == "fail"
    assert rep_biased["position_bias"]["order_flip_rate"] == pytest.approx(1.0)
    assert any("order-flip" in w.lower() or "position bias" in w.lower() for w in rep_biased["warnings"])

    # 3) Accurate but overconfident hard-argmax judge (0.999 / 0.001) -> WARN about calibration
    def _hard_score(q, a, b):
        sa = next((v for k, v in rank_map.items() if k in a), 0.0)
        sb = next((v for k, v in rank_map.items() if k in b), 0.0)
        return 0.999 if sa > sb else 0.001

    rep_hard = audit_judge(_FakeLLM(score_fn=_hard_score))
    assert rep_hard["verdict"] == "warn"
    assert rep_hard["confidence"]["extreme_rate"] == pytest.approx(1.0)
    assert any("calibrate" in w.lower() for w in rep_hard["warnings"])

    # 4) Custom items without truth still run cleanly and return strict JSON
    rep_custom = pairsort.audit_judge(
        _FakeLLM(score_fn=lambda q, a, b: 0.7 if len(a) > len(b) else 0.3),
        items=["tiny", "medium text", "a substantially longer explanation"],
        question="Which is longer?",
    )
    assert rep_custom["n_items"] == 3 and rep_custom["n_pairs"] == 3
    assert rep_custom["kendall_tau"] is None
    json.dumps(rep_custom, allow_nan=False)


def test_agreement_finite_sanitizes_numpy_and_nan():
    raw = {"a": np.float64(float("nan")), "b": np.int64(3), "c": np.bool_(True), "d": [float("inf"), 1.5]}
    clean = _finite(raw)
    assert clean == {"a": None, "b": 3, "c": True, "d": [None, 1.5]}
    json.dumps(clean, allow_nan=False)
