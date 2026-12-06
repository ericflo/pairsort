"""Cycle 101 regression tests: O(1) bounded diagnostic tracking, component-bridging active insertion,
JevWireJudge cached-token pricing & input validation, and VLLMJudge max_requests=0 cache-only replay."""

from __future__ import annotations

import asyncio
import json

import httpx
import numpy as np
import pytest

from pairsort.backends.base import BudgetExceededError, Choice, JudgeBackend
from pairsort.backends.jev import JevWireJudge, VLLMJudge
from pairsort.backends.jury import JuryJudge
from pairsort.backends.open_models import InProcessSystemOne
from pairsort.couple import bradley_terry
from pairsort.pairwise import PairwiseMatrix
from pairsort.sorter import PairSorter


def test_o1_label_mass_and_bounded_jury_disagreement_counters() -> None:
    # _HTTPJudgeBase running counters reject booleans and compute exact mean in O(1)
    j = JevWireJudge("http://127.0.0.1:8000", model="m", cache_dir=None)
    assert j.mean_label_mass is None
    j._record_label_mass(True)  # type: ignore[arg-type]
    assert j.mean_label_mass is None
    j._record_label_mass(0.8)
    j._record_label_mass(1.0)
    assert j.mean_label_mass == pytest.approx(0.9)
    assert not hasattr(j, "_label_masses")

    # InProcessSystemOne running counters
    ip = InProcessSystemOne(
        lambda s, qs: {
            "diagnostics": {"label_mass": 0.92},
            "answers": {k: {"probabilities": {o: 0.5 for o in q["criteria"]}} for k, q in qs.items()},
        },
        name="inproc",
    )
    ip.system_one("s", {"q": Choice("?", {"A": "a", "B": "b"})})
    assert ip.mean_label_mass == pytest.approx(0.92)
    assert not hasattr(ip, "_label_masses")

    # JuryJudge bounded deque + exact running sum/max/count
    class _FixedJudge(JudgeBackend):
        def __init__(self, name: str, p: float) -> None:
            super().__init__(cache_dir=None)
            self.name = name
            self.p = p

        def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
            return {k: {"A": self.p, "B": 1.0 - self.p} for k in questions}

    jury = JuryJudge([_FixedJudge("j1", 0.9), _FixedJudge("j2", 0.1)], cache_dir=None)
    jury.system_one("s", {"q1": Choice("1?", {"A": "a", "B": "b"}), "q2": Choice("2?", {"A": "a", "B": "b"})})
    ds = jury.disagreement_summary()
    assert ds["n_questions"] == 2
    assert ds["mean_jsd"] is not None and ds["mean_jsd"] > 0.4
    assert jury._disagreements.maxlen == 65536


def test_insert_active_pairs_bridges_unlinked_components_and_validates_result_type() -> None:
    # Existing 3-item connected board (0,1,2) + 2 brand-new unlinked items (3, 4) with prior=0.0
    # Under prior=0.0, items 3 and 4 sit in separate components with finite 0.0 covariance!
    m = PairwiseMatrix(5)
    m.add(0, 1, 0.8)
    m.add(1, 2, 0.7)
    m.add(0, 2, 0.9)
    coupled = bradley_terry(m, prior=0.0, compute_cov=True)
    assert coupled.cov is not None
    assert coupled.component_ids is not None
    assert len(set(coupled.component_ids.tolist())) == 3

    sorter = PairSorter(lambda q, a, b: 0.5, ["q"])
    picks = sorter._insert_active_pairs(coupled, asked={(0, 1), (1, 2), (0, 2)}, k0=3, k=5, n_pick=2)
    assert len(picks) == 2
    # Both unlinked new items (3 and 4) must be bridged in 2 picks!
    touched_new = {b for _, b in picks} | {a for a, _ in picks if a >= 3}
    assert 3 in touched_new and 4 in touched_new

    # _prepare_insert rejects non-SortResult cleanly with TypeError
    with pytest.raises(TypeError, match="expected SortResult"):
        sorter.insert({"not": "a SortResult"}, ["new item"])  # type: ignore[arg-type]


def test_jev_wire_cached_token_pricing_question_id_alias_and_vllm_zero_request_cache_replay(tmp_path) -> None:
    # Input validation on JevWireJudge
    with pytest.raises(ValueError, match="base_url"):
        JevWireJudge("   ", model="m")
    with pytest.raises(ValueError, match="model"):
        JevWireJudge("http://127.0.0.1:8000", model="   ")

    # JevWireJudge caller pricing respects cached_tokens + list response recognizes question_id
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "decisions": [{"question_id": "q1", "probabilities": {"A": 0.8, "B": 0.2}}],
                "usage": {
                    "input_tokens": 1_000_000,
                    "output_tokens": 0,
                    "prompt_tokens_details": {"cached_tokens": 900_000},
                },
            },
        )

    j = JevWireJudge("http://127.0.0.1:8000", model="m", pricing=(1.0, 2.0), cache_dir=None)
    j._client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        out = j.system_one("s", {"q1": Choice("?", {"A": "a", "B": "b"})})
        assert out["q1"]["A"] == pytest.approx(0.8, abs=1e-4)
        # 100k uncached * $1/M + 900k cached * $0.1/M = $0.10 + $0.09 = $0.19 (not $1.00!)
        assert j.usage.cost_usd == pytest.approx(0.19, abs=1e-6)
    finally:
        j.close()

    # VLLMJudge(protocol="auto", max_requests=0) replays a previously cached "decisions" run offline (sync + async)
    cache_dir = tmp_path / "vllm_cache"
    vj_live = VLLMJudge(model="d3", base_url="http://127.0.0.1:8000", cache_dir=cache_dir)

    def vllm_dec_only(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/systemone":
            return httpx.Response(404, json={"detail": "Not Found"})
        if request.url.path == "/v1/decisions":
            return httpx.Response(200, json={"answers": {"q": {"probabilities": {"A": 0.77, "B": 0.23}}}})
        return httpx.Response(404, json={"detail": "Not Found"})

    transport = httpx.MockTransport(vllm_dec_only)
    vj_live._sys1._client = httpx.Client(transport=transport)
    vj_live._dec._client = httpx.Client(transport=transport)
    try:
        res_live = vj_live.system_one("state", {"q": Choice("Which?", {"A": "a", "B": "b"})})
        assert vj_live.active_protocol == "decisions"
        assert res_live["q"]["A"] == pytest.approx(0.77, abs=1e-4)
    finally:
        vj_live.close()

    # Fresh VLLMJudge(protocol="auto", max_requests=0) must replay from "decisions" cache with 0 network calls!
    vj_replay = VLLMJudge(model="d3", base_url="http://127.0.0.1:8000", cache_dir=cache_dir, max_requests=0)
    res_replay = vj_replay.system_one("state", {"q": Choice("Which?", {"A": "a", "B": "b"})})
    assert vj_replay.active_protocol == "decisions"
    assert res_replay["q"]["A"] == pytest.approx(0.77, abs=1e-4)
    assert vj_replay.usage.requests == 0

    # Async parity + cache miss raises BudgetExceededError
    async def _check_async() -> None:
        vj_a = VLLMJudge(model="d3", base_url="http://127.0.0.1:8000", cache_dir=cache_dir, max_requests=0)
        res_a = await vj_a.asystem_one("state", {"q": Choice("Which?", {"A": "a", "B": "b"})})
        assert vj_a.active_protocol == "decisions"
        assert res_a["q"]["A"] == pytest.approx(0.77, abs=1e-4)

        vj_miss = VLLMJudge(model="d3", base_url="http://127.0.0.1:8000", cache_dir=cache_dir, max_requests=0)
        with pytest.raises(BudgetExceededError):
            await vj_miss.asystem_one("uncached-state", {"q": Choice("Other?", {"A": "a", "B": "b"})})

    asyncio.run(_check_async())
