"""Cycle 144 tests: OPENROUTER_BASE_URL normalization, partial-jury resource cleanup,
BudgetedJudge(JuryJudge, max_requests=0) member-cache replay, and None/non-numeric ValueError parity."""

from __future__ import annotations

import pytest

from pairsort import PairwiseMatrix, as_judge, make_backend
from pairsort.backends import Choice, JudgeBackend, JuryJudge, OpenRouterJevJudge, OpenRouterJudge
from pairsort.backends.base import BudgetedJudge
from pairsort.metrics import rbo
from pairsort.pairwise import clip
from pairsort.serve import handle_decisions, handle_systemone


def test_openrouter_base_url_normalization_and_suffix_rejection(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://proxy.example.com/api/v1/chat/completions")
    jev = OpenRouterJevJudge()
    llm = OpenRouterJudge()
    try:
        assert jev.base_url == "https://proxy.example.com/api"
        assert jev.path == "/alpha/decisions"
        assert llm.base_url == "https://proxy.example.com/api/v1/chat/completions"
    finally:
        jev.close()
        llm.close()

    for bad_url in ("/v1", "/chat/completions", "proxy-no-scheme.local/api"):
        monkeypatch.setenv("OPENROUTER_BASE_URL", bad_url)
        with pytest.raises(ValueError, match="OPENROUTER_BASE_URL"):
            OpenRouterJevJudge()
        with pytest.raises(ValueError, match="OPENROUTER_BASE_URL"):
            OpenRouterJudge()


def test_jury_partial_construction_closes_members_and_budgeted_member_cache_replay(tmp_path, monkeypatch) -> None:
    closed: list[str] = []

    class _TrackedJudge(JudgeBackend):
        def __init__(self, label: str, p_a: float = 0.7, cache_dir=None):
            super().__init__(cache_dir=cache_dir)
            self.name = label
            self._p_a = p_a
            self.calls = 0

        def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
            self.calls += 1
            self.usage.add(requests=1)
            return {k: {"A": self._p_a, "B": 1.0 - self._p_a} for k in questions}

        def close(self) -> None:
            closed.append(self.name)

    orig_make = make_backend

    def _patched_make(spec: str = "openrouter", *args, **kwargs):
        if spec == "tracked1":
            return _TrackedJudge("tracked1")
        return orig_make(spec, *args, **kwargs)

    monkeypatch.setattr("pairsort.backends.make_backend", _patched_make)
    monkeypatch.setattr("pairsort.api.make_backend", _patched_make)

    # 1. make_backend("jury:tracked1+nonexistent_xyz") closes tracked1 before raising ValueError.
    closed.clear()
    with pytest.raises(ValueError, match="unknown backend"):
        orig_make("jury:tracked1+nonexistent_xyz")
    assert closed == ["tracked1"]

    # 2. as_judge([caller_backend, "tracked1", "nonexistent_xyz"]) closes owned "tracked1" but NOT caller_backend.
    closed.clear()
    caller = _TrackedJudge("caller_owned")
    with pytest.raises(ValueError, match="unknown backend"):
        as_judge([caller, "tracked1", "nonexistent_xyz"], cache=False)
    assert closed == ["tracked1"]

    # 3. BudgetedJudge(JuryJudge([j1, j2], cache_dir=None), max_requests=0) replays from member caches.
    j1 = _TrackedJudge("m1", p_a=0.8, cache_dir=tmp_path)
    j2 = _TrackedJudge("m2", p_a=0.6, cache_dir=tmp_path)
    q = Choice("Which?", {"A": "alpha", "B": "beta"})
    j1.system_one("ctx", {"q": q})
    j2.system_one("ctx", {"q": q})
    assert j1.calls == 1 and j2.calls == 1

    jury = JuryJudge([j1, j2], cache_dir=None)
    budgeted = BudgetedJudge(jury, max_requests=0)
    ans = budgeted.system_one("ctx", {"q": q})
    assert j1.calls == 1 and j2.calls == 1
    assert budgeted.usage.as_dict()["requests"] == 0
    assert budgeted.usage.as_dict()["cache_hits"] == 1
    assert 0.65 < ans["q"]["A"] < 0.78


def test_jury_base_pairwise_metrics_serve_none_and_non_numeric_value_errors() -> None:
    class _StubJudge(JudgeBackend):
        name = "stub"
        mean_label_mass = "not-a-float"  # type: ignore[assignment]

        def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
            return {k: {o: 1.0 / len(q.options) for o in q.options} for k, q in questions.items()}

    s = _StubJudge(cache_dir=None)
    with pytest.raises(ValueError, match="weights"):
        JuryJudge([s, s], weights="12")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="temperatures"):
        JuryJudge([s, s], temperatures="12")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="temperatures"):
        JuryJudge([s, s], temperatures=[1.0, None])  # type: ignore[list-item]

    jury = JuryJudge([s], cache_dir=None)
    assert jury.mean_label_mass is None
    r1 = handle_systemone(s, {"state": "x", "questions": {"q": {"type": "choice", "criteria": ["A", "B"]}}})
    r2 = handle_decisions(s, {"input": "x", "questions": {"q": {"type": "choice", "criteria": ["A", "B"]}}})
    assert "diagnostics" not in r1 and "diagnostics" not in r2

    with pytest.raises(ValueError, match="max_cost_usd"):
        _StubJudge(max_cost_usd=[1.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_requests"):
        _StubJudge(max_requests=[1])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_cost_usd"):
        make_backend("openai", max_cost_usd=[1.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_requests"):
        make_backend("openai", max_requests=[1])  # type: ignore[arg-type]

    pm = PairwiseMatrix(3)
    with pytest.raises(ValueError, match="eps"):
        clip(0.5, eps=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="p_ij"):
        pm.add(0, 1, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight"):
        pm.add(0, 1, 0.5, weight=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="q_ij"):
        pm.add_both_orders(0, 1, None, 0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight"):
        pm.add_choice([0, 1], [0.6, 0.4], weight=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight"):
        pm.add_ranking([0, 1], weight=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight"):
        pm.merge(pm, weight=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="persistence p"):
        rbo(["a", "b"], ["a", "b"], p=None)  # type: ignore[arg-type]
