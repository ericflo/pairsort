"""Cycle 99 regression tests: sync fail-fast thread-pool cancellation, Usage boolean guard,
SortResult.merge() config parity, compare_with/win_prob/to_dataframe guards, and strict from_dict()."""

from __future__ import annotations

import threading
import time

import pytest

import pairsort
from pairsort.backends.base import BudgetExceededError, Choice, JudgeBackend, Usage
from pairsort.backends.mock import SyntheticJudge
from pairsort.result import Item, SortResult


class _StragglerFailJudge(JudgeBackend):
    name = "straggler-fail"
    max_questions_per_request = 1
    max_concurrency = 2

    def __init__(self, *, fail_exc: type[Exception] = RuntimeError) -> None:
        super().__init__(cache_dir=None)
        self.fail_exc = fail_exc
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        k = next(iter(questions))
        with self._lock:
            self.calls.append(k)
        if k == "q0":
            time.sleep(0.20)
        elif k == "q1":
            time.sleep(0.01)
            raise self.fail_exc("fast fail on q1")
        else:
            time.sleep(0.02)
        return {k: {opt: 0.5 for opt in q.options} for k, q in questions.items()}


def test_sync_system_one_and_system_one_many_cancel_queued_work_on_fast_failure() -> None:
    """When q0 is a slow straggler and q1 fails fast, queued q2..q11 must be cancelled instead of running."""
    j1 = _StragglerFailJudge(fail_exc=BudgetExceededError)
    qs = {f"q{i}": Choice(f"pick {i}", {"A": "a", "B": "b"}) for i in range(12)}
    with pytest.raises(BudgetExceededError, match="fast fail on q1"):
        j1.system_one("shared", qs)
    assert len(j1.calls) <= 3, f"expected fail-fast cancellation, ran {len(j1.calls)}/12: {j1.calls}"

    j2 = _StragglerFailJudge(fail_exc=RuntimeError)
    reqs = [(f"s{i}", {f"q{i}": Choice(f"pick {i}", {"A": "a", "B": "b"})}) for i in range(12)]
    with pytest.raises(RuntimeError, match="fast fail on q1"):
        j2.system_one_many(reqs)
    assert len(j2.calls) <= 3, f"expected fail-fast cancellation, ran {len(j2.calls)}/12: {j2.calls}"

    # Verify ordering preservation on success.
    class _OrderJudge(JudgeBackend):
        name = "order"
        max_questions_per_request = 1
        max_concurrency = 4

        def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
            k = next(iter(questions))
            idx = int(k[1:])
            time.sleep(0.005 * (5 - idx))
            p = 0.1 + 0.15 * idx
            return {k: {"A": p, "B": 1.0 - p}}

    jo = _OrderJudge(cache_dir=None)
    reqs_ok = [(f"s{i}", {f"q{i}": Choice(f"pick {i}", {"A": "a", "B": "b"})}) for i in range(6)]
    out_ok = jo.system_one_many(reqs_ok)
    for i, res in enumerate(out_ok):
        assert res[f"q{i}"]["A"] == pytest.approx(0.1 + 0.15 * i, abs=1e-5)


def test_usage_add_ignores_boolean_values() -> None:
    u = Usage()
    u.add(requests=True, questions=True, cost_usd=True, input_tokens=True)
    assert u.as_dict() == {
        "requests": 0,
        "questions": 0,
        "cache_hits": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
    }


def test_merge_updates_config_delta_and_fusion_and_compare_with_validates_type() -> None:
    items_a = [Item(f"a{i}", f"item a{i}") for i in range(8)]
    items_b = [Item(f"b{i}", f"item b{i}") for i in range(8)]
    judge = SyntheticJudge(
        {f"a{i}": {"q": float(i)} for i in range(8)} | {f"b{i}": {"q": float(i)} for i in range(8)},
        seed=1,
    )

    res_a = pairsort.sort(items_a, {"q": "Which is better?"}, judge=judge, fusion="linear+meta", budget=16)
    res_b = pairsort.sort(items_b, {"q": "Which is better?"}, judge=judge, budget=16)
    assert res_a.config["delta"] == pytest.approx(0.02)
    assert res_a.config["fusion"] == "linear+meta"

    merged = res_a.merge(res_b)
    # Merged K=16 -> _effective_delta(None, 16) = 0.2 / 16 = 0.0125, fusion="linear"
    assert merged.config["delta"] == pytest.approx(0.2 / 16)
    assert merged.config["fusion"] == "linear"
    assert merged.fused.method == "linear"

    # compare_with must reject non-SortResult inputs cleanly with TypeError
    with pytest.raises(TypeError, match="expected SortResult"):
        res_a.compare_with(res_b.to_dict())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="expected SortResult"):
        res_a.compare_with(None)  # type: ignore[arg-type]

    # Strict bool/str guards on win_prob, to_records, to_dataframe
    with pytest.raises(ValueError, match="ci must be a boolean"):
        res_a.win_prob("a0", "a1", ci="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="include_ci must be a boolean"):
        res_a.to_records(include_ci="no")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="library must be"):
        res_a.to_dataframe(library=None)  # type: ignore[arg-type]


def test_from_dict_rejects_blank_ids_dims_bool_matrices_and_negative_counts() -> None:
    base_items = [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}]
    # None / blank / bool item ids or malformed text
    for bad_item in [
        {"id": None, "text": "A"},
        {"id": "   ", "text": "A"},
        {"id": True, "text": "A"},
        {"id": "a", "text": None},
        {"id": "a", "text": {"nested": 1}},
    ]:
        with pytest.raises(ValueError):
            SortResult.from_dict({"items": [bad_item], "dimensions": ["q"]})

    # Non-string / blank dimension names
    for bad_dim in [None, "", "  ", 123, True]:
        with pytest.raises(ValueError, match="dimensions"):
            SortResult.from_dict({"items": base_items, "dimensions": [bad_dim]})

    # Boolean pairwise matrix entries
    with pytest.raises(ValueError, match="not booleans"):
        SortResult.from_dict({
            "items": base_items,
            "dimensions": ["q"],
            "pairwise": {"q": [[False, True], [False, False]]},
        })

    # Boolean pairwise_counts entries
    with pytest.raises(ValueError, match="not booleans"):
        SortResult.from_dict({
            "items": base_items,
            "dimensions": ["q"],
            "pairwise": {"q": [[None, 0.8], [0.2, None]]},
            "pairwise_counts": {"q": [[False, True], [True, False]]},
        })

    # Negative or infinite pairwise_counts
    with pytest.raises(ValueError, match="finite and >= 0"):
        SortResult.from_dict({
            "items": base_items,
            "dimensions": ["q"],
            "pairwise": {"q": [[None, 0.8], [0.2, None]]},
            "pairwise_counts": {"q": [[0.0, -2.0], [-2.0, 0.0]]},
        })
