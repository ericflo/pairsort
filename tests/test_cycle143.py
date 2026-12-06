"""Cycle 143 tests: FunctionJudge bracket preservation & shared-state dereferencing, as_items bytes guard,
sort_dataframe float32 NaN handling, insert null dimension_specs, Sorter/estimate normalization, and serve null/duplicate guards."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

import pairsort
from pairsort.api import FunctionJudge, as_items, estimate
from pairsort.backends.base import Choice, JudgeBackend
from pairsort.serve import handle_decisions, handle_systemone


def test_function_judge_preserves_brackets_in_compare_and_resolves_shared_state_mode() -> None:
    seen_cmp: list[tuple[str, str]] = []

    def spy_cmp(q: str, a: str, b: str) -> float:
        seen_cmp.append((a, b))
        return 0.8 if a.startswith("[WIP]") else 0.2

    p = pairsort.compare("[WIP] Fix login", "[RFC] Add cache", "Which is urgent?", judge=spy_cmp)
    assert p == pytest.approx(0.8)
    assert seen_cmp == [("[WIP] Fix login", "[RFC] Add cache"), ("[RFC] Add cache", "[WIP] Fix login")]

    seen_acmp: list[tuple[str, str]] = []

    async def aspy_cmp(q: str, a: str, b: str) -> float:
        seen_acmp.append((a, b))
        return 0.7 if a.startswith("[P0]") else 0.3

    pa = asyncio.run(pairsort.acompare("[P0] Outage", "[P2] Typo", "Which is urgent?", judge=aspy_cmp))
    assert pa == pytest.approx(0.7)
    assert seen_acmp == [("[P0] Outage", "[P2] Typo"), ("[P2] Typo", "[P0] Outage")]

    # state_mode="shared" resolves "the item at `items.<id>`" to actual item text for FunctionJudge.
    seen_shared: list[tuple[str, str]] = []

    def spy_len(q: str, a: str, b: str) -> float:
        seen_shared.append((a, b))
        return 0.9 if len(a) > len(b) else 0.1

    res_shared = pairsort.sort(["x", "yyyy", "zz"], "Which is longer?", judge=spy_len, state_mode="shared")
    assert res_shared.best == "yyyy"
    assert all("the item at" not in a and "the item at" not in b for a, b in seen_shared)
    assert any("yyyy" in (a, b) for a, b in seen_shared)

    # state_mode="pair" strips ONLY PairSorter's synthetic [item1] prefix, preserving user's [2026] tag.
    seen_pair: list[tuple[str, str]] = []

    def spy_pair(q: str, a: str, b: str) -> float:
        seen_pair.append((a, b))
        return 0.8 if "[2026]" in a else 0.2

    res_pair = pairsort.sort(["[2026] Alpha", "[2025] Beta"], "Which is newer?", judge=spy_pair, state_mode="pair")
    assert res_pair.best == "[2026] Alpha"
    assert ("[2026] Alpha", "[2025] Beta") in seen_pair


def test_as_items_rejects_bytes_sort_dataframe_float32_nan_and_insert_null_specs() -> None:
    with pytest.raises(TypeError, match="not bytes"):
        as_items(b"abc")
    with pytest.raises(TypeError, match="not bytes"):
        as_items(bytearray(b"abc"))

    # sort_dataframe treats np.float32('nan') as missing ("") rather than literal "nan".
    seen_df: list[tuple[str, str]] = []
    rows = [{"id": "a", "txt": np.float32("nan")}, {"id": "b", "txt": "concrete content"}]
    pairsort.sort_dataframe(
        rows,
        "Which is richer?",
        text_col="txt",
        id_col="id",
        judge=lambda q, a, b: (seen_df.append((a, b)), 0.8 if len(a) > len(b) else 0.2)[1],
    )
    assert ("", "concrete content") in seen_df
    assert all("nan" not in a and "nan" not in b for a, b in seen_df)

    # insert() handles null guidance and null weight in saved dimension_specs without "None" or TypeError.
    res = pairsort.sort(["a", "bbb"], {"clarity": "Which is clearer?"}, judge=lambda q, a, b: 0.8 if len(a) > len(b) else 0.2)
    res.config["dimension_specs"] = [{"name": "clarity", "question": "Which is clearer?", "guidance": None, "weight": None}]
    seen_q: list[str] = []
    updated = pairsort.insert(
        res,
        ["cc"],
        judge=lambda q, a, b: (seen_q.append(q), 0.8 if len(a) > len(b) else 0.2)[1],
    )
    assert len(updated) == 3
    assert all("None" not in q for q in seen_q)
    assert updated.config["dimension_specs"][0]["guidance"] == ""


def test_estimate_and_sorter_normalization_numpy_ints_and_serve_null_and_duplicate_criteria() -> None:
    est = estimate(10, pair_strategy="  Round-Robin ")
    assert est["pair_strategy"] == "round_robin"

    b = (
        pairsort.sorter()
        .by("Which is better?")
        .coupling(" BT ")
        .norm(" NONE ")
        .strategy(" Active ")
        .budget(np.int64(20))
        .max_requests(np.int64(50))
        .focus_top_k(np.int64(3))
    )
    assert b._opts["coupling"] == "bt"
    assert b._opts["norm"] == "none"
    assert b._opts["pair_strategy"] == "active"
    assert b._opts["max_pairs"] == 20 and type(b._opts["max_pairs"]) is int

    with pytest.raises(ValueError, match="weight"):
        pairsort.sorter().ask("Which?", weight=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_cost_usd"):
        pairsort.sorter().max_cost(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stop_confidence"):
        pairsort.sorter().stop_confidence(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tau_threshold"):
        pairsort.sorter().adaptive(True, tau_threshold="bad")  # type: ignore[arg-type]

    # serve.py: handle_systemone & handle_decisions null coalescing + duplicate/blank criteria validation.
    class _UniformJudge(JudgeBackend):
        name = "uniform"

        def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
            assert state is not None
            return {k: {o: 1.0 / len(q.options) for o in q.options} for k, q in questions.items()}

    uj = _UniformJudge(cache_dir=None)
    s1 = handle_systemone(
        uj,
        {
            "state": None,
            "questions": {
                "ok": {"type": " Choice ", "instructions": None, "criteria": ["A", "B"]},
                "bad_instr": {"type": "choice", "instructions": 123, "criteria": ["A", "B"]},
                "dup": {"type": "choice", "criteria": ["A", "A"]},
                "blank": {"type": "choice", "criteria": ["A", "  "]},
            },
        },
    )
    assert "ok" in s1["answers"]
    assert "bad_instr" in s1["errors"] and "instructions" in s1["errors"]["bad_instr"]
    assert "dup" in s1["errors"] and "duplicate" in s1["errors"]["dup"]
    assert "blank" in s1["errors"]

    dec = handle_decisions(
        uj,
        {
            "input": None,
            "questions": [
                {"name": "rng", "type": " Score ", "instructions": None, "min": None, "max": 10},
                {"name": "dup_c", "type": "choice", "choices": ["X", "X"]},
                {"name": "bad_i", "type": "choice", "instructions": {"bad": 1}, "choices": ["X", "Y"]},
            ],
        },
    )
    assert "rng" in dec["results"]
    assert dec["results"]["rng"]["value"] == pytest.approx(5.0)
    assert "dup_c" in dec["errors"] and "duplicate" in dec["errors"]["dup_c"]
    assert "bad_i" in dec["errors"] and "instructions" in dec["errors"]["bad_i"]
