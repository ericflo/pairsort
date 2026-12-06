"""Cycle 103 regression tests: CLI backends pool cleanup, insert --focus-top-k & inheritance,
merge >=2 file guard, as_items/sort_dataframe blank-ID round-trip safety, and api.py fail-fast guards."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import pairsort
from pairsort.api import ainsert, as_items, asort, estimate, insert, sort, sort_dataframe, sorter
from pairsort.backends.mock import SyntheticJudge
from pairsort.backends.openrouter import OpenRouterJevJudge
from pairsort.cli import main as cli_main
from pairsort.result import Item, SortResult


def test_cli_backends_closes_probe_client_and_merge_requires_two_files(monkeypatch, tmp_path) -> None:
    closed: list[bool] = []
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setattr(OpenRouterJevJudge, "probe", lambda self: None)
    orig_close = OpenRouterJevJudge.close

    def tracked_close(self) -> None:
        closed.append(True)
        orig_close(self)

    monkeypatch.setattr(OpenRouterJevJudge, "close", tracked_close)
    assert cli_main(["backends"]) == 0
    assert closed == [True]

    # merge with a single existing result file fails cleanly
    judge = SyntheticJudge({"a": {"q": 1.0}, "b": {"q": 2.0}}, seed=0)
    res = sort([Item("a", "A"), Item("b", "B")], {"q": "Which?"}, judge=judge)
    p1 = tmp_path / "one.json"
    res.save(p1)
    with pytest.raises(SystemExit, match="at least two"):
        cli_main(["merge", str(p1)])


def test_cli_insert_focus_top_k_flag_and_inheritance(monkeypatch, tmp_path) -> None:
    judge = SyntheticJudge({f"x{i}": {"q": float(i)} for i in range(6)}, seed=0)
    base = sort([Item(f"x{i}", f"item {i}") for i in range(4)], {"q": "Which?"}, judge=judge, focus_top_k=2)
    board = tmp_path / "board.json"
    out_inherit = tmp_path / "out_inherit.json"
    out_override = tmp_path / "out_override.json"
    new_f = tmp_path / "new.json"
    base.save(board)
    new_f.write_text('[{"id": "x4", "text": "item 4"}]', encoding="utf-8")

    monkeypatch.setattr("pairsort.cli._backend", lambda args: judge)
    assert cli_main(["insert", str(board), str(new_f), "--pairs-per-item", "2", "--out", str(out_inherit), "-q"]) == 0
    r_inh = SortResult.load(out_inherit)
    assert r_inh.config["focus_top_k"] == 2

    assert (
        cli_main(["insert", str(board), str(new_f), "--pairs-per-item", "2", "--focus-top-k", "3", "--out", str(out_override), "-q"])
        == 0
    )
    r_ovr = SortResult.load(out_override)
    assert r_ovr.config["focus_top_k"] == 3


def test_api_blank_id_roundtrip_safety_and_fail_fast_guards() -> None:
    # Blank / boolean dict keys rejected cleanly in as_items
    with pytest.raises(ValueError, match="non-empty ids"):
        as_items({"   ": "hello"})
    with pytest.raises(ValueError, match="non-empty ids"):
        as_items({True: "hello"})  # type: ignore[dict-item]

    # Blank / boolean `.id` with key= falls back to clean item1..itemN and round-trips via SortResult.from_dict
    objs = [SimpleNamespace(id="   ", title="alpha"), SimpleNamespace(id=True, title="beta")]
    its, _, _ = as_items(objs, key=lambda o: o.title)
    assert [it.id for it in its] == ["item1", "item2"]
    res = sort(objs, "Which?", key=lambda o: o.title, judge=lambda q, a, b: 0.7)
    reloaded = SortResult.from_dict(res.to_dict())
    assert reloaded.ids == res.ids

    # sort_dataframe treats blank/boolean id_col as missing -> rowN and round-trips cleanly
    df = [{"my_id": "   ", "body": "alpha"}, {"my_id": False, "body": "beta"}]
    _, res_df = sort_dataframe(df, "Which?", text_col="body", id_col="my_id", judge=lambda q, a, b: 0.7, return_result=True)
    assert set(res_df.ids) == {"row0", "row1"}
    assert SortResult.from_dict(res_df.to_dict()).ids == res_df.ids

    # Fail-fast type guards on estimate, insert, ainsert, sort, asort, Sorter.objective
    with pytest.raises(ValueError, match="both_orders must be a bool"):
        estimate(10, both_orders="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pair_strategy must be a string"):
        estimate(10, pair_strategy=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="model must be a string"):
        estimate(10, model=123)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="expected SortResult"):
        insert({"not": "result"}, ["x"], "Which?", judge=lambda q, a, b: 0.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="expected SortResult"):
        asyncio.run(ainsert({"not": "result"}, ["x"], "Which?", judge=lambda q, a, b: 0.5))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="verbose must be a bool"):
        sort(["a", "b"], "Which?", judge=lambda q, a, b: 0.5, verbose="no")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="verbose must be a bool"):
        asyncio.run(asort(["a", "b"], "Which?", judge=lambda q, a, b: 0.5, verbose="no"))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="objective must be a string"):
        sorter().objective(123)  # type: ignore[arg-type]
