"""Cycle 86 tests: budget/max_pairs=None, blank env keys, explicit FunctionJudge cache, Sorter fail-fast & estimate/insert guards."""

from __future__ import annotations

import asyncio

import pytest

import pairsort
from pairsort.api import (
    _reconstruct_profile_for_insert,
    as_dimensions,
    as_items,
    as_judge,
    asort,
    estimate,
    resolve_default_judge,
    sort,
    sort_dataframe,
    sorter,
)
from pairsort.backends.base import BudgetExceededError
from pairsort.cli import main as cli_main


def _len_judge(q: str, a: str, b: str) -> float:
    return 0.8 if len(a) > len(b) else (0.2 if len(a) < len(b) else 0.5)


def test_sort_and_asort_honor_budget_when_max_pairs_is_none_and_reject_conflicts():
    items = [f"item_{'x' * i}" for i in range(1, 7)]  # 15 possible pairs
    res = sort(items, "Which is longer?", judge=_len_judge, budget=4, max_pairs=None, pair_strategy="random")
    assert res.usage["pairs"] <= 4

    res_a = asyncio.run(asort(items, "Which is longer?", judge=_len_judge, budget=4, max_pairs=None, pair_strategy="random"))
    assert res_a.usage["pairs"] <= 4

    with pytest.raises(ValueError, match="conflicting"):
        sort(items, "Which is longer?", judge=_len_judge, budget=4, max_pairs=6)


def test_whitespace_only_env_keys_ignored_and_function_judge_explicit_cache(monkeypatch, tmp_path):
    for key in (
        "PAIRSORT_JUDGE",
        "PAIRSORT_BACKEND",
        "OPENROUTER_API_KEY",
        "TYPESAFE_API_KEY",
        "FASTINO_API_KEY",
        "CLOUDFLARE_ACCOUNT_ID",
        "CLOUDFLARE_API_TOKEN",
        "CLOUDFLARE_AUTH_TOKEN",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "   ")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-real")
    spec, src = resolve_default_judge()
    assert spec == "anthropic" and src == "ANTHROPIC_API_KEY"

    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        as_judge("openrouter")

    # FunctionJudge: default cache=True stays uncached (lambda-safe), explicit cache=path caches to disk
    calls = 0

    def counting_fn(q: str, a: str, b: str) -> float:
        nonlocal calls
        calls += 1
        return _len_judge(q, a, b)

    assert as_judge(counting_fn, cache=True)._cache_dir is None
    j_cached = as_judge(counting_fn, cache=tmp_path)
    assert j_cached._cache_dir == tmp_path

    sort(["aa", "bbb", "cccc"], "Longer?", judge=counting_fn, cache=tmp_path)
    first_calls = calls
    assert first_calls > 0
    # Second run replays from tmp_path with zero new invocations even under max_requests=0
    res2 = sort(["aa", "bbb", "cccc"], "Longer?", judge=counting_fn, cache=tmp_path, max_requests=0)
    assert calls == first_calls
    assert res2.best == "cccc"


def test_api_guards_dimensions_profile_callable_id_dataframe_partial_and_builder():
    # Tuple-form empty question rejected
    with pytest.raises(ValueError, match="non-empty string"):
        as_dimensions([("clarity", "   ")])

    # Callable .id method on custom object is not stringified as item ID
    class _Obj:
        def __init__(self, txt: str):
            self.txt = txt

        def id(self) -> str:
            return self.txt

    its, _, _ = as_items([_Obj("alpha"), _Obj("beta")], key=lambda o: o.txt)
    assert [it.id for it in its] == ["item1", "item2"]

    # _reconstruct_profile_for_insert rejects booleans
    base_res = sort(["a", "bb", "ccc"], "Longer?", judge=_len_judge)
    base_res.config["profile_blend_weights"] = {"longer": True}
    with pytest.raises(ValueError, match="profile_blend_weights"):
        _reconstruct_profile_for_insert(base_res, None)
    base_res.config["profile_blend_weights"] = {}
    base_res.config["profile_blend_bias"] = True
    with pytest.raises(ValueError, match="profile_blend_bias"):
        _reconstruct_profile_for_insert(base_res, None)

    # sort_dataframe attaches original dicts on BudgetExceededError.partial_result
    rows = [{"id": f"r{i}", "body": "x" * (i + 1)} for i in range(6)]
    with pytest.raises(BudgetExceededError) as exc_info:
        sort_dataframe(
            rows,
            "Longer?",
            text_col="body",
            id_col="id",
            judge=_len_judge,
            max_requests=4,
            batch_size=2,
            pair_strategy="random",
        )
    assert exc_info.value.partial_result is not None
    assert exc_info.value.partial_result.originals == rows
    assert isinstance(exc_info.value.partial_result.best, dict)

    # estimate() float/range guards + cmd_estimate clean SystemExit
    with pytest.raises(ValueError, match="integer"):
        estimate(3.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer"):
        estimate(5, 1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_round_robin"):
        estimate(5, max_round_robin=-1)
    with pytest.raises(ValueError, match="max_shared_chars"):
        estimate(5, max_shared_chars=0)
    with pytest.raises(SystemExit, match="error:"):
        cli_main(["estimate", "-5"])

    # Sorter builder fail-fast validation
    b = sorter()
    with pytest.raises(ValueError, match="coupling"):
        b.coupling("invalid")
    with pytest.raises(ValueError, match="norm"):
        b.norm("invalid")
    with pytest.raises(ValueError, match="strategy"):
        b.strategy("invalid")
    with pytest.raises(ValueError, match="tau_threshold"):
        b.adaptive(tau_threshold=1.5)
    with pytest.raises(ValueError, match="patience"):
        b.adaptive(patience=0)
    with pytest.raises(ValueError, match="patience"):
        b.adaptive(patience=1.5)  # type: ignore[arg-type]
