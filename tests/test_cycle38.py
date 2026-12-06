"""Cycle 38 tests: null-safe agent tools & default_judge pinning, OpenRouter reasoning models, Jury NaN guard, vectorized LinearBlend, agreement bounds."""

from __future__ import annotations

import asyncio
import math

import numpy as np
import pytest

from pairsort.agreement import cohen_kappa, judge_prob, wilson
from pairsort.backends import Choice, JudgeBackend, JuryJudge, OpenRouterJudge
from pairsort.blend import LinearBlend
from pairsort.couple import Coupled
from pairsort.tools import adispatch_tool, dispatch_tool


def test_agent_tools_null_optional_args_preserve_default_judge_and_text_dim():
    calls = 0

    def local_judge(q, a, b):
        nonlocal calls
        calls += 1
        return 0.85 if len(a) > len(b) else 0.15

    # 1) Explicit null / "" / "auto" for judge must NEVER bypass default_judge (sync + async)
    for j_val in (None, "", "auto"):
        out = dispatch_tool(
            "pairsort_sort",
            {
                "items": ["short", "longer item"],
                "questions": {"text": "Which has clearer text?"},
                "judge": j_val,
                "max_cost_usd": None,
                "budget": None,
                "top": None,
            },
            default_judge=local_judge,
        )
        assert out["best"] == "longer item"
        assert out["ranking"][0]["text"] == "longer item"
        assert 0.0 <= out["ranking"][0]["dim_text"] <= 1.0

    assert calls >= 6  # local_judge actually ran for all three invocations

    # 2) pairsort_compare & pairsort_estimate tolerate explicit null optional fields
    cmp_out = dispatch_tool(
        "pairsort_compare",
        {"a": "longer item", "b": "short", "question": None, "objective": None, "judge": None, "max_cost_usd": None},
        default_judge=local_judge,
    )
    assert cmp_out["verdict"] == "a"
    assert cmp_out["question"] == "Which is better?"

    est_out = dispatch_tool(
        "pairsort_estimate",
        {
            "n_items": 10,
            "n_dims": None,
            "pair_strategy": None,
            "both_orders": None,
            "model": None,
            "avg_item_chars": None,
            "context_chars": None,
        },
    )
    assert est_out["n_items"] == 10
    assert est_out["n_dims"] == 1
    assert est_out["judgments_max"] == 2 * est_out["pairs_max"]

    # 3) Async adispatch_tool also preserves default_judge on judge=None
    async def _run():
        res = await adispatch_tool(
            "pairsort_compare",
            {"a": "longer item", "b": "short", "judge": None},
            default_judge=local_judge,
        )
        assert res["verdict"] == "a"
        res2 = await adispatch_tool(
            "pairsort_sort",
            {"items": ["short", "longer item"], "questions": "Which?", "judge": None},
            default_judge=local_judge,
        )
        assert res2["best"] == "longer item"

    asyncio.run(_run())

    # 4) Missing required arguments raise descriptive ValueError (not bare KeyError)
    with pytest.raises(ValueError, match="requires 'n_items'"):
        dispatch_tool("pairsort_estimate", {})
    with pytest.raises(ValueError, match="requires 'a' and 'b'"):
        dispatch_tool("pairsort_compare", {"a": "only-a"})
    with pytest.raises(ValueError, match="requires 'items' and 'questions'"):
        dispatch_tool("pairsort_sort", {"items": ["a", "b"]})


def test_openrouter_mandatory_reasoning_models_omit_reasoning_disabled():
    # Mandatory-reasoning models on OpenRouter should NOT send reasoning.enabled=False
    for m in ("deepseek/deepseek-r1", "qwen/qwq-32b", "openai/o3-mini", "moonshotai/kimi-k2-thinking"):
        j = OpenRouterJudge(model=m, api_key="k")
        assert j._logprobs_ok is False
        body = j._verbal_body("prompt", 2)
        assert "reasoning" not in body
        assert body["max_tokens"] >= 1024

    # Default / hybrid OpenRouter models keep reasoning.enabled=False so token-0 logprobs fire
    j_std = OpenRouterJudge(model="deepseek/deepseek-v4.1-flash", api_key="k")
    assert j_std._logprobs_ok is None
    assert j_std._logprobs_body("prompt", "AB", 1)["reasoning"] == {"enabled": False}


def test_jury_pool_answers_sanitizes_nan_from_misbehaving_member():
    class _NaNJudge(JudgeBackend):
        name = "nan-judge"

        def _answer(self, state, questions):
            return {k: {"A": float("nan"), "B": 0.9} for k in questions}

    class _GoodJudge(JudgeBackend):
        name = "good-judge"

        def _answer(self, state, questions):
            return {k: {"A": 0.2, "B": 0.8} for k in questions}

    jury = JuryJudge([_NaNJudge(), _GoodJudge()], combine="logit")
    out = jury.system_one("ctx", {"q": Choice("Which?", {"A": "a", "B": "b"})})
    assert math.isfinite(out["q"]["A"]) and math.isfinite(out["q"]["B"])
    assert out["q"]["A"] + out["q"]["B"] == pytest.approx(1.0)
    assert out["q"]["B"] > out["q"]["A"]
    assert math.isfinite(jury.mean_disagreement)


def test_linear_blend_vectorized_fit_pairwise_and_length_validation():
    rng = np.random.default_rng(7)
    K = 40
    ls1 = rng.normal(0.0, 1.0, K)
    ls2 = rng.normal(0.0, 1.0, K)
    truth = 2.0 * ls1 - 0.5 * ls2 + rng.normal(0.0, 0.2, K)
    truth[3] = float("nan")  # NaN item must be cleanly ignored

    def _coupled(ls):
        ex = np.exp(ls - ls.max())
        return Coupled(ex / ex.sum(), "bt", log_strength=ls - ls.mean())

    coupled = {"d1": _coupled(ls1), "d2": _coupled(ls2)}
    blend = LinearBlend(norm="z").fit_pairwise(coupled, ["d1", "d2"], truth)
    assert blend.fitted is True
    assert blend.weights["d1"] > 0.0 and blend.weights["d2"] < 0.0

    # Length mismatch fails fast instead of IndexError / silent truncation
    with pytest.raises(ValueError, match="truth length"):
        LinearBlend().fit_pairwise(coupled, ["d1", "d2"], truth[:-1])
    with pytest.raises(ValueError, match="labels length"):
        LinearBlend().fit_pointwise(coupled, ["d1", "d2"], [1, 0])


def test_agreement_validation_and_nan_safety():
    with pytest.raises(ValueError, match="0 <= k <= n"):
        wilson(5, 3)
    with pytest.raises(ValueError, match="0 <= k <= n"):
        wilson(-1, 5)
    with pytest.raises(ValueError, match="z must be finite"):
        wilson(1, 2, z=-1.0)
    with pytest.raises(ValueError, match="equal-length"):
        cohen_kappa([True, False], [True])

    j = {"log_strength": {"overall": {"a": 1.0, "b": None, "c": float("nan"), "d": -0.5}}}
    assert judge_prob(j, "overall", "a", "b") is None
    assert judge_prob(j, "overall", "a", "c") is None
    assert judge_prob(j, "overall", "a", "d") > 0.5
