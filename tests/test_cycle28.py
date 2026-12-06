"""Cycle 28 regression tests: non-finite logprob safety, unified mean_label_mass across
OpenAI/Gemini/vLLM-chat/Fallback judges, richer verbal aliases + empty-choices safety,
real_suite balanced calibrated ROC on pre-sorted items, and top-level exports."""

from __future__ import annotations

import math

import httpx
import pytest

import pairsort
from pairsort.backends import GeminiJudge, OpenAICompatJudge, VLLMJudge
from pairsort.backends.base import Choice
from pairsort.backends.openrouter import FallbackJudge, OpenRouterJevJudge
from pairsort.backends.providers import (
    _extract_gemini_logprob_mass,
    _extract_logprob_mass,
    _parse_verbal_response,
)
from pairsort.eval import real_suite, synthetic_judge
from pairsort.sorter import Item


def test_logprob_extractors_ignore_null_and_non_finite_values():
    """Null / -inf / NaN logprob entries from quirky servers must not crash or poison probabilities."""
    content = [
        {
            "token": "A",
            "top_logprobs": [
                {"token": "A", "logprob": math.log(0.75)},
                {"token": "B", "logprob": math.log(0.20)},
                {"token": "C", "logprob": None},
                {"token": "D", "logprob": float("-inf")},
                {"token": "E", "logprob": float("nan")},
            ],
        }
    ]
    dist, ws = _extract_logprob_mass(content, "AB")
    assert not ws and dist is not None
    assert dist["A"] == pytest.approx(0.75 / 0.95, abs=1e-4)
    assert dist["B"] == pytest.approx(0.20 / 0.95, abs=1e-4)

    gem_cand = {
        "logprobsResult": {
            "topCandidates": [
                {
                    "candidates": [
                        {"token": "A", "logProbability": math.log(0.80)},
                        {"token": "B", "logProbability": math.log(0.15)},
                        {"token": "X", "logProbability": float("-inf")},
                        {"token": "Y", "logProbability": None},
                    ]
                }
            ]
        }
    }
    gdist = _extract_gemini_logprob_mass(gem_cand, "AB")
    assert gdist is not None
    assert gdist["A"] == pytest.approx(0.80 / 0.95, abs=1e-4)


def test_unified_label_mass_across_openai_gemini_vllm_chat_and_fallback():
    """OpenAICompatJudge, GeminiJudge, VLLMJudge (chat fallback), and FallbackJudge all expose mean_label_mass."""
    def lp_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(("/v1/systemone", "/v1/decisions")):
            return httpx.Response(404, json={"error": "not found"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "A"},
                        "logprobs": {
                            "content": [
                                {
                                    "token": "A",
                                    "top_logprobs": [
                                        {"token": "A", "logprob": math.log(0.60)},
                                        {"token": "B", "logprob": math.log(0.25)},
                                        {"token": "other", "logprob": math.log(0.15)},
                                    ],
                                }
                            ]
                        },
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 1},
            },
        )

    j = OpenAICompatJudge(model="m", base_url="https://example.test/v1", api_key="k", mode="logprobs", cache_dir=None)
    j._client = httpx.Client(transport=httpx.MockTransport(lp_transport))
    res = pairsort.sort(["alpha", "beta"], "Better?", judge=j, cache=False)
    assert j.mean_label_mass == pytest.approx(0.85, abs=1e-4)
    assert res.diagnostics().get("label_mass") == pytest.approx(0.85, abs=1e-4)
    assert "label mass: 85.0%" in res.explain_text()
    j.close()

    # VLLMJudge falling back to chat mode forwards _chat.mean_label_mass
    vj = VLLMJudge(model="m", base_url="http://127.0.0.1:8000/v1", cache_dir=None)
    for d in (vj._sys1, vj._dec, vj._chat):
        d._client = httpx.Client(transport=httpx.MockTransport(lp_transport))
    vj.system_one("ctx", {"q": Choice("Better?", {"A": "x", "B": "y"})})
    assert vj.active_protocol == "chat"
    assert vj.mean_label_mass == pytest.approx(0.85, abs=1e-4)
    vj.close()

    # FallbackJudge forwards active delegate mean_label_mass
    prim = OpenRouterJevJudge(api_key=None, cache_dir=None)
    prim._key = None
    fb = FallbackJudge(prim, j)
    assert fb.mean_label_mass == pytest.approx(0.85, abs=1e-4)

    # GeminiJudge records label_mass too
    def gem_transport(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "logprobsResult": {
                            "topCandidates": [
                                {
                                    "candidates": [
                                        {"token": "A", "logProbability": math.log(0.70)},
                                        {"token": "B", "logProbability": math.log(0.22)},
                                    ]
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 1},
            },
        )

    gj = GeminiJudge(model="gemini-2.5-flash-lite", api_key="k", mode="logprobs", cache_dir=None)
    gj._client = httpx.Client(transport=httpx.MockTransport(gem_transport))
    gj.system_one("ctx", {"q": Choice("Better?", {"A": "x", "B": "y"})})
    assert gj.mean_label_mass == pytest.approx(0.92, abs=1e-4)
    gj.close()


def test_verbal_aliases_and_empty_choices_error():
    """_parse_verbal_response handles selected/answer/winner + probability; empty choices raises RuntimeError."""
    d1 = _parse_verbal_response('{"selected": "B", "probability": 0.8}', "AB")
    assert d1["B"] == pytest.approx(0.8, abs=1e-3)
    d2 = _parse_verbal_response('{"winner": "A", "confidence": 0.9}', "AB")
    assert d2["A"] == pytest.approx(0.9, abs=1e-3)

    def empty_choices(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [], "usage": {}})

    j = OpenAICompatJudge(model="m", base_url="https://example.test/v1", api_key="k", mode="verbal", cache_dir=None)
    j._client = httpx.Client(transport=httpx.MockTransport(empty_choices))
    with pytest.raises(RuntimeError, match="no choices"):
        j.system_one("ctx", {"q": Choice("Better?", {"A": "x", "B": "y"})})
    j.close()


def test_real_suite_cal_auc_finite_on_presorted_items():
    """real_suite() must alternate orientation on calibrated pairs so sorted inputs don't produce NaN AUC."""
    # Strictly descending ground truth order: previously caused all y=True -> NaN AUC in blk['cal']
    items = [
        Item(f"p{i}", f"paper {i}", meta={"labels": {"evidence": 6 - i, "relevance": 6 - i, "contribution": 6 - i}})
        for i in range(6)
    ]
    lat = {it.id: {d: float(v) for d, v in it.meta["labels"].items()} for it in items}
    ov = {it.id: float(6 - i) for i, it in enumerate(items)}
    j = synthetic_judge(lat, ov, seed=0, overconfidence=2.0, opinion_noise=0.2, call_noise=0.1)
    rep = real_suite(items, "obj", j, meta=False, referee=False)
    for d in ("evidence", "relevance", "contribution"):
        auc_cal = rep["per_dim"][d]["cal"]["auc"]
        assert math.isfinite(auc_cal)
        assert auc_cal > 0.7


def test_top_level_exports_complete():
    for sym in ("CloudflareClefJudge", "format_audit", "resolve_default_judge"):
        assert hasattr(pairsort, sym)
        assert sym in pairsort.__all__
