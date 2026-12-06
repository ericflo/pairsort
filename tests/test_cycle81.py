"""Cycle 81 tests: tie-aware expected NDCG/top_k_recall, boolean logprob guard, Gemini WS retry & env URL, Anthropic stringified tool JSON."""

from __future__ import annotations

import asyncio
import itertools
import math

import numpy as np
import pytest

from pairsort.backends.base import Choice
from pairsort.backends.providers import (
    AnthropicJudge,
    GeminiJudge,
    _extract_gemini_logprob_details,
    _extract_logprob_mass_with_total,
    make_preset_judge,
)
from pairsort.metrics import _expected_capped_hypergeom, ndcg, rbo, top_k_recall


def _brute_expected_ndcg(pred, truth, k):
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    rel = truth - truth.min() if truth.min() < 0 else truth
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=float))
    idcg = float(np.sum(np.sort(rel)[::-1][:k] * discounts))
    # Group indices by equal pred_scores, descending
    uniq = sorted(set(pred.tolist()), reverse=True)
    groups = [[i for i, v in enumerate(pred) if v == u] for u in uniq]
    vals = []
    for combo in itertools.product(*(itertools.permutations(g) for g in groups)):
        order = [idx for part in combo for idx in part][:k]
        vals.append(float(np.sum(rel[order] * discounts)) / idcg)
    return float(np.mean(vals))


def _brute_expected_recall(pred, truth, k):
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    cutoff = np.sort(truth)[::-1][k - 1]
    strictly_above = set(np.flatnonzero(truth > cutoff).tolist())
    at_cutoff = set(np.flatnonzero(truth == cutoff).tolist())
    rem_cap = k - len(strictly_above)
    uniq = sorted(set(pred.tolist()), reverse=True)
    groups = [[i for i, v in enumerate(pred) if v == u] for u in uniq]
    vals = []
    for combo in itertools.product(*(itertools.permutations(g) for g in groups)):
        top = set([idx for part in combo for idx in part][:k])
        hits = len(top & strictly_above) + min(rem_cap, len(top & at_cutoff))
        vals.append(hits / k)
    return float(np.mean(vals))


def test_ndcg_and_top_k_recall_are_tie_aware_and_permutation_invariant():
    # Constant predictor on descending vs ascending truth must give identical expected scores (NOT 1.0!)
    const = [0.5, 0.5, 0.5, 0.5]
    desc = [10.0, 5.0, 1.0, 0.0]
    asc = [0.0, 1.0, 5.0, 10.0]
    assert ndcg(const, desc, k=2) == pytest.approx(ndcg(const, asc, k=2), abs=1e-12)
    assert ndcg(const, desc, k=2) < 0.7
    assert top_k_recall(const, desc, k=2) == pytest.approx(0.5, abs=1e-12)
    assert top_k_recall(const, asc, k=2) == pytest.approx(0.5, abs=1e-12)

    # Verify exact agreement with brute-force permutation averages across mixed pred & truth ties
    cases = [
        ([2.0, 1.0, 1.0, 0.0], [10.0, 5.0, 1.0, 0.0], 2),
        ([1.0, 1.0, 1.0, 1.0, 1.0], [10.0, 5.0, 5.0, 5.0, 0.0], 2),
        ([2.0, 1.0, 1.0, 1.0, 0.0], [5.0, 5.0, 5.0, 1.0, 0.0], 3),
        ([3.0, 2.0, 2.0, 2.0, 1.0], [4.0, 4.0, 2.0, 2.0, 1.0], 3),
    ]
    for pred, truth, k in cases:
        assert ndcg(pred, truth, k=k) == pytest.approx(_brute_expected_ndcg(pred, truth, k), abs=1e-12)
        assert top_k_recall(pred, truth, k=k) == pytest.approx(_brute_expected_recall(pred, truth, k), abs=1e-12)

    # Verify large-population log-gamma hypergeometric branch matches exact math.comb
    pop, succ, draws, cap = 250, 80, 40, 10
    exact_comb = sum(
        min(cap, x) * math.comb(succ, x) * math.comb(pop - succ, draws - x)
        for x in range(max(0, draws - (pop - succ)), min(draws, succ) + 1)
    ) / math.comb(pop, draws)
    assert _expected_capped_hypergeom(pop, succ, draws, cap) == pytest.approx(exact_comb, rel=1e-11)

    with pytest.raises(ValueError, match="persistence p"):
        rbo(["a", "b"], ["a", "b"], p=True)  # type: ignore[arg-type]


def test_boolean_logprobs_are_rejected_in_openai_and_gemini_extractors():
    oai_content = [
        {
            "token": "A",
            "top_logprobs": [
                {"token": "A", "logprob": False},
                {"token": "B", "logprob": True},
            ],
        }
    ]
    dist, ws, mass = _extract_logprob_mass_with_total(oai_content, "AB")
    assert dist is None and ws is False and mass is None

    gem_cand = {
        "logprobsResult": {
            "topCandidates": [
                {
                    "candidates": [
                        {"token": "A", "logProbability": False},
                        {"token": "B", "logProbability": True},
                    ]
                }
            ]
        }
    }
    g_dist, g_ws, g_mass = _extract_gemini_logprob_details(gem_cand, "AB")
    assert g_dist is None and g_ws is False and g_mass is None


def test_gemini_leading_whitespace_retry_env_base_url_and_thinking_guard(monkeypatch):
    # Env base URL support + whitespace-only fallback
    monkeypatch.setenv("GEMINI_BASE_URL", "  https://proxy.example.com/gemini/v1beta/  ")
    g_env = GeminiJudge("gemini-2.5-flash", api_key="k", cache_dir=None)
    assert g_env._endpoint == "https://proxy.example.com/gemini/v1beta/models/gemini-2.5-flash:generateContent"

    monkeypatch.setenv("GEMINI_BASE_URL", "   ")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "https://alt-proxy.example.com/v1beta")
    g_alt = GeminiJudge("gemini-2.5-flash", api_key="k", cache_dir=None)
    assert g_alt._endpoint == "https://alt-proxy.example.com/v1beta/models/gemini-2.5-flash:generateContent"

    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
    monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)

    # -thinking model in explicit logprobs mode must not attach thinkingBudget: 0
    g_think = GeminiJudge("gemini-2.5-flash-thinking", api_key="k", mode="logprobs", cache_dir=None)
    assert "thinkingConfig" not in g_think._lp_body("prompt", "AB")["generationConfig"]

    # Leading whitespace on maxOutputTokens=1 triggers maxOutputTokens=4 retry (sync & async)
    ws_resp = {
        "candidates": [
            {
                "logprobsResult": {
                    "chosenCandidates": [{"token": "\n", "logProbability": -0.01}],
                    "topCandidates": [{"candidates": [{"token": "\n", "logProbability": -0.01}]}],
                }
            }
        ]
    }
    full_resp = {
        "candidates": [
            {
                "logprobsResult": {
                    "chosenCandidates": [
                        {"token": "\n", "logProbability": -0.01},
                        {"token": "A", "logProbability": math.log(0.8)},
                    ],
                    "topCandidates": [
                        {"candidates": [{"token": "\n", "logProbability": -0.01}]},
                        {
                            "candidates": [
                                {"token": "A", "logProbability": math.log(0.8)},
                                {"token": "B", "logProbability": math.log(0.2)},
                            ]
                        },
                    ],
                }
            }
        ]
    }
    seen_max_toks: list[int] = []
    g = GeminiJudge("gemini-2.5-flash-lite", api_key="k", mode="auto", cache_dir=None)

    def _fake_post(body):
        mt = body["generationConfig"]["maxOutputTokens"]
        seen_max_toks.append(mt)
        return ws_resp if mt == 1 else full_resp

    async def _fake_apost(body):
        return _fake_post(body)

    g._post = _fake_post  # type: ignore[method-assign]
    g._apost = _fake_apost  # type: ignore[method-assign]
    q = Choice("Which?", {"A": "one", "B": "two"})
    out_sync = g.system_one("s", {"q": q})["q"]
    assert seen_max_toks == [1, 4]
    assert g._logprobs_ok is True
    assert out_sync["A"] == pytest.approx(0.8, abs=1e-3)

    seen_max_toks.clear()
    g._logprobs_ok = None
    out_async = asyncio.run(g.asystem_one("s", {"q": q}))["q"]
    assert seen_max_toks == [1, 4]
    assert g._logprobs_ok is True
    assert out_async["A"] == pytest.approx(0.8, abs=1e-3)


def test_anthropic_stringified_probabilities_and_preset_blank_base_url(monkeypatch):
    ant = AnthropicJudge(api_key="sk-ant-test", cache_dir=None)
    resp = {
        "content": [
            {
                "type": "tool_use",
                "name": "submit_judgment",
                "input": {"probabilities": '{"A": 0.85, "B": 0.15}'},
            }
        ],
        "usage": {"input_tokens": 100, "output_tokens": 20},
    }
    parsed = ant._record_and_parse(resp, ["item_a", "item_b"], "AB")
    assert parsed["item_a"] == pytest.approx(0.85, abs=1e-3)
    assert parsed["item_b"] == pytest.approx(0.15, abs=1e-3)

    # Whitespace-only base URL env vars fall back to preset defaults cleanly
    monkeypatch.setenv("OPENAI_BASE_URL", "   ")
    monkeypatch.setenv("VLLM_BASE_URL", "   ")
    j_oai = make_preset_judge("openai", api_key="k", cache_dir=None)
    assert j_oai.base_url == "https://api.openai.com/v1"
    j_vllm = make_preset_judge("vllm", cache_dir=None)
    assert j_vllm.base_url == "http://127.0.0.1:8000/v1"
