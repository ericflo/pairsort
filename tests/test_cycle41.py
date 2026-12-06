"""Cycle 41 tests: Gemini thought-part filtering & thoughtsTokenCount & Gemini-3 auto fast-path, HTTP 402 parity, atomic add_ranking, eval partial truth & None-safe summarize."""

from __future__ import annotations

import json

import httpx
import numpy as np
import pytest

from pairsort.backends import AnthropicJudge, BackendUnavailable, Choice, GeminiJudge
from pairsort.eval import audit_judge, summarize
from pairsort.pairwise import PairwiseMatrix
from pairsort.result import Item


def test_gemini_filters_thought_parts_counts_thoughts_tokens_and_skips_probe_on_gemini3():
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": 'Let me think. Initially {"A": 0.9, "B": 0.1}, wait Option A is wrong!',
                                    "thought": True,
                                },
                                {"text": '{"A": 0.12, "B": 0.88}'},
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "candidatesTokenCount": 15,
                    "thoughtsTokenCount": 250,
                },
            },
        )

    for model_id in ("gemini-3-pro", "gemini-2.5-pro", "gemini-2.0-flash-thinking-exp"):
        g = GeminiJudge(model=model_id, api_key="k", mode="auto")
        assert g._logprobs_ok is False

    gj = GeminiJudge(model="gemini-3-pro", api_key="k", mode="auto", pricing=(1.0, 4.0))
    gj._client = httpx.Client(transport=httpx.MockTransport(handler), headers=gj._headers())
    out = gj.system_one("ctx", {"q": Choice("Which?", {"A": "a", "B": "b"})})
    # Single schema-JSON call (no doomed 1-token responseLogprobs probe)
    assert len(seen_bodies) == 1
    assert "responseLogprobs" not in seen_bodies[0]["generationConfig"]
    # Thought part's {"A": 0.9, "B": 0.1} was ignored; visible answer {"A": 0.12, "B": 0.88} parsed!
    assert out["q"]["B"] == pytest.approx(0.88, abs=1e-3)
    # Output tokens include thoughtsTokenCount (15 + 250 = 265)
    u = gj.usage.as_dict()
    assert u["input_tokens"] == 100
    assert u["output_tokens"] == 265
    expected_cost = (100 * 1.0 + 265 * 4.0) / 1_000_000.0
    assert u["cost_usd"] == pytest.approx(expected_cost, rel=1e-6)


def test_anthropic_and_gemini_treat_http_402_as_backend_unavailable():
    def handler_402(request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, json={"error": "insufficient credits"})

    aj = AnthropicJudge(api_key="k")
    aj._client = httpx.Client(transport=httpx.MockTransport(handler_402), headers=aj._headers())
    with pytest.raises(BackendUnavailable, match="HTTP 402"):
        aj.system_one("ctx", {"q": Choice("Which?", {"A": "a", "B": "b"})})

    gj = GeminiJudge(api_key="k", mode="verbal")
    gj._client = httpx.Client(transport=httpx.MockTransport(handler_402), headers=gj._headers())
    with pytest.raises(BackendUnavailable, match="HTTP 402"):
        gj.system_one("ctx", {"q": Choice("Which?", {"A": "a", "B": "b"})})


def test_add_ranking_is_atomic_on_out_of_range_index():
    m = PairwiseMatrix(3)
    with pytest.raises(IndexError, match="out of range"):
        m.add_ranking([0, 1, 99])
    # Matrix must remain completely untouched after failed call!
    assert float(m.n.sum()) == 0.0
    assert float(m.wins.sum()) == 0.0


def test_eval_audit_partial_truth_dict_and_none_safe_summarize():
    items = [Item("a", "short"), Item("b", "medium item"), Item("c", "much longer item")]
    # Partial truth dict (missing "b" and None wouldn't crash)
    rep = audit_judge(
        lambda q, a, b: 0.85 if len(a) > len(b) else 0.15,
        items=items,
        question="Which is longer?",
        truth={"a": 1.0, "b": None, "c": 3.0},
    )
    assert rep["kendall_tau"] == pytest.approx(1.0)
    assert rep["pairwise_accuracy"] == pytest.approx(1.0)

    # summarize() handles None / NaN metrics from sanitized JSON reports cleanly
    sanitized = {
        "mode": "real",
        "k": 4,
        "backend": "test",
        "per_dim": {
            "evidence": {
                "raw": {"auc": None},
                "sym": {"auc": 0.9},
                "cal": {"auc": float("nan")},
                "coupled": {"auc": 0.95},
                "kendall_tau": None,
            }
        },
        "temperatures": {"evidence": {"all": 1.25}},
        "fused": {"equal": {"auc": None, "kendall_tau": None}},
        "reliability": {"pooled": {"raw": {"ece": None}, "calibrated": {"ece": 0.04}}},
        "tau_vs_pairs": {
            "total_pairs": 6,
            "round_robin_tau": None,
            "runs": {"active": {"stop_pairs": 4, "stop_tau": None, "reason": "done"}},
        },
    }
    txt = summarize(sanitized)
    assert "evidence" in txt and "n/a" in txt and "0.950" in txt
