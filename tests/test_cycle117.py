"""Cycle 117 regression tests: AnthropicJudge partial-probability complement mass, GeminiJudge /models URL deduplication & HTTP 400 quota fast-fail, order-insensitive insert() dimensions."""

from __future__ import annotations

import httpx
import pytest

import pairsort
from pairsort.backends.base import BackendUnavailable, Choice
from pairsort.backends.providers import AnthropicJudge, GeminiJudge


def test_anthropic_partial_tool_probabilities_recover_complementary_mass():
    def transport(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "content": [
                    {"type": "tool_use", "name": "submit_judgment", "input": {"probabilities": {"A": 0.75}}}
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    aj = AnthropicJudge(api_key="k", base_url="https://example.test/v1/messages")
    aj._client = httpx.Client(transport=httpx.MockTransport(transport))
    out = aj.system_one("s", {"q": Choice("Better?", {"A": "one", "B": "two"})})
    assert out["q"]["A"] == pytest.approx(0.75, abs=1e-4)
    assert out["q"]["B"] == pytest.approx(0.25, abs=1e-4)
    aj.close()


def test_gemini_strips_trailing_models_and_classifies_400_quota_as_unavailable():
    gm = GeminiJudge(
        model="gemini-2.5-flash-lite",
        api_key="k",
        base_url="https://generativelanguage.googleapis.com/v1beta/models",
    )
    assert gm._endpoint == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent"

    # HTTP 400 with permanent quota exhaustion must raise BackendUnavailable instead of _LogprobsRejected.
    calls = {"n": 0}

    def transport(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, json={"error": {"code": 400, "message": "Account has insufficient credits / billing hard limit reached"}})

    gm._client = httpx.Client(transport=httpx.MockTransport(transport))
    with pytest.raises(BackendUnavailable, match="gemini HTTP 400"):
        gm.system_one("s", {"q": Choice("Better?", {"A": "a", "B": "b"})})
    assert calls["n"] == 1
    gm.close()


def test_insert_accepts_same_dimensions_in_any_order():
    def _judge(q, a, b):
        if "longer" in q.lower():
            return 0.85 if len(a) > len(b) else (0.15 if len(a) < len(b) else 0.5)
        return 0.85 if a < b else (0.15 if a > b else 0.5)

    base = pairsort.sort(
        ["alpha", "bb", "cccc"],
        clarity="Which is longer?",
        alpha="Which comes earlier alphabetically?",
        judge=_judge,
        cache=False,
    )
    # Supply the exact same dimensions in reversed keyword order — must succeed cleanly.
    updated = pairsort.insert(
        base,
        ["dddddd"],
        alpha="Which comes earlier alphabetically?",
        clarity="Which is longer?",
        judge=_judge,
        cache=False,
    )
    assert len(updated.ids) == 4
    assert set(updated.dims) == {"clarity", "alpha"}

    # Missing or extra dimension still raises ValueError.
    with pytest.raises(ValueError, match="dimension mismatch"):
        pairsort.insert(base, ["eeee"], clarity="Which is longer?", judge=_judge, cache=False)
