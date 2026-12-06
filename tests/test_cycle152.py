"""Cycle 152 regression tests: indefinite-article 'A' refusal guard, list-shaped JSON probs, and blend.py ValueError parity."""

from __future__ import annotations

import asyncio

import httpx
import numpy as np
import pytest

from pairsort.backends.base import Choice
from pairsort.backends.providers import OpenAICompatJudge, _parse_verbal_response_checked
from pairsort.blend import ameta_judge, apairwise_meta, close_pairs, meta_judge, pairwise_meta
from pairsort.couple import Coupled


def test_verbal_parser_rejects_english_article_a_in_refusals_and_accepts_real_verdicts(tmp_path):
    # Refusals / hedges starting with English article "A " must NOT become 90% Option A votes!
    for refusal in (
        "A safety policy prevents me from answering this.",
        "A comparison cannot be made from the provided items.",
        "A clear determination is not possible here.",
        "A tie.",
        "A draw between the two candidates.",
    ):
        dist, ok = _parse_verbal_response_checked(refusal, "AB")
        assert ok is False, f"unexpectedly parsed refusal {refusal!r} as {dist}"
        assert abs(dist["A"] - 0.5) < 1e-6 and abs(dist["B"] - 0.5) < 1e-6

    # Real verdicts for Option A must still parse cleanly
    for valid_a in (
        "A",
        "**A**",
        "Answer: A",
        "Option A is stronger.",
        "A is stronger than the other one.",
        "A provides stronger experimental evidence.",
        "A beats the second option clearly.",
        "After careful analysis, I choose A.",
    ):
        dist, ok = _parse_verbal_response_checked(valid_a, "AB")
        assert ok is True, f"failed to parse valid A verdict {valid_a!r}"
        assert dist["A"] > 0.85

    # Refusal starting with "A " must NOT be cached by OpenAICompatJudge
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "A safety policy prevents me from answering this."}}]},
        )

    j = OpenAICompatJudge(
        model="test-model",
        base_url="https://api.example.test/v1",
        api_key="test-key",
        mode="verbal",
        cache_dir=tmp_path / "cache",
    )
    j._client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        q = Choice("Which?", {"A": "x", "B": "y"})
        out = j.system_one("s", {"q": q})
        assert abs(out["q"]["A"] - 0.5) < 1e-6
        assert j._lookup_cache_item("s", q) is None
    finally:
        j.close()


def test_verbal_parser_handles_list_shaped_json_probabilities():
    dist, ok = _parse_verbal_response_checked('{"probabilities": [0.2, 0.8]}', "AB")
    assert ok is True
    assert dist["A"] == pytest.approx(0.2, abs=1e-3)
    assert dist["B"] == pytest.approx(0.8, abs=1e-3)

    dist3, ok3 = _parse_verbal_response_checked('{"scores": [10, 30, 60]}', "ABC")
    assert ok3 is True
    assert dist3["C"] == pytest.approx(0.6, abs=1e-3)

    dist_tie, ok_tie = _parse_verbal_response_checked('{"probabilities": [0, 0]}', "AB")
    assert ok_tie is True
    assert abs(dist_tie["A"] - 0.5) < 1e-6


def test_blend_none_and_non_numeric_args_raise_value_error():
    c = Coupled(np.array([0.6, 0.4]), "bt", log_strength=np.array([0.2, -0.2]))
    with pytest.raises(ValueError, match="top_m"):
        meta_judge(None, "", [], {}, [], c, top_m=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_m"):
        asyncio.run(ameta_judge(None, "", [], {}, [], c, top_m=[]))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_n"):
        close_pairs(c, None, 0.1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="margin"):
        close_pairs(c, 5, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="meta_weight"):
        pairwise_meta(None, "", [], {}, [], c, [], meta_weight=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="meta_weight"):
        asyncio.run(apairwise_meta(None, "", [], {}, [], c, [], meta_weight=[]))  # type: ignore[arg-type]
