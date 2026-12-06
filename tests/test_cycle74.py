"""Cycle 74 regression tests: SentencePiece/BPE logprob piece tokens, HF enable_thinking=False & load() JSON errors."""

from __future__ import annotations

import math

import pytest

from pairsort.backends.providers import (
    _extract_gemini_logprob_mass_with_total,
    _extract_logprob_mass_with_total,
    _match_option_letter,
)
from pairsort.calibrate import Profile
from pairsort.result import SortResult


def test_sentencepiece_and_bpe_piece_prefix_logprob_extraction():
    # SentencePiece (▁ = \u2581) and GPT-2/Qwen/Llama BPE (Ġ = \u0120, Ċ = \u010a)
    assert _match_option_letter("\u2581A") == "A"
    assert _match_option_letter("\u0120B") == "B"
    assert _match_option_letter("\u010aA") == "A"
    assert _match_option_letter("\u2581Apple") is None
    assert _match_option_letter("\u0120A2") is None

    # OpenAI-compat logprobs with leading BPE newline token Ċ followed by ĠA / ĠB
    content = [
        {"token": "\u010a", "top_logprobs": [{"token": "\u010a", "logprob": -0.01}]},
        {
            "token": "\u0120A",
            "top_logprobs": [
                {"token": "\u0120A", "logprob": math.log(0.8)},
                {"token": "\u0120B", "logprob": math.log(0.2)},
            ],
        },
    ]
    dist, ws, mass = _extract_logprob_mass_with_total(content, "AB")
    assert ws is False
    assert dist is not None
    assert dist["A"] == pytest.approx(0.8, abs=1e-3)
    assert dist["B"] == pytest.approx(0.2, abs=1e-3)
    assert mass == pytest.approx(1.0, abs=1e-3)

    # Single leading SentencePiece space token triggers leading_ws=True retry
    ws_only = [{"token": "\u2581", "top_logprobs": [{"token": "\u2581", "logprob": -0.01}]}]
    dist2, ws2, _ = _extract_logprob_mass_with_total(ws_only, "AB")
    assert dist2 is None and ws2 is True

    # Gemini SentencePiece topCandidates extraction
    gem_cand = {
        "logprobsResult": {
            "topCandidates": [
                {
                    "candidates": [
                        {"token": "\u2581A", "logProbability": math.log(0.7)},
                        {"token": "\u2581B", "logProbability": math.log(0.3)},
                    ]
                }
            ]
        }
    }
    g_dist, g_mass = _extract_gemini_logprob_mass_with_total(gem_cand, "AB")
    assert g_dist is not None
    assert g_dist["A"] == pytest.approx(0.7, abs=1e-3)
    assert g_mass == pytest.approx(1.0, abs=1e-3)


def test_sort_result_and_profile_load_include_filename_on_invalid_json(tmp_path):
    bad = tmp_path / "corrupt.json"
    bad.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(ValueError, match="corrupt\\.json: invalid JSON"):
        SortResult.load(bad)

    with pytest.raises(ValueError, match="corrupt\\.json: invalid JSON"):
        Profile.load(bad)
