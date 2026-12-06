"""Cycle 118 regression tests: parse_answer partial-dict complement & null fallback keys, CloudflareClefJudge blank env/args, DecisionsJudge base_url guard, make_preset_judge & mode normalization."""

from __future__ import annotations

import pytest

from pairsort.backends.jev import CloudflareClefJudge, DecisionsJudge, parse_answer
from pairsort.backends.providers import GeminiJudge, OpenAICompatJudge, make_preset_judge


def test_parse_answer_recovers_complementary_mass_and_handles_null_choice_confidence():
    # Partial probabilities dict recovers complementary mass instead of collapsing omitted option to 0.
    d_bin = parse_answer({"probabilities": {"A": 0.8}}, {"A": "one", "B": "two"})
    assert d_bin["A"] == pytest.approx(0.8) and d_bin["B"] == pytest.approx(0.2)

    d_tri = parse_answer({"probabilities": {"A": 0.5, "B": 0.2}}, {"A": "1", "B": "2", "C": "3"})
    assert d_tri["A"] == pytest.approx(0.5)
    assert d_tri["B"] == pytest.approx(0.2)
    assert d_tri["C"] == pytest.approx(0.3)

    # Explicit null "choice" or "confidence" falls back cleanly to "selected" / "probability".
    d_null = parse_answer(
        {"choice": None, "selected": "B", "confidence": None, "probability": 0.9},
        {"A": "one", "B": "two"},
    )
    assert d_null["B"] == pytest.approx(0.9) and d_null["A"] == pytest.approx(0.1)


def test_cloudflare_clef_whitespace_env_and_decisions_judge_base_url_validation(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_CLEF_MODEL", "   ")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-123")
    monkeypatch.setenv("CLOUDFLARE_BASE_URL", "   ")
    cf = CloudflareClefJudge(model="   ", account_id="   ", base_url="   ", api_key="tok")
    assert cf.model == CloudflareClefJudge.DEFAULT_MODEL
    assert cf.account_id == "acct-123"
    assert cf.base_url == "https://api.cloudflare.com/client/v4"
    assert cf.available()

    for bad_url in (None, 123, "", "   "):
        with pytest.raises(ValueError, match="base_url"):
            DecisionsJudge(base_url=bad_url)  # type: ignore[arg-type]


def test_make_preset_judge_and_mode_normalization():
    j = make_preset_judge("  OpenAI ", api_key="k", mode=" VERBAL ")
    assert j.provider_name == "openai" and j.mode == "verbal"

    for bad_preset in ("", "   ", "unknown-provider", 123):
        with pytest.raises(ValueError, match="unknown provider preset"):
            make_preset_judge(bad_preset)  # type: ignore[arg-type]

    g = GeminiJudge(api_key="k", mode=" LogProbs ")
    assert g.mode == "logprobs"
    with pytest.raises(ValueError, match="mode"):
        GeminiJudge(api_key="k", mode=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mode"):
        OpenAICompatJudge(model="m", mode=123)  # type: ignore[arg-type]
