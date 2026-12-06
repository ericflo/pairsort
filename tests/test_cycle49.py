"""Cycle 49 regression tests: endpoint URL normalization, pricing validation, malformed usage guards, and docs links."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from pairsort.backends.base import Choice
from pairsort.backends.jev import DecisionsJudge, JevWireJudge, VLLMJudge
from pairsort.backends.providers import AnthropicJudge, GeminiJudge, OpenAICompatJudge, estimate_token_cost


def test_jev_decisions_and_vllm_normalize_full_endpoint_urls():
    # JevWireJudge should never double-append /v1/systemone or /v1
    j1 = JevWireJudge("http://127.0.0.1:8000/v1/systemone", cache_dir=None)
    assert f"{j1.base_url}{j1.path}" == "http://127.0.0.1:8000/v1/systemone"

    j2 = JevWireJudge("http://127.0.0.1:8000/v1/", cache_dir=None)
    assert f"{j2.base_url}{j2.path}" == "http://127.0.0.1:8000/v1/systemone"

    # DecisionsJudge should never double-append /v1/decisions
    d1 = DecisionsJudge("http://127.0.0.1:8000/v1/decisions", cache_dir=None)
    assert f"{d1.base_url}{d1.path}" == "http://127.0.0.1:8000/v1/decisions"

    d2 = DecisionsJudge("http://127.0.0.1:8000/v1", cache_dir=None)
    assert f"{d2.base_url}{d2.path}" == "http://127.0.0.1:8000/v1/decisions"

    # VLLMJudge should normalize full /v1/decisions, /v1/systemone, and /v1/chat/completions URLs
    for raw in (
        "http://127.0.0.1:8000",
        "http://127.0.0.1:8000/v1",
        "http://127.0.0.1:8000/v1/systemone",
        "http://127.0.0.1:8000/v1/decisions",
        "http://127.0.0.1:8000/v1/chat/completions",
    ):
        v = VLLMJudge(model="test-m", base_url=raw, cache_dir=None)
        assert f"{v._sys1.base_url}{v._sys1.path}" == "http://127.0.0.1:8000/v1/systemone"
        assert f"{v._dec.base_url}{v._dec.path}" == "http://127.0.0.1:8000/v1/decisions"
        assert v._chat._endpoint == "http://127.0.0.1:8000/v1/chat/completions"


def test_pricing_and_estimate_token_cost_validation():
    assert estimate_token_cost(1_000_000, 1_000_000, input_usd_per_1m=1.0, output_usd_per_1m=2.0) == pytest.approx(3.0)

    with pytest.raises(ValueError, match="token pricing rates"):
        estimate_token_cost(100, 10, input_usd_per_1m=-1.0, output_usd_per_1m=1.0)
    with pytest.raises(ValueError, match="token pricing rates"):
        estimate_token_cost(100, 10, input_usd_per_1m=float("nan"), output_usd_per_1m=1.0)
    with pytest.raises(ValueError, match="cached_discount"):
        estimate_token_cost(100, 10, input_usd_per_1m=1.0, output_usd_per_1m=1.0, cached_discount=1.5)

    with pytest.raises(ValueError, match="pricing"):
        OpenAICompatJudge("m", base_url="http://127.0.0.1:9999/v1", api_key="k", pricing=(-0.5, 1.0), cache_dir=None)
    with pytest.raises(ValueError, match="pricing"):
        OpenAICompatJudge("m", base_url="http://127.0.0.1:9999/v1", api_key="k", pricing=(1.0,), cache_dir=None)  # type: ignore[arg-type]


def test_malformed_usage_and_content_payloads_do_not_crash_judges():
    # JevWireJudge: non-dict usage and non-numeric token counts degrade cleanly to 0
    jw = JevWireJudge("http://127.0.0.1:8000", cache_dir=None)
    qs = {"q0": Choice("Pick", {"a": "A", "b": "B"})}
    out = jw._record_and_parse(
        {"answers": {"q0": {"probabilities": {"a": 0.7, "b": 0.3}}}, "usage": "not-a-dict"},
        qs,
    )
    assert out["q0"]["a"] == pytest.approx(0.7)
    assert jw.usage.input_tokens == 0

    out2 = jw._record_and_parse(
        {"answers": {"q0": {"probabilities": {"a": 0.6, "b": 0.4}}}, "usage": {"input_tokens": "N/A", "output_tokens": True}},
        qs,
    )
    assert out2["q0"]["a"] == pytest.approx(0.6)
    assert jw.usage.output_tokens == 0

    # OpenAICompatJudge: non-dict usage / prompt_tokens_details
    oa = OpenAICompatJudge("m", base_url="http://127.0.0.1:9999/v1", api_key="k", pricing=(1.0, 2.0), cache_dir=None)
    oa._record_usage({"usage": {"prompt_tokens": "bad", "completion_tokens": None, "prompt_tokens_details": []}})
    assert oa.usage.requests == 1 and oa.usage.input_tokens == 0 and oa.usage.cost_usd == 0.0

    # AnthropicJudge: non-dict usage and non-dict blocks in content list
    an = AnthropicJudge(api_key="k", cache_dir=None)
    ans = an._record_and_parse(
        {"usage": "bad", "content": ["stray-string", {"type": "text", "text": '{"A": 0.8, "B": 0.2}'}]},
        ["a", "b"],
        "AB",
    )
    assert ans["a"] > ans["b"]

    # GeminiJudge: non-dict usageMetadata
    gm = GeminiJudge(api_key="k", cache_dir=None)
    gm._record_usage({"usageMetadata": ["unexpected"]})
    assert gm.usage.requests == 1 and gm.usage.input_tokens == 0


def test_github_pages_docs_have_no_broken_local_links():
    docs = Path(__file__).resolve().parent.parent / "docs"
    broken: list[tuple[str, str]] = []
    for f in sorted(list(docs.glob("*.md")) + list(docs.glob("*.html"))):
        txt = f.read_text(encoding="utf-8")
        for m in re.finditer(r"""(?:href|src)=["']([^"'#?]+)""", txt):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:", "{{", "./")):
                continue
            p = docs / target
            if not p.exists() and target.endswith(".html") and (docs / (target[:-5] + ".md")).exists():
                continue
            if not p.exists():
                broken.append((f.name, target))
    assert broken == []
