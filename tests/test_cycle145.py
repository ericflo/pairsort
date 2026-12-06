"""Cycle 145 tests: skip-cache on unparseable/empty/safety-blocked verbal fallbacks,
content-filter logprobs-probe preservation, strict http(s) base_url validation & ValueError parity."""

from __future__ import annotations

import math

import httpx
import pytest

from pairsort.backends import AnthropicJudge, Choice, GeminiJudge, OpenAICompatJudge
from pairsort.backends.providers import _parse_verbal_response_checked, estimate_token_cost


def test_unparseable_and_truncated_thinking_verbal_fallbacks_do_not_poison_disk_cache(tmp_path) -> None:
    # Unit-check parsed_ok flag directly: explicit ties are valid, empty/truncated-think/prose are not.
    dist_tie, ok_tie = _parse_verbal_response_checked('{"A": 0.5, "B": 0.5}', "AB")
    assert ok_tie is True and dist_tie["A"] == pytest.approx(0.5)
    _, ok_empty = _parse_verbal_response_checked("", "AB")
    assert ok_empty is False
    _, ok_think = _parse_verbal_response_checked("<think>Comparing options carefully...", "AB")
    assert ok_think is False
    _, ok_junk = _parse_verbal_response_checked("cannot decide right now", "AB")
    assert ok_junk is False

    # 1. OpenAICompatJudge: truncated thinking -> 50/50 NOT cached; next valid call IS cached.
    oai_calls = {"n": 0}

    def _oai_transport(request: httpx.Request) -> httpx.Response:
        oai_calls["n"] += 1
        txt = "<think>Still thinking..." if oai_calls["n"] == 1 else '{"A": 0.85, "B": 0.15}'
        return httpx.Response(200, json={"choices": [{"message": {"content": txt}}]})

    q = Choice("Which is better?", {"A": "alpha", "B": "beta"})
    oai = OpenAICompatJudge("test-model", api_key="k", mode="verbal", cache_dir=tmp_path / "oai")
    oai._client = httpx.Client(transport=httpx.MockTransport(_oai_transport))
    try:
        r1 = oai.system_one("ctx", {"q": q})
        assert r1["q"]["A"] == pytest.approx(0.5, abs=1e-3)
        assert oai_calls["n"] == 1
        # Must NOT have cached the truncated 50/50 fallback!
        r2 = oai.system_one("ctx", {"q": q})
        assert oai_calls["n"] == 2
        assert r2["q"]["A"] == pytest.approx(0.85, abs=1e-3)
        # Valid reply IS cached on call 3.
        r3 = oai.system_one("ctx", {"q": q})
        assert oai_calls["n"] == 2
        assert r3["q"]["A"] == pytest.approx(0.85, abs=1e-3)
    finally:
        oai.close()

    # 2. AnthropicJudge: empty content [] skips disk cache; subsequent tool_use reply caches cleanly.
    ant_calls = {"n": 0}

    def _ant_transport(request: httpx.Request) -> httpx.Response:
        ant_calls["n"] += 1
        if ant_calls["n"] == 1:
            return httpx.Response(200, json={"content": [], "usage": {"input_tokens": 10, "output_tokens": 0}})
        return httpx.Response(
            200,
            json={
                "content": [{"type": "tool_use", "name": "submit_judgment", "input": {"probabilities": {"A": 0.9, "B": 0.1}}}],
                "usage": {"input_tokens": 10, "output_tokens": 8},
            },
        )

    ant = AnthropicJudge(api_key="k", cache_dir=tmp_path / "ant")
    ant._client = httpx.Client(transport=httpx.MockTransport(_ant_transport))
    try:
        a1 = ant.system_one("ctx", {"q": q})
        assert a1["q"]["A"] == pytest.approx(0.5, abs=1e-3)
        a2 = ant.system_one("ctx", {"q": q})
        assert ant_calls["n"] == 2 and a2["q"]["A"] == pytest.approx(0.9, abs=1e-3)
        a3 = ant.system_one("ctx", {"q": q})
        assert ant_calls["n"] == 2 and a3["q"]["A"] == pytest.approx(0.9, abs=1e-3)
    finally:
        ant.close()

    # 3. GeminiJudge: safety block skips disk cache; subsequent JSON reply caches cleanly.
    gem_calls = {"n": 0}

    def _gem_transport(request: httpx.Request) -> httpx.Response:
        gem_calls["n"] += 1
        if gem_calls["n"] == 1:
            return httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"A": 0.8, "B": 0.2}'}]}}]})

    gem = GeminiJudge(api_key="k", mode="verbal", cache_dir=tmp_path / "gem")
    gem._client = httpx.Client(transport=httpx.MockTransport(_gem_transport))
    try:
        g1 = gem.system_one("ctx", {"q": q})
        assert g1["q"]["A"] == pytest.approx(0.5, abs=1e-3)
        g2 = gem.system_one("ctx", {"q": q})
        assert gem_calls["n"] == 2 and g2["q"]["A"] == pytest.approx(0.8, abs=1e-3)
        g3 = gem.system_one("ctx", {"q": q})
        assert gem_calls["n"] == 2 and g3["q"]["A"] == pytest.approx(0.8, abs=1e-3)
    finally:
        gem.close()


def test_content_filter_on_first_prompt_does_not_permanently_disable_logprobs() -> None:
    q1 = Choice("q1?", {"A": "flagged", "B": "other"})
    q2 = Choice("q2?", {"A": "clean a", "B": "clean b"})

    # 1. GeminiJudge(mode="auto"): safety-blocked prompt 1 leaves _logprobs_ok=None; prompt 2 uses logprobs.
    gem_seen_lp: list[bool] = []

    def _gem_lp_transport(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        is_lp = '"responseLogprobs":true' in body or '"responseLogprobs": true' in body
        gem_seen_lp.append(is_lp)
        if "flagged" in body:
            return httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "logprobsResult": {
                            "topCandidates": [
                                {
                                    "candidates": [
                                        {"token": "A", "logProbability": math.log(0.9)},
                                        {"token": "B", "logProbability": math.log(0.1)},
                                    ]
                                }
                            ]
                        }
                    }
                ]
            },
        )

    gj = GeminiJudge(api_key="k", mode="auto", cache_dir=None)
    gj._client = httpx.Client(transport=httpx.MockTransport(_gem_lp_transport))
    try:
        gj.system_one("ctx", {"q1": q1})
        assert gj._logprobs_ok is None  # NOT permanently disabled!
        res2 = gj.system_one("ctx", {"q2": q2})
        assert gj._logprobs_ok is True
        assert res2["q2"]["A"] == pytest.approx(0.9, abs=1e-3)
        assert gem_seen_lp[-1] is True
    finally:
        gj.close()

    # 2. OpenAICompatJudge(mode="auto"): content_filter on prompt 1 leaves _logprobs_ok=None; prompt 2 uses logprobs.
    def _oai_lp_transport(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        if "flagged" in body:
            return httpx.Response(
                200,
                json={"choices": [{"finish_reason": "content_filter", "message": {"content": ""}, "logprobs": None}]},
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "logprobs": {
                            "content": [
                                {
                                    "token": "A",
                                    "top_logprobs": [
                                        {"token": "A", "logprob": math.log(0.8)},
                                        {"token": "B", "logprob": math.log(0.2)},
                                    ],
                                }
                            ]
                        },
                    }
                ]
            },
        )

    oj = OpenAICompatJudge("gpt-4o-mini", api_key="k", mode="auto", cache_dir=None)
    oj._client = httpx.Client(transport=httpx.MockTransport(_oai_lp_transport))
    try:
        oj.system_one("ctx", {"q1": q1})
        assert oj._logprobs_ok is None
        res2 = oj.system_one("ctx", {"q2": q2})
        assert oj._logprobs_ok is True
        assert res2["q2"]["A"] == pytest.approx(0.8, abs=1e-3)
    finally:
        oj.close()


def test_provider_base_url_validation_and_http_cost_value_errors() -> None:
    for bad_url in ("/chat/completions", "/v1", "not-a-url", "ftp://example.com/v1"):
        with pytest.raises(ValueError, match="host/root URL"):
            OpenAICompatJudge("gpt-4o-mini", base_url=bad_url, api_key="k")
    for bad_url in ("/messages", "/v1", "not-a-url"):
        with pytest.raises(ValueError, match="host/root URL"):
            AnthropicJudge(api_key="k", base_url=bad_url)
    for bad_url in ("/models", "bad-host"):
        with pytest.raises(ValueError, match="host/root URL"):
            GeminiJudge(api_key="k", base_url=bad_url)

    with pytest.raises(ValueError, match="require_api_key"):
        OpenAICompatJudge("gpt-4o-mini", api_key="k", require_api_key="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="is_local"):
        OpenAICompatJudge("gpt-4o-mini", api_key="k", is_local="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_concurrency"):
        OpenAICompatJudge("gpt-4o-mini", api_key="k", max_concurrency=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_retries"):
        OpenAICompatJudge("gpt-4o-mini", api_key="k", max_retries=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="timeout"):
        OpenAICompatJudge("gpt-4o-mini", api_key="k", timeout=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pricing"):
        OpenAICompatJudge("gpt-4o-mini", api_key="k", pricing=(None, 1.0))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="input_tokens"):
        estimate_token_cost(None, 10, input_usd_per_1m=1.0, output_usd_per_1m=1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="token pricing"):
        estimate_token_cost(10, 10, input_usd_per_1m=None, output_usd_per_1m=1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cached_discount"):
        estimate_token_cost(10, 10, input_usd_per_1m=1.0, output_usd_per_1m=1.0, cached_discount=None)  # type: ignore[arg-type]
