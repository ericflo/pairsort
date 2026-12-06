"""Cycle 72 regression tests: percentage JSON parsing, OpenRouter HTTP-200 error codes, token-cost bools & serve caps."""

from __future__ import annotations

import httpx
import pytest

from pairsort.api import FunctionJudge
from pairsort.backends.base import BackendUnavailable
from pairsort.backends.providers import OpenAICompatJudge, _parse_verbal_response, estimate_token_cost
from pairsort.serve import _per_request_caps


def test_parse_verbal_response_handles_percentage_strings_and_confidence_scale():
    # Previously {"A": "75%", "B": "25%"} failed float() and fell through to last letter "B" (0.10 / 0.90)!
    d1 = _parse_verbal_response('{"A": "75%", "B": "25%"}', "AB")
    assert d1["A"] == pytest.approx(0.75, abs=1e-3)
    assert d1["B"] == pytest.approx(0.25, abs=1e-3)

    d2 = _parse_verbal_response('{"probabilities": {"A": "80 %", "B": "20 %"}}', "AB")
    assert d2["A"] == pytest.approx(0.80, abs=1e-3)
    assert d2["B"] == pytest.approx(0.20, abs=1e-3)

    d3 = _parse_verbal_response('{"choice": "A", "confidence": "85%"}', "AB")
    assert d3["A"] == pytest.approx(0.85, abs=1e-3)
    assert d3["B"] == pytest.approx(0.15, abs=1e-3)

    d4 = _parse_verbal_response('{"choice": "A", "confidence": 85}', "AB")
    assert d4["A"] == pytest.approx(0.85, abs=1e-3)
    assert d4["B"] == pytest.approx(0.15, abs=1e-3)


def test_openai_compat_http200_error_codes_and_cost_bool_guards():
    j = OpenAICompatJudge("deepseek/deepseek-v4.1-flash", api_key="k", provider_name="openrouter-llm", cache_dir=None)

    for code in (401, 402, 403, 404, "402"):
        r = httpx.Response(200, json={"error": {"code": code, "message": "provider unavailable"}})
        with pytest.raises(BackendUnavailable):
            j._handle_response(r, {}, attempt=0)

    # Boolean usage.cost must not add $1.00 phantom spend
    j._record_usage({"usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": True}})
    assert j.usage.cost_usd == 0.0

    # estimate_token_cost rejects booleans
    with pytest.raises(ValueError, match="not boolean"):
        estimate_token_cost(True, 10, input_usd_per_1m=1.0, output_usd_per_1m=1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not boolean"):
        estimate_token_cost(10, 10, input_usd_per_1m=True, output_usd_per_1m=1.0)  # type: ignore[arg-type]


def test_serve_per_request_caps_rejects_float_max_requests():
    b = FunctionJudge(lambda q, a, b: 0.5, cache_dir=None, max_requests=10)
    assert _per_request_caps(b, {"max_requests": 4}) == (None, 4)
    assert _per_request_caps(b, {"max_requests": 50}) == (None, 10)
    with pytest.raises(ValueError, match="max_requests"):
        _per_request_caps(b, {"max_requests": 2.5})
