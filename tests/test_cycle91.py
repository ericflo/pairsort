"""Cycle 91 tests: per-question label_mass, VLLMJudge pricing propagation, parse_answer hardening, structured context unpacking & env hygiene."""

from __future__ import annotations

import httpx
import pytest

from pairsort.backends import (
    AnthropicJudge,
    Choice,
    DecisionsJudge,
    VLLMJudge,
    make_backend,
)
from pairsort.backends.jev import parse_answer
from pairsort.backends.openrouter import _unpack_shared_for_pair_backend


def test_per_question_label_mass_and_vllm_pricing_propagation():
    # Mock vLLM /v1/systemone returning per-question diagnostics.label_mass and token counts (no cost field)
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "vllm-sr/d3"}]})
        if request.url.path == "/v1/systemone":
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "q1": {"probabilities": {"A": 0.8, "B": 0.2}, "diagnostics": {"label_mass": 0.96}},
                        "q2": {"probabilities": {"A": 0.3, "B": 0.7}, "label_mass": 0.90},
                    },
                    "usage": {"input_tokens": 1000, "output_tokens": 200},
                },
            )
        return httpx.Response(404)

    vllm = VLLMJudge(base_url="http://vllm.test", pricing=(2.0, 5.0))
    vllm._sys1._client = httpx.Client(transport=httpx.MockTransport(handler))
    res = vllm.system_one(
        "ctx",
        {
            "q1": Choice("Which?", {"A": "a", "B": "b"}),
            "q2": Choice("Which?", {"A": "b", "B": "a"}),
        },
    )
    assert res["q1"]["A"] == pytest.approx(0.8)
    assert vllm.active_protocol == "systemone"
    assert vllm.mean_label_mass == pytest.approx(0.93)
    # 1000 * $2/1M + 200 * $5/1M = $0.002 + $0.001 = $0.003
    assert vllm.usage.cost_usd == pytest.approx(0.003)

    # Also test usage.total_cost alias on DecisionsJudge (preferred over pricing when present)
    def dec_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "decisions": {"q1": {"probabilities": {"A": 0.7, "B": 0.3}}},
                "usage": {"prompt_tokens": 500, "completion_tokens": 10, "total_cost": 0.0123},
            },
        )

    dj = DecisionsJudge(base_url="http://dec.test", model="m", pricing=(99.0, 99.0))
    dj._client = httpx.Client(transport=httpx.MockTransport(dec_handler))
    dj.system_one("ctx", {"q1": Choice("Which?", {"A": "a", "B": "b"})})
    assert dj.usage.cost_usd == pytest.approx(0.0123)


def test_parse_answer_unmatched_choice_and_all_zero_probs_fallback():
    opts = {"A": "first", "B": "second"}
    # Unrecognized choice label returns clean uniform distribution (never {A: 0, B: 0})
    p_unk = parse_answer({"choice": "Z", "confidence": 1.0}, opts)
    assert p_unk == {"A": pytest.approx(0.5), "B": pytest.approx(0.5)}

    # All-zero probabilities fall through to valid "choice" field
    p_fb = parse_answer({"probabilities": {"A": 0.0, "B": 0.0}, "choice": "B", "confidence": 0.85}, opts)
    assert p_fb["B"] == pytest.approx(0.85)
    assert p_fb["A"] == pytest.approx(0.15)


def test_unpack_shared_preserves_structured_dict_context():
    shared = {
        "objective": "Pick the faithful summary.",
        "items": {"x1": "Summary 1", "x2": "Summary 2"},
        "context": {"source_doc": "Facts here"},
    }
    qs = {"q": Choice("More faithful?", {"A": "the item at `items.x1`", "B": "the item at `items.x2`"})}
    unpacked = _unpack_shared_for_pair_backend(shared, qs)
    assert unpacked is not None
    pair_state, expanded = unpacked
    assert pair_state == {"objective": "Pick the faithful summary.", "context": {"source_doc": "Facts here"}}
    assert expanded["q"].options == {"A": "[x1] Summary 1", "B": "[x2] Summary 2"}


def test_whitespace_env_hygiene_and_vllm_discovered_reasoning_model(monkeypatch):
    monkeypatch.setenv("VLLM_BASE_URL", "   ")
    monkeypatch.setenv("VLLM_MODEL", "   ")
    monkeypatch.setenv("DECISIONS_API_KEY", "   ")
    monkeypatch.setenv("OPENAI_COMPAT_API_KEY", "   ")
    monkeypatch.setenv("OPENAI_API_KEY", "valid-openai")
    monkeypatch.setenv("ANTHROPIC_MODEL", "   ")

    v = VLLMJudge()
    assert v.base_url == "http://127.0.0.1:8000/v1"
    assert not v._model_resolved
    assert v.model == "default"
    v._apply_discovered_model("o3-mini")
    assert v._chat._logprobs_ok is False

    dec = make_backend("decisions:http://127.0.0.1:8000#m")
    assert dec._key == "valid-openai"
    compat = make_backend("openai-compat:http://127.0.0.1:8000/v1#m")
    assert compat._key == "valid-openai"
    ant = AnthropicJudge()
    assert ant.model == AnthropicJudge.DEFAULT_MODEL
