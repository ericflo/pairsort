"""Cycle 17 tests: vLLM native Structured Decisions (/v1/systemone & /v1/decisions), OpenAI/LiteLLM Decisions, serve /v1/decisions."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

import pairsort
from pairsort.backends import (
    BackendUnavailable,
    Choice,
    DecisionsJudge,
    OpenAIDecisionsJudge,
    VLLMJudge,
    make_backend,
)
from pairsort.backends.base import JudgeBackend
from pairsort.serve import handle_decisions


def _attach_mock_transport(judge: VLLMJudge, handler) -> None:
    """Inject httpx.MockTransport onto all three VLLMJudge internal delegates (sync + async)."""
    transport = httpx.MockTransport(handler)
    async_transport = httpx.MockTransport(handler)
    for d in judge._delegates.values():
        d._client = httpx.Client(transport=transport, headers=d._headers())
        d._aclient = httpx.AsyncClient(transport=async_transport, headers=d._headers())
        d._aclient_loop = None


def _attach_single_mock(judge, handler) -> None:
    judge._client = httpx.Client(transport=httpx.MockTransport(handler), headers=judge._headers())
    judge._aclient = httpx.AsyncClient(transport=httpx.MockTransport(handler), headers=judge._headers())
    judge._aclient_loop = None


def test_vllm_auto_prefers_native_systemone_with_diagnostics_and_tokens():
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        body = json.loads(request.content.decode("utf-8"))
        assert request.url.path == "/v1/systemone"
        assert body["model"] == "vllm-sr/d3"
        assert "state" in body
        return httpx.Response(
            200,
            json={
                "model": "vllm-sr/d3",
                "answers": {
                    k: {"type": "choice", "choice": "A", "confidence": 0.85, "probabilities": {"A": 0.85, "B": 0.15}}
                    for k in body["questions"]
                },
                "usage": {"prompt_tokens": 120, "completion_tokens": 0, "total_tokens": 120},
                "diagnostics": {"label_mass": 0.97},
            },
        )

    vj = make_backend("vllm:http://gpu:8000/v1#vllm-sr/d3")
    assert isinstance(vj, VLLMJudge)
    assert vj.base_url == "http://gpu:8000/v1"
    assert vj.prefers_shared_state is True
    _attach_mock_transport(vj, handler)

    q = {"q1": Choice("Which?", {"A": "the item at `items.a`", "B": "the item at `items.b`"})}
    out = vj.system_one({"objective": "Rank", "items": {"a": "Alpha", "b": "Beta"}}, q)
    assert out["q1"]["A"] == pytest.approx(0.85)
    assert vj.active_protocol == "systemone"
    assert vj.prefers_shared_state is True
    assert vj.mean_label_mass == pytest.approx(0.97)
    assert vj.usage.as_dict()["input_tokens"] == 120
    assert seen_paths == ["/v1/systemone"]


def test_vllm_auto_falls_back_501_to_decisions_and_404_to_chat_with_unpack():
    # 1) /v1/systemone returns 501 -> automatically negotiates /v1/decisions
    paths_1: list[str] = []

    def handler_decisions(request: httpx.Request) -> httpx.Response:
        paths_1.append(request.url.path)
        if request.url.path == "/v1/systemone":
            return httpx.Response(501, json={"error": "Not Implemented"})
        assert request.url.path == "/v1/decisions"
        body = json.loads(request.content.decode("utf-8"))
        assert "input" in body and "questions" in body
        return httpx.Response(
            200,
            json={
                "id": "dec-1",
                "object": "decision.completion",
                "model": body["model"],
                "results": {
                    k: {"type": "choice", "choice": "B", "probabilities": {"A": 0.2, "B": 0.8}, "confidence": 0.8}
                    for k in body["questions"]
                },
                "usage": {"prompt_tokens": 80, "completion_tokens": 0},
                "diagnostics": {"label_mass": 0.93},
            },
        )

    vj1 = VLLMJudge(model="Qwen/Qwen3-8B", base_url="http://127.0.0.1:8000")
    _attach_mock_transport(vj1, handler_decisions)
    q = {"k1": Choice("Which?", {"A": "one", "B": "two"})}
    res1 = vj1.system_one("context", q)
    assert res1["k1"]["B"] == pytest.approx(0.8)
    assert vj1.active_protocol == "decisions"
    assert vj1.mean_label_mass == pytest.approx(0.93)
    assert paths_1 == ["/v1/systemone", "/v1/decisions"]

    # Subsequent call goes directly to /v1/decisions without re-probing /v1/systemone
    vj1.system_one("context", {"k2": Choice("Which?", {"A": "one", "B": "two"})})
    assert paths_1 == ["/v1/systemone", "/v1/decisions", "/v1/decisions"]

    # 2) Both /v1/systemone and /v1/decisions return 404 -> falls back to /v1/chat/completions + unpacks shared state!
    paths_2: list[str] = []
    seen_chat_prompts: list[str] = []

    def handler_legacy_chat(request: httpx.Request) -> httpx.Response:
        paths_2.append(request.url.path)
        if request.url.path in ("/v1/systemone", "/v1/decisions"):
            return httpx.Response(404, json={"error": "Not Found"})
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content.decode("utf-8"))
        seen_chat_prompts.append(body["messages"][-1]["content"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "A"},
                        "logprobs": {
                            "content": [
                                {"token": "A", "logprob": -0.2, "top_logprobs": [{"token": "A", "logprob": -0.2}, {"token": "B", "logprob": -1.7}]}
                            ]
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 1},
            },
        )

    vj2 = VLLMJudge(model="legacy-model", base_url="http://127.0.0.1:8000/v1")
    _attach_mock_transport(vj2, handler_legacy_chat)
    shared = {"objective": "Pick best", "items": {"P1": "Alpha text", "P2": "Beta text"}}
    q_shared = {"q": Choice("Which?", {"A": "the item at `items.P1`", "B": "the item at `items.P2`"})}
    res2 = vj2.system_one(shared, q_shared)
    assert vj2.active_protocol == "chat"
    assert vj2.prefers_shared_state is False
    assert res2["q"]["A"] > 0.7
    assert paths_2 == ["/v1/systemone", "/v1/decisions", "/v1/chat/completions"]
    # Shared state references were unpacked into actual item text for chat completions!
    assert "[P1] Alpha text" in seen_chat_prompts[0]
    assert "[P2] Beta text" in seen_chat_prompts[0]
    assert "items.P1" not in seen_chat_prompts[0]

    # 3) Async auto-negotiation works identically
    async def _run_async():
        vj_a = VLLMJudge(model="Qwen/Qwen3-8B", base_url="http://127.0.0.1:8000")
        async_t = httpx.MockTransport(handler_decisions)
        for d in vj_a._delegates.values():
            d._aclient = httpx.AsyncClient(transport=async_t, headers=d._headers())
            d._aclient_loop = asyncio.get_running_loop()
        out_a = await vj_a.asystem_one("ctx", q)
        assert out_a["k1"]["B"] == pytest.approx(0.8)
        assert vj_a.active_protocol == "decisions"
        await vj_a.aclose()

    asyncio.run(_run_async())


def test_vllm_does_not_swallow_auth_errors():
    def handler_401(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "invalid api key"})

    vj = VLLMJudge(model="m", base_url="http://127.0.0.1:8000")
    _attach_mock_transport(vj, handler_401)
    with pytest.raises(BackendUnavailable, match="HTTP 401"):
        vj.system_one("s", {"q": Choice("Which?", {"A": "a", "B": "b"})})


def test_decisions_judge_list_format_and_openai_decisions():
    seen_bodies: list[dict] = []

    def handler_list(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/decisions"
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        assert isinstance(body["questions"], list)
        return httpx.Response(
            200,
            json={
                "id": "dec-xyz",
                "object": "decision.response",
                "model": body["model"],
                "answers": [
                    {
                        "name": q["name"],
                        "type": "choice",
                        "selected": "A",
                        "probabilities": {"A": 0.91, "B": 0.09},
                    }
                    for q in body["questions"]
                ],
                "usage": {"prompt_tokens": 44, "completion_tokens": 0, "total_tokens": 44},
            },
        )

    dj = DecisionsJudge("http://proxy:4000/v1", model="gpt-6-luna", question_format="list")
    assert dj.base_url == "http://proxy:4000"
    _attach_single_mock(dj, handler_list)
    out = dj.system_one("checkout failed", {"route": Choice("Which?", {"A": "billing", "B": "support"})})
    assert out["route"]["A"] == pytest.approx(0.91)
    assert dj.usage.as_dict()["input_tokens"] == 44
    assert seen_bodies[0]["questions"][0]["name"] == "route"
    assert seen_bodies[0]["questions"][0]["criteria"] == {"A": "billing", "B": "support"}

    # make_backend specs
    oad = make_backend("openai-decisions:gpt-6-luna")
    assert isinstance(oad, OpenAIDecisionsJudge) and oad.model == "gpt-6-luna"
    assert isinstance(make_backend("vllm-decisions:http://gpu:8000#d3"), VLLMJudge)
    assert make_backend("vllm-decisions:http://gpu:8000#d3").protocol == "decisions"
    assert make_backend("vllm-systemone:http://gpu:8000#d3").protocol == "systemone"
    assert make_backend("vllm-chat:http://gpu:8000#d3").protocol == "chat"
    assert isinstance(make_backend("decisions:http://proxy:4000#m"), DecisionsJudge)


def test_serve_handle_decisions_dict_and_list_formats():
    class _FixedBackend(JudgeBackend):
        name = "fixed"
        max_questions_per_request = 64

        def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
            self.usage.add(requests=1, input_tokens=25, output_tokens=0)
            out = {}
            for k, q in questions.items():
                opts = list(q.options.keys())
                probs = {opts[0]: 0.8}
                rem = 0.2 / max(1, len(opts) - 1)
                for o in opts[1:]:
                    probs[o] = rem
                out[k] = probs
            return out

    b = _FixedBackend()
    # 1) vLLM dict-shaped request
    resp_dict = handle_decisions(
        b,
        {
            "model": "vllm-sr/d3",
            "input": "Server returning 503",
            "questions": {
                "urgent": {"type": "noul", "instructions": "Is this urgent?"},
                "team": {"type": "choice", "instructions": "Route", "criteria": {"ops": "Infra", "billing": "Pay"}},
                "sev": {"type": "score", "instructions": "Severity", "criteria": ["Low", "Med", "High"]},
            },
        },
    )
    assert resp_dict["object"] == "decision.completion"
    assert resp_dict["results"]["team"]["choice"] == "ops"
    assert resp_dict["results"]["team"]["selected"] == "ops"
    assert resp_dict["results"]["urgent"]["noul"] == pytest.approx(0.8)
    assert resp_dict["results"]["sev"]["legend"] == ["Low", "Med", "High"]
    assert resp_dict["usage"]["prompt_tokens"] == 25 and resp_dict["usage"]["input_tokens"] == 25

    # 2) OpenAI / LiteLLM list-shaped request
    resp_list = handle_decisions(
        b,
        {
            "model": "gpt-6-luna",
            "input": "Checkout timed out",
            "questions": [
                {"name": "is_outage", "type": "predicate", "instructions": "Is this an outage?"},
                {"name": "dept", "type": "choice", "instructions": "Team?", "choices": ["eng", "support"]},
                {"name": "frustration", "type": "score", "instructions": "Frustration", "min": 0.0, "max": 1.0},
            ],
        },
    )
    assert isinstance(resp_list["answers"], list) and len(resp_list["answers"]) == 3
    by_name = {a["name"]: a for a in resp_list["answers"]}
    assert by_name["is_outage"]["probability"] == pytest.approx(0.8)
    assert by_name["dept"]["selected"] == "eng"
    assert 0.0 <= by_name["frustration"]["value"] <= 1.0
