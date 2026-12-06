import asyncio
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import pairsort
from pairsort import (
    AnthropicJudge,
    Choice,
    GeminiJudge,
    JudgeBackend,
    JuryJudge,
    OpenAICompatJudge,
    PairSorter,
    make_backend,
)
from pairsort.backends.providers import estimate_token_cost
from pairsort.eval import synthetic_judge, synthetic_world


# ------------------------------------------------------------------ backend spec routing & pricing
def test_direct_provider_routing_and_pricing(monkeypatch):
    for var in (
        "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "DEEPSEEK_API_KEY",
        "GROQ_API_KEY", "CEREBRAS_API_KEY", "TOGETHER_API_KEY", "FIREWORKS_API_KEY",
        "XAI_API_KEY", "MISTRAL_API_KEY",
    ):
        monkeypatch.setenv(var, "sk-dummy")

    assert isinstance(make_backend("openai:gpt-5-mini"), OpenAICompatJudge)
    assert make_backend("openai:gpt-5-mini").model == "gpt-5-mini"
    assert isinstance(make_backend("anthropic"), AnthropicJudge)
    assert isinstance(make_backend("claude:claude-sonnet-4-5"), AnthropicJudge)
    assert isinstance(make_backend("gemini"), GeminiJudge)
    assert isinstance(make_backend("google:gemini-2.5-pro"), GeminiJudge)
    assert make_backend("deepseek").base_url == "https://api.deepseek.com/v1"
    assert make_backend("groq").mode == "verbal"
    assert make_backend("grok").provider_name == "xai"
    assert make_backend("ollama:qwen3:8b").available() is True
    assert make_backend("ollama:qwen3:8b").model == "qwen3:8b"
    assert make_backend("lmstudio").available() is True
    assert make_backend("vllm:http://gpu:8000/v1#my-model").base_url == "http://gpu:8000/v1"
    assert make_backend("openai-compat:http://127.0.0.1:9000/v1#custom").model == "custom"

    jury = make_backend("jury:openai:gpt-4o-mini+anthropic+gemini")
    assert isinstance(jury, JuryJudge) and len(jury.judges) == 3

    # Pricing calculator requires explicit caller-supplied rates (no stale hardcoded tables)
    c_uncached = estimate_token_cost(1_000_000, 0, input_usd_per_1m=0.15, output_usd_per_1m=0.60, cached_input_tokens=0)
    c_cached = estimate_token_cost(1_000_000, 0, input_usd_per_1m=0.15, output_usd_per_1m=0.60, cached_input_tokens=900_000)
    assert c_uncached == pytest.approx(0.15)
    assert c_cached < c_uncached * 0.25

    # Fastino GLiDE routing
    monkeypatch.setenv("FASTINO_API_KEY", "sk-fastino-dummy")
    fst = make_backend("fastino")
    assert isinstance(fst, pairsort.FastinoJudge) and fst.model == "fastino/GLiDE" and fst.available()


# ------------------------------------------------------------------ OpenAICompatJudge sync + async
def test_openai_compat_logprobs_rejection_fallback_and_async(monkeypatch):
    j = OpenAICompatJudge(
        "gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        api_key="sk-test",
        provider_name="openai",
        pricing=(0.15, 0.60),
    )
    calls = []

    class FakeSyncClient:
        def post(self, url, json):
            calls.append(json)
            if json.get("logprobs"):
                return SimpleNamespace(status_code=400, headers={}, text='{"error": "logprobs not supported"}',
                                       json=lambda: {"error": {"message": "logprobs not supported"}})
            return SimpleNamespace(
                status_code=200,
                headers={},
                json=lambda: {
                    "choices": [{"message": {"content": '{"A": 0.8, "B": 0.2}'}}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 20},
                },
            )

    monkeypatch.setattr(j, "_http", lambda: FakeSyncClient())
    ans = j.system_one("state", {"q": Choice("Which?", {"A": "x", "B": "y"})})["q"]
    assert ans["A"] == pytest.approx(0.8, rel=1e-3)
    assert len(calls) == 2 and j._logprobs_ok is False
    assert j.usage.cost_usd > 0.0  # estimated from gpt-4o-mini pricing!

    # Native async logprobs path
    ja = OpenAICompatJudge("gpt-4o-mini", base_url="https://api.openai.com/v1", api_key="sk-test", provider_name="openai")

    class FakeAsyncClient:
        async def post(self, url, json):
            return SimpleNamespace(
                status_code=200,
                headers={},
                json=lambda: {
                    "choices": [{
                        "message": {"content": "B"},
                        "logprobs": {"content": [{"token": "B", "top_logprobs": [{"token": "B", "logprob": np.log(0.9)}, {"token": "A", "logprob": np.log(0.1)}]}]},
                    }],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 1},
                },
            )

    monkeypatch.setattr(ja, "_ahttp", lambda: FakeAsyncClient())
    ans_a = asyncio.run(ja.asystem_one("state", {"q": Choice("Which?", {"A": "x", "B": "y"})}))["q"]
    assert ans_a["B"] == pytest.approx(0.9, rel=1e-3)


# ------------------------------------------------------------------ AnthropicJudge sync + async + prompt cache
def test_anthropic_judge_prompt_cache_tool_use_and_async(monkeypatch):
    j = AnthropicJudge(model="claude-haiku-4-5-20251001", api_key="sk-ant-test", pricing=(0.80, 4.00))
    sent_bodies = []

    def fake_resp():
        return SimpleNamespace(
            status_code=200,
            headers={},
            json=lambda: {
                "content": [{"type": "tool_use", "name": "submit_judgment", "input": {"probabilities": {"A": 0.3, "B": 0.7}}}],
                "usage": {"input_tokens": 200, "cache_read_input_tokens": 800, "output_tokens": 30},
            },
        )

    class FakeSync:
        def post(self, url, json):
            sent_bodies.append(json)
            return fake_resp()

    class FakeAsync:
        async def post(self, url, json):
            sent_bodies.append(json)
            return fake_resp()

    monkeypatch.setattr(j, "_http", lambda: FakeSync())
    monkeypatch.setattr(j, "_ahttp", lambda: FakeAsync())

    ans = j.system_one("long shared doc", {"q": Choice("Which is clearer?", {"A": "draft 1", "B": "draft 2"})})["q"]
    assert ans["B"] == pytest.approx(0.7, rel=1e-3)
    body = sent_bodies[0]
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["tool_choice"] == {"type": "tool", "name": "submit_judgment"}
    assert j.usage.input_tokens == 1000 and j.usage.cost_usd > 0.0

    ans_a = asyncio.run(j.asystem_one("long shared doc", {"q": Choice("Which is clearer?", {"A": "draft 1", "B": "draft 2"})}))["q"]
    assert ans_a["B"] == pytest.approx(0.7, rel=1e-3)


# ------------------------------------------------------------------ GeminiJudge logprobs + fallback + async
def test_gemini_judge_logprobs_fallback_and_async(monkeypatch):
    j = GeminiJudge(model="gemini-2.5-flash", api_key="AIza-test", pricing=(0.15, 0.60))
    assert "AIza-test" not in j._endpoint  # API key stays in header, never query string!
    assert j._headers()["x-goog-api-key"] == "AIza-test"

    class FakeSyncLP:
        def post(self, url, json):
            return SimpleNamespace(
                status_code=200,
                headers={},
                json=lambda: {
                    "candidates": [{
                        "content": {"parts": [{"text": "A"}]},
                        "logprobsResult": {
                            "topCandidates": [{
                                "candidates": [
                                    {"token": "A", "logProbability": float(np.log(0.85))},
                                    {"token": "B", "logProbability": float(np.log(0.15))},
                                ]
                            }]
                        },
                    }],
                    "usageMetadata": {"promptTokenCount": 400, "candidatesTokenCount": 1},
                },
            )

    monkeypatch.setattr(j, "_http", lambda: FakeSyncLP())
    ans = j.system_one("ctx", {"q": Choice("Which?", {"A": "one", "B": "two"})})["q"]
    assert ans["A"] == pytest.approx(0.85, rel=1e-3) and j.usage.cost_usd > 0.0

    # Async fallback when logprobs returns HTTP 400
    ja = GeminiJudge(model="gemini-2.5-flash-lite", api_key="AIza-test")

    class FakeAsyncFallback:
        async def post(self, url, json):
            if json.get("generationConfig", {}).get("responseLogprobs"):
                return SimpleNamespace(status_code=400, headers={}, text="logprobs unsupported")
            return SimpleNamespace(
                status_code=200,
                headers={},
                json=lambda: {
                    "candidates": [{"content": {"parts": [{"text": '{"A": 0.2, "B": 0.8}'}]}}],
                    "usageMetadata": {"promptTokenCount": 300, "candidatesTokenCount": 15},
                },
            )

    monkeypatch.setattr(ja, "_ahttp", lambda: FakeAsyncFallback())
    ans_a = asyncio.run(ja.asystem_one("ctx", {"q": Choice("Which?", {"A": "one", "B": "two"})}))["q"]
    assert ans_a["B"] == pytest.approx(0.8, rel=1e-3) and ja._logprobs_ok is False


# ------------------------------------------------------------------ JuryJudge ensemble + fault tolerance
def test_jury_judge_logit_mean_fault_tolerance_and_shorthand():
    class ConstJudge(JudgeBackend):
        def __init__(self, name, p_a, cost=0.01, fail=False):
            super().__init__()
            self.name = name
            self.p_a = p_a
            self.cost = cost
            self.fail = fail

        def _answer(self, state, questions):
            if self.fail:
                raise RuntimeError("provider down")
            self.usage.add(requests=1, cost_usd=self.cost)
            return {k: {"A": self.p_a, "B": 1.0 - self.p_a} for k in questions}

    # Logit pooling: equal weights on 0.9 and 0.1 -> exact 0.50 (log-odds cancel)
    j1, j2 = ConstJudge("j1", 0.9, cost=0.01), ConstJudge("j2", 0.1, cost=0.02)
    jury = JuryJudge([j1, j2], combine="logit")
    res = jury.system_one("s", {"q": Choice("Q?", {"A": "a", "B": "b"})})["q"]
    assert res["A"] == pytest.approx(0.5, abs=1e-4)
    assert jury.usage.cost_usd == pytest.approx(0.03)
    assert jury.mean_disagreement > 0.3

    # Weighted arithmetic mean: 0.75 * 0.8 + 0.25 * 0.4 = 0.70
    jm = JuryJudge([ConstJudge("a", 0.8), ConstJudge("b", 0.4)], weights=[3, 1], combine="mean")
    assert jm.system_one("s", {"q": Choice("Q?", {"A": "a", "B": "b"})})["q"]["A"] == pytest.approx(0.7, abs=1e-4)

    # Fault-tolerant jury (min_judges=2 survives 1 failing member) — both sync and async!
    jf = JuryJudge([ConstJudge("ok1", 0.8), ConstJudge("ok2", 0.8), ConstJudge("bad", 0.1, fail=True)], min_judges=2)
    assert jf.system_one("s", {"q": Choice("Q?", {"A": "a", "B": "b"})})["q"]["A"] == pytest.approx(0.8, abs=1e-4)
    assert asyncio.run(jf.asystem_one("s", {"q": Choice("Q?", {"A": "a", "B": "b"})}))["q"]["A"] == pytest.approx(0.8, abs=1e-4)

    # List shorthand in pairsort.sort!
    r = pairsort.sort(
        ["a", "bbbb", "cc"],
        "Which is longer?",
        judge=[lambda q, a, b: len(a) > len(b), lambda q, a, b: 0.9 if len(a) > len(b) else 0.1],
    )
    assert r.sorted == ["bbbb", "cc", "a"]


# ------------------------------------------------------------------ Async sort/compare + observability hooks
def test_async_sort_compare_builder_and_on_event():
    items, lat, ov, L, O = synthetic_world(12, seed=4)
    j = synthetic_judge(lat, ov, seed=4)
    events = []
    res = asyncio.run(
        PairSorter(j, "papers", pair_strategy="active", max_pairs=25, fusion="linear+meta+pairwise",
                   on_event=events.append).asort(items)
    )
    assert res.usage["pairs"] <= 25
    event_types = {e["type"] for e in events}
    assert {"start", "batch_start", "batch_done", "round", "meta", "stop", "done"} <= event_types

    # Top-level asort, acompare, and Sorter.asort
    r_top = asyncio.run(pairsort.asort(["a", "bbb", "cc"], "Which is longer?", judge=lambda q, a, b: len(a) > len(b)))
    assert r_top.sorted == ["bbb", "cc", "a"]
    p = asyncio.run(pairsort.acompare("long text", "hi", "Which is longer?", judge=lambda q, a, b: len(a) > len(b)))
    assert p > 0.99
    r_b = asyncio.run(
        pairsort.sorter().by("Which is longer?").judge(lambda q, a, b: len(a) > len(b)).on_event(lambda e: None).asort(["a", "bb"])
    )
    assert r_b.best == "bb"


# ------------------------------------------------------------------ Estimate + missing key hint + CLI
def test_estimate_missing_key_hint_and_cli(monkeypatch):
    est = pairsort.estimate(100, 3, model="gpt-4o-mini")
    assert est["pair_strategy"] == "active"
    assert est["pairs_max"] == 664 and est["pairs_possible"] == 4950
    assert est["estimated_cost_usd"] is None  # never fabricates stale hardcoded prices

    est_priced = pairsort.estimate(100, 3, model="gpt-4o-mini", input_usd_per_1m=0.15, output_usd_per_1m=0.60)
    assert est_priced["estimated_cost_usd"] > 0.0

    est_jev = pairsort.estimate(100, 3, model="typesafe/jev-1.13", input_usd_per_1m=0.042, output_usd_per_1m=0.0)
    assert est_jev["estimated_cost_usd"] < est_priced["estimated_cost_usd"]

    # Explicit openrouter without OPENROUTER_API_KEY still gives smart missing-key hint detecting OPENAI_API_KEY
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    with pytest.raises(RuntimeError, match="judge='openai'"):
        pairsort.as_judge("openrouter")

    # CLI estimate --json & backends
    r1 = subprocess.run([sys.executable, "-m", "pairsort", "estimate", "50", "--dims", "2", "--json"],
                        capture_output=True, text=True, check=True)
    parsed = json.loads(r1.stdout)
    assert parsed["n_items"] == 50 and parsed["n_dims"] == 2 and parsed["pair_strategy"] == "active"

    r2 = subprocess.run([sys.executable, "-m", "pairsort", "backends"], capture_output=True, text=True, check=True)
    assert "anthropic[:MODEL]" in r2.stdout and "gemini[:MODEL]" in r2.stdout and "ollama[:MODEL]" in r2.stdout
