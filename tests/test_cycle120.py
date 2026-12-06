"""Cycle 120 regression tests: URL path/query injection guards on Gemini/Cloudflare/tools,
serve.py score criteria validation & HTTP 402 compact parity, whitespace env fallback & null confidence."""

from __future__ import annotations

import threading
import time

import httpx
import pytest

from pairsort.backends import CloudflareClefJudge, GeminiJudge, JudgeBackend, OpenRouterJevJudge
from pairsort.backends.providers import AnthropicJudge, _parse_verbal_response
from pairsort.serve import handle_decisions, serve
from pairsort.tools import dispatch_tool


class _SimpleJudge(JudgeBackend):
    name = "simple"
    prefers_shared_state = True
    max_questions_per_request = 2
    max_concurrency = 1

    def __init__(self, **kw):
        super().__init__(cache_dir=None, **kw)

    def _answer(self, state, questions):
        self.usage.add(requests=1)
        return {k: {opt: (0.8 if i == 0 else 0.2 / max(1, len(q.options) - 1)) for i, opt in enumerate(q.options)} for k, q in questions.items()}


def test_gemini_and_cloudflare_url_path_traversal_and_query_injection_rejected():
    # Valid Gemini model IDs still work (including optional models/ prefix)
    assert GeminiJudge("models/gemini-2.5-flash", api_key="k").model == "gemini-2.5-flash"
    assert GeminiJudge("gemini-2.5-flash-lite", api_key="k").model == "gemini-2.5-flash-lite"

    for bad_gem in (
        "../files",
        "models/../../files",
        "gemini-2.5-flash?alt=media",
        "gemini-2.5-flash#frag",
        "foo/bar",
        "foo\\bar",
        "%2e%2e",
        "gemini 2.5",
        "gemini\t2.5",
    ):
        with pytest.raises(ValueError, match="invalid Gemini model"):
            GeminiJudge(bad_gem, api_key="k")

    # Valid Cloudflare model IDs and account IDs still work
    cf_ok = CloudflareClefJudge(model="@cf/cloudflare/clef-omni", account_id="acct-123", api_key="tok")
    assert cf_ok.path == "/accounts/acct-123/ai/run/@cf/cloudflare/clef-omni"

    for bad_cf_model in (
        "../../tokens",
        "@cf/cloudflare/../tokens",
        "clef?per_page=10",
        "clef#frag",
        "@cf//clef",
        "/@cf/clef",
        "@cf/clef/",
        "@cf/clef%2f..%2ftokens",
        "clef omni",
    ):
        with pytest.raises(ValueError, match="invalid Cloudflare model"):
            CloudflareClefJudge(model=bad_cf_model, account_id="acct-123", api_key="tok")

    for bad_acct in ("../user", "acct/sub", "acct?x=1", "acct#x", "acct%2fsub", "acct 1"):
        with pytest.raises(ValueError, match="invalid Cloudflare account_id"):
            CloudflareClefJudge(model="clef-omni", account_id=bad_acct, api_key="tok")


def test_tools_blocks_path_query_injection_and_control_chars():
    for bad_spec in (
        "gemini:../../files",
        "cloudflare:clef?per_page=100",
        "openai:gpt-4o#frag",
        "gemini:%2e%2e",
        "openai:gpt-4o\\bad",
        "openai:gpt-4o\x1b",
        "jury:openai+gemini:../files",
    ):
        with pytest.raises(ValueError, match="disallowed path/query|control characters"):
            dispatch_tool("pairsort_compare", {"a": "x", "b": "y", "judge": bad_spec, "max_requests": 0})


def test_serve_decisions_invalid_score_criteria_and_http_402_compact():
    j = _SimpleJudge()
    # Invalid explicit criteria must return per-question errors, NOT silently fabricate a [0, 1] grid.
    res = handle_decisions(
        j,
        {
            "input": "sample",
            "questions": {
                "empty": {"type": "score", "instructions": "Rate", "criteria": []},
                "str_crit": {"type": "score", "instructions": "Rate", "criteria": "bad"},
                "dict_crit": {"type": "score", "instructions": "Rate", "criteria": {"a": 1}},
                "cont_ok": {"type": "score", "instructions": "Rate", "min": 0, "max": 10},
                "none_ok": {"type": "score", "instructions": "Rate", "criteria": None, "min": 1, "max": 5},
            },
        },
    )
    assert set(res["errors"].keys()) == {"empty", "str_crit", "dict_crit"}
    assert set(res["results"].keys()) == {"cont_ok", "none_ok"}

    # Live HTTP 402 partial result respects caller's compact=True flag.
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    srv_judge = _SimpleJudge()
    t = threading.Thread(target=serve, args=(srv_judge,), kwargs={"host": "127.0.0.1", "port": port}, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            r = httpx.get(f"{url}/health", timeout=0.5)
            if r.status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.02)

    # 4 items with both_orders=True and batch_size default needs >2 requests; max_requests=2 finishes >=1 pair then trips 402.
    r402 = httpx.post(
        f"{url}/v1/sort",
        json={
            "items": ["alpha", "beta", "gamma", "delta"],
            "questions": "Which is better?",
            "pair_strategy": "active",
            "max_requests": 2,
            "compact": True,
        },
        timeout=5.0,
    )
    assert r402.status_code == 402
    body = r402.json()
    assert body["budget_exceeded"] is True
    assert body["partial"] is True
    assert "pairwise_edges" in body["result"]
    assert "pairwise" not in body["result"]


def test_anthropic_base_url_openrouter_surface_whitespace_and_verbal_null_confidence(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://proxy.anthropic.test/v1")
    ant = AnthropicJudge(api_key="k", base_url="   ")
    assert ant._endpoint == "https://proxy.anthropic.test/v1/messages"

    monkeypatch.setenv("PAIRSORT_JEV_SURFACE", "systemone")
    orj = OpenRouterJevJudge(api_key="k", surface="   ")
    assert orj.surface == "systemone"
    assert orj.path == "/v1/systemone"

    dist = _parse_verbal_response('{"choice": "A", "confidence": null, "probability": 0.72}', "AB")
    assert abs(dist["A"] - 0.72) < 1e-3 and abs(dist["B"] - 0.28) < 1e-3
