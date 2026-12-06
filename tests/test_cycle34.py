"""Cycle 34 regression tests: serve query-string routing + per-request caps + 503 on
BackendUnavailable, OpenAI/Gemini mode typo validation, InProcessSystemOne list envelopes
& label_mass, and Sorter fluent .compare/.acompare/.coupling/.max_requests."""

from __future__ import annotations

import asyncio
import threading
import time

import httpx
import pytest

import pairsort
from pairsort.backends import GeminiJudge, InProcessSystemOne, OpenAICompatJudge
from pairsort.backends.base import BackendUnavailable, BudgetExceededError, Choice, JudgeBackend
from pairsort.serve import handle_sort, serve


class _TestBackend(JudgeBackend):
    name = "srv-test"
    max_concurrency = 1

    def __init__(self, *, cost_per_req: float = 0.01, fail_unavail: bool = False, **kw):
        super().__init__(cache_dir=None, **kw)
        self._cost = cost_per_req
        self._fail_unavail = fail_unavail

    def _answer(self, state, questions):
        if self._fail_unavail:
            raise BackendUnavailable("upstream down")
        self.usage.add(requests=1, cost_usd=self._cost)
        return {
            k: {"A": 0.8, "B": 0.2} if str(q.options["A"]) < str(q.options["B"]) else {"A": 0.2, "B": 0.8}
            for k, q in questions.items()
        }


def test_serve_per_request_caps_and_monotonic_server_limit():
    """handle_sort enforces per-request max_requests/max_cost_usd without mutating shared backend."""
    shared = _TestBackend(cost_per_req=0.05, max_cost_usd=0.22)
    # Client asks for max_cost_usd=999 -> clamped to server cap 0.22 (commits 2-pair sub-batch at $0.20, stops on next)!
    with pytest.raises(BudgetExceededError) as exc:
        handle_sort(shared, {"items": ["a", "b", "c", "d"], "questions": "Better?", "max_cost_usd": 999.0})
    assert exc.value.partial_result is not None
    assert exc.value.partial_result.usage["pairs"] >= 2
    assert shared.max_cost_usd == 0.22  # never mutated

    # Tighter per-request max_requests does not mutate shared backend
    shared2 = _TestBackend(cost_per_req=0.0)
    with pytest.raises(BudgetExceededError):
        handle_sort(shared2, {"items": ["a", "b", "c"], "questions": "Better?", "max_requests": 2})
    assert shared2.max_requests is None


def test_serve_http_query_strings_and_503_on_unavailable():
    """HTTP server strips query strings on /health and /v1/* and returns 503 on BackendUnavailable."""
    import socket

    # Find an open ephemeral port cleanly
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    backend = _TestBackend(fail_unavail=False)
    t = threading.Thread(target=serve, args=(backend, "127.0.0.1", port), daemon=True)
    t.start()

    base = f"http://127.0.0.1:{port}"
    # Wait briefly for server socket to bind
    for _ in range(40):
        try:
            r = httpx.get(f"{base}/health?probe=1", timeout=1.0)
            if r.status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.025)
    assert r.status_code == 200
    assert r.json()["ok"] is True

    rc = httpx.post(f"{base}/v1/compare?trace=abc", json={"a": "alpha", "b": "beta", "question": "Better?"}, timeout=2.0)
    assert rc.status_code == 200
    assert rc.json()["verdict"] == "a"

    # Toggle BackendUnavailable -> must return 503 Service Unavailable
    backend._fail_unavail = True
    r503 = httpx.post(f"{base}/v1/compare", json={"a": "x", "b": "y"}, timeout=2.0)
    assert r503.status_code == 503


def test_openai_and_gemini_reject_mode_typos():
    with pytest.raises(ValueError, match="mode"):
        OpenAICompatJudge("gpt-4o-mini", api_key="k", mode="logprob")
    with pytest.raises(ValueError, match="mode"):
        GeminiJudge("gemini-2.5-flash-lite", api_key="k", mode="json")


def test_in_process_system_one_list_envelope_label_mass_and_missing_key():
    def list_fn(state, wire):
        return {
            "decisions": [{"name": "q1", "selected": "A", "probability": 0.85}],
            "diagnostics": {"label_mass": 0.97},
        }

    j = InProcessSystemOne(list_fn, "local-test", cache_dir=None)
    ans = j.system_one("s", {"q1": Choice("Better?", {"A": "x", "B": "y"})})
    assert ans["q1"]["A"] == pytest.approx(0.85, abs=1e-4)
    assert j.mean_label_mass == pytest.approx(0.97)

    with pytest.raises(RuntimeError, match="missing answer"):
        j.system_one("s", {"q_missing": Choice("Better?", {"A": "x", "B": "y"})})


def test_sorter_fluent_compare_acompare_coupling_and_max_requests():
    b = (
        pairsort.sorter()
        .by("Which is shorter?")
        .key(lambda d: d["text"])
        .coupling("wlw")
        .judge(lambda q, a, b: 0.9 if len(a) < len(b) else 0.1)
        .no_cache()
    )
    res = b.sort([{"text": "hi"}, {"text": "longer text"}])
    assert res.per_dim[res.dims[0]].method == "wlw"
    assert res.best["text"] == "hi"

    p = b.compare({"text": "hi"}, {"text": "longer text"})
    assert p == pytest.approx(0.9, abs=1e-3)
    pa = asyncio.run(b.acompare({"text": "hi"}, {"text": "longer text"}))
    assert pa == pytest.approx(0.9, abs=1e-3)

    capped = b.max_requests(1)
    with pytest.raises(BudgetExceededError):
        capped.sort([{"text": "a"}, {"text": "bb"}, {"text": "ccc"}])
