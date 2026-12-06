"""Cycle 148 regression tests: parent-chained per-question skip-cache, open_models guards, CLI --json parity, tools/MCP edge cases."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from types import SimpleNamespace

import httpx
import pytest

from pairsort.backends.base import _SKIP_CACHE_CUR, BackendUnavailable, Choice, JudgeBackend, _mark_skip_cache
from pairsort.backends.jev import JevWireJudge
from pairsort.backends.jury import JuryJudge
from pairsort.backends.open_models import HFCausalChoiceJudge, InProcessSystemOne, VerdictJudge, fetch_decision_index
from pairsort.backends.openrouter import FallbackJudge
from pairsort.cli import main as cli_main
from pairsort.mcp import serve_stdio
from pairsort.tools import dispatch_tool


def test_skip_cache_survives_async_to_thread_and_jury_and_is_per_question(tmp_path):
    q_good = Choice("Which is better?", {"A": "good1", "B": "good2"})
    q_bad = Choice("Which is better?", {"A": "bad1", "B": "bad2"})

    # 1. Default _aanswer (asyncio.to_thread) preserves both _mark_skip_cache and legacy _SKIP_CACHE_CUR.set(True)
    class LegacySyncCorrupt(JudgeBackend):
        name = "legacy-corrupt"

        def _answer(self, state, questions):
            _SKIP_CACHE_CUR.set(True)
            return {k: {"A": 0.5, "B": 0.5} for k in questions}

    async def _run_async():
        j = LegacySyncCorrupt(cache_dir=tmp_path / "c1")
        await j.asystem_one("s1", {"q": q_bad})
        assert j._lookup_cache_item("s1", q_bad) is None

        # 2. Per-question granularity in batched JevWireJudge (sync & async): 1 corrupt answer only skips that key
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "good": {"choice": "A", "probabilities": {"A": 0.9, "B": 0.1}},
                        "bad": {"choice": "UNKNOWN_OPTION"},
                    }
                },
            )

        jev = JevWireJudge(
            base_url="https://jev.example.test",
            model="test-jev",
            cache_dir=tmp_path / "c2",
        )
        jev._client = httpx.Client(transport=httpx.MockTransport(handler))
        jev._aclient = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        jev._aclient_loop = asyncio.get_running_loop()
        try:
            res_sync = jev.system_one("s_batch", {"good": q_good, "bad": q_bad})
            assert res_sync["good"]["A"] > 0.85
            assert abs(res_sync["bad"]["A"] - 0.5) < 1e-6
            assert jev._lookup_cache_item("s_batch", q_good) is not None
            assert jev._lookup_cache_item("s_batch", q_bad) is None

            res_async = await jev.asystem_one("s_batch_async", {"good": q_good, "bad": q_bad})
            assert res_async["good"]["A"] > 0.85
            assert jev._lookup_cache_item("s_batch_async", q_good) is not None
            assert jev._lookup_cache_item("s_batch_async", q_bad) is None
        finally:
            await jev.aclose()

        # 3. JuryJudge propagates per-question skip-cache from members in both sync and async modes
        class PartialCorruptMember(JudgeBackend):
            name = "member-partial"
            max_questions_per_request = 16

            def _answer(self, state, questions):
                out = {}
                for k in questions:
                    if k == "bad":
                        _mark_skip_cache(k)
                        out[k] = {"A": 0.5, "B": 0.5}
                    else:
                        out[k] = {"A": 0.8, "B": 0.2}
                return out

        class CleanMember(JudgeBackend):
            name = "member-clean"
            max_questions_per_request = 16

            def _answer(self, state, questions):
                return {k: {"A": 0.8, "B": 0.2} for k in questions}

        jury_sync = JuryJudge(
            [PartialCorruptMember(cache_dir=tmp_path / "m1"), CleanMember(cache_dir=tmp_path / "m2")],
            cache_dir=tmp_path / "jury_sync",
        )
        jury_sync.system_one("sj", {"good": q_good, "bad": q_bad})
        assert jury_sync._lookup_cache_item("sj", q_good) is not None
        assert jury_sync._lookup_cache_item("sj", q_bad) is None

        jury_async = JuryJudge(
            [PartialCorruptMember(cache_dir=tmp_path / "m3"), CleanMember(cache_dir=tmp_path / "m4")],
            cache_dir=tmp_path / "jury_async",
        )
        await jury_async.asystem_one("sja", {"good": q_good, "bad": q_bad})
        assert jury_async._lookup_cache_item("sja", q_good) is not None
        assert jury_async._lookup_cache_item("sja", q_bad) is None

        # 4. Failed FallbackJudge primary that marked skip-cache before raising must NOT taint fallback/jury cache
        class PoisonThenFail(JudgeBackend):
            name = "poison-fail"

            def _answer(self, state, questions):
                _mark_skip_cache()
                raise BackendUnavailable("down")

        fb = FallbackJudge(PoisonThenFail(cache_dir=tmp_path / "p1"), CleanMember(cache_dir=tmp_path / "f1"))
        jury_fb = JuryJudge([fb], cache_dir=tmp_path / "jury_fb")
        jury_fb.system_one("sfb", {"good": q_good})
        assert jury_fb._lookup_cache_item("sfb", q_good) is not None

    asyncio.run(_run_async())


def test_open_models_skip_cache_and_validation(tmp_path, monkeypatch):
    q_good = Choice("Which?", {"A": "x", "B": "y"})
    q_bad = Choice("Which?", {"A": "u", "B": "v"})

    # InProcessSystemOne: per-question skip-cache on corrupt answer in both sync & async (to_thread)
    def fake_fn(state, wire):
        return {
            "answers": {
                "good": {"choice": "A", "probabilities": {"A": 0.9, "B": 0.1}},
                "bad": {"choice": "BOGUS"},
            }
        }

    ip = InProcessSystemOne(fake_fn, "fake-open", cache_dir=tmp_path / "ip")
    ip.system_one("s1", {"good": q_good, "bad": q_bad})
    assert ip._lookup_cache_item("s1", q_good) is not None
    assert ip._lookup_cache_item("s1", q_bad) is None

    asyncio.run(ip.asystem_one("s2", {"good": q_good, "bad": q_bad}))
    assert ip._lookup_cache_item("s2", q_good) is not None
    assert ip._lookup_cache_item("s2", q_bad) is None

    # VerdictJudge: per-question skip-cache on empty/corrupt result object
    fake_rlcd = SimpleNamespace(
        Option=lambda id, description: (id, description),
        Choice=lambda question, options: (question, options),
        DecisionEngine=lambda: SimpleNamespace(
            evaluate=lambda context, queries: SimpleNamespace(
                results=[
                    SimpleNamespace(probabilities={"A": 0.85, "B": 0.15}, selected_option_id="A", confidence=0.7),
                    SimpleNamespace(probabilities={}, selected_option_id="NOPE", confidence=None),
                ]
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "rlcd", fake_rlcd)
    vj = VerdictJudge(cache_dir=tmp_path / "vj")
    vj.system_one("sv", {"good": q_good, "bad": q_bad})
    assert vj._lookup_cache_item("sv", q_good) is not None
    assert vj._lookup_cache_item("sv", q_bad) is None

    # fetch_decision_index clean ValueError on None / non-numeric args
    for bad_kw in (
        {"limit": None},
        {"limit": "abc"},
        {"max_params_b": "ten"},
        {"max_params_b": {}},
        {"timeout": None},
        {"timeout": []},
    ):
        with pytest.raises(ValueError):
            fetch_decision_index(**bad_kw)

    # HFCausalChoiceJudge validates device
    with pytest.raises(ValueError, match="device"):
        HFCausalChoiceJudge("org/model", device="   ")
    with pytest.raises(ValueError, match="device"):
        HFCausalChoiceJudge("org/model", device=123)  # type: ignore[arg-type]


def test_cli_backends_and_cache_clear_json_and_tools_mcp(tmp_path, monkeypatch, capsys):
    # Clear API keys so pairsort backends --json stays 100% offline
    for k in (
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "FASTINO_API_KEY",
        "TYPESAFE_API_KEY",
        "CLOUDFLARE_ACCOUNT_ID",
        "CLOUDFLARE_API_TOKEN",
        "PAIRSORT_JUDGE",
        "PAIRSORT_BACKEND",
    ):
        monkeypatch.delenv(k, raising=False)

    rc = cli_main(["backends", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert "providers" in data and "open_models" in data and "ready" in data
    assert data["providers"]["openrouter"]["status"] == "no key"
    assert data["providers"]["ollama"]["local"] is True
    assert len(data["open_models"]) >= 10

    # pairsort cache clear --json (missing dir, populated dir with non-cache file, disabled cache)
    missing = tmp_path / "no_such_cache"
    assert cli_main(["cache", "clear", "--cache-dir", str(missing), "--json"]) == 0
    c_miss = json.loads(capsys.readouterr().out)
    assert c_miss["existed"] is False and c_miss["cleared"] == 0

    cdir = tmp_path / "pop_cache"
    (cdir / "ab").mkdir(parents=True)
    (cdir / "ab" / "ab1234.json").write_text('{"A":0.6,"B":0.4}', encoding="utf-8")
    (cdir / "keep.txt").write_text("do not delete", encoding="utf-8")
    assert cli_main(["cache", "clear", "--cache-dir", str(cdir), "--json"]) == 0
    c_pop = json.loads(capsys.readouterr().out)
    assert c_pop["existed"] is True and c_pop["cleared"] == 1 and c_pop["preserved_non_cache"] is True
    assert (cdir / "keep.txt").exists()

    monkeypatch.setenv("PAIRSORT_CACHE", "")
    assert cli_main(["cache", "clear", "--json"]) == 0
    c_dis = json.loads(capsys.readouterr().out)
    assert c_dis["disabled"] is True and c_dis["cleared"] == 0

    # tools.py clean ValueError on non-numeric containers
    with pytest.raises(ValueError):
        dispatch_tool("pairsort_estimate", {"n_items": []})
    with pytest.raises(ValueError):
        dispatch_tool("pairsort_compare", {"a": "x", "b": "y", "max_cost_usd": {}})
    with pytest.raises(ValueError):
        dispatch_tool("pairsort_compare", {"a": "x", "b": "y", "max_requests": "ten"})

    # mcp.py framed message preceded by UTF-8 BOM
    body = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode("utf-8")
    raw_in = b"\xef\xbb\xbfContent-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n" + body
    in_buf = io.BytesIO(raw_in)
    out_buf = io.BytesIO()
    assert serve_stdio(stdin=in_buf, stdout=out_buf) == 0
    raw_out = out_buf.getvalue()
    assert raw_out.startswith(b"Content-Length: ")
    _, _, resp_json = raw_out.partition(b"\r\n\r\n")
    assert json.loads(resp_json.decode("utf-8")) == {"jsonrpc": "2.0", "id": 7, "result": {}}
