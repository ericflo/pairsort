"""Cycle 37 tests: thinking-model verbal parsing, vLLM model auto-discovery, reserved dim-name safety, safe cache clear."""

from __future__ import annotations

import asyncio
import csv
import io
import json

import httpx
import pytest

import pairsort
from pairsort.backends import BackendUnavailable, Choice, OpenAICompatJudge, VLLMJudge
from pairsort.backends.providers import _parse_verbal_response
from pairsort.cli import build_parser
from pairsort.result import Dimension, SortResult


def test_parse_verbal_response_strips_thinking_and_fixes_prose_verdicts():
    # 1) <think> block containing scratchpad JSON + "Option A" must not override final verdict B
    resp1 = (
        '<think>Let us compare Option A and Option B. Initially {"A": 0.8, "B": 0.2}, '
        "wait Option A misses key facts. Option B is stronger.</think>\nB"
    )
    d1 = _parse_verbal_response(resp1, "AB")
    assert d1["B"] > 0.85

    # 2) <thought> block followed by calibrated JSON
    resp2 = '<thought>Option A might be {"A": 0.9, "B": 0.1}, no actually B wins.</thought>\n{"A": 0.12, "B": 0.88}'
    d2 = _parse_verbal_response(resp2, "AB")
    assert d2["B"] == pytest.approx(0.88, abs=1e-3)

    # 3) <reasoning> block
    resp3 = "<reasoning>Option A is first, Option B is second. Prefer B.</reasoning>\nAnswer: **B**"
    d3 = _parse_verbal_response(resp3, "AB")
    assert d3["B"] > 0.85

    # 4) Prose comparing A then concluding B (previously matched first "Option A")
    d4 = _parse_verbal_response("Option A is concise, but Option B is far more accurate. Answer: B", "AB")
    assert d4["B"] > 0.85

    # 5) English phrase "answer a question" must NOT false-match option A
    d5 = _parse_verbal_response("I will answer a question about which is better: Option B wins.", "AB")
    assert d5["B"] > 0.85

    # 6) Sentence-initial English article "A " must NOT beat final uppercase "B"
    d6 = _parse_verbal_response("A clear winner here is B.", "AB")
    assert d6["B"] > 0.85

    # 7) Explicit punctuated lowercase + markdown/parens
    assert _parse_verbal_response("Final answer: **b**.", "AB")["B"] > 0.85
    assert _parse_verbal_response("Best: (B)", "AB")["B"] > 0.85
    assert _parse_verbal_response("Option A has flaws, so Option B is clearly better.", "AB")["B"] > 0.85


def test_openai_compat_thinking_models_skip_logprobs_probe_and_raise_max_tokens():
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '<think>Option A is weaker than Option B.</think>\n{"A": 0.15, "B": 0.85}'
                        }
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 25},
            },
        )

    for model_id in ("deepseek-reasoner", "deepseek/deepseek-r1-distill-qwen-32b", "Qwen/QwQ-32B", "moonshotai/kimi-k2-thinking"):
        j = OpenAICompatJudge(model_id, base_url="https://api.example.com/v1", api_key="k", provider_name="deepseek", mode="auto")
        assert j._logprobs_ok is False
        assert j._verbal_body("prompt", 2)["max_tokens"] >= 1024

    # Single request (no wasted 1-token logprobs probe) and respects extra_body max_tokens override
    j_r1 = OpenAICompatJudge(
        "deepseek-reasoner",
        base_url="https://api.example.com/v1",
        api_key="k",
        provider_name="deepseek",
        mode="auto",
        extra_body={"max_tokens": 2048},
    )
    j_r1._client = httpx.Client(transport=httpx.MockTransport(handler), headers=j_r1._headers())
    out = j_r1.system_one("ctx", {"q": Choice("Which?", {"A": "a", "B": "b"})})
    assert len(seen_bodies) == 1
    assert "logprobs" not in seen_bodies[0]
    assert seen_bodies[0]["max_tokens"] == 2048
    assert out["q"]["B"] == pytest.approx(0.85, abs=1e-3)

    # Regular chat model keeps auto probe & default 160 max_tokens
    j_chat = OpenAICompatJudge("deepseek-chat", base_url="https://api.example.com/v1", api_key="k", provider_name="deepseek", mode="auto")
    assert j_chat._logprobs_ok is None
    assert j_chat._verbal_body("prompt", 2)["max_tokens"] == 160


def test_vllm_auto_discovers_served_model_sync_async_and_fails_fast_on_unknown_model(monkeypatch):
    monkeypatch.delenv("VLLM_MODEL", raising=False)
    seen_calls: list[tuple[str, str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v1/models":
            seen_calls.append(("GET", "/v1/models", None))
            return httpx.Response(200, json={"object": "list", "data": [{"id": "vllm-sr/d3", "object": "model"}]})
        body = json.loads(request.content.decode("utf-8"))
        seen_calls.append((request.method, request.url.path, body.get("model")))
        if body.get("model") != "vllm-sr/d3":
            return httpx.Response(404, json={"object": "error", "message": f"The model `{body.get('model')}` does not exist."})
        return httpx.Response(
            200,
            json={
                "model": "vllm-sr/d3",
                "answers": {k: {"type": "choice", "choice": "A", "probabilities": {"A": 0.8, "B": 0.2}} for k in body["questions"]},
            },
        )

    def _attach(vj: VLLMJudge) -> None:
        t_sync = httpx.MockTransport(handler)
        t_async = httpx.MockTransport(handler)
        for d in vj._delegates.values():
            d._client = httpx.Client(transport=t_sync, headers=d._headers())
            d._aclient = httpx.AsyncClient(transport=t_async, headers=d._headers())
            d._aclient_loop = None

    # 1) Sync zero-config discovery when model is omitted
    vj = VLLMJudge(base_url="http://127.0.0.1:8000")
    _attach(vj)
    out = vj.system_one("ctx", {"q": Choice("Which?", {"A": "one", "B": "two"})})
    assert out["q"]["A"] == pytest.approx(0.8)
    assert vj.model == "vllm-sr/d3"
    assert vj.active_protocol == "systemone"
    assert "vllm-sr/d3" in vj.cache_id
    assert seen_calls == [("GET", "/v1/models", None), ("POST", "/v1/systemone", "vllm-sr/d3")]

    # Second call does not re-query /v1/models
    vj.system_one("ctx", {"q2": Choice("Which?", {"A": "one", "B": "two"})})
    assert len([c for c in seen_calls if c[1] == "/v1/models"]) == 1

    # 2) Async zero-config discovery
    async def _run_async():
        vj_a = VLLMJudge(base_url="http://127.0.0.1:8000")
        t_async = httpx.MockTransport(handler)
        for d in vj_a._delegates.values():
            d._aclient = httpx.AsyncClient(transport=t_async, headers=d._headers())
            d._aclient_loop = asyncio.get_running_loop()
        res_a = await vj_a.asystem_one("ctx", {"q": Choice("Which?", {"A": "one", "B": "two"})})
        assert res_a["q"]["A"] == pytest.approx(0.8)
        assert vj_a.model == "vllm-sr/d3"
        await vj_a.aclose()

    asyncio.run(_run_async())

    # 3) Explicit wrong model gets model-not-found 404 -> fails fast without probing /v1/decisions or /v1/chat/completions
    seen_calls.clear()
    vj_bad = VLLMJudge(model="typo-model", base_url="http://127.0.0.1:8000")
    _attach(vj_bad)
    with pytest.raises(BackendUnavailable, match="does not exist"):
        vj_bad.system_one("ctx", {"q": Choice("Which?", {"A": "one", "B": "two"})})
    assert seen_calls == [("POST", "/v1/systemone", "typo-model")]


def test_reserved_dimension_names_do_not_crash_result_or_cli_exports(tmp_path, capsys, monkeypatch):
    items = ["short", "medium text", "much longer detailed text"]
    dims = [
        Dimension("id", "Which has clearer identity?"),
        Dimension("rank", "Which should rank higher?"),
        Dimension("fused", "Which is better fused?"),
        Dimension("ranks", "Which ranks better?"),
        Dimension("text", "Which has cleaner text?"),
    ]
    res = pairsort.sort(items, dims, judge=lambda q, a, b: 0.85 if len(a) > len(b) else 0.15)

    # rows(), table(), markdown(), repr(), round-trip JSON all work cleanly without TypeError
    rows = res.rows()
    assert all(isinstance(r["id"], str) and isinstance(r["rank"], int) and isinstance(r["ranks"], dict) for r in rows)
    assert "dim_id" in rows[0] and "dim_rank" in rows[0] and "dim_fused" in rows[0] and "dim_ranks" in rows[0]
    assert "text" in rows[0]
    assert res.table() and res.markdown() and repr(res)
    reloaded = SortResult.from_dict(json.loads(res.to_json()))
    assert reloaded.ids == res.ids

    # CLI CSV & JSONL export avoid duplicate headers and preserve both item text and "text" dimension score
    import pairsort.cli as cli_mod

    monkeypatch.setattr(cli_mod, "_backend", lambda args: pairsort.as_judge(lambda q, a, b: 0.85 if len(a) > len(b) else 0.15))
    f_items = tmp_path / "items.txt"
    f_items.write_text("\n".join(items) + "\n", encoding="utf-8")

    parser = build_parser()
    for fmt in ("csv", "jsonl"):
        args = parser.parse_args(
            [
                "sort",
                str(f_items),
                'id="Which identity?"',
                'rank="Which rank?"',
                'text="Which text?"',
                "--format",
                fmt,
            ]
        )
        assert args.fn(args) == 0
        out = capsys.readouterr().out
        if fmt == "csv":
            parsed = list(csv.reader(io.StringIO(out)))
            header = parsed[0]
            assert len(header) == len(set(header))  # strictly unique columns
            assert "dim_id" in header and "dim_rank" in header and "dim_text" in header and "text" in header
            text_col_idx = header.index("text")
            dim_text_idx = header.index("dim_text")
            assert parsed[1][text_col_idx] == "much longer detailed text"
            assert 0.0 <= float(parsed[1][dim_text_idx]) <= 1.0
        else:
            recs = [json.loads(ln) for ln in out.strip().splitlines()]
            assert recs[0]["text"] == "much longer detailed text"
            assert 0.0 <= float(recs[0]["dim_text"]) <= 1.0

    # compare_text() renders RBO & top-k overlap cleanly even when kendall_tau is None (all-tied opponent)
    res_tied = pairsort.sort(items, "Which?", judge=lambda q, a, b: 0.5)
    txt = res.compare_text(res_tied)
    assert "RBO=" in txt and "overlap=" in txt and "mean |ΔP|=" in txt


def test_cache_clear_only_removes_pairsort_entries_and_preserves_non_cache_files(tmp_path, capsys):
    # 1) Pure cache directory -> clears entries and removes directory cleanly
    pure = tmp_path / "pure_cache"
    b = pairsort.FunctionJudge(lambda q, a, b: 0.8, cache_dir=pure)
    pairsort.sort(["alpha", "beta", "gamma"], "Which?", judge=b)
    assert any(pure.rglob("*.json"))

    parser = build_parser()
    args = parser.parse_args(["cache", "clear", "--cache-dir", str(pure)])
    assert args.fn(args) == 0
    out = capsys.readouterr().out
    assert "cleared" in out and "preserved" not in out
    assert not pure.exists()

    # 2) Directory containing non-cache user files -> deletes ONLY pairsort cache entries, preserves user files!
    mixed = tmp_path / "project_dir"
    mixed.mkdir()
    user_file = mixed / "important.txt"
    user_file.write_text("do not delete me", encoding="utf-8")
    user_json = mixed / "package.json"
    user_json.write_text('{"name": "app"}', encoding="utf-8")
    hex_dir = mixed / "ab"
    hex_dir.mkdir()
    user_in_hex = hex_dir / "notes.json"
    user_in_hex.write_text('{"note": "keep"}', encoding="utf-8")
    fake_cache = hex_dir / ("ab" + "0" * 62 + ".json")
    fake_cache.write_text('{"A": 0.9, "B": 0.1}', encoding="utf-8")

    args2 = parser.parse_args(["cache", "clear", "--cache-dir", str(mixed)])
    assert args2.fn(args2) == 0
    out2 = capsys.readouterr().out
    assert "cleared 1 cached judgment" in out2 and "preserved non-cache files" in out2
    assert not fake_cache.exists()
    assert user_file.exists() and user_file.read_text() == "do not delete me"
    assert user_json.exists()
    assert user_in_hex.exists()
