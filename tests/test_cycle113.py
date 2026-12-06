"""Cycle 113 regression tests: incremental insert stop_confidence & focus_top_k inheritance across PairSorter/API/CLI/serve, plus VLLMJudge URL/protocol/model-discovery hardening."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import httpx
import pytest

import pairsort
from pairsort.api import FunctionJudge
from pairsort.backends.base import Choice
from pairsort.backends.jev import VLLMJudge
from pairsort.cli import main as cli_main
from pairsort.serve import handle_insert


def _sharp_score_judge(scores: dict[str, float]):
    def _fn(q, a, b):
        return 1.0 / (1.0 + math.exp(-3.0 * (scores[a] - scores[b])))

    return _fn


def test_insert_and_ainsert_honor_and_inherit_stop_confidence_and_focus_top_k():
    # 12-item board with a clearly separated top-2 tier.
    items = [f"cand_{i:02d}" for i in range(12)]
    scores = {f"cand_{i:02d}": (10.0 if i < 2 else -0.1 * i) for i in range(12)}
    scores["cand_weak_1"] = -5.0
    fn = _sharp_score_judge(scores)

    base = pairsort.sort(items, "Better?", judge=fn, focus_top_k=2, stop_confidence=0.90, cache=False)
    assert base.config["focus_top_k"] == 2 and base.config["stop_confidence"] == 0.90

    # Sync insert inherits focus_top_k & stop_confidence and stops early well before pairs_per_item=10.
    ins_sync = pairsort.insert(base, ["cand_weak_1"], judge=fn, pairs_per_item=10, cache=False)
    assert ins_sync.config["focus_top_k"] == 2 and ins_sync.config["stop_confidence"] == 0.90
    assert ins_sync.usage["new_pairs"] < 10
    assert "separation confidence" in ins_sync.config["stop_reason"]

    # Async ainsert behaves identically and stops early too.
    ins_async = asyncio.run(pairsort.ainsert(base, ["cand_weak_1"], judge=fn, pairs_per_item=10, cache=False))
    assert ins_async.usage["new_pairs"] == ins_sync.usage["new_pairs"]
    assert ins_async.ids == ins_sync.ids
    assert "separation confidence" in ins_async.config["stop_reason"]

    # Explicitly passing stop_confidence=None disables inherited early stopping and uses full budget.
    ins_full = pairsort.insert(base, ["cand_weak_1"], judge=fn, pairs_per_item=10, stop_confidence=None, cache=False)
    assert ins_full.config["stop_confidence"] is None
    assert ins_full.usage["new_pairs"] == 10


def test_cli_and_serve_insert_forward_stop_confidence(tmp_path: Path, monkeypatch):
    items = [f"c{i}" for i in range(10)]
    scores = {f"c{i}": (10.0 if i < 2 else -0.1 * i) for i in range(10)}
    scores["tail_new"] = -5.0
    fn = _sharp_score_judge(scores)

    base = pairsort.sort(items, "Better?", judge=fn, focus_top_k=2, stop_confidence=0.90, cache=False)
    board = tmp_path / "board.json"
    out_board = tmp_path / "board_out.json"
    new_file = tmp_path / "new.txt"
    base.save(board)
    new_file.write_text("tail_new\n", encoding="utf-8")

    # Serve handle_insert forwards stop_confidence cleanly.
    backend = FunctionJudge(fn, cache_dir=None)
    served = handle_insert(
        backend,
        {
            "result": base.to_dict(),
            "new_items": ["tail_new"],
            "pairs_per_item": 9,
            "focus_top_k": 2,
            "stop_confidence": 0.90,
        },
    )
    assert served["usage"]["new_pairs"] < 9
    assert "separation confidence" in served["config"]["stop_reason"]

    # CLI insert accepts --stop-confidence and inherits saved config.
    monkeypatch.setattr("pairsort.cli._backend", lambda args: FunctionJudge(fn, cache_dir=None))
    rc = cli_main([
        "insert",
        str(board),
        str(new_file),
        "--pairs-per-item",
        "9",
        "--stop-confidence",
        "0.90",
        "--out",
        str(out_board),
        "-q",
    ])
    assert rc == 0
    reloaded = pairsort.SortResult.load(out_board)
    assert reloaded.usage["new_pairs"] < 9
    assert "separation confidence" in reloaded.config["stop_reason"]


def test_vllm_judge_normalizes_schemeless_url_protocol_and_blank_model_discovery(monkeypatch):
    monkeypatch.setenv("VLLM_BASE_URL", "127.0.0.1:8000/v1")
    vj = VLLMJudge(protocol=" AUTO ", cache_dir=None)
    assert vj.base_url == "http://127.0.0.1:8000/v1"
    assert vj._root_url == "http://127.0.0.1:8000"
    assert vj.protocol == "auto"

    # Model discovery must skip whitespace-only IDs and pick the first non-blank model ID.
    def transport(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "   "}, {"id": "  vllm-sr/d3  "}]})
        if req.url.path == "/v1/systemone":
            return httpx.Response(
                200,
                json={"answers": {"q": {"type": "choice", "choice": "A", "probabilities": {"A": 0.8, "B": 0.2}}}},
            )
        return httpx.Response(404)

    vj._sys1._client = httpx.Client(transport=httpx.MockTransport(transport))
    out = vj.system_one("s", {"q": Choice("Better?", {"A": "a", "B": "b"})})
    assert vj.model == "vllm-sr/d3"
    assert out["q"]["A"] == pytest.approx(0.8)
    vj.close()

    # Non-string protocol fails cleanly with ValueError.
    with pytest.raises(ValueError, match="vllm protocol"):
        VLLMJudge(protocol=123)  # type: ignore[arg-type]
