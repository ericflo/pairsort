"""Cycle 36 regression tests: finite Dimension.weight validation, rank_intervals n_samples guard,
AnthropicJudge case-insensitive tool-output keys, Gemini 2.5 Pro auto verbal fast-path, and
CLI fail-fast empty-items checks before backend initialization."""

from __future__ import annotations

import json

import httpx
import pytest

import pairsort
from pairsort.backends import AnthropicJudge, GeminiJudge
from pairsort.backends.base import Choice
from pairsort.cli import main as cli_main
from pairsort.result import Dimension


@pytest.mark.parametrize("bad_w", [float("nan"), float("inf"), float("-inf")])
def test_dimension_rejects_non_finite_weights_before_judging(bad_w):
    calls = []
    with pytest.raises(ValueError, match="finite"):
        Dimension("q", "Better?", weight=bad_w)
    with pytest.raises(ValueError, match="finite"):
        pairsort.sort(["a", "b"], {"q": ("Better?", bad_w)}, judge=lambda q, a, b: calls.append(1) or 0.7, cache=False)
    assert len(calls) == 0


def test_rank_intervals_validates_n_samples():
    res = pairsort.sort(["a", "b"], "Better?", judge=lambda q, a, b: 0.8 if a < b else 0.2, cache=False)
    with pytest.raises(ValueError, match="n_samples"):
        res.rank_intervals(n_samples=0)
    with pytest.raises(ValueError, match="n_samples"):
        res.rank_intervals(n_samples=-5)


def test_anthropic_judge_accepts_lowercase_tool_probability_keys():
    """AnthropicJudge must normalize tool_use probability keys case-insensitively."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu_1",
                        "name": "submit_judgment",
                        "input": {"probabilities": {"a": 0.85, "b": 0.15}},
                    }
                ],
                "usage": {"input_tokens": 50, "output_tokens": 15},
            },
        )

    j = AnthropicJudge(model="claude-haiku-4-5-20251001", api_key="k", cache_dir=None)
    j._client = httpx.Client(transport=httpx.MockTransport(handler))
    ans = j.system_one("ctx", {"q": Choice("Better?", {"A": "first", "B": "second"})})
    assert ans["q"]["A"] == pytest.approx(0.85, abs=1e-3)
    assert ans["q"]["B"] == pytest.approx(0.15, abs=1e-3)
    j.close()


def test_gemini_25_pro_skips_logprobs_probe_in_auto_mode():
    """Gemini 2.5 Pro goes straight to schema JSON in mode='auto' without wasting a 1-token logprobs probe."""
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"A": 0.8, "B": 0.2}'}]}}],
                "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 12},
            },
        )

    gj = GeminiJudge(model="gemini-2.5-pro", api_key="k", mode="auto", cache_dir=None)
    assert gj._logprobs_ok is False
    gj._client = httpx.Client(transport=httpx.MockTransport(handler))
    ans = gj.system_one("ctx", {"q": Choice("Better?", {"A": "x", "B": "y"})})
    assert len(seen_bodies) == 1
    assert "responseLogprobs" not in seen_bodies[0]["generationConfig"]
    assert seen_bodies[0]["generationConfig"]["maxOutputTokens"] >= 512
    assert ans["q"]["A"] == pytest.approx(0.8, abs=1e-3)
    gj.close()


def test_cli_fails_fast_on_empty_items_before_backend_init(tmp_path, monkeypatch):
    """CLI sort/insert/calibrate must exit cleanly on empty items before constructing a backend."""
    backend_called = []
    monkeypatch.setattr("pairsort.cli._backend", lambda args: backend_called.append(True))

    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("\n   \n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no items found"):
        cli_main(["sort", str(empty_txt), "Better?"])

    board = tmp_path / "board.json"
    pairsort.sort(["a", "b"], "Better?", judge=lambda q, a, b: 0.7, cache=False).save(board)
    with pytest.raises(SystemExit, match="no new items found"):
        cli_main(["insert", str(board), str(empty_txt)])

    empty_json = tmp_path / "empty.json"
    empty_json.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit, match="no items found"):
        cli_main(["calibrate", str(empty_json)])

    assert len(backend_called) == 0
