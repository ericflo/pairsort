"""Cycle 111 regression tests: serve.py short-read body framing, compact & compare/sort/insert validation, CLI BrokenPipeError & leaderboard resilience."""

from __future__ import annotations

import io

import pytest

from pairsort.api import FunctionJudge
from pairsort.cli import main as cli_main
from pairsort.serve import _read_request_body, handle_compare, handle_insert, handle_sort, serve


class _ShortReader:
    def __init__(self, data: bytes, step: int = 2):
        self._buf = io.BytesIO(data)
        self._step = step

    def readline(self, limit: int = -1) -> bytes:
        return self._buf.readline(limit)

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            return self._buf.read()
        return self._buf.read(min(n, self._step))


def _len_judge(q, a, b):
    return 0.85 if len(a) > len(b) else (0.15 if len(a) < len(b) else 0.5)


def test_serve_read_request_body_handles_short_reads_for_content_length_and_chunked():
    payload = b'{"hello":"world","n":123}'
    got_cl = _read_request_body(_ShortReader(payload, step=3), {"Content-Length": str(len(payload))}, 1024)
    assert got_cl == payload

    chunked = f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n0\r\n\r\n"
    got_ch = _read_request_body(_ShortReader(chunked, step=4), {"Transfer-Encoding": "chunked"}, 1024)
    assert got_ch == payload


def test_serve_compare_sort_insert_validation_and_compact_flag():
    backend = FunctionJudge(_len_judge, cache_dir=None)

    # handle_compare rejects boolean a/b and non-string question/objective.
    for bad_body, pat in [
        ({"a": True, "b": "yy"}, "booleans"),
        ({"a": "x", "b": False}, "booleans"),
        ({"a": "x", "b": "yy", "question": 123}, "question"),
        ({"a": "x", "b": "yy", "objective": {"k": 1}}, "objective"),
    ]:
        with pytest.raises(ValueError, match=pat):
            handle_compare(backend, bad_body)

    # handle_sort and handle_insert validate objective & compact, and honor compact=True.
    with pytest.raises(ValueError, match="compact"):
        handle_sort(backend, {"items": ["a", "bb"], "questions": "Longer?", "compact": "yes"})
    with pytest.raises(ValueError, match="objective"):
        handle_sort(backend, {"items": ["a", "bb"], "questions": "Longer?", "objective": 99})

    sorted_compact = handle_sort(backend, {"items": ["a", "bb", "ccc"], "questions": "Longer?", "compact": True})
    assert "pairwise_edges" in sorted_compact and "pairwise" not in sorted_compact

    with pytest.raises(ValueError, match="compact"):
        handle_insert(backend, {"result": sorted_compact, "new_items": ["dddd"], "compact": 1})
    with pytest.raises(ValueError, match="objective"):
        handle_insert(backend, {"result": sorted_compact, "new_items": ["dddd"], "objective": True})

    inserted_compact = handle_insert(
        backend,
        {"result": sorted_compact, "new_items": ["dddd"], "compact": True},
    )
    assert "pairwise_edges" in inserted_compact and inserted_compact["ranking"][0]["id"] == "item4"

    # serve() validates host string.
    for bad_host in ("", "   ", 123):
        with pytest.raises(ValueError, match="host"):
            serve(backend, host=bad_host, port=0)  # type: ignore[arg-type]


def test_cli_broken_pipe_exits_cleanly_without_stderr(monkeypatch, capsys):
    def _boom_print(*args, **kwargs):
        raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr("builtins.print", _boom_print)
    rc = cli_main(["estimate", "10"])
    assert rc == 0
    assert capsys.readouterr().err == ""


def test_cli_backends_leaderboard_tolerates_missing_and_non_numeric_rows(monkeypatch, capsys):
    rows = [
        {
            "rank": None,
            "model": None,
            "organization": "org",
            "full_score": "N/A",
            "params_b": True,
            "kind": "jev",
            "latency_median_ms": float("nan"),
            "model_url": None,
            "is_jev": True,
        },
        {
            "rank": 1,
            "model": "clean-model",
            "organization": "org",
            "full_score": 74.5,
            "params_b": 8.4,
            "kind": "jev",
            "latency_median_ms": 12.3,
            "model_url": "https://huggingface.co/org/clean-model",
            "is_jev": False,
        },
    ]

    monkeypatch.setattr("pairsort.backends.fetch_decision_index", lambda **kw: rows)
    rc = cli_main(["backends", "--leaderboard", "--limit", "5"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "? [Jev]" in out
    assert "clean-model" in out and "74.50" in out and "8.4B" in out
