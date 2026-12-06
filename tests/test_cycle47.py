"""Cycle 47 tests: dynamic PAIRSORT_CACHE in CLI, JudgeBackend budget validation, UTC parse_retry_after, CLI shorthand weights."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import pytest

from pairsort.api import FunctionJudge
from pairsort.backends import make_backend
from pairsort.backends.base import parse_retry_after
from pairsort.cli import _backend, _dims, build_parser


def test_judge_backend_and_make_backend_validate_budget_caps():
    with pytest.raises(ValueError, match="max_cost_usd"):
        FunctionJudge(lambda q, a, b: 0.5, max_cost_usd=float("nan"))
    with pytest.raises(ValueError, match="max_cost_usd"):
        FunctionJudge(lambda q, a, b: 0.5, max_cost_usd=-0.01)
    with pytest.raises(ValueError, match="max_requests"):
        FunctionJudge(lambda q, a, b: 0.5, max_requests=-1)
    # max_requests=0 is valid (cache-only mode: allows zero live requests)
    assert FunctionJudge(lambda q, a, b: 0.5, max_requests=0).max_requests == 0

    with pytest.raises(ValueError, match="max_cost_usd"):
        make_backend("ollama:llama3.2", max_cost_usd=float("inf"))
    with pytest.raises(ValueError, match="max_requests"):
        make_backend("ollama:llama3.2", max_requests=-1)


def test_parse_retry_after_treats_naive_http_date_as_utc():
    target_ts = time.time() + 12.0
    dt_utc = datetime.fromtimestamp(target_ts, tz=timezone.utc)
    # Naive HTTP-date string without GMT/UTC suffix
    naive_header = dt_utc.strftime("%a, %d %b %Y %H:%M:%S")
    secs = parse_retry_after(naive_header, cap=60.0)
    assert secs is not None
    assert 8.0 <= secs <= 15.0


def test_cli_honors_runtime_pairsort_cache_env_and_shorthand_weights(tmp_path, capsys, monkeypatch):
    parser = build_parser()

    # 1) PAIRSORT_CACHE="" disables disk cache dynamically in CLI _backend() and cache stats/clear
    monkeypatch.setenv("PAIRSORT_CACHE", "")
    args = parser.parse_args(["sort", "x.txt", "Which?", "--judge", "ollama:llama3.2"])
    b = _backend(args)
    try:
        assert b._cache_dir is None
    finally:
        b.close()

    args_stats = parser.parse_args(["cache", "stats", "--json"])
    assert args_stats.fn(args_stats) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["cache_dir"] is None and info["entries"] == 0

    # 2) PAIRSORT_CACHE=<custom path> picked up dynamically without re-importing cli
    custom = tmp_path / "dyn_cache"
    monkeypatch.setenv("PAIRSORT_CACHE", str(custom))
    args2 = parser.parse_args(["sort", "x.txt", "Which?", "--judge", "ollama:llama3.2"])
    b2 = _backend(args2)
    try:
        assert b2._cache_dir == custom
    finally:
        b2.close()

    # 3) Shorthand signed & leading-dot CLI weights
    args_w = parser.parse_args(
        ["sort", "x.txt", 'fast:+.5="Which is faster?"', 'cost:-.25="Which costs more?"', 'useful:+2="Which is useful?"']
    )
    dims = _dims(args_w)
    assert [d.name for d in dims] == ["fast", "cost", "useful"]
    assert [d.weight for d in dims] == pytest.approx([0.5, -0.25, 2.0])
