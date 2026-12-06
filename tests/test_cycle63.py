"""Cycle 63 regression tests: CLI --max-requests, quote/preset/dir handling, and api.py validation."""

from __future__ import annotations

import types

import pytest

import pairsort
from pairsort.api import _split_kwargs, as_judge
from pairsort.cli import _backend, _dims, _read_items, _validate_run_args, build_parser, main
from pairsort.sorter import PRESETS


def test_cli_max_requests_flag_validation_and_forwarding(monkeypatch, tmp_path):
    p = build_parser()
    args = p.parse_args(["sort", "items.txt", "Which?", "--max-requests", "0"])
    assert args.max_requests == 0
    _validate_run_args(args)  # 0 is valid (cache-only replay)

    bad = p.parse_args(["sort", "items.txt", "Which?", "--max-requests", "-1"])
    with pytest.raises(SystemExit, match="--max-requests must be >= 0"):
        _validate_run_args(bad)

    captured = {}

    class _DummyBackend:
        def available(self):
            return True

    def _fake_make_backend(spec, **kw):
        captured["spec"] = spec
        captured.update(kw)
        return _DummyBackend()

    monkeypatch.setattr("pairsort.cli.make_backend", _fake_make_backend)
    args_b = p.parse_args(
        ["sort", "items.txt", "Which?", "--judge", "ollama:qwen3", "--max-requests", "5", "--cache-dir", str(tmp_path)]
    )
    _backend(args_b)
    assert captured["max_requests"] == 5

    # Subcommands like compare, insert, audit, serve also accept --max-requests
    for argv in (
        ["compare", "a", "b", "Which?", "--max-requests", "2"],
        ["insert", "board.json", "new.txt", "--max-requests", "0"],
        ["audit", "--max-requests", "12"],
        ["serve", "--max-requests", "100"],
    ):
        parsed = p.parse_args(argv)
        assert parsed.max_requests is not None


def test_cli_dims_quote_unwrapping_and_preset_copy():
    # Internal trailing quote should NOT be mangled when outer quotes aren't balanced.
    ns = types.SimpleNamespace(questions=['fit=Which fits "A"', "tone='Which is warmer?'"], dim=None, preset=None)
    dims = _dims(ns)
    assert dims[0].name == "fit"
    assert dims[0].question == 'Which fits "A"'
    assert dims[1].name == "tone"
    assert dims[1].question == "Which is warmer?"

    # Balanced double quotes around a question containing internal quotes unwrap once.
    ns2 = types.SimpleNamespace(questions=['fit="Which fits "A""'], dim=None, preset=None)
    dims2 = _dims(ns2)
    assert dims2[0].question == 'Which fits "A"'

    # Empty quoted question raises clean SystemExit instead of empty Dimension.
    ns_empty = types.SimpleNamespace(questions=['fit=""'], dim=None, preset=None)
    with pytest.raises(SystemExit, match="empty question"):
        _dims(ns_empty)

    # Preset returns fresh copies, not the live PRESETS[name] list.
    ns_preset = types.SimpleNamespace(questions=[], dim=None, preset="papers")
    got = _dims(ns_preset)
    assert got is not PRESETS["papers"]
    assert got[0] is not PRESETS["papers"][0]


def test_cli_read_items_rejects_directory_cleanly(tmp_path):
    with pytest.raises(SystemExit, match="is a directory"):
        _read_items(str(tmp_path))

    # Also verified end-to-end via main()
    with pytest.raises(SystemExit, match="is a directory"):
        main(["sort", str(tmp_path), "Which is better?"])


def test_api_as_judge_cache_type_and_split_kwargs_bool_weight():
    with pytest.raises(TypeError, match="cache must be bool, path, or None"):
        as_judge(lambda q, a, b: 0.5, cache=123)  # type: ignore[arg-type]

    # Boolean tuple weight must be rejected by _split_kwargs and pairsort.sort
    with pytest.raises(TypeError, match="unknown option"):
        _split_kwargs({"useful": ("Which is more useful?", True)})

    with pytest.raises(TypeError, match="unknown option"):
        pairsort.sort(["a", "b"], judge=lambda q, a, b: 0.5, useful=("Which is more useful?", False))
