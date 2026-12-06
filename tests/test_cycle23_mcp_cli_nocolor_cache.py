"""Cycle 23 tests: MCP initialize instructions, pairsort_backends default_judge, NO_COLOR/pipe CLI, compare tie, /tmp cache fallback."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pairsort
from pairsort.backends.base import default_cache_dir
from pairsort.cli import _c, _summary, build_parser
from pairsort.mcp import handle_rpc_message
from pairsort.tools import dispatch_tool


def test_mcp_initialize_instructions_and_backends_default_judge(monkeypatch):
    resp = handle_rpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
    assert resp is not None
    instr = resp["result"].get("instructions", "")
    assert "pairsort_sort" in instr and "focus_top_k" in instr

    monkeypatch.setenv("PAIRSORT_JUDGE", "vllm:http://127.0.0.1:8000#vllm-sr/d3")
    snap = dispatch_tool("pairsort_backends", {})
    assert snap["default_judge"] == "vllm:http://127.0.0.1:8000#vllm-sr/d3"
    assert snap["default_judge_source"] == "PAIRSORT_JUDGE"


def test_cli_no_color_non_tty_and_compare_exact_tie(capsys, monkeypatch):
    class _FakeTTY:
        def isatty(self) -> bool:
            return True

    # Under NO_COLOR=1, even a TTY emits zero ANSI escapes
    monkeypatch.setenv("NO_COLOR", "1")
    assert "\033[" not in _c("32", "hello", _FakeTTY())

    # Without NO_COLOR, TTY gets ANSI while non-TTY (piped) gets clean plain text
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert "\033[32m" in _c("32", "hello", _FakeTTY())

    res = pairsort.sort(["a", "bb", "ccc"], "Which?", judge=lambda q, a, b: 0.8 if len(a) > len(b) else 0.2)
    _summary(res)
    out = capsys.readouterr().out
    assert "\033[" not in out
    assert "#1 is" in out

    # cmd_compare exact tie reports "tie" instead of "50% sure the second is better"
    import pairsort.cli as cli_mod

    monkeypatch.setattr(cli_mod, "_backend", lambda args: pairsort.as_judge(lambda q, a, b: 0.5))
    parser = build_parser()
    args = parser.parse_args(["compare", "alpha", "beta", "Which?"])
    assert args.fn(args) == 0
    cmp_out = capsys.readouterr().out
    assert cmp_out.startswith("tie")
    assert "second is better" not in cmp_out


def test_default_cache_dir_falls_back_to_tmpdir_when_cwd_and_xdg_unwritable(tmp_path, monkeypatch):
    monkeypatch.delenv("PAIRSORT_CACHE", raising=False)
    ro_cwd = tmp_path / "ro_cwd"
    ro_xdg = tmp_path / "ro_xdg"
    ro_cwd.mkdir()
    ro_xdg.mkdir()
    monkeypatch.chdir(ro_cwd)
    monkeypatch.setenv("XDG_CACHE_HOME", str(ro_xdg))

    orig_access = os.access

    def fake_access(path, mode):
        p_str = str(path)
        if str(ro_cwd) in p_str or str(ro_xdg) in p_str or p_str == ".pairsort_cache":
            return False
        return orig_access(path, mode)

    monkeypatch.setattr(os, "access", fake_access)
    d = default_cache_dir()
    assert d is not None
    assert Path(tempfile.gettempdir()) in d.parents
    assert "pairsort_cache" in d.name
