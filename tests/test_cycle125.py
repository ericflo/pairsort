"""Cycle 125 regression tests: disk cache resilience, diagnostic backend fault isolation, env error messages & MCP non-finite id."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from pairsort.backends import CloudflareClefJudge, GeminiJudge
from pairsort.backends.base import Choice, JudgeBackend, default_cache_dir
from pairsort.cli import main as cli_main
from pairsort.mcp import handle_rpc_message
from pairsort.tools import dispatch_tool


class _CountJudge(JudgeBackend):
    name = "count"

    def __init__(self, cache_dir):
        super().__init__(cache_dir=cache_dir)
        self.calls = 0

    def _answer(self, state, choices):
        self.calls += 1
        return {k: {"A": 0.75, "B": 0.25} for k in choices}


def test_disk_cache_survives_corrupt_non_utf8_bytes(tmp_path):
    j = _CountJudge(cache_dir=tmp_path)
    q = Choice("Which?", {"A": "one", "B": "two"})
    key = j._cache_key("state", q)
    cache_file = j._cache_path(key)
    assert cache_file is not None
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    # Write invalid UTF-8 bytes to simulate a corrupted cache entry on disk.
    cache_file.write_bytes(b"\xff\xfe\x00not-utf8")

    # Must fall back cleanly to a cache miss instead of raising UnicodeDecodeError.
    ans = j.system_one("state", {"q": q})
    assert j.calls == 1
    assert ans["q"]["A"] == pytest.approx(0.75, abs=1e-4)

    # Subsequent call hits the refreshed cache cleanly.
    j2 = _CountJudge(cache_dir=tmp_path)
    ans2 = j2.system_one("state", {"q": q})
    assert j2.calls == 0
    assert ans2["q"]["A"] == pytest.approx(0.75, abs=1e-4)


def test_default_cache_dir_skips_regular_file_broken_symlink_and_blank_xdg(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv("PAIRSORT_CACHE", raising=False)

    # 1) Regular file named .pairsort_cache must be skipped in favor of XDG_CACHE_HOME.
    (work / ".pairsort_cache").write_text("not a dir", encoding="utf-8")
    xdg_dir = tmp_path / "xdg"
    xdg_dir.mkdir()
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))
    assert default_cache_dir() == xdg_dir / "pairsort"

    # 2) Broken symlink at .pairsort_cache must also be skipped, and whitespace-only XDG_CACHE_HOME ignored.
    (work / ".pairsort_cache").unlink()
    (work / ".pairsort_cache").symlink_to(tmp_path / "does_not_exist_target")
    home_dir = tmp_path / "home"
    (home_dir / ".cache").mkdir(parents=True)
    monkeypatch.setenv("XDG_CACHE_HOME", "   ")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home_dir))
    assert default_cache_dir() == home_dir / ".cache" / "pairsort"

    # 3) PAIRSORT_CACHE strips surrounding whitespace.
    monkeypatch.setenv("PAIRSORT_CACHE", f"  {tmp_path / 'explicit'}  ")
    assert default_cache_dir() == tmp_path / "explicit"


def test_env_validation_errors_name_offending_value_and_backends_diagnostics_never_crash(monkeypatch, capsys):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "bad account id")
    monkeypatch.setenv("CLOUDFLARE_CLEF_MODEL", "bad?model")
    monkeypatch.setenv("GEMINI_MODEL", "bad/model")
    monkeypatch.setenv("PAIRSORT_JEV_SURFACE", "bogus_surface")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    # Direct constructor errors must name the offending resolved value, not None.
    with pytest.raises(ValueError, match="bad\\?model"):
        CloudflareClefJudge()
    monkeypatch.delenv("CLOUDFLARE_CLEF_MODEL", raising=False)
    with pytest.raises(ValueError, match="bad account id"):
        CloudflareClefJudge()
    with pytest.raises(ValueError, match="bad/model"):
        GeminiJudge()

    # MCP / agent pairsort_backends tool must isolate per-provider config errors instead of crashing.
    snap = dispatch_tool("pairsort_backends", {})
    assert snap["providers"]["cloudflare"]["ready"] is False
    assert "bad account id" in snap["providers"]["cloudflare"]["error"]
    assert snap["providers"]["gemini"]["ready"] is False
    assert "bad/model" in snap["providers"]["gemini"]["error"]
    assert snap["providers"]["openrouter"]["ready"] is False
    assert "bogus_surface" in snap["providers"]["openrouter"]["error"]
    assert "openai" in snap["providers"]

    # CLI `pairsort backends` must also succeed and surface each invalid config cleanly.
    rc = cli_main(["backends"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "invalid" in out
    assert "bad account id" in out
    assert "bad/model" in out
    assert "bogus_surface" in out


def test_mcp_rejects_non_finite_float_request_ids():
    for bad_id in (float("nan"), float("inf"), float("-inf")):
        resp = handle_rpc_message({"jsonrpc": "2.0", "id": bad_id, "method": "ping"})
        assert resp is not None
        assert resp["id"] is None
        assert resp["error"]["code"] == -32600
