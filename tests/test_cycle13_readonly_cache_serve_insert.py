"""Cycle 13 tests: read-only cache fallback, default_cache_dir, serve POST /v1/insert, CLI insert partial save & --top guard."""

from __future__ import annotations

import socket
import threading
import time
import warnings
from pathlib import Path

import httpx
import numpy as np
import pytest

import pairsort
from pairsort import Choice, JudgeBackend, SortResult
from pairsort.api import FunctionJudge
from pairsort.backends.base import default_cache_dir
from pairsort.cli import main as cli_main
from pairsort.serve import handle_insert, handle_sort, serve


def _numeric_judge(q: str, a: str, b: str) -> float:
    va = float(a.split("=")[-1])
    vb = float(b.split("=")[-1])
    return float(1.0 / (1.0 + np.exp(-(va - vb) * 2.0)))


def test_readonly_cache_degrades_gracefully_and_default_cache_dir(tmp_path, monkeypatch):
    # 1. PAIRSORT_CACHE="" disables disk cache cleanly
    monkeypatch.setenv("PAIRSORT_CACHE", "")
    assert default_cache_dir() is None

    # 2. When CWD is read-only, default_cache_dir falls back to XDG_CACHE_HOME/pairsort
    monkeypatch.delenv("PAIRSORT_CACHE", raising=False)
    xdg = tmp_path / "xdg_cache"
    xdg.mkdir()
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    orig_access = pairsort.backends.base.os.access

    def fake_access(path, mode):
        p = Path(path).resolve()
        if p == Path.cwd().resolve() or p == (Path.cwd() / ".pairsort_cache").resolve():
            return False
        return orig_access(path, mode)

    monkeypatch.setattr("pairsort.backends.base.os.access", fake_access)
    resolved = default_cache_dir()
    assert resolved == xdg / "pairsort"

    # 3. _cache_put hitting PermissionError warns once, never crashes, and keeps in-memory LRU cache working!
    class SimpleJudge(JudgeBackend):
        name = "simple"

        def _answer(self, state, questions):
            self.usage.add(requests=1)
            return {k: {"A": 0.8, "B": 0.2} for k in questions}

    # Point cache_dir at an existing regular file so mkdir(parents=True) fails with OSError (FileExistsError / NotADirectoryError)
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file", encoding="utf-8")
    j = SimpleJudge(cache_dir=blocker)

    q = {"q1": Choice("Which?", {"A": "one", "B": "two"})}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ans1 = j.system_one("ctx", q)
        ans2 = j.system_one("ctx", q)
    assert ans1["q1"]["A"] == pytest.approx(0.8)
    assert ans2["q1"]["A"] == pytest.approx(0.8)
    assert j.usage.requests == 1
    assert j.usage.cache_hits == 1
    assert len(caught) == 1
    assert "not writable" in str(caught[0].message)


def test_serve_v1_insert_endpoint_and_validation():
    backend = FunctionJudge(_numeric_judge, cache_dir=None)

    base_dict = handle_sort(backend, {"items": ["val=1", "val=3", "val=5"], "questions": "Which is larger?"})
    upd_dict = handle_insert(
        backend,
        {"result": base_dict, "new_items": ["val=9", "val=0"], "questions": "Which is larger?", "pairs_per_item": 4},
    )
    assert len(upd_dict["items"]) == 5
    assert upd_dict["ranking"][0]["id"] == "item4"  # val=9

    with pytest.raises(ValueError, match="required"):
        handle_insert(backend, {"result": base_dict})

    # Live HTTP roundtrip: /v1/sort -> /v1/insert
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    t = threading.Thread(target=serve, args=(backend, "127.0.0.1", port), daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(30):
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.05)

    assert "/v1/insert" in httpx.get(f"{base_url}/health", timeout=2.0).json()["endpoints"]
    r1 = httpx.post(f"{base_url}/v1/sort", json={"items": ["val=2", "val=4", "val=6"], "questions": "Which is larger?"}, timeout=5.0)
    assert r1.status_code == 200
    r2 = httpx.post(
        f"{base_url}/v1/insert",
        json={"result": r1.json(), "new_items": ["val=10"], "questions": "Which is larger?"},
        timeout=5.0,
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert len(body2["items"]) == 4
    top_id = body2["ranking"][0]["id"]
    top_text = next(it["text"] for it in body2["items"] if it["id"] == top_id)
    assert top_text == "val=10"


def test_cli_insert_partial_save_on_budget_exceeded_and_top_validation(tmp_path, monkeypatch):
    # 1. --top 0 fails cleanly with SystemExit
    in_file = tmp_path / "nums.txt"
    in_file.write_text("val=1\nval=2\nval=3\n", encoding="utf-8")
    monkeypatch.setattr("pairsort.cli._backend", lambda args: FunctionJudge(_numeric_judge, cache_dir=None))
    with pytest.raises(SystemExit, match="--top must be >= 1"):
        cli_main(["sort", str(in_file), "Which is larger?", "--top", "0", "-q"])

    # 2. CLI `insert` saves partial result on BudgetExceededError (exit code 3)
    board = tmp_path / "board.json"
    pairsort.sort(["val=1", "val=3", "val=5"], "Which is larger?", judge=_numeric_judge).save(board)
    new_f = tmp_path / "new.txt"
    new_f.write_text("val=7\nval=9\n", encoding="utf-8")
    out_partial = tmp_path / "partial_insert.json"

    class CostlyInsertJudge(JudgeBackend):
        name = "costly-ins"
        max_concurrency = 1

        def _answer(self, state, questions):
            out = {}
            for k, q in questions.items():
                opts = list(q.options)
                p = _numeric_judge(str(q.instructions), str(q.options[opts[0]]), str(q.options[opts[1]]))
                out[k] = {opts[0]: p, opts[1]: 1.0 - p}
                self.usage.add(requests=1, cost_usd=0.05)
            return out

    # Default batch = max(2, 2*2) = 4 pairs = 8 requests = $0.40; cap $0.45 completes chunk 1 (4 pairs) and trips on chunk 2!
    monkeypatch.setattr(
        "pairsort.cli._backend",
        lambda args: CostlyInsertJudge(cache_dir=None, max_cost_usd=args.max_cost),
    )
    rc = cli_main([
        "insert", str(board), str(new_f), "Which is larger?",
        "--pairs-per-item", "6", "--max-cost", "0.45", "--out", str(out_partial), "-q",
    ])
    assert rc == 3
    assert out_partial.exists()
    reloaded = SortResult.load(out_partial)
    assert reloaded.usage["new_pairs"] > 0
