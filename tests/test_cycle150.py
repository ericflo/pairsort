"""Cycle 150 regression tests: serve.py null-alias fallbacks, port=0 bound banner, insert fusion parity, and ValueError hardening."""

from __future__ import annotations

import threading
import time

import httpx
import pytest

import pairsort
import pairsort.serve as srv_mod
from pairsort.api import as_judge
from pairsort.backends.base import JudgeBackend
from pairsort.cli import build_parser, main as cli_main
from pairsort.serve import handle_decisions, handle_estimate, handle_insert, handle_sort, serve
from pairsort.sorter import PairSorter


class _CaptureStateBackend(JudgeBackend):
    name = "capture"

    def __init__(self):
        super().__init__(cache_dir=None)
        self.states: list = []

    def _answer(self, state, questions):
        self.states.append(state)
        out = {}
        for k, q in questions.items():
            opts = list(q.options)
            if len(opts) == 2:
                va, vb = str(q.options[opts[0]]), str(q.options[opts[1]])
                p = 0.8 if len(va) >= len(vb) else 0.2
                out[k] = {opts[0]: p, opts[1]: 1.0 - p}
            else:
                out[k] = {o: 1.0 / len(opts) for o in opts}
        return out


def test_serve_null_alias_fallbacks_and_insert_fusion():
    b = _CaptureStateBackend()
    # 1. /v1/decisions: input=null must fall back to state
    resp = handle_decisions(
        b,
        {
            "input": None,
            "state": {"context": "preserved"},
            "questions": {"q": {"type": "choice", "instructions": "Pick?", "criteria": {"A": "long text", "B": "no"}}},
        },
    )
    assert resp["answers"]["q"]["choice"] == "A"
    assert b.states[-1] == {"context": "preserved"}

    # 2. /v1/sort: questions=null must fall back to by
    s_out = handle_sort(b, {"items": ["a", "bbb", "cc"], "questions": None, "by": "Longer?"})
    by_id = {it["id"]: it["text"] for it in s_out["items"]}
    assert by_id[s_out["ranking"][0]["id"]] == "bbb"

    # 3. /v1/insert: questions=null falls back to by, and fusion is forwarded
    i_out = handle_insert(
        b,
        {
            "result": s_out,
            "new_items": ["dddd"],
            "questions": None,
            "by": "Longer?",
            "fusion": "linear+pairwise",
        },
    )
    assert len(i_out["items"]) == 4
    assert "pairwise" in i_out["config"]["fusion"]


def test_serve_port_zero_prints_actual_bound_port_and_serves_routes(monkeypatch, capsys):
    bound: dict = {}
    orig_cls = srv_mod.ThreadingHTTPServer

    class _CapturingServer(orig_cls):
        def __init__(self, addr, handler):
            super().__init__(addr, handler)
            bound["httpd"] = self
            bound["port"] = self.server_address[1]

    monkeypatch.setattr(srv_mod, "ThreadingHTTPServer", _CapturingServer)
    j = as_judge(lambda q, a, b: 0.8 if len(a) > len(b) else 0.2)
    t = threading.Thread(target=serve, args=(j,), kwargs={"host": "127.0.0.1", "port": 0, "cors": True}, daemon=True)
    t.start()
    for _ in range(100):
        if "port" in bound:
            break
        time.sleep(0.01)
    assert "port" in bound and bound["port"] > 0
    port = bound["port"]
    try:
        with httpx.Client() as c:
            r_h = c.get(f"http://127.0.0.1:{port}/health")
            assert r_h.status_code == 200 and r_h.json()["ok"] is True
            r_m = c.get(f"http://127.0.0.1:{port}/v1/models")
            assert r_m.status_code == 200 and len(r_m.json()["data"]) == 1
            r_s = c.post(
                f"http://127.0.0.1:{port}/v1/sort",
                json={"items": ["short", "much longer"], "questions": None, "by": "Longer?"},
            )
            assert r_s.status_code == 200
            body_s = r_s.json()
            by_id_s = {it["id"]: it["text"] for it in body_s["items"]}
            assert by_id_s[body_s["ranking"][0]["id"]] == "much longer"
    finally:
        bound["httpd"].shutdown()
        t.join(timeout=2)
    banner = capsys.readouterr().out
    assert f"http://127.0.0.1:{port}" in banner
    assert ":0 " not in banner
    assert "/v1/models" in banner


def test_cli_insert_fusion_and_value_error_parity(tmp_path):
    # CLI insert parses --fusion and validates invalid fusion before backend construction
    p = build_parser()
    ns = p.parse_args(["insert", "board.json", "new.txt", "--fusion", "linear+meta"])
    assert ns.fusion == "linear+meta"
    with pytest.raises(SystemExit, match="unknown --fusion"):
        cli_main(["insert", "board.json", "new.txt", "--fusion", "bogus"])

    # serve.py ValueError normalization
    j = as_judge(lambda q, a, b: 0.5)
    with pytest.raises(ValueError, match="port"):
        serve(j, port=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_body_bytes"):
        serve(j, max_body_bytes=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_items"):
        handle_estimate({"n_items": []})
    with pytest.raises(ValueError, match="pair_strategy"):
        handle_estimate({"n_items": 5, "pair_strategy": 123})

    # api.estimate ValueError normalization
    for bad in (
        {"n_items": None},
        {"n_items": []},
        {"n_items": 5, "n_dims": None},
        {"n_items": 5, "max_pairs": {}},
        {"n_items": 5, "avg_item_chars": None},
        {"n_items": 5, "context_chars": []},
        {"n_items": 5, "input_usd_per_1m": {}},
        {"n_items": 5, "output_usd_per_1m": "free"},
    ):
        with pytest.raises(ValueError):
            pairsort.estimate(**bad)  # type: ignore[arg-type]

    # sorter.py _validate_pairs & _prepare_insert ValueError normalization
    with pytest.raises(ValueError, match="pair indices"):
        PairSorter._validate_pairs([(None, 1)], 3)
    with pytest.raises(ValueError, match="pair indices"):
        PairSorter._validate_pairs([([], 1)], 3)
    base = pairsort.sort(["a", "bb", "ccc"], "Longer?", judge=lambda q, a, b: 0.8 if len(a) > len(b) else 0.2)
    with pytest.raises(ValueError, match="pairs_per_item"):
        pairsort.insert(base, ["dddd"], judge=lambda q, a, b: 0.7, pairs_per_item=[])  # type: ignore[arg-type]
