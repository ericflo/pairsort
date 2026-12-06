"""Cycle 40 tests: lossless calibrated Profile blend_weights across save/load/insert, compare max_requests, MCP JSON-RPC hardening, couple auto/wlw/bt checks, leaderboard safety."""

from __future__ import annotations

import asyncio
import io
import json

import httpx
import numpy as np
import pytest

import pairsort
from pairsort.backends import BackendUnavailable, BudgetExceededError, fetch_decision_index
from pairsort.calibrate import Profile
from pairsort.couple import bradley_terry, couple, wlw
from pairsort.mcp import handle_rpc_message, serve_stdio
from pairsort.pairwise import PairwiseMatrix
from pairsort.result import SortResult
from pairsort.serve import handle_compare


def test_calibrated_profile_blend_weights_survive_save_load_and_insert(tmp_path):
    # Two opposing dimensions: d_pos favors longer text, d_neg favors shorter text.
    # Calibrated Option-A profile gives d_pos=+3.0 and d_neg=-2.0 (strongly favors long text!).
    prof = Profile(
        temperatures={"d_pos": 1.4, "d_neg": 1.1},
        blend_weights={"d_pos": 3.0, "d_neg": -2.0},
        blend_bias=0.25,
    )

    def judge(q, a, b):
        if "longer" in q:
            return 0.85 if len(a) > len(b) else 0.15
        return 0.85 if len(a) < len(b) else 0.15

    dims = {"d_pos": "Which is longer?", "d_neg": "Which is shorter?"}
    res = pairsort.sort(["a", "bb", "ccc", "dddd"], dims, judge=judge, profile=prof)
    assert res.config["profile_blend_weights"] == {"d_pos": 3.0, "d_neg": -2.0}
    assert res.config["profile_blend_bias"] == pytest.approx(0.25)
    assert res.sorted[0] == "dddd"

    # Save -> reload -> insert WITHOUT passing profile or questions: learned weights MUST survive!
    p = tmp_path / "calibrated_run.json"
    res.save(p)
    reloaded = SortResult.load(p)
    res2 = pairsort.insert(reloaded, ["eeeee"], judge=judge)
    assert res2.weights == {"d_pos": 3.0, "d_neg": -2.0}
    assert res2.config["profile_blend_weights"] == {"d_pos": 3.0, "d_neg": -2.0}
    assert res2.config["temperatures"]["d_pos"] == pytest.approx(1.4)
    assert res2.sorted[0] == "eeeee"
    assert res2.sorted[-1] == "a"


def test_compare_acompare_sorter_and_serve_enforce_max_requests():
    fn = lambda q, a, b: 0.8 if len(a) > len(b) else 0.2

    # compare asks 2 orders (2 requests on FunctionJudge) -> max_requests=1 raises BudgetExceededError!
    with pytest.raises(BudgetExceededError):
        pairsort.compare("long", "s", "Which?", judge=fn, max_requests=1)

    with pytest.raises(BudgetExceededError):
        asyncio.run(pairsort.acompare("long", "s", "Which?", judge=fn, max_requests=1))

    with pytest.raises(BudgetExceededError):
        pairsort.sorter().judge(fn).max_requests(1).compare("long", "s", "Which?")

    with pytest.raises(BudgetExceededError):
        asyncio.run(pairsort.sorter().judge(fn).max_requests(1).acompare("long", "s", "Which?"))

    # serve.handle_compare forwards max_requests too
    b = pairsort.as_judge(fn)
    with pytest.raises(BudgetExceededError):
        handle_compare(b, {"a": "long", "b": "s", "max_requests": 1})


def test_mcp_hardens_non_dict_params_non_string_method_and_negative_content_length():
    # 1) Non-dict params returns JSON-RPC -32602 (never crashes with AttributeError)
    r_list = handle_rpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": ["bad"]})
    assert r_list is not None and r_list["error"]["code"] == -32602

    # 2) Non-string method returns JSON-RPC -32600 Invalid Request
    r_meth = handle_rpc_message({"jsonrpc": "2.0", "id": 2, "method": 123, "params": {}})
    assert r_meth is not None and r_meth["error"]["code"] == -32600

    # 3) tools/call error carries structuredContent + valid JSON
    r_err = handle_rpc_message({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "no_such_tool"}})
    assert r_err is not None
    assert r_err["result"]["isError"] is True
    assert "error" in r_err["result"]["structuredContent"]

    # 4) Negative Content-Length returns -32700 Parse error and keeps server alive for subsequent messages
    payload_ok = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}).encode("utf-8")
    raw_in = (
        b"Content-Length: -5\r\n\r\n"
        + f"Content-Length: {len(payload_ok)}\r\n\r\n".encode("ascii")
        + payload_ok
    )
    out_buf = io.BytesIO()
    rc = serve_stdio(stdin=io.BytesIO(raw_in), stdout=out_buf)
    assert rc == 0
    out_text = out_buf.getvalue().decode("utf-8")
    assert "-32700" in out_text
    assert '"id":9' in out_text


def test_couple_auto_short_circuits_and_validates_bt_and_wlw():
    # Empty graph wlw returns uniform without linear-system issues
    empty = PairwiseMatrix(5)
    c_wlw = wlw(empty)
    assert np.allclose(c_wlw.posterior, 0.2)

    with pytest.raises(ValueError, match="prior"):
        wlw(empty, prior=-0.1)
    with pytest.raises(ValueError, match="max_iter"):
        bradley_terry(empty, max_iter=0)
    with pytest.raises(ValueError, match="tol"):
        bradley_terry(empty, tol=0.0)

    # couple(m, "auto") skips m.P allocation when m.k > max_pkpd_k or incomplete
    class _SpyMatrix(PairwiseMatrix):
        p_reads = 0

        @property
        def P(self):
            type(self).p_reads += 1
            return super().P

    sparse = _SpyMatrix(20)
    sparse.add(0, 1, 0.8)
    _SpyMatrix.p_reads = 0
    c = couple(sparse, "auto")
    assert c.method == "bt"
    assert _SpyMatrix.p_reads == 0


def test_fetch_decision_index_rejects_malformed_non_dict_payload(monkeypatch):
    def fake_get(url, timeout=15.0, follow_redirects=True):
        return httpx.Response(200, json=["not", "an", "object"], request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)
    with pytest.raises(BackendUnavailable, match="unexpected leaderboard response"):
        fetch_decision_index(limit=5)
