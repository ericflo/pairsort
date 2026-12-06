"""Cycle 127 regression tests: serve duplicate Transfer-Encoding guard, BOM JSON POST, tau/delta forwarding & Coupled shape guards."""
from __future__ import annotations

import email.message
import io
import json
import socket
import threading
import urllib.request

import numpy as np
import pytest

from pairsort.api import FunctionJudge
from pairsort.couple import Coupled
from pairsort.serve import _read_request_body, handle_insert, handle_sort, serve


def test_serve_rejects_duplicate_transfer_encoding_headers():
    headers = email.message.Message()
    headers.add_header("Transfer-Encoding", "chunked")
    headers.add_header("Transfer-Encoding", "gzip")
    with pytest.raises(ValueError, match="duplicate Transfer-Encoding"):
        _read_request_body(io.BytesIO(b"0\r\n\r\n"), headers, 1024)

    headers_dup = email.message.Message()
    headers_dup.add_header("Transfer-Encoding", "chunked")
    headers_dup.add_header("Transfer-Encoding", "chunked")
    with pytest.raises(ValueError, match="duplicate Transfer-Encoding"):
        _read_request_body(io.BytesIO(b"0\r\n\r\n"), headers_dup, 1024)

    # Single valid Transfer-Encoding: chunked still works cleanly.
    ok_headers = email.message.Message()
    ok_headers.add_header("Transfer-Encoding", "chunked")
    assert _read_request_body(io.BytesIO(b"4\r\ntest\r\n0\r\n\r\n"), ok_headers, 1024) == b"test"


def test_serve_sort_and_insert_forward_tau_and_delta():
    backend = FunctionJudge(lambda q, a, b: 0.9 if len(a) > len(b) else 0.1, cache_dir=None)
    res = handle_sort(
        backend,
        {
            "items": ["a", "bb", "ccc", "dddd"],
            "questions": "Which is longer?",
            "tau": 0.99,
            "delta": 0.25,
        },
    )
    assert res["abstained"] is True
    assert res["config"]["tau"] == pytest.approx(0.99)
    assert res["config"]["delta_explicit"] == pytest.approx(0.25)

    # Insert inherits tau/delta, and explicit override on /v1/insert takes precedence.
    ins_inherited = handle_insert(backend, {"result": res, "new_items": ["eeeee"]})
    assert ins_inherited["config"]["tau"] == pytest.approx(0.99)
    assert ins_inherited["config"]["delta_explicit"] == pytest.approx(0.25)

    ins_override = handle_insert(
        backend,
        {"result": res, "new_items": ["eeeee"], "tau": 0.1, "delta": 0.01},
    )
    assert ins_override["config"]["tau"] == pytest.approx(0.1)
    assert ins_override["config"]["delta_explicit"] == pytest.approx(0.01)


def test_serve_http_accepts_utf8_bom_json_payload():
    backend = FunctionJudge(lambda q, a, b: 0.9 if len(a) > len(b) else 0.1, cache_dir=None)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    # Start server on ephemeral port in daemon thread.
    t = threading.Thread(target=serve, args=(backend, "127.0.0.1", port), daemon=True)
    t.start()

    # Wait briefly for socket bind.
    for _ in range(50):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
                if r.status == 200:
                    break
        except Exception:
            import time
            time.sleep(0.02)

    bom_body = b"\xef\xbb\xbf" + json.dumps({"n_items": 5, "n_dims": 2}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/estimate",
        data=bom_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=2.0) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert data["n_items"] == 5
        assert data["n_dims"] == 2


def test_coupled_post_init_validates_cov_stderr_and_component_ids_shapes():
    with pytest.raises(ValueError, match="cov shape"):
        Coupled(np.array([0.5, 0.5]), "bt", cov=np.eye(3))
    with pytest.raises(ValueError, match="cov shape"):
        Coupled(np.array([0.5, 0.5]), "bt", cov=np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="stderr shape"):
        Coupled(np.array([0.5, 0.5]), "bt", stderr=np.array([0.1, 0.2, 0.3]))
    with pytest.raises(ValueError, match="component_ids shape"):
        Coupled(np.array([0.5, 0.5]), "bt", component_ids=np.array([0, 1, 2]))

    ok = Coupled(
        np.array([0.6, 0.4]),
        "bt",
        cov=np.array([[0.2, -0.2], [-0.2, 0.2]]),
        component_ids=np.array([0, 0]),
    )
    assert ok.stderr is not None and ok.stderr.shape == (2,)
    assert ok.component_ids is not None and ok.component_ids.shape == (2,)
