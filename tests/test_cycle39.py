"""Cycle 39 tests: serve /v1/models & label_mass & null safety, calibrate NaN/Profile/cv_folds, CSV labels_of, mismatched Profile fallback."""

from __future__ import annotations

import json
import math
import socket
import threading
import time

import httpx
import numpy as np
import pytest

import pairsort
from pairsort.backends import Choice, JudgeBackend, VLLMJudge
from pairsort.calibrate import Profile, brier, brier_skill_score, calibrate_profile, nll
from pairsort.io import labels_of, load_items
from pairsort.serve import handle_decisions, handle_estimate, handle_systemone, serve


class _DiagnosticBackend(JudgeBackend):
    name = "diag-judge"
    max_questions_per_request = 64

    @property
    def mean_label_mass(self) -> float:
        return 0.945

    def describe(self) -> str:
        return "diag-model-v1"

    def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        out = {}
        for k, q in questions.items():
            opts = list(q.options.keys())
            if len(opts) == 2:
                out[k] = {opts[0]: 0.8, opts[1]: 0.2}
            else:
                out[k] = {o: 1.0 / len(opts) for o in opts}
        return out


def test_serve_handlers_null_safety_diagnostics_and_v1_models_end_to_end():
    b = _DiagnosticBackend()

    # 1) handle_systemone tolerates non-dict noul criteria & surfaces diagnostics.label_mass
    s1 = handle_systemone(
        b,
        {
            "state": "ctx",
            "questions": {
                "ok": {"type": "noul", "instructions": "Valid?", "criteria": ["yes", "no"]},
                "pick": {"type": None, "instructions": "Pick", "criteria": {"A": "a", "B": "b"}},
            },
        },
    )
    assert s1["answers"]["ok"]["type"] == "noul"
    assert s1["answers"]["pick"]["choice"] == "A"
    assert s1["diagnostics"]["label_mass"] == pytest.approx(0.945)

    # 2) handle_decisions tolerates type: None and surfaces diagnostics.label_mass
    d1 = handle_decisions(
        b,
        {
            "input": "ctx",
            "questions": {"q": {"type": None, "instructions": "Pick", "choices": ["A", "B"]}},
        },
    )
    assert d1["results"]["q"]["choice"] == "A"
    assert d1["diagnostics"]["label_mass"] == pytest.approx(0.945)

    # 3) handle_estimate tolerates explicit JSON null optional fields
    est = handle_estimate(
        {
            "n_items": 8,
            "n_dims": None,
            "pair_strategy": None,
            "both_orders": None,
            "avg_item_chars": None,
            "context_chars": None,
        }
    )
    assert est["n_items"] == 8 and est["n_dims"] == 1 and est["judgments_max"] == 2 * est["pairs_max"]
    with pytest.raises(ValueError, match="n_items"):
        handle_estimate({"n_items": None})

    # 4) Live loopback GET /v1/models interoperates seamlessly with zero-config VLLMJudge!
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    # Run serve() in a daemon thread and verify /v1/models + VLLMJudge auto-discovery + diagnostics
    from http.server import ThreadingHTTPServer
    import pairsort.serve as serve_mod

    captured_httpd: list[ThreadingHTTPServer] = []
    orig_cls = serve_mod.ThreadingHTTPServer

    class _CapturingHTTPServer(orig_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured_httpd.append(self)

    serve_mod.ThreadingHTTPServer = _CapturingHTTPServer  # type: ignore[misc]
    t = threading.Thread(target=serve, args=(b, "127.0.0.1", port), daemon=True)
    try:
        t.start()
        deadline = time.monotonic() + 3.0
        while not captured_httpd and time.monotonic() < deadline:
            time.sleep(0.02)
        assert captured_httpd

        r_models = httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=5.0)
        assert r_models.status_code == 200
        mdata = r_models.json()
        assert mdata["object"] == "list" and mdata["data"][0]["id"] == "diag-model-v1"

        vj = VLLMJudge(base_url=f"http://127.0.0.1:{port}")
        try:
            ans = vj.system_one("ctx", {"q1": Choice("Which?", {"A": "one", "B": "two"})})
            assert ans["q1"]["A"] == pytest.approx(0.8)
            assert vj.model == "diag-model-v1"
            assert vj.active_protocol == "systemone"
            assert vj.mean_label_mass == pytest.approx(0.945)
        finally:
            vj.close()
    finally:
        serve_mod.ThreadingHTTPServer = orig_cls  # type: ignore[misc]
        if captured_httpd:
            captured_httpd[0].shutdown()
        t.join(timeout=2.0)


def test_calibrate_nan_filtering_profile_validation_and_cv_folds(tmp_path):
    p = np.array([0.8, 0.2, float("nan"), 0.9])
    y = np.array([1.0, 0.0, 1.0, 1.0])
    assert math.isfinite(nll(p, y))
    assert math.isfinite(brier(p, y))
    assert math.isfinite(brier_skill_score(p, y))
    assert nll(p, y) == pytest.approx(nll([0.8, 0.2, 0.9], [1.0, 0.0, 1.0]))
    assert brier(p, y) == pytest.approx(brier([0.8, 0.2, 0.9], [1.0, 0.0, 1.0]))
    assert math.isnan(nll([float("nan")], [1.0]))
    assert math.isnan(brier([float("nan")], [1.0]))

    # Profile.load validates blend_weights, blend_bias, and meta
    bad_w = tmp_path / "bad_w.json"
    bad_w.write_text(json.dumps({"temperatures": {"d": 1.0}, "blend_weights": {"d": "nan"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="blend_weight"):
        Profile.load(bad_w)

    bad_b = tmp_path / "bad_b.json"
    bad_b.write_text(json.dumps({"temperatures": {}, "blend_bias": "inf"}), encoding="utf-8")
    with pytest.raises(ValueError, match="blend_bias"):
        Profile.load(bad_b)

    bad_m = tmp_path / "bad_m.json"
    bad_m.write_text(json.dumps({"temperatures": {}, "meta": "not-a-dict"}), encoding="utf-8")
    with pytest.raises(ValueError, match="meta"):
        Profile.load(bad_m)

    # calibrate_profile honors cv_folds=1 and rejects cv_folds < 1
    res = pairsort.sort(["a", "bb", "ccc", "dddd", "eeeee"], "Which?", judge=lambda q, a, b: 0.85 if len(a) > len(b) else 0.15)
    dim = res.dims[0]
    prof1, rep1 = calibrate_profile(res, {dim: [1, 2, 3, 4, 5]}, cv_folds=1)
    assert rep1["cv_folds"] == 1
    assert math.isfinite(prof1.temperatures[dim])
    with pytest.raises(ValueError, match="cv_folds"):
        calibrate_profile(res, {dim: [1, 2, 3, 4, 5]}, cv_folds=0)


def test_io_csv_top_level_labels_non_numeric_and_ragged_rows(tmp_path):
    csv_path = tmp_path / "cal.csv"
    csv_path.write_text(
        "id,text,overall,clarity,notes\n"
        "a,Strong item,5.0,4.5,great\n"
        "b,Weak item,1.0,,bad\n"
        "c,Mid item,not-a-num,3.0,extra,ragged_overflow\n",
        encoding="utf-8",
    )
    items, _ = load_items(csv_path)
    assert len(items) == 3
    # Ragged overflow key None is never stored in item.meta
    assert all(None not in it.meta for it in items)

    ov = labels_of(items, "overall")
    assert ov[0] == pytest.approx(5.0)
    assert ov[1] == pytest.approx(1.0)
    assert math.isnan(ov[2])

    cl = labels_of(items, "clarity")
    assert cl[0] == pytest.approx(4.5)
    assert math.isnan(cl[1])
    assert cl[2] == pytest.approx(3.0)


def test_mismatched_profile_blend_weights_warns_and_preserves_ranking():
    stale_prof = Profile(temperatures={"old_dim": 1.2}, blend_weights={"old_dim": 1.0})
    with pytest.warns(UserWarning, match="do not match active dimensions"):
        res = pairsort.sort(
            ["short", "medium text", "much longer text"],
            {"clarity": "Which is clearer?"},
            judge=lambda q, a, b: 0.85 if len(a) > len(b) else 0.15,
            profile=stale_prof,
        )
    # Must NOT collapse to uniform 1/K ties!
    assert res.sorted[0] == "much longer text"
    assert res.fused.posterior.max() > 0.5
