"""Cycle 5 tests: lossless persistence, Bayesian/top-k stopping, CV calibration, Karpo/Strands, CLI insert."""

from __future__ import annotations

import json
import sys
import types

import numpy as np
import pytest

import pairsort
from pairsort import Choice, Dimension, Item, PairSorter, SortResult, calibrate_profile, make_backend
from pairsort.backends.mock import SyntheticJudge
from pairsort.backends.open_models import InProcessSystemOne, karpo_judge, strands_judge
from pairsort.cli import main as cli_main
from pairsort.tools import dispatch_tool


def _numeric_judge(q: str, a: str, b: str) -> float:
    va = float(a.split("=")[-1])
    vb = float(b.split("=")[-1])
    return float(1.0 / (1.0 + np.exp(-(va - vb) * 2.0)))


def test_sort_result_save_load_lossless_and_insert_roundtrip(tmp_path):
    items = [Item(f"x{i}", f"val={i}") for i in range(6)]
    dims = [
        Dimension("size", "Which has larger value?"),
        Dimension("bonus", "Which has larger bonus?"),
    ]
    latent = {it.id: {"size": float(i), "bonus": float(i * 0.8 + (i % 2) * 0.3)} for i, it in enumerate(items)}
    j = SyntheticJudge(latent, {d.name: d.question for d in dims}, beta=1.5, seed=7)

    res = PairSorter(j, dims, objective="Rank highest values", fusion="linear+meta", pair_strategy="round_robin").sort(items)
    out_file = tmp_path / "board.json"
    res.save(out_file)

    reloaded = SortResult.load(out_file)
    assert reloaded.order == res.order
    assert reloaded.dims == res.dims
    assert reloaded.weights == pytest.approx(res.weights, abs=1e-6)
    assert np.allclose(reloaded.fused.log_strength, res.fused.log_strength, atol=1e-4)
    for d in res.dims:
        assert np.allclose(reloaded.matrices[d].n, res.matrices[d].n, atol=1e-5)
        obs = res.matrices[d].observed
        assert np.allclose(reloaded.matrices[d].P[obs], res.matrices[d].P[obs], atol=1e-5)

    p_orig, lo_o, hi_o = res.win_prob("x5", "x0", ci=True)
    p_load, lo_l, hi_l = reloaded.win_prob("x5", "x0", ci=True)
    assert p_load == pytest.approx(p_orig, abs=1e-4)
    assert lo_l == pytest.approx(lo_o, abs=1e-3)
    assert hi_l == pytest.approx(hi_o, abs=1e-3)

    # Insert a new top item into the reloaded result without re-judging old pairs
    res_single = pairsort.sort([f"val={i}" for i in (1, 3, 5, 7, 9)], "Which is larger?", judge=_numeric_judge)
    p_single = tmp_path / "single.json"
    res_single.save(p_single)
    loaded_single = SortResult.load(p_single)
    updated = pairsort.insert(loaded_single, ["val=12", "val=0"], "Which is larger?", judge=_numeric_judge)
    assert len(updated.items) == 7
    assert updated.items[updated.order[0]].text == "val=12"
    assert updated.items[updated.order[-1]].text == "val=0"

    # K=1 save/load roundtrip
    one = pairsort.sort(["only"], "Which is better?", judge=_numeric_judge)
    p_one = tmp_path / "one.json"
    one.save(p_one)
    one_loaded = SortResult.load(p_one)
    assert len(one_loaded.items) == 1
    assert one_loaded.order == [0]


def test_stop_confidence_and_focus_top_k_rbo_stopping():
    K = 16
    items = [Item(f"i{n:02d}", f"val={n}") for n in range(K)]
    # Clear top-2 cluster separated from the rest of the field
    scores = [float(n * 0.08) for n in range(K - 2)] + [3.5, 4.5]
    latent = {it.id: {"q": scores[n]} for n, it in enumerate(items)}
    j = SyntheticJudge(latent, {"q": "Which is higher?"}, beta=1.5, call_noise=0.05, seed=3)

    res = PairSorter(
        j,
        [Dimension("q", "Which is higher?")],
        pair_strategy="active",
        max_pairs=100,
        focus_top_k=2,
        stop_confidence=0.90,
        batch_size=6,
        min_pairs=16,
        seed=3,
    ).sort(items)
    assert "statistical confidence" in res.config["stop_reason"]
    assert res.usage["pairs"] < 90
    top2_ids = {res.items[i].id for i in res.order[:2]}
    assert top2_ids == {"i14", "i15"}

    # Invalid stop_confidence raises ValueError
    with pytest.raises(ValueError, match="stop_confidence"):
        PairSorter(j, [Dimension("q", "Which is higher?")], stop_confidence=0.5)
    with pytest.raises(ValueError, match="stop_confidence"):
        PairSorter(j, [Dimension("q", "Which is higher?")], stop_confidence=1.0)

    # Builder immutability & propagation
    b1 = pairsort.sorter().by("Which is higher?").judge(j).focus_top_k(2)
    b2 = b1.stop_confidence(0.92)
    assert "stop_confidence" not in b1._opts
    assert b2._opts["stop_confidence"] == pytest.approx(0.92)

    # focus_top_k without stop_confidence uses top-k RBO adaptive stopping
    res_rbo = PairSorter(
        j,
        [Dimension("q", "Which is higher?")],
        pair_strategy="active",
        max_pairs=100,
        focus_top_k=3,
        tau_threshold=0.95,
        patience=2,
        batch_size=8,
        min_pairs=16,
        seed=5,
    ).sort(items)
    if "diminishing returns" in res_rbo.config["stop_reason"]:
        assert "top-3 RBO" in res_rbo.config["stop_reason"]

    # Tool schema + dispatch supports stop_confidence
    out = dispatch_tool(
        "pairsort_sort",
        {
            "items": [f"val={n}" for n in range(10)],
            "questions": "Which is larger?",
            "focus_top_k": 2,
            "stop_confidence": 0.85,
            "budget": 40,
        },
        default_judge=_numeric_judge,
    )
    assert out["best"] == "val=9"


def test_calibrate_profile_cv_honest_metrics_and_dict_labels():
    rng = np.random.default_rng(42)
    K = 14
    d1 = rng.normal(0, 1.4, size=K)
    d2 = rng.normal(0, 1.4, size=K)
    overall = 0.8 * d1 + 0.2 * d2
    items = [Item(f"p{i:02d}", f"paper {i}") for i in range(K)]
    dims = [Dimension("rigor", "Which is more rigorous?"), Dimension("clarity", "Which is clearer?")]
    latent = {it.id: {"rigor": float(d1[i]), "clarity": float(d2[i])} for i, it in enumerate(items)}
    # Overconfident noisy judge (like a raw LLM): predicts ~0.99 when only ~75% accurate -> T > 2 improves CV NLL & Brier
    j = SyntheticJudge(latent, {d.name: d.question for d in dims}, beta=0.6, overconfidence=6.0, opinion_noise=4.5, seed=11)
    res = PairSorter(j, dims, pair_strategy="round_robin").sort(items)

    # Test with both dict labels and array labels (including a NaN)
    d2_with_nan = d2.copy()
    d2_with_nan[0] = np.nan
    prof, report = calibrate_profile(
        res,
        {"rigor": {it.id: float(d1[i]) for i, it in enumerate(items)}, "clarity": d2_with_nan},
        overall={it.id: float(overall[i]) for i, it in enumerate(items)},
        cv_folds=2,
        seed=0,
    )
    assert prof.temperature("rigor") > 1.5
    assert prof.temperature("clarity") > 1.5
    assert report["cv_folds"] == 2
    for d in ("rigor", "clarity"):
        st = report["per_dim"][d]
        assert st["n_pairs"] > 0
        assert st["calibrated_cv"]["nll"] < st["raw"]["nll"]
        assert st["calibrated_cv"]["brier"] < st["raw"]["brier"]
        assert st["calibrated_cv"]["ece"] < st["raw"]["ece"]
        assert np.isfinite(st["calibrated_cv"]["adaptive_ece"])
    assert prof.blend_weights["rigor"] > prof.blend_weights["clarity"]


def test_karpo_and_strands_adapters_and_routing(monkeypatch, tmp_path):
    # Mock karpo_decision.decider.Decider + huggingface_hub
    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.snapshot_download = lambda repo: str(tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    fake_karpo_pkg = types.ModuleType("karpo_decision")
    fake_karpo_mod = types.ModuleType("karpo_decision.decider")
    karpo_calls = []

    class FakeKarpoDecider:
        @classmethod
        def from_pretrained(cls, repo, **kw):
            karpo_calls.append(("load", repo, kw))
            return cls()

        def decide(self, payload):
            karpo_calls.append(("decide", payload))
            return {
                "answers": {
                    k: {"A": 0.8, "B": 0.2}
                    for k in payload["questions"]
                }
            }

    fake_karpo_mod.Decider = FakeKarpoDecider
    fake_karpo_pkg.decider = fake_karpo_mod
    monkeypatch.setitem(sys.modules, "karpo_decision", fake_karpo_pkg)
    monkeypatch.setitem(sys.modules, "karpo_decision.decider", fake_karpo_mod)

    kj = make_backend("karpo", cache_dir=None)
    assert isinstance(kj, InProcessSystemOne)
    assert "karpo-decision-31B" in kj.name
    ans = kj.system_one("pick best", {"q1": Choice("Which?", {"A": "one", "B": "two"})})
    assert ans["q1"]["A"] == pytest.approx(0.8)
    assert karpo_calls[0][0] == "load"
    assert karpo_calls[1][0] == "decide"

    # Mock strands_decider.core & strands_decider.decision
    fake_strands_pkg = types.ModuleType("strands_decider")
    fake_strands_core = types.ModuleType("strands_decider.core")
    fake_strands_dec = types.ModuleType("strands_decider.decision")
    strands_calls = []

    class FakeRequest:
        def __init__(self, payload):
            self.payload = payload

        @classmethod
        def model_validate(cls, payload):
            return cls(payload)

    class FakeEngine:
        def evaluate(self, req):
            strands_calls.append(req.payload)
            return {"decisions": {k: {"probabilities": {"A": 0.25, "B": 0.75}} for k in req.payload["questions"]}}

    fake_strands_core.Request = FakeRequest
    fake_strands_dec.load_decision_engine = lambda repo, **kw: FakeEngine()
    monkeypatch.setitem(sys.modules, "strands_decider", fake_strands_pkg)
    monkeypatch.setitem(sys.modules, "strands_decider.core", fake_strands_core)
    monkeypatch.setitem(sys.modules, "strands_decider.decision", fake_strands_dec)

    sj = make_backend("strands:StrandsAgents/custom-decider", cache_dir=None)
    assert isinstance(sj, InProcessSystemOne)
    assert "custom-decider" in sj.name
    ans_s = sj.system_one("pick best", {"q1": Choice("Which?", {"A": "one", "B": "two"})})
    assert ans_s["q1"]["B"] == pytest.approx(0.75)
    assert len(strands_calls) == 1


def test_cli_insert_calibrate_and_stop_confidence(tmp_path, monkeypatch, capsys):
    from pairsort.api import FunctionJudge

    base_items = tmp_path / "base.txt"
    base_items.write_text("val=1\nval=3\nval=5\nval=7\n", encoding="utf-8")
    new_items = tmp_path / "new.txt"
    new_items.write_text("val=9\nval=0\n", encoding="utf-8")
    board = tmp_path / "board.json"
    updated = tmp_path / "updated.json"

    monkeypatch.setattr("pairsort.cli._backend", lambda args: FunctionJudge(_numeric_judge, cache_dir=None))

    rc = cli_main([
        "sort", str(base_items), "Which is larger?",
        "--stop-confidence", "0.95", "--json", str(board), "-q",
    ])
    assert rc == 0
    assert board.exists()
    capsys.readouterr()  # discard sort stdout before testing insert output

    rc2 = cli_main([
        "insert", str(board), str(new_items), "Which is larger?",
        "--out", str(updated), "--format", "ids", "-q",
    ])
    assert rc2 == 0
    out_ids = capsys.readouterr().out.strip().splitlines()
    # 6 items total, val=9 first, val=0 last
    loaded = SortResult.load(updated)
    assert len(loaded.items) == 6
    assert loaded.items[loaded.order[0]].text == "val=9"
    assert loaded.items[loaded.order[-1]].text == "val=0"
    assert len(out_ids) == 6

    # CLI calibrate with CV reporting
    cal_data = tmp_path / "labeled.json"
    cal_data.write_text(
        json.dumps({
            "objective": "Rank numbers",
            "questions": {"size": "Which is larger?"},
            "items": [
                {"id": f"n{i}", "text": f"val={i}", "labels": {"size": float(i), "overall": float(i)}}
                for i in range(8)
            ],
        }),
        encoding="utf-8",
    )
    prof_out = tmp_path / "prof.json"
    rc3 = cli_main(["calibrate", str(cal_data), "--out", str(prof_out), "--cv-folds", "2", "-q"])
    assert rc3 == 0
    cal_stdout = capsys.readouterr().out
    assert "CV adaptive=" in cal_stdout
    assert prof_out.exists()
    prof_data = json.loads(prof_out.read_text(encoding="utf-8"))
    assert "size" in prof_data["temperatures"]
