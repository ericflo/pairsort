"""Cycle 82 tests: agreement empty-set/malformed-data guards, Decision Index NaN/bool filter, open-model budget kwargs, float max_requests."""

from __future__ import annotations

import sys
import types

import httpx
import pytest

from pairsort.agreement import (
    Vote,
    agreement_report,
    ballots_from_github,
    judge_prob,
    main as agreement_main,
    votes_from_ballots,
)
from pairsort.backends import Choice, make_backend
from pairsort.backends.mock import SyntheticJudge
from pairsort.backends.open_models import (
    HFCausalChoiceJudge,
    InProcessSystemOne,
    VerdictJudge,
    fetch_decision_index,
)


def test_agreement_empty_set_filter_malformed_strengths_and_cli_errors(tmp_path):
    ballots = [
        "not-a-dict",
        {"ballot_id": "b_none", "votes": None},
        {"ballot_id": "b1", "votes": [{"a": "x1", "b": "x2", "dim": "clarity", "pick": "A"}]},
    ]
    # Empty filter sets must reject everything, NOT disable filtering
    assert votes_from_ballots(ballots, valid_ids=set()) == []  # type: ignore[arg-type]
    assert votes_from_ballots(ballots, dims=set()) == []  # type: ignore[arg-type]
    good_votes = votes_from_ballots(ballots, valid_ids={"x1", "x2"}, dims={"clarity"})
    assert len(good_votes) == 1

    # agreement_report must not crash on string/bool log_strengths or missing log_strength
    votes = [
        Vote("b1", "a", "b", "d", True),
        Vote("b1", "b", "c", "d", True),
        Vote("b1", "a", "c", "d", True),
        Vote("b2", "a", "d_bad", "d", True),
        Vote("b2", "b", "d_bad", "d", True),
        Vote("b2", "a", "d_bool", "d", True),
        Vote("b2", "b", "d_bool", "d", True),
    ]
    judges = {
        "j_dirty": {
            "log_strength": {
                "d": {"a": 1.0, "b": 0.0, "c": -1.0, "d_bad": "N/A", "d_bool": True},
                "overall": {"a": 1.0, "b": 0.0, "c": -1.0, "d_bad": "N/A", "d_bool": True},
            }
        },
        "j_empty": {},
    }
    assert judge_prob(judges["j_empty"], "d", "a", "b") is None
    assert judge_prob(judges["j_dirty"], "d", "a", "d_bad") is None
    assert judge_prob(judges["j_dirty"], "d", "a", "d_bool") is None

    rep = agreement_report(judges, votes, min_votes_for_rank=2)
    assert rep["judges"]["j_dirty"]["rank_correlation"]["d"]["items"] == 3
    assert rep["judges"]["j_dirty"]["rank_correlation"]["d"]["kendall_tau"] == pytest.approx(1.0)
    assert rep["judges"]["j_empty"]["votes"] == 0

    for bad_min in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="min_votes_for_rank"):
            agreement_report(judges, votes, min_votes_for_rank=bad_min)  # type: ignore[arg-type]
    for bad_lim in (0, True, 2.5):
        with pytest.raises(ValueError, match="limit"):
            ballots_from_github("owner/repo", limit=bad_lim)  # type: ignore[arg-type]

    # Clean SystemExit errors for invalid --judges paths
    with pytest.raises(SystemExit, match="judges file not found"):
        agreement_main(["--judges", str(tmp_path / "missing.json")])
    with pytest.raises(SystemExit, match="is a directory"):
        agreement_main(["--judges", str(tmp_path)])
    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{bad", encoding="utf-8")
    with pytest.raises(SystemExit, match="could not read judges file"):
        agreement_main(["--judges", str(bad_json)])
    bad_shape = tmp_path / "shape.json"
    bad_shape.write_text('{"foo": 1}', encoding="utf-8")
    with pytest.raises(SystemExit, match="judges"):
        agreement_main(["--judges", str(bad_shape)])


def test_fetch_decision_index_filters_nan_and_bool_params_and_inprocess_bool_label_mass(monkeypatch):
    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "rows": [
                    {"row": {"rank": 1, "model": "nan-model", "params_b": float("nan"), "full_score": 80.0}},
                    {"row": {"rank": 2, "model": "bool-false", "params_b": False, "full_score": 79.0}},
                    {"row": {"rank": 3, "model": "bool-true", "params_b": True, "full_score": 78.0}},
                    {"row": {"rank": 4, "model": "none-model", "params_b": None, "full_score": 77.0}},
                    {"row": {"rank": 5, "model": "big-model", "params_b": 31.0, "full_score": 75.0}},
                    {"row": {"rank": 6, "model": "small-model", "params_b": 2.2, "full_score": 64.0}},
                ]
            }

    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _FakeResp())
    rows = fetch_decision_index(limit=10, max_params_b=10.0)
    assert [r["model"] for r in rows] == ["small-model"]

    # InProcessSystemOne ignores boolean label_mass
    ip = InProcessSystemOne(
        lambda s, qs: {"answers": {k: {"A": 0.7, "B": 0.3} for k in qs}, "diagnostics": {"label_mass": True}},
        name="ip-test",
    )
    ip.system_one("s", {"q": Choice("Which?", {"A": "1", "B": "2"})})
    assert ip.mean_label_mass is None


def test_verdict_and_hf_causal_accept_budget_kwargs_and_float_max_requests_rejected(monkeypatch):
    # Float max_requests rejected across JudgeBackend and make_backend
    with pytest.raises(ValueError, match="max_requests"):
        SyntheticJudge({"a": {"q": 1.0}, "b": {"q": 0.0}}, {"q": "Q?"}, max_requests=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_requests"):
        make_backend("openai", max_requests=1.5)  # type: ignore[arg-type]

    # litellm-decisions normalizes whitespace-only and scheme-less LITELLM_BASE_URL
    monkeypatch.setenv("LITELLM_BASE_URL", "   ")
    ll1 = make_backend("litellm-decisions")
    assert ll1.base_url == "http://127.0.0.1:4000"  # type: ignore[attr-defined]
    monkeypatch.setenv("LITELLM_BASE_URL", "localhost:4001/")
    ll2 = make_backend("litellm-decisions")
    assert ll2.base_url == "http://localhost:4001"  # type: ignore[attr-defined]

    # VerdictJudge accepts max_cost_usd & max_requests
    fake_rlcd = types.ModuleType("rlcd")
    fake_rlcd.DecisionEngine = lambda: object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rlcd", fake_rlcd)
    vj = VerdictJudge(cache_dir=None, max_cost_usd=0.25, max_requests=7)
    assert vj.max_cost_usd == pytest.approx(0.25)
    assert vj.max_requests == 7

    # HFCausalChoiceJudge accepts max_cost_usd & max_requests
    class _FakeTok:
        def encode(self, text, add_special_tokens=False):
            return [ord(text[-1])]

    class _FakeModel:
        def to(self, dev):
            return self

        def eval(self):
            return self

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda repo: _FakeTok())  # type: ignore[attr-defined]
    fake_tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda repo, **kw: _FakeModel())  # type: ignore[attr-defined]
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    hf = HFCausalChoiceJudge("org/model", cache_dir=None, max_cost_usd=0.5, max_requests=4)
    assert hf.max_cost_usd == pytest.approx(0.5)
    assert hf.max_requests == 4
