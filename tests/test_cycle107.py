"""Cycle 107 regression tests: agreement NaN/glob/injection hardening, SyntheticJudge cache_id & scalar latent, InProcessSystemOne list keys, vectorized add_choice/add_ranking."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from pairsort.agreement import (
    Vote,
    agreement_report,
    ballots_from_files,
    ballots_from_github,
    cohen_kappa,
    human_bt,
    parse_ballot,
)
from pairsort.backends.base import Choice
from pairsort.backends.mock import SyntheticJudge
from pairsort.backends.open_models import InProcessSystemOne
from pairsort.pairwise import PairwiseMatrix


def test_cohen_kappa_filters_nan_none_and_rejects_strings():
    # Floating-point NaN/inf entries must be dropped rather than silently cast to True.
    k_clean = cohen_kappa([1.0, 0.0, 1.0], [1.0, 1.0, 0.0])
    k_with_nan = cohen_kappa([1.0, 0.0, 1.0, float("nan")], [1.0, 1.0, 0.0, float("nan")])
    assert k_with_nan == pytest.approx(k_clean)
    assert k_with_nan == pytest.approx(-0.5)

    # Object arrays with None / NaN skip missing ratings cleanly.
    k_obj = cohen_kappa([True, False, True, None], [True, True, False, True])
    assert k_obj == pytest.approx(-0.5)
    assert math.isnan(cohen_kappa([float("nan"), float("nan")], [float("nan"), float("nan")]))

    # String labels must be rejected rather than silently coerced to all-True.
    with pytest.raises(ValueError, match="not strings"):
        cohen_kappa(["A", "B", "A"], ["A", "B", "B"])
    with pytest.raises(ValueError, match="not strings"):
        cohen_kappa(np.array(["A", None], dtype=object), np.array(["A", True], dtype=object))


def test_agreement_ballot_parsing_single_pattern_github_guards_and_human_bt(tmp_path: Path):
    # Non-string input to parse_ballot returns None cleanly instead of AttributeError.
    assert parse_ballot(None) is None  # type: ignore[arg-type]
    assert parse_ballot(123) is None  # type: ignore[arg-type]

    # Passing a single string or Path to ballots_from_files must NOT iterate char-by-char.
    bfile = tmp_path / "b1.json"
    bfile.write_text(json.dumps({"v": 1, "votes": [{"a": "x", "b": "y", "dim": "d", "pick": "A"}]}), encoding="utf-8")
    res_str = ballots_from_files(str(tmp_path / "*.json"))
    res_path = ballots_from_files(bfile)
    assert len(res_str) == 1 and res_str[0]["ballot_id"] == "b1"
    assert len(res_path) == 1 and res_path[0]["ballot_id"] == "b1"

    # ballots_from_github blocks blank / flag-injection repo and label values before shelling out.
    for bad_repo in ("", "   ", "--help", "-flag", 123):
        with pytest.raises(ValueError, match="repo"):
            ballots_from_github(bad_repo)  # type: ignore[arg-type]
    for bad_label in ("", "   ", "--search", 123):
        with pytest.raises(ValueError, match="label"):
            ballots_from_github("owner/repo", label=bad_label)  # type: ignore[arg-type]

    # human_bt skips out-of-subset votes and rejects duplicate ids.
    votes = [
        Vote("b1", "a", "b", "d", True),
        Vote("b1", "a", "outside", "d", True),
        Vote("b1", "a", "a", "d", True),
    ]
    c, m = human_bt(votes, ["a", "b"])
    assert m.n_pairs == 1 and c.log_strength[0] > c.log_strength[1]
    with pytest.raises(ValueError, match="unique"):
        human_bt(votes, ["a", "a"])

    # agreement_report validates judges type and preserves exact judge_vs_judge results with cached probs.
    with pytest.raises(TypeError, match="dict"):
        agreement_report([], votes)  # type: ignore[arg-type]
    judges = {
        "j1": {"log_strength": {"d": {"a": 2.0, "b": 0.0}}},
        "j2": {"log_strength": {"d": {"a": 0.0, "b": 2.0}}},
    }
    rep = agreement_report(judges, [Vote("b1", "a", "b", "d", True)])
    assert rep["judge_vs_judge"]["j1 | j2"]["agreement"] == 0.0
    assert rep["judge_vs_judge"]["j1 | j2"]["votes"] == 1


def test_synthetic_judge_cache_id_isolation_and_scalar_latent(tmp_path: Path):
    # Two SyntheticJudge instances with the same seed=0 but different position_bias must NOT collide in cache_dir.
    latent = {"a": {"q": 0.0}, "b": {"q": 0.0}}
    j_unbiased = SyntheticJudge(
        latent, position_bias=0.0, opinion_noise=0.0, call_noise=0.0, seed=0, cache_dir=tmp_path
    )
    j_biased = SyntheticJudge(
        latent, position_bias=2.0, opinion_noise=0.0, call_noise=0.0, seed=0, cache_dir=tmp_path
    )
    assert j_unbiased.cache_id != j_biased.cache_id

    q = {"p": Choice("Which?", {"A": "[a] first", "B": "[b] second"})}
    p_unbiased = j_unbiased.system_one("", q)["p"]["A"]
    p_biased = j_biased.system_one("", q)["p"]["A"]
    assert p_unbiased == pytest.approx(0.5)
    assert p_biased > 0.85

    # Scalar latent {item: score} works cleanly without AttributeError; empty dict raises ValueError (no RuntimeWarning).
    j_scalar = SyntheticJudge({"a": 2.0, "b": 0.0}, position_bias=0.0, opinion_noise=0.0, call_noise=0.0)
    assert j_scalar.system_one("", q)["p"]["A"] > 0.9

    j_empty = SyntheticJudge({"a": {}, "b": {"q": 1.0}}, position_bias=0.0, opinion_noise=0.0, call_noise=0.0)
    with pytest.raises(ValueError, match="no dimensions"):
        j_empty.system_one("", q)

    with pytest.raises(TypeError, match="latent"):
        SyntheticJudge(["a", "b"])  # type: ignore[arg-type]


def test_in_process_system_one_list_response_recognizes_question_id_key_and_zero():
    def fake_model(state, wire):
        return {
            "decisions": [
                {"question_id": "q1", "probabilities": {"A": 0.9, "B": 0.1}},
                {"key": "q2", "probabilities": {"A": 0.2, "B": 0.8}},
                {"id": 0, "probabilities": {"A": 0.7, "B": 0.3}},
            ]
        }

    judge = InProcessSystemOne(fake_model, name="test-inproc")
    out = judge.system_one(
        "",
        {
            "q1": Choice("Q1?", {"A": "a", "B": "b"}),
            "q2": Choice("Q2?", {"A": "a", "B": "b"}),
            "0": Choice("Q0?", {"A": "a", "B": "b"}),
        },
    )
    assert out["q1"]["A"] == pytest.approx(0.9)
    assert out["q2"]["B"] == pytest.approx(0.8)
    assert out["0"]["A"] == pytest.approx(0.7)


def test_pairwise_matrix_vectorized_add_choice_and_add_ranking_exactness():
    # Compare vectorized add_choice (including zero-probability entries) against explicit pairwise Luce formula.
    idxs = [4, 1, 7, 2, 0]
    probs = [0.5, 0.0, 0.3, 0.2, 0.0]
    m_vec = PairwiseMatrix(10)
    m_vec.add_choice(idxs, probs, weight=2.5)

    m_ref = PairwiseMatrix(10)
    for a in range(len(idxs)):
        for b in range(a + 1, len(idxs)):
            qa, qb = probs[a], probs[b]
            if qa + qb > 0.0:
                m_ref.wins[idxs[a], idxs[b]] += 2.5 * qa
                m_ref.wins[idxs[b], idxs[a]] += 2.5 * qb
                m_ref.n[idxs[a], idxs[b]] += 2.5 * (qa + qb)
                m_ref.n[idxs[b], idxs[a]] += 2.5 * (qa + qb)

    np.testing.assert_allclose(m_vec.wins, m_ref.wins, atol=1e-15)
    np.testing.assert_allclose(m_vec.n, m_ref.n, atol=1e-15)
    # Zero-zero pair (1, 0) must remain completely unobserved.
    assert m_vec.n[1, 0] == 0.0 and m_vec.n[0, 1] == 0.0
    assert np.all(np.diag(m_vec.n) == 0.0)

    # Compare vectorized add_ranking against explicit pair additions.
    order = [6, 3, 8, 1, 9]
    r_vec = PairwiseMatrix(10)
    r_vec.add_ranking(order, weight=1.5)
    r_ref = PairwiseMatrix(10)
    for p, ia in enumerate(order):
        for ib in order[p + 1 :]:
            r_ref.add(ia, ib, 1.0, weight=1.5)
    np.testing.assert_allclose(r_vec.wins, r_ref.wins, atol=1e-15)
    np.testing.assert_allclose(r_vec.n, r_ref.n, atol=1e-15)
    assert np.all(np.diag(r_vec.n) == 0.0)
