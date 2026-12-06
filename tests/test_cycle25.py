"""Cycle 25 regression tests: pairwise_accuracy tie symmetry, prior=0 unobserved pair_stderr
and active scheduling, Option C Laplace covariance tightening, Profile/calibrate validation,
profile norm inheritance, negative-weight tie-breaking, JSON dict loading, and Clef estimate."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import pairsort
from pairsort.backends.base import JudgeBackend
from pairsort.blend import pairwise_meta
from pairsort.calibrate import Profile, calibrate_profile
from pairsort.couple import Coupled, bradley_terry
from pairsort.io import labels_of, load_items
from pairsort.metrics import pairwise_accuracy
from pairsort.pairwise import PairwiseMatrix
from pairsort.schedule import _active_pairs_large, active_pairs
from pairsort.sorter import Item, PairSorter


def test_pairwise_accuracy_exact_tie_is_symmetric():
    """An all-0.5 tie matrix must score 0.5 regardless of ascending or descending truth order."""
    P = np.full((5, 5), 0.5, dtype=float)
    np.fill_diagonal(P, np.nan)
    assert pairwise_accuracy(P, [1, 2, 3, 4, 5]) == pytest.approx(0.5)
    assert pairwise_accuracy(P, [5, 4, 3, 2, 1]) == pytest.approx(0.5)
    # Mixed: 2 right, 1 tie, 0 wrong -> (2 + 0.5) / 3
    P3 = np.array([[np.nan, 0.9, 0.5], [0.1, np.nan, 0.8], [0.5, 0.2, np.nan]])
    assert pairwise_accuracy(P3, [3.0, 2.0, 1.0]) == pytest.approx(2.5 / 3.0)


def test_unobserved_item_prior_zero_pair_stderr_and_active_pairs():
    """Unobserved items under prior=0 must report pair_stderr=inf and be prioritized by active_pairs."""
    m = PairwiseMatrix(4)
    # Items 0, 1, 2 fully compared; item 3 completely unobserved
    m.add(0, 1, 0.7)
    m.add(1, 2, 0.7)
    m.add(0, 2, 0.85)
    c = bradley_terry(m, prior=0.0, compute_cov=True)
    assert not math.isfinite(c.stderr[3])
    assert not math.isfinite(c.pair_stderr(0, 3))
    assert not math.isfinite(c.pair_stderr(3, 1))
    assert math.isfinite(c.pair_stderr(0, 1))

    # active_pairs must schedule item 3 first instead of seeing pinv(H)[3,3] == 0
    asked = {(0, 1), (1, 2), (0, 2)}
    picks = active_pairs(c, asked, n_pairs=1)
    assert len(picks) == 1
    assert 3 in picks[0]

    # Large-K path also handles inf stderr without NaN
    ls = np.array([1.0, 0.5, 0.0, 0.0])
    se = np.array([0.3, 0.3, 0.3, np.inf])
    big_picks = _active_pairs_large(ls, se, asked, 1, [0, 1, 2, 3], None)
    assert len(big_picks) == 1
    assert 3 in big_picks[0]


def test_pairwise_meta_tightens_laplace_covariance_and_validates_weight():
    """Option C pairwise_meta must tighten pair_stderr on re-judged pairs and reject negative weight."""
    m = PairwiseMatrix(4)
    m.add(0, 1, 0.52)
    m.add(1, 2, 0.70)
    m.add(2, 3, 0.75)
    m.add(0, 2, 0.72)
    fused = bradley_terry(m, compute_cov=True)
    items = [Item(f"i{k}", f"item {k}") for k in range(4)]

    class _FixedMeta(JudgeBackend):
        def _answer(self, state, questions):
            return {k: {"A": 0.85, "B": 0.15} if k == "ab" else {"A": 0.15, "B": 0.85} for k in questions}

    backend = _FixedMeta(cache_dir=None)
    se_before = fused.pair_stderr(0, 1)
    new_fused, mres, _ = pairwise_meta(backend, "obj", items, {"q": fused}, ["q"], fused, [(0, 1)], meta_weight=3.0)
    assert new_fused.cov is not None
    eigvals = np.linalg.eigvalsh(new_fused.cov)
    assert np.all(eigvals >= -1e-10)  # stays PSD
    assert new_fused.pair_stderr(0, 1) < se_before  # uncertainty strictly tightened on refined pair

    with pytest.raises(ValueError, match="meta_weight"):
        pairwise_meta(backend, "obj", items, {"q": fused}, ["q"], fused, [(0, 1)], meta_weight=-1.0)


def test_profile_load_validation_and_norm_inheritance(tmp_path):
    """Profile.load validates temperatures; PairSorter inherits calibrated profile norm when norm is omitted."""
    bad = tmp_path / "bad_profile.json"
    bad.write_text(json.dumps({"temperatures": {"q": -2.0}}), encoding="utf-8")
    with pytest.raises(ValueError, match="temperature"):
        Profile.load(bad)

    bad_root = tmp_path / "bad_root.json"
    bad_root.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="object"):
        Profile.load(bad_root)

    # Calibrated profile with rankgauss norm is automatically honored when norm is omitted
    prof = Profile(temperatures={"a": 1.2, "b": 1.0}, blend_weights={"a": 1.0, "b": 0.5}, meta={"norm": "rankgauss"})
    s_auto = PairSorter(lambda q, x, y: 0.7, {"a": "A?", "b": "B?"}, profile=prof)
    assert s_auto.norm == "rankgauss"
    # Explicit norm overrides profile metadata
    s_explicit = PairSorter(lambda q, x, y: 0.7, {"a": "A?", "b": "B?"}, profile=prof, norm="z")
    assert s_explicit.norm == "z"

    # calibrate_profile validates label length mismatch
    res = pairsort.sort(["x", "y", "z"], "Better?", judge=lambda q, a, b: 0.7 if a < b else 0.3, cache=False)
    with pytest.raises(ValueError, match="length"):
        calibrate_profile(res, {res.dims[0]: [1.0, 2.0]})


def test_negative_weight_tie_breaking_direction():
    """Exact ties on fused posterior must break toward lower posterior on negative-weight tie_break dims."""
    # Two dimensions with equal opposite contributions so fused posteriors tie exactly at 0.5/0.5:
    # item0 beats item1 on 'good' (0.8 vs 0.2) AND beats item1 on 'bad' (0.8 vs 0.2, i.e. item0 is worse on 'bad').
    # With tie_break=["bad"] and weights good=+1, bad=-1, item1 (lower on 'bad') must win the tie!
    def judge(q, a, b):
        return 0.8 if a == "item0" else 0.2

    res = pairsort.sort(
        ["item0", "item1"],
        {"good": ("Good?", 1.0), "bad": ("Bad?", -1.0)},
        judge=judge,
        tie_break=["bad"],
        cache=False,
    )
    assert res.fused.posterior[0] == pytest.approx(res.fused.posterior[1], abs=1e-9)
    assert res.sorted[0] == "item1"


def test_io_json_dict_mapping_and_null_labels(tmp_path):
    """load_items supports {id: text} JSON files, rejects invalid shapes, and labels_of handles null labels."""
    p_map = tmp_path / "ideas.json"
    p_map.write_text(json.dumps({"p1": "First idea", "p2": "Second idea"}), encoding="utf-8")
    items, extra = load_items(p_map)
    assert [it.id for it in items] == ["p1", "p2"]
    assert [it.text for it in items] == ["First idea", "Second idea"]
    assert extra == {}

    p_bad = tmp_path / "bad.json"
    p_bad.write_text("42", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON array or object"):
        load_items(p_bad)

    p_null = tmp_path / "null_labels.json"
    p_null.write_text(json.dumps([{"id": "a", "text": "hello", "labels": None}]), encoding="utf-8")
    null_items, _ = load_items(p_null)
    arr = labels_of(null_items, "overall")
    assert len(arr) == 1 and math.isnan(arr[0])


def test_estimate_recognizes_cloudflare_clef_decision_models():
    """estimate() treats Cloudflare Clef models as shared-state zero-output-token decision models."""
    est = pairsort.estimate(10, 1, model="@cf/cloudflare/clef-omni")
    assert est["estimated_output_tokens"] == 0
    est_flash = pairsort.estimate(10, 1, model="clef-flash")
    assert est_flash["estimated_output_tokens"] == 0
