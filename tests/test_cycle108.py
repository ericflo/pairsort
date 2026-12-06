"""Cycle 108 regression tests: lossless sparse pairwise_edges serialization, sparse diagnostics/explain, and exact tiled compare_with."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import pairsort
from pairsort.calibrate import sigmoid
from pairsort.result import SortResult


def _len_judge(q, a, b):
    if a == b:
        return 0.5
    return 0.85 if len(a) > len(b) else (0.15 if len(a) < len(b) else 0.5)


def test_compact_pairwise_edges_roundtrip_and_auto_threshold(tmp_path: Path):
    # Small slate (K <= 128): default emits dense pairwise/pairwise_counts for full backward compatibility.
    r_small = pairsort.sort(["a", "bb", "ccc", "dddd"], q1="Longer?", q2=("Longer?", -0.5), judge=_len_judge, cache=False)
    d_default = r_small.to_dict()
    assert "pairwise" in d_default and "pairwise_counts" in d_default and "pairwise_edges" not in d_default

    # Explicit compact=True emits pairwise_edges and round-trips losslessly through save/load.
    d_compact = r_small.to_dict(compact=True)
    assert "pairwise_edges" in d_compact and "pairwise" not in d_compact and "pairwise_counts" not in d_compact
    p_file = tmp_path / "compact.json"
    r_small.save(p_file, compact=True)
    r_loaded = SortResult.load(p_file)
    assert r_loaded.ids == r_small.ids
    for dim in r_small.dims:
        np.testing.assert_allclose(r_loaded.matrices[dim].wins, r_small.matrices[dim].wins, atol=1e-5)
        np.testing.assert_allclose(r_loaded.matrices[dim].n, r_small.matrices[dim].n, atol=1e-5)
    np.testing.assert_allclose(r_loaded.fused.posterior, r_small.fused.posterior, atol=1e-5)

    # 3-tuple [i, j, p] shorthand (implicit count=1.0) is accepted by from_dict.
    d_short = dict(d_compact)
    d_short["pairwise_edges"] = {dim: [e[:3] for e in edges] for dim, edges in d_compact["pairwise_edges"].items()}
    r_short = SortResult.from_dict(d_short)
    assert r_short.matrices["q1"].n_pairs == r_small.matrices["q1"].n_pairs

    # Invalid compact argument fails fast.
    for bad in ("yes", 1, 0):
        with pytest.raises(ValueError, match="compact"):
            r_small.to_dict(compact=bad)  # type: ignore[arg-type]

    # Large slate (K > 128): default auto-switches to sparse pairwise_edges; compact=False forces dense.
    K = 140
    items = [f"item_{i:03d}" for i in range(K)]
    scores = {it: float(K - i) for i, it in enumerate(items)}
    r_big = pairsort.sort(
        items,
        "Better?",
        judge=lambda q, a, b: 1.0 / (1.0 + math.exp(-(scores[a] - scores[b]) / 30.0)),
        max_pairs=200,
        pair_strategy="random",
        seed=0,
        cache=False,
    )
    d_big = r_big.to_dict()
    assert "pairwise_edges" in d_big and "pairwise" not in d_big
    assert len(d_big["pairwise_edges"]["quality"]) == r_big.matrices["quality"].n_pairs
    r_big_rt = SortResult.from_dict(d_big)
    assert r_big_rt.ids == r_big.ids
    np.testing.assert_allclose(r_big_rt.matrices["quality"].wins, r_big.matrices["quality"].wins, atol=1e-5)
    np.testing.assert_allclose(r_big_rt.matrices["quality"].n, r_big.matrices["quality"].n, atol=1e-5)

    d_big_dense = r_big.to_dict(compact=False)
    assert "pairwise" in d_big_dense and "pairwise_edges" not in d_big_dense


def test_from_dict_validates_malformed_pairwise_edges():
    base = pairsort.sort(["a", "bb", "ccc"], "Longer?", judge=_len_judge, cache=False).to_dict(compact=True)
    dim = base["dimensions"][0]

    bad_cases = [
        ("not-a-dict", "object"),
        ({dim: "not-a-list"}, "list"),
        ({dim: [[0, 1]]}, "must be"),
        ({dim: [[True, 1, 0.5, 1.0]]}, "integers"),
        ({dim: [[0.5, 1, 0.5, 1.0]]}, "integers"),
        ({dim: [[0, 99, 0.5, 1.0]]}, "out of range"),
        ({dim: [[1, 1, 0.5, 1.0]]}, "out of range"),
        ({dim: [[0, 1, True, 1.0]]}, "not booleans"),
        ({dim: [[0, 1, 0.5, True]]}, "not booleans"),
        ({dim: [[0, 1, 1.5, 1.0]]}, r"\[0, 1\]"),
        ({dim: [[0, 1, float("nan"), 1.0]]}, r"\[0, 1\]"),
        ({dim: [[0, 1, 0.5, -1.0]]}, ">= 0"),
        ({dim: [[0, 1, 0.5, float("inf")]]}, ">= 0"),
    ]
    for bad_edges, pat in bad_cases:
        d = {**base, "pairwise_edges": bad_edges}
        with pytest.raises(ValueError, match=pat):
            SortResult.from_dict(d)


def test_compare_with_tiled_large_n_matches_dense_formula_exactly():
    # n = 540 triggers the >512 block-tiled path; verify bit-for-bit agreement with full upper-triangle formula.
    n = 540
    rng = np.random.default_rng(7)
    ls_a = rng.normal(0.0, 1.5, size=n)
    ls_b = ls_a * 0.7 + rng.normal(0.0, 0.9, size=n)
    # Include exact ties in both rankings to exercise decisive masking.
    ls_a[10] = ls_a[11]
    ls_b[20] = ls_b[21]

    items = [pairsort.Item(f"id_{i:04d}", f"text {i}") for i in range(n)]

    def _make_res(ls: np.ndarray) -> SortResult:
        ls_c = ls - ls.mean()
        ex = np.exp(ls_c - ls_c.max())
        post = ex / ex.sum()
        c = pairsort.Coupled(post, "bt", log_strength=ls_c)
        m = pairsort.PairwiseMatrix(n)
        return SortResult(
            items=items,
            dims=["q"],
            order=[int(i) for i in c.order],
            fused=c,
            per_dim={"q": c},
            matrices={"q": m},
            features=ls_c[:, None],
            weights={"q": 1.0},
            abstained=False,
            reason="ok",
            audit=[],
            usage={},
            config={},
        )

    ra, rb = _make_res(ls_a), _make_res(ls_b)
    got = ra.compare_with(rb, top_k=10)

    # Exact reference computation via full dense upper triangle.
    pa = sigmoid((ls_a - ls_a.mean())[:, None] - (ls_a - ls_a.mean())[None, :])
    pb = sigmoid((ls_b - ls_b.mean())[:, None] - (ls_b - ls_b.mean())[None, :])
    iu, ju = np.triu_indices(n, k=1)
    pa_u, pb_u = pa[iu, ju], pb[iu, ju]
    dec = (np.abs(pa_u - 0.5) > 1e-9) & (np.abs(pb_u - 0.5) > 1e-9)
    exp_agree = round(float(np.mean((pa_u[dec] > 0.5) == (pb_u[dec] > 0.5))), 5)
    exp_diff = round(float(np.mean(np.abs(pa_u - pb_u))), 5)

    assert got["shared_items"] == n
    assert got["pairwise_agreement"] == pytest.approx(exp_agree, abs=1e-5)
    assert got["mean_prob_diff"] == pytest.approx(exp_diff, abs=1e-5)


def test_sparse_diagnostics_and_explain_match_observed_pairs():
    items = ["a", "bb", "ccc", "dddd", "eeeee", "ffffff"]
    r = pairsort.sort(items, "Longer?", judge=_len_judge, max_pairs=5, pair_strategy="random", seed=3, cache=False)
    diag = r.diagnostics()
    dim = r.dims[0]
    assert diag["coupling_rmse"][dim] is not None
    assert 0.0 <= diag["coupling_agreement"][dim] <= 1.0

    ex_all = r.explain()
    assert ex_all["scope"] == "overall"
    assert isinstance(ex_all["biggest_upsets"], list)

    for iid in r.ids:
        ex_i = r.explain(iid)
        assert ex_i["scope"] == "item"
        rec = ex_i["record"]
        assert rec["wins"] + rec["losses"] + rec["ties"] == rec["comparisons"]
