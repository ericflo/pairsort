"""Cycle 32 regression tests: PKPD-safe merge & from_dict, vectorized from_dict validation,
Usage.add NaN/negative cost circuit-breaker safety, and subsampled-first intransitivity_rate."""

from __future__ import annotations

import httpx
import numpy as np
import pytest

import pairsort
from pairsort.backends import JevWireJudge, OpenAICompatJudge
from pairsort.backends.base import BudgetExceededError, Choice, Usage
from pairsort.pairwise import PairwiseMatrix
from pairsort.result import SortResult


def test_merge_and_from_dict_handle_pkpd_sparse_union_gracefully():
    """Merging two complete PKPD results with non-identical item sets must fall back to BT instead of crashing."""
    fn = lambda q, a, b: 0.8 if a < b else 0.2
    ra = pairsort.sort({"a": "alpha", "b": "beta", "c": "gamma"}, "Better?", judge=fn, coupling="pkpd", cache=False)
    rb = pairsort.sort({"c": "gamma", "d": "delta", "e": "epsilon"}, "Better?", judge=fn, coupling="pkpd", cache=False)
    assert ra.per_dim[ra.dims[0]].method == "pkpd"
    merged = ra.merge(rb)
    assert len(merged.items) == 5
    assert merged.per_dim[merged.dims[0]].method == "bt"

    # from_dict on an incomplete matrix still labeled "pkpd" also falls back cleanly
    d = merged.to_dict()
    d["coupling"] = {merged.dims[0]: "pkpd"}
    reloaded = SortResult.from_dict(d)
    assert reloaded.per_dim[reloaded.dims[0]].method == "bt"


def test_from_dict_validates_matrix_shape_and_probability_bounds():
    """Vectorized from_dict rejects mismatched shapes and out-of-range probabilities."""
    base = pairsort.sort(["x", "y"], "Better?", judge=lambda q, a, b: 0.7 if a < b else 0.3, cache=False).to_dict()

    bad_shape = {**base, "pairwise": {base["dimensions"][0]: [[None]]}}
    with pytest.raises(ValueError, match="shape"):
        SortResult.from_dict(bad_shape)

    bad_prob = {**base, "pairwise": {base["dimensions"][0]: [[None, 1.5], [-0.5, None]]}}
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        SortResult.from_dict(bad_prob)


def test_usage_and_providers_ignore_nan_and_negative_cost_poisoning():
    """Upstream NaN/Inf/negative cost values must never poison Usage.cost_usd or bypass max_cost_usd."""
    u = Usage()
    u.add(cost_usd=0.05)
    u.add(cost_usd=float("nan"))
    u.add(cost_usd=float("inf"))
    u.add(cost_usd=-0.50)
    assert u.cost_usd == pytest.approx(0.05)

    # Provider returning NaN/negative cost cannot bypass max_cost_usd
    calls = 0

    def transport(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        cost_val = "NaN" if calls == 1 else 0.10
        return httpx.Response(
            200,
            json={
                "answers": {"q": {"type": "choice", "choice": "A", "probabilities": {"A": 0.8, "B": 0.2}}},
                "usage": {"input_tokens": 10, "output_tokens": 0, "cost": cost_val},
            },
        )

    j = JevWireJudge("https://example.test", model="jev", max_cost_usd=0.08, cache_dir=None)
    j._client = httpx.Client(transport=httpx.MockTransport(transport))
    j.system_one("s1", {"q": Choice("Better?", {"A": "a", "B": "b"})})
    assert j.usage.cost_usd == pytest.approx(0.0)
    j.system_one("s2", {"q": Choice("Better?", {"A": "a", "B": "b"})})
    assert j.usage.cost_usd == pytest.approx(0.10)
    # Circuit breaker MUST still trigger on the third call!
    with pytest.raises(BudgetExceededError):
        j.system_one("s3", {"q": Choice("Better?", {"A": "a", "B": "b"})})
    j.close()

    # OpenAICompatJudge also sanitizes negative upstream usage.cost
    def oai_transport(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"A": 0.7, "B": 0.3}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": -99.0},
            },
        )

    oj = OpenAICompatJudge("m", base_url="https://example.test/v1", api_key="k", mode="verbal", cache_dir=None)
    oj._client = httpx.Client(transport=httpx.MockTransport(oai_transport))
    oj.system_one("s", {"q": Choice("Better?", {"A": "a", "B": "b"})})
    assert oj.usage.cost_usd == 0.0
    oj.close()


def test_intransitivity_rate_large_k_subsampled_first():
    """Subsampled intransitivity_rate for K > 400 is exact on transitive (0.0) graphs."""
    K = 450
    m = PairwiseMatrix(K)
    iu, ju = np.triu_indices(K, k=1)
    m.wins[iu, ju] = 0.8
    m.wins[ju, iu] = 0.2
    m.n[iu, ju] = 1.0
    m.n[ju, iu] = 1.0
    assert m.intransitivity_rate() == pytest.approx(0.0)
