"""Cycle 128 regression tests: _logreg/fit_pointwise target validation, CLI audit uncached default & _validate_pairs guards."""
from __future__ import annotations

import json

import numpy as np
import pytest

import pairsort
from pairsort.blend import LinearBlend, _logreg
from pairsort.cli import main as cli_main
from pairsort.couple import Coupled


def test_logreg_and_fit_pointwise_validate_targets_and_shapes():
    X = np.array([[1.0], [-1.0], [0.5]])

    # 2D or length-mismatched y must raise ValueError instead of broadcasting.
    with pytest.raises(ValueError, match="1D array"):
        _logreg(X, np.array([[1.0], [0.0], [1.0]]))
    with pytest.raises(ValueError, match="1D array"):
        _logreg(X, np.array([1.0, 0.0]))

    # Non-finite X or y must raise ValueError.
    with pytest.raises(ValueError, match="finite"):
        _logreg(np.array([[1.0], [np.nan]]), np.array([1.0, 0.0]))
    with pytest.raises(ValueError, match="finite"):
        _logreg(np.array([[1.0], [-1.0]]), np.array([1.0, np.nan]))

    # Targets outside [0, 1] must raise ValueError (logistic NLL would be unbounded below).
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        _logreg(X, np.array([0.0, 1.0, 2.0]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        _logreg(X, np.array([-1.0, 1.0, 0.5]))

    # Non-bool fit_intercept rejected cleanly.
    with pytest.raises(ValueError, match="fit_intercept"):
        _logreg(X, np.array([1.0, 0.0, 1.0]), fit_intercept="yes")  # type: ignore[arg-type]

    # fit_pointwise rejects continuous scores outside [0, 1] with a hint to use fit_pairwise.
    c = Coupled(np.array([0.6, 0.3, 0.1]), "bt")
    with pytest.raises(ValueError, match="fit_pairwise"):
        LinearBlend().fit_pointwise({"q": c}, ["q"], [1.0, 2.0, 3.0])

    # Valid soft probabilities in [0, 1] work cleanly.
    b = LinearBlend().fit_pointwise({"q": c}, ["q"], [0.9, 0.4, 0.1])
    assert b.fitted is True
    assert b.weights is not None and b.weights["q"] > 0.0


def test_cli_audit_defaults_to_uncached_unless_cache_dir_explicit(tmp_path, monkeypatch, capsys):
    seen_no_cache: list[bool] = []
    seen_cache_dir: list[str | None] = []

    class _FakeJudge(pairsort.backends.JudgeBackend):
        name = "fake"

        def _answer(self, state, questions):
            out = {}
            for k, q in questions.items():
                a, b = str(q.options["A"]), str(q.options["B"])
                p = 0.85 if len(a) > len(b) else 0.15
                out[k] = {"A": p, "B": 1.0 - p}
            return out

    def _capture_backend(args):
        seen_no_cache.append(bool(args.no_cache))
        seen_cache_dir.append(args.cache_dir)
        return _FakeJudge(cache_dir=None)

    monkeypatch.setattr("pairsort.cli._backend", _capture_backend)

    # Default invocation (neither --no-cache nor --cache-dir) disables caching for live measurement.
    rc1 = cli_main(["audit", "--json"])
    assert rc1 == 0
    assert json.loads(capsys.readouterr().out)["backend"] == "fake"
    assert seen_no_cache[-1] is True
    assert seen_cache_dir[-1] is None

    # Explicit --cache-dir keeps caching enabled unless --no-cache is also passed.
    rc2 = cli_main(["audit", "--cache-dir", str(tmp_path), "--json"])
    assert rc2 == 0
    _ = json.loads(capsys.readouterr().out)
    assert seen_no_cache[-1] is False
    assert seen_cache_dir[-1] == str(tmp_path)


def test_pair_sorter_validate_pairs_rejects_malformed_entries():
    sorter = pairsort.PairSorter(lambda q, a, b: 0.7 if len(a) > len(b) else 0.3, "Which is longer?")
    with pytest.raises(ValueError, match="2-tuple"):
        sorter.sort(["a", "bb", "ccc"], pairs=[0, 1])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="2-tuple"):
        sorter.sort(["a", "bb", "ccc"], pairs=[(0, 1, 2)])  # type: ignore[arg-type]
