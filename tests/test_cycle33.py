"""Cycle 33 regression tests: format_audit label_mass & partial-None safety, _oriented one-order
handling, CLI calibrate positional questions + --norm + fail-fast --cv-folds, and
HFCausalChoiceJudge PROMPT_VERSION cache_id + mean_label_mass + dtype fallback."""

from __future__ import annotations

import json
import math
import sys
import types

import numpy as np
import pytest

import pairsort
from pairsort.backends.base import Choice, JudgeBackend
from pairsort.backends.open_models import HFCausalChoiceJudge
from pairsort.backends.providers import PROMPT_VERSION
from pairsort.calibrate import Profile
from pairsort.cli import main as cli_main
from pairsort.eval import _oriented, format_audit


def test_format_audit_shows_label_mass_and_handles_partial_none_accuracy():
    """format_audit renders label_mass and doesn't crash when tau is None while pairwise_accuracy is finite."""
    rep = {
        "backend": "demo",
        "verdict": "warn",
        "elapsed_ms": 12.0,
        "ms_per_question": 1.0,
        "n_pairs": 6,
        "kendall_tau": None,
        "pairwise_accuracy": 0.5,
        "position_bias": {"mean": 0.0, "std": 0.0, "order_flip_rate": 0.0},
        "confidence": {"mean_margin": 0.0, "extreme_rate": 0.0, "mean_entropy_bits": 1.0},
        "intransitivity_rate": None,
        "coupling_agreement": None,
        "label_mass": 0.82,
        "usage": {"requests": 6, "cost_usd": 0.0},
        "warnings": ["low label mass"],
    }
    txt = format_audit(rep)
    assert "Kendall tau=n/a  pairwise=50.0%" in txt
    assert "label mass: 82.0% (low: mass leaking outside valid labels)" in txt


def test_eval_oriented_raw_handles_one_order_none_q_ab():
    """_oriented(..., which='raw') handles one-order records where q_ab is None."""
    recs = [
        (0, 1, 0.8, None, 0.8),
        (1, 2, None, 0.2, 0.8),
        (0, 2, None, None, 0.5),
    ]
    truth = np.array([3.0, 2.0, 1.0])
    s, y = _oriented(recs, truth, "raw")
    assert len(s) == 2
    assert np.all(np.isfinite(s))


def test_cli_calibrate_positional_questions_norm_and_fail_fast_cv_folds(tmp_path, monkeypatch):
    """pairsort calibrate accepts positional questions, --norm rankgauss, and rejects --cv-folds 0 before backend."""
    data_p = tmp_path / "labeled.json"
    data_p.write_text(
        json.dumps([
            {"id": "a", "text": "strong", "labels": {"q": 4, "overall": 4}},
            {"id": "b", "text": "mid", "labels": {"q": 3, "overall": 3}},
            {"id": "c", "text": "weak", "labels": {"q": 2, "overall": 2}},
            {"id": "d", "text": "poor", "labels": {"q": 1, "overall": 1}},
        ]),
        encoding="utf-8",
    )
    out_p = tmp_path / "prof.json"

    backend_called = []

    class _CalJudge(JudgeBackend):
        name = "cal-mock"

        def _answer(self, state, questions):
            return {k: {"A": 0.8, "B": 0.2} for k in questions}

    def fake_backend(args):
        backend_called.append(True)
        return _CalJudge(cache_dir=None)

    monkeypatch.setattr("pairsort.cli._backend", fake_backend)

    # --cv-folds 0 must fail BEFORE calling _backend
    with pytest.raises(SystemExit, match="cv-folds"):
        cli_main(["calibrate", str(data_p), 'q="Better?"', "--cv-folds", "0", "--out", str(out_p)])
    assert len(backend_called) == 0

    # Positional question + --norm rankgauss persists meta["norm"] = "rankgauss"
    rc = cli_main([
        "calibrate", str(data_p), 'q="Better?"', "--norm", "rankgauss", "--out", str(out_p), "--quiet",
    ])
    assert rc == 0
    prof = Profile.load(out_p)
    assert prof.meta.get("norm") == "rankgauss"
    assert "q" in prof.temperatures


def test_hf_causal_choice_judge_cache_id_label_mass_and_dtype_fallback(monkeypatch):
    """HFCausalChoiceJudge includes PROMPT_VERSION in cache_id, tracks mean_label_mass, and falls back on dtype kwarg."""

    class _FakeTensor:
        def __init__(self, arr):
            self.arr = np.asarray(arr, dtype=float)

        def float(self):
            return self

        def __getitem__(self, idx):
            return _FakeTensor(self.arr[idx])

        def softmax(self, dim=-1):
            ex = np.exp(self.arr - np.max(self.arr))
            return _FakeTensor(ex / ex.sum())

        def tolist(self):
            return self.arr.tolist()

        def item(self):
            return float(self.arr)

        def __sub__(self, other):
            return _FakeTensor(self.arr - other.arr)

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *a):
            return False

    fake_torch.no_grad = lambda: _NoGrad()
    fake_torch.stack = lambda xs: _FakeTensor([x.item() for x in xs])
    fake_torch.logsumexp = lambda x, dim=0: _FakeTensor(
        float(np.log(np.sum(np.exp(x.arr - np.max(x.arr)))) + np.max(x.arr))
    )
    fake_torch.exp = lambda x: _FakeTensor(math.exp(x.item()))

    seen_kwargs = []

    class _FakeModel:
        def to(self, dev):
            return self

        def eval(self):
            return self

        def __call__(self, **kw):
            # Vocab size 3: idx 0 = 'A' (prob 0.6), idx 1 = 'B' (prob 0.2), idx 2 = noise (prob 0.2) -> label_mass = 0.8
            logits = np.array([[[math.log(0.6), math.log(0.2), math.log(0.2)]]])
            return types.SimpleNamespace(logits=_FakeTensor(logits))

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(repo, **kw):
            seen_kwargs.append(kw)
            if "dtype" in kw:
                raise TypeError("unexpected keyword argument 'dtype'")
            return _FakeModel()

    class _FakeTok:
        chat_template = None

        @staticmethod
        def from_pretrained(repo):
            return _FakeTok()

        def encode(self, s, add_special_tokens=False):
            if s == "A":
                return [0]
            if s == "B":
                return [1]
            return [0, 2]  # multi-token so skipped

        def __call__(self, text, return_tensors="pt"):
            class _Inputs(dict):
                def to(self, dev):
                    return self

            return _Inputs(input_ids=[0])

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = _FakeTok
    fake_tf.AutoModelForCausalLM = _FakeAutoModel

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    j = HFCausalChoiceJudge("org/fake-lm", cache_dir=None)
    assert j.cache_id == f"hf:org/fake-lm:{PROMPT_VERSION}"
    assert seen_kwargs == [{"dtype": "auto"}, {"torch_dtype": "auto"}]
    ans = j.system_one("ctx", {"q": Choice("Better?", {"A": "first", "B": "second"})})
    assert ans["q"]["A"] == pytest.approx(0.75, abs=1e-4)
    assert j.mean_label_mass == pytest.approx(0.80, abs=1e-4)
