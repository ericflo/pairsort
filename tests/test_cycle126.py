"""Cycle 126 regression tests: SortResult.merge None-config, BOM/binary load(), OpenRouterJudge pricing/URL, open_models repo stripping."""
from __future__ import annotations

import json
import sys
import types

import pytest

import pairsort
from pairsort.backends.open_models import (
    HFCausalChoiceJudge,
    d3_judge,
    decider_judge,
    karpo_judge,
    strands_judge,
)
from pairsort.backends.openrouter import OpenRouterJudge
from pairsort.calibrate import Profile


def test_sort_result_merge_survives_none_config_and_load_handles_bom_and_binary(tmp_path):
    judge = lambda q, a, b: 0.9 if len(a) > len(b) else 0.1
    r1 = pairsort.sort({"a": "a", "b": "bb", "c": "ccc"}, "Which is longer?", judge=judge)
    r2 = pairsort.sort({"b": "bb", "c": "ccc", "d": "dddd"}, "Which is longer?", judge=judge)

    # Hand-edited config with explicit None entries must not crash merge().
    r1.config.update({"tau": None, "delta": None, "coupling": None, "norm": None})
    r1.config.pop("delta_explicit", None)
    merged = r1.merge(r2)
    assert len(merged) == 4
    assert merged.ids[0] == "d"

    # UTF-8 BOM JSON loads cleanly for both SortResult and Profile.
    bom_result = tmp_path / "bom_result.json"
    bom_result.write_bytes(b"\xef\xbb\xbf" + r1.to_json().encode("utf-8"))
    loaded_res = pairsort.SortResult.load(bom_result)
    assert loaded_res.ids == r1.ids

    bom_prof = tmp_path / "bom_profile.json"
    bom_prof.write_bytes(b"\xef\xbb\xbf" + json.dumps({"temperatures": {"q": 1.2}}).encode("utf-8"))
    loaded_prof = Profile.load(bom_prof)
    assert loaded_prof.temperatures["q"] == pytest.approx(1.2)

    # Non-UTF-8 binary files raise actionable ValueError naming the file, not raw UnicodeDecodeError.
    bad_bin = tmp_path / "bad.bin"
    bad_bin.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(ValueError, match="not valid UTF-8"):
        pairsort.SortResult.load(bad_bin)
    with pytest.raises(ValueError, match="not valid UTF-8"):
        Profile.load(bad_bin)


def test_openrouter_judge_pricing_and_jev_endpoint_base_url_normalization(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://proxy.example.com/api/alpha/decisions")
    j = OpenRouterJudge(model="deepseek/deepseek-v4.1-flash", pricing=(0.5, 1.5), cache_dir=None)
    assert j.pricing == (0.5, 1.5)
    assert j._endpoint == "https://proxy.example.com/api/v1/chat/completions"

    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://proxy.example.com/api/v1/systemone")
    j2 = OpenRouterJudge(cache_dir=None)
    assert j2._endpoint == "https://proxy.example.com/api/v1/chat/completions"

    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://proxy.example.com/custom/chat/completions")
    j3 = OpenRouterJudge(cache_dir=None)
    assert j3._endpoint == "https://proxy.example.com/custom/chat/completions"


def test_open_models_repo_stripping_and_blank_validation(monkeypatch):
    for fn in (karpo_judge, strands_judge, decider_judge):
        with pytest.raises(ValueError, match="repo"):
            fn("   ")

    # d3_judge("   ") falls back cleanly to "ultra" ("vllm-sr/d3-ultra").
    seen_d3: list[str] = []

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(repo, **kw):
            seen_d3.append(repo)

            class _M:
                def eval(self):
                    return self

                def system_one(self, state, questions):
                    return {k: {"A": 0.5, "B": 0.5} for k in questions}

            return _M()

    class _FakeTok:
        chat_template = None

        @staticmethod
        def from_pretrained(repo):
            seen_hf.append(("tok", repo))
            return _FakeTok()

        def encode(self, s, add_special_tokens=False):
            return [ord(s[-1])]

    class _FakeCausal:
        @staticmethod
        def from_pretrained(repo, **kw):
            seen_hf.append(("model", repo))

            class _CM:
                def to(self, dev):
                    return self

                def eval(self):
                    return self

            return _CM()

    seen_hf: list[tuple[str, str]] = []
    fake_tf = types.SimpleNamespace(
        AutoModel=_FakeAutoModel,
        AutoTokenizer=_FakeTok,
        AutoModelForCausalLM=_FakeCausal,
    )
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    d3_judge("   ", cache_dir=None)
    assert seen_d3 == ["vllm-sr/d3-ultra"]

    hf = HFCausalChoiceJudge("  org/my-model  ", cache_dir=None)
    assert hf.repo == "org/my-model"
    assert seen_hf == [("tok", "org/my-model"), ("model", "org/my-model")]
