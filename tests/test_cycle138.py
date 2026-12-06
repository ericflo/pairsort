"""Cycle 138 tests: InProcessSystemOne opaque list IDs via shared _index_list_answers, open_models factory validation, and docs/app.js Model-column sort fix."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from pairsort.backends import open_models as om
from pairsort.backends.base import Choice


def test_inprocess_system_one_handles_opaque_server_ids_in_list_answers() -> None:
    qs = {
        "q1": Choice("better?", {"A": "a1", "B": "b1"}),
        "q2": Choice("better?", {"A": "a2", "B": "b2"}),
    }

    # Case 1: opaque "id" alongside explicit "question_id" (out of order)
    def _fn_qid(state, wire):
        return {
            "decisions": [
                {"id": "dec_2", "question_id": "q2", "probabilities": {"A": 0.25, "B": 0.75}},
                {"id": "dec_1", "question_id": "q1", "probabilities": {"A": 0.9, "B": 0.1}},
            ]
        }

    j1 = om.InProcessSystemOne(_fn_qid, "inproc-qid", cache_dir=None)
    res1 = j1.system_one("ctx", qs)
    assert res1["q1"]["A"] == pytest.approx(0.9)
    assert res1["q2"]["A"] == pytest.approx(0.25)

    # Case 2: opaque "id" only, aligned positionally
    def _fn_pos(state, wire):
        return [
            {"id": "opaque_a", "probabilities": {"A": 0.8, "B": 0.2}},
            {"id": "opaque_b", "probabilities": {"A": 0.3, "B": 0.7}},
        ]

    j2 = om.InProcessSystemOne(_fn_pos, "inproc-pos", cache_dir=None)
    res2 = j2.system_one("ctx", qs)
    assert res2["q1"]["A"] == pytest.approx(0.8)
    assert res2["q2"]["A"] == pytest.approx(0.3)

    # Case 3: explicit mismatched "name" must NEVER silently impersonate a missing question positionally
    j3 = om.InProcessSystemOne(
        lambda state, wire: [{"name": "wrong_q", "probabilities": {"A": 0.9, "B": 0.1}}],
        "inproc-mismatch",
        cache_dir=None,
    )
    with pytest.raises(RuntimeError, match="missing answer"):
        j3.system_one("ctx", {"q1": Choice("better?", {"A": "a1", "B": "b1"})})


def test_open_models_factory_validation_and_whitespace_normalization(monkeypatch) -> None:
    with pytest.raises(ValueError, match="trust_remote_code"):
        om.hf_systemone_judge("org/repo", trust_remote_code="yes")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="device"):
        om.karpo_judge("org/repo", device="   ")

    with pytest.raises(ValueError, match="device"):
        om.strands_judge("org/repo", device="")

    with pytest.raises(ValueError, match="device"):
        om.nanojev_judge(device="   ")

    with pytest.raises(ValueError, match="path"):
        om.meteor_judge(path=123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="model"):
        om.laya_judge(model=123)  # type: ignore[arg-type]

    # Whitespace-only path/device in meteor_judge & model in laya_judge coalesce cleanly to defaults
    seen_meteor_kw: dict = {}

    class _FakeMeteor:
        def __init__(self, **kw):
            seen_meteor_kw.update(kw)

        def decide(self, state, questions):
            return {k: {"probabilities": {o: 0.5 for o in q["criteria"]}} for k, q in questions.items()}

    fake_meteor_mod = types.SimpleNamespace(Meteor=_FakeMeteor)
    monkeypatch.setattr(om, "_need", lambda pkg, hint: fake_meteor_mod)
    mj = om.meteor_judge(path="   ", device="  ")
    assert seen_meteor_kw == {}
    assert mj.name == "meteor:default"

    seen_laya_calls: list[dict] = []

    class _FakeRouter:
        def __init__(self, preload=False):
            pass

        def predict(self, state, questions, **kw):
            seen_laya_calls.append(kw)
            return {k: {"probabilities": {o: 0.5 for o in q["criteria"]}} for k, q in questions.items()}

    fake_laya_mod = types.SimpleNamespace(Router=_FakeRouter)
    monkeypatch.setattr(om, "_need", lambda pkg, hint: fake_laya_mod)
    lj = om.laya_judge(model="   ")
    assert lj.name == "laya:router"
    lj.system_one("s", {"q": Choice("?", {"A": "1", "B": "2"})})
    assert seen_laya_calls == [{}]


def test_docs_app_js_defines_model_name_sort_and_safe_keydown() -> None:
    app_js_path = Path(__file__).resolve().parents[1] / "docs" / "app.js"
    if not app_js_path.exists():
        pytest.skip("docs/app.js is not packaged in sdist")
    app_js = app_js_path.read_text(encoding="utf-8")
    assert 'name: { label: "Model' in app_js
    assert "spec.cmp" in app_js
    assert 'e.target.matches("input, textarea, select")' in app_js
    assert "URL.revokeObjectURL" in app_js
