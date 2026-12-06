"""Cycle 129 regression tests: sort_dataframe column guards, Sorter.ask/compare guards & JuryJudge 1D/combine/empty-options guards."""
from __future__ import annotations

import asyncio

import pytest

import pairsort
from pairsort.backends import Choice, JudgeBackend, JuryJudge


def test_sort_dataframe_rejects_colliding_columns_and_invalid_id_col():
    rows = [{"id": "a", "text": "short"}, {"id": "b", "text": "longer text"}]
    fn = lambda q, a, b: 0.9 if len(a) > len(b) else 0.1

    with pytest.raises(ValueError, match="distinct"):
        pairsort.sort_dataframe(rows, "Which is longer?", judge=fn, score_col="rank", rank_col="rank")
    with pytest.raises(ValueError, match="id_col"):
        pairsort.sort_dataframe(rows, "Which is longer?", judge=fn, id_col="")
    with pytest.raises(ValueError, match="id_col"):
        pairsort.sort_dataframe(rows, "Which is longer?", judge=fn, id_col=True)  # type: ignore[arg-type]


def test_sorter_ask_name_and_compare_blank_question_guards():
    s = pairsort.sorter().judge(lambda q, a, b: 0.9 if len(a) > len(b) else 0.1)

    with pytest.raises(ValueError, match="name"):
        s.ask("Which is clearer?", name="   ")
    with pytest.raises(ValueError, match="name"):
        s.ask("Which is clearer?", name=123)  # type: ignore[arg-type]

    s2 = s.ask("Which is longer?", name="  len_q  ")
    assert s2._dims[0].name == "len_q"

    # Explicit blank question on Sorter.compare / acompare must fail fast, while omitted question uses builder's question.
    with pytest.raises(ValueError, match="question"):
        s2.compare("short", "longer", question="")
    with pytest.raises(ValueError, match="question"):
        asyncio.run(s2.acompare("short", "longer", question="   "))
    assert s2.compare("longer text", "short") > 0.5
    assert asyncio.run(s2.acompare("longer text", "short")) > 0.5


def test_jury_judge_combine_normalization_1d_weights_and_empty_options():
    class _FixedJudge(JudgeBackend):
        name = "fixed"

        def _answer(self, state, questions):
            return {k: {o: 1.0 / len(q.options) for o in q.options} if q.options else {} for k, q in questions.items()}

    j = _FixedJudge(cache_dir=None)
    # 2D weights for 1-member jury must be rejected.
    with pytest.raises(ValueError, match="weights"):
        JuryJudge([j], weights=[[1.0, 2.0]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="combine"):
        JuryJudge([j], combine=123)  # type: ignore[arg-type]

    # Case/whitespace normalization on combine.
    jury = JuryJudge([j], combine="  MEAN ", cache_dir=None)
    assert jury.combine == "mean"

    # Empty options Choice must not crash with zero-size array max().
    res = jury.system_one("state", {"empty": Choice("Empty?", {})})
    assert res == {"empty": {}}
