"""Cycle 73 regression tests: Option-A JSON key normalization, Anthropic pct parsing, case-insensitive parse_answer & CLI file checks."""

from __future__ import annotations

import pytest

from pairsort.backends.jev import parse_answer
from pairsort.backends.providers import AnthropicJudge, _parse_verbal_response
from pairsort.cli import main


def test_parse_verbal_response_option_prefix_keys_and_choices():
    # Previously {"Option A": 0.8, "Option B": 0.2} missed exact keys and inverted to 90% B!
    d1 = _parse_verbal_response('{"Option A": 0.8, "Option B": 0.2}', "AB")
    assert d1["A"] == pytest.approx(0.8, abs=1e-3)
    assert d1["B"] == pytest.approx(0.2, abs=1e-3)

    d2 = _parse_verbal_response('{"option_a": "75%", "option_b": "25%"}', "AB")
    assert d2["A"] == pytest.approx(0.75, abs=1e-3)
    assert d2["B"] == pytest.approx(0.25, abs=1e-3)

    d3 = _parse_verbal_response('{"choice": "Option A", "confidence": "85%"}', "AB")
    assert d3["A"] == pytest.approx(0.85, abs=1e-3)
    assert d3["B"] == pytest.approx(0.15, abs=1e-3)


def test_anthropic_tool_use_handles_option_prefix_percentages_and_booleans():
    ant = AnthropicJudge(api_key="k", cache_dir=None)
    dist = ant._record_and_parse(
        {
            "content": [
                {
                    "type": "tool_use",
                    "name": "submit_judgment",
                    "input": {"probabilities": {"Option A": "80%", "Option B": "20%"}},
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
        keys=["first", "second"],
        letters="AB",
    )
    assert dist["first"] == pytest.approx(0.8, abs=1e-3)
    assert dist["second"] == pytest.approx(0.2, abs=1e-3)


def test_jev_parse_answer_case_insensitive_dict_fallback():
    opts = {"A": "one", "B": "two"}
    d1 = parse_answer({"probabilities": {"a": 0.7, "b": 0.3}}, opts)
    assert d1 == {"A": pytest.approx(0.7), "B": pytest.approx(0.3)}

    d2 = parse_answer({"a": 0.9, "b": 0.1}, opts)
    assert d2 == {"A": pytest.approx(0.9), "B": pytest.approx(0.1)}


def test_cli_subcommands_fail_cleanly_on_directories_and_missing_files(tmp_path):
    items_f = tmp_path / "items.txt"
    items_f.write_text("alpha\nbeta\n", encoding="utf-8")

    for argv in (
        ["explain", str(tmp_path)],
        ["diff", str(tmp_path), str(items_f)],
        ["merge", str(tmp_path)],
        ["insert", str(tmp_path), str(items_f)],
        ["calibrate", str(tmp_path)],
        ["eval", "--data", str(tmp_path)],
        ["audit", "--items", str(tmp_path)],
        ["sort", str(items_f), "Which?", "--profile", str(tmp_path)],
    ):
        with pytest.raises(SystemExit, match="is a directory"):
            main(argv)

    with pytest.raises(SystemExit, match="no such profile file"):
        main(["sort", str(items_f), "Which?", "--profile", str(tmp_path / "missing.json")])
