"""Cycle 9 tests: max_shared_chars guard, PairwiseMatrix/SortResult.merge + CLI, disconnected BT prior=0, BOM CSV/TSV, new provider presets."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import pairsort
from pairsort import Choice, Dimension, Item, JudgeBackend, OpenAICompatJudge, PairSorter, PairwiseMatrix, SortResult, make_backend
from pairsort.cli import main as cli_main
from pairsort.couple import bradley_terry
from pairsort.io import load_items


def _numeric_judge(q: str, a: str, b: str) -> float:
    va = float(a.split("=")[-1])
    vb = float(b.split("=")[-1])
    return float(1.0 / (1.0 + np.exp(-(va - vb) * 2.0)))


def test_shared_state_auto_falls_back_to_pair_mode_above_max_shared_chars():
    seen_states = []

    class SharedCapableJudge(JudgeBackend):
        name = "shared-cap"
        prefers_shared_state = True
        max_questions_per_request = 64

        def _answer(self, state, questions):
            seen_states.append(state)
            self.usage.add(requests=1)
            return {k: {o: (0.7 if i == 0 else 0.3) for i, o in enumerate(q.options)} for k, q in questions.items()}

    small_items = [Item(f"s{i}", f"short {i}") for i in range(4)]
    j1 = SharedCapableJudge(cache_dir=None)
    r_small = PairSorter(j1, [Dimension("q", "Which?")], max_shared_chars=500).sort(small_items)
    assert r_small.config["state_mode"] == "shared"
    assert isinstance(seen_states[-1], dict) and "items" in seen_states[-1]

    seen_states.clear()
    long_items = [Item(f"L{i}", f"long-doc-{i} " + ("x" * 200)) for i in range(4)]
    j2 = SharedCapableJudge(cache_dir=None)
    r_large = PairSorter(j2, [Dimension("q", "Which?")], max_shared_chars=300).sort(long_items)
    assert r_large.config["state_mode"] == "pair"
    assert all(isinstance(s, str) for s in seen_states)


def test_pairwise_matrix_and_sort_result_merge_and_cli(tmp_path, capsys):
    # PairwiseMatrix.merge unit checks
    m1 = PairwiseMatrix(3)
    m1.add(0, 1, 0.8)
    m2 = PairwiseMatrix(3)
    m2.add(0, 1, 0.6)
    m2.add(1, 2, 0.9)
    mm = m1.merge(m2, weight=2.0)
    assert mm.n[0, 1] == pytest.approx(3.0)
    assert mm.P[0, 1] == pytest.approx((0.8 + 2.0 * 0.6) / 3.0)
    assert mm.P[1, 2] == pytest.approx(0.9)
    assert m1.n[1, 2] == 0.0  # original unmutated

    with pytest.raises(ValueError, match="dimension mismatch"):
        m1.merge(PairwiseMatrix(4))
    with pytest.raises(ValueError, match="weight"):
        m1.merge(m2, weight=0.0)

    # Disjoint pair shards merged -> full round-robin recovery
    items = [Item(f"x{i}", f"val={i}") for i in range(6)]
    all_pairs = list(itertools.combinations(range(6), 2))
    j = pairsort.as_judge(_numeric_judge)
    r_a = PairSorter(j, [Dimension("size", "Which is larger?")]).sort(items, pairs=all_pairs[:7])
    r_b = PairSorter(j, [Dimension("size", "Which is larger?")]).sort(items, pairs=all_pairs[7:])

    merged = r_a.merge(r_b)
    assert merged.usage["pairs"] == 15
    assert merged.ids == ["x5", "x4", "x3", "x2", "x1", "x0"]

    # Union of overlapping item sets: {x0..x3} + {x2..x5}
    r_lo = pairsort.sort(items[:4], "Which is larger?", judge=_numeric_judge)
    r_hi = pairsort.sort(items[2:], "Which is larger?", judge=_numeric_judge)
    u = r_lo.merge(r_hi)
    assert len(u.items) == 6
    assert u.ids[0] == "x5" and u.ids[-1] == "x0"

    # CLI `pairsort merge`
    pa, pb, pout = tmp_path / "s1.json", tmp_path / "s2.json", tmp_path / "merged.json"
    r_a.save(pa)
    r_b.save(pb)
    rc = cli_main(["merge", str(pa), str(pb), "--out", str(pout), "--format", "ids", "-q"])
    assert rc == 0
    assert capsys.readouterr().out.strip().splitlines() == ["x5", "x4", "x3", "x2", "x1", "x0"]
    assert SortResult.load(pout).usage["pairs"] == 15


def test_bradley_terry_zero_prior_on_disconnected_graph():
    m = PairwiseMatrix(6)
    # Component 1: 0 > 1 > 2
    m.add(0, 1, 0.85)
    m.add(1, 2, 0.85)
    m.add(0, 2, 0.95)
    # Component 2: 3 > 4 > 5 (disconnected from component 1)
    m.add(3, 4, 0.80)
    m.add(4, 5, 0.80)
    m.add(3, 5, 0.92)
    assert m.connected_components() == 2

    c = bradley_terry(m, prior=0.0)
    assert np.all(np.isfinite(c.log_strength))
    assert np.all(np.isfinite(c.posterior))
    assert c.log_strength[0] > c.log_strength[1] > c.log_strength[2]
    assert c.log_strength[3] > c.log_strength[4] > c.log_strength[5]


def test_io_utf8_bom_csv_blank_rows_and_tsv(tmp_path):
    csv_path = tmp_path / "excel.csv"
    # UTF-8 BOM + CRLF + trailing blank row
    csv_path.write_bytes(b"\xef\xbb\xbfid,text\r\np1,First item\r\np2,Second item\r\n,\r\n")
    items, _ = load_items(csv_path)
    assert [it.id for it in items] == ["p1", "p2"]
    assert [it.text for it in items] == ["First item", "Second item"]

    tsv_path = tmp_path / "rows.tsv"
    tsv_path.write_text("id\ttitle\tbody\na1\tHello\tWorld\na2\tFoo\tBar\n\t\t\n", encoding="utf-8")
    t_items, _ = load_items(tsv_path)
    assert [it.id for it in t_items] == ["a1", "a2"]
    assert t_items[0].text == "Hello\nWorld"


def test_new_provider_presets_hf_router_deepinfra_nebius_perplexity():
    hf = make_backend("huggingface:Qwen/Qwen3-8B", cache_dir=None)
    assert isinstance(hf, OpenAICompatJudge)
    assert hf._endpoint.startswith("https://router.huggingface.co/v1")
    assert hf.model == "Qwen/Qwen3-8B"

    di = make_backend("deepinfra", cache_dir=None)
    assert isinstance(di, OpenAICompatJudge)
    assert "deepinfra.com" in di._endpoint

    neb = make_backend("nebius", cache_dir=None)
    assert isinstance(neb, OpenAICompatJudge)
    assert "nebius.ai" in neb._endpoint

    pplx = make_backend("perplexity", cache_dir=None)
    assert isinstance(pplx, OpenAICompatJudge)
    assert pplx.mode == "verbal"
