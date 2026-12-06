"""Cycle 96 tests: PYTHONHASHSEED-invariant active_pairs(), cov=None component bridging at K<=128, schedule guards & concurrency invariants."""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from pairsort.backends.base import BackendUnavailable, Choice, JudgeBackend
from pairsort.backends.openrouter import FallbackJudge
from pairsort.couple import bradley_terry, wlw
from pairsort.pairwise import PairwiseMatrix
from pairsort.schedule import active_pairs, default_budget, random_pairs, swiss_pairs


def test_active_pairs_large_deterministic_across_pythonhashseed():
    code = (
        "import numpy as np\n"
        "from pairsort.couple import Coupled\n"
        "from pairsort.schedule import active_pairs\n"
        "c = Coupled(np.full(140, 1.0/140), 'bt', log_strength=np.zeros(140), stderr=np.ones(140))\n"
        "print(active_pairs(c, set(), 12))\n"
    )
    outs = []
    for seed in ("1", "424242"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
        outs.append(proc.stdout.strip())
    assert outs[0] == outs[1]


def test_active_pairs_bridges_disconnected_components_when_cov_is_none_small_k():
    # 3 disconnected 4-item components (K = 12 <= 128) with prior=0.0 and cov=None (both wlw and bt)
    m = PairwiseMatrix(12)
    asked: set[tuple[int, int]] = set()
    for start in (0, 4, 8):
        for i in range(start, start + 4):
            for j in range(i + 1, start + 4):
                m.add(i, j, 0.7 if i > j else 0.3)
                asked.add((i, j))
    assert m.connected_components() == 3

    for coupled in (wlw(m, prior=0.0), bradley_terry(m, prior=0.0, compute_cov=False)):
        assert coupled.cov is None
        assert coupled.component_ids is not None
        picks = active_pairs(coupled, asked, 2)
        assert len(picks) == 2
        m_test = m.copy()
        for a, b in picks:
            m_test.add(a, b, 0.5)
        assert m_test.connected_components() == 1


def test_schedule_default_budget_and_seed_guards():
    for bad_k in (True, 10.5, -1):
        with pytest.raises(ValueError, match="k must be"):
            default_budget(bad_k, "active")  # type: ignore[arg-type]
    for bad_seed in (True, 1.5):
        with pytest.raises(ValueError, match="seed"):
            random_pairs(5, 3, seed=bad_seed)
        with pytest.raises(ValueError, match="seed"):
            swiss_pairs([1.0, 2.0, 3.0], set(), 1, seed=bad_seed)


def test_concurrent_disk_cache_and_fallback_failover(tmp_path):
    class _Fast(JudgeBackend):
        name = "fast"

        def _answer(self, state, questions):
            self.usage.add(requests=1)
            return {k: {"A": 0.7, "B": 0.3} for k in questions}

    j = _Fast(cache_dir=tmp_path)
    qs = {f"q{i}": Choice("Which?", {"A": f"a{i}", "B": f"b{i}"}) for i in range(8)}
    with ThreadPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(lambda _: j.system_one("s", qs), range(24)))
    assert all(r["q0"]["A"] == pytest.approx(0.7) for r in res)
    assert list(tmp_path.rglob("*.tmp")) == []

    class _FailPrimary(JudgeBackend):
        name = "p"

        def _answer(self, state, questions):
            self.usage.add(requests=1)
            raise BackendUnavailable("blocked")

    class _OkFallback(JudgeBackend):
        name = "f"

        def _answer(self, state, questions):
            self.usage.add(requests=1)
            return {k: {"A": 0.6, "B": 0.4} for k in questions}

    warns: list[str] = []
    fb = FallbackJudge(_FailPrimary(), _OkFallback(), warn=warns.append)
    with ThreadPoolExecutor(max_workers=8) as ex:
        outs = list(ex.map(lambda _: fb.system_one("s", {"q": Choice("?", {"A": "1", "B": "2"})}), range(12)))
    assert len(warns) == 1
    assert all(o["q"]["A"] == pytest.approx(0.6) for o in outs)
