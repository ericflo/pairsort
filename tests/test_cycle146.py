"""Cycle 146 tests: PairSorter init backend cleanup & numeric/profile-norm guards,
multi-round refine BudgetExceededError meta preservation, non-numeric mean_label_mass safety,
and pair_count/calls_estimate capping & validation."""

from __future__ import annotations

import asyncio

import pytest

from pairsort import PairSorter, Profile
from pairsort.backends.base import BudgetExceededError, Choice, JudgeBackend
from pairsort.sorter import calls_estimate, pair_count


def test_pairsorter_init_closes_owned_backend_on_validation_error_and_normalizes_profile_norm(monkeypatch) -> None:
    closed: list[str] = []

    class _Tracked(JudgeBackend):
        name = "tracked"
        mean_label_mass = "not-a-float"  # type: ignore[assignment]

        def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
            return {k: {o: 1.0 / len(q.options) for o in q.options} for k, q in questions.items()}

        def close(self) -> None:
            closed.append(self.name)

    monkeypatch.setattr("pairsort.api.make_backend", lambda *a, **kw: _Tracked(cache_dir=None))

    # 1. Spec-created owned backend is closed if PairSorter.__init__ fails option validation.
    with pytest.raises(ValueError, match="unknown coupling"):
        PairSorter("tracked-spec", "Which?", coupling="bogus")
    assert closed == ["tracked"]

    # 2. Caller-owned JudgeBackend instance is NOT closed on PairSorter.__init__ error.
    closed.clear()
    owned_by_caller = _Tracked(cache_dir=None)
    with pytest.raises(ValueError, match="unknown coupling"):
        PairSorter(owned_by_caller, "Which?", coupling="bogus")
    assert closed == []

    # 3. None/non-numeric constructor params raise clean ValueError (not TypeError).
    for kw in ({"patience": None}, {"tau": None}, {"eps": None}, {"seed": None}, {"meta_alpha": "bad"}):
        with pytest.raises(ValueError):
            PairSorter(owned_by_caller, "Which?", **kw)  # type: ignore[arg-type]

    # 4. Profile meta["norm"] with uppercase/whitespace is normalized cleanly, and non-numeric mean_label_mass is ignored.
    prof = Profile(blend_weights={"q": 1.0}, meta={"norm": " NONE "})
    ps = PairSorter(owned_by_caller, {"q": "Which?"}, profile=prof)
    assert ps.norm == "none"
    res = ps.sort(["alpha", "beta"])
    assert "mean_label_mass" not in res.config


def test_multi_round_refine_budget_exceeded_preserves_round1_meta_fusion() -> None:
    class _MetaThenBudgetJudge(JudgeBackend):
        name = "meta-budget"

        def __init__(self) -> None:
            super().__init__(cache_dir=None)
            self.meta_calls = 0

        def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
            out: dict[str, dict[str, float]] = {}
            for k, q in questions.items():
                opts = list(q.options)
                if k in ("meta_fwd", "meta_rev"):
                    self.meta_calls += 1
                    # Strongly prefer item1 in meta-judge so meta shifts fused posterior away from 50/50 tie.
                    out[k] = {o: (0.85 if o == "item1" else 0.15 / max(1, len(opts) - 1)) for o in opts}
                elif k in ("ab", "ba"):
                    # Trigger BudgetExceededError during refine round 2's pairwise_meta call.
                    raise BudgetExceededError("pairwise_meta cap hit")
                else:
                    # Pairwise ties keep abstained=True (gap=0 < delta=0.95).
                    out[k] = {o: 1.0 / len(opts) for o in opts}
            return out

    items = ["a", "b", "c", "d"]

    # Sync: round 1 runs fresh pairs + meta_judge (putting item1 clearly on top);
    # round 2 hits BudgetExceededError in pairwise_meta -> partial_result must KEEP round 1's meta-fused ranking!
    j_sync = _MetaThenBudgetJudge()
    ps_sync = PairSorter(
        j_sync,
        {"q1": "Q1?", "q2": "Q2?"},
        pair_strategy="random",
        max_pairs=6,
        batch_size=2,
        adaptive=False,
        fusion="linear+meta",
        delta=0.95,
        refine_rounds=2,
        seed=0,
    )
    # Initial pairs: 4 of 6 (leaving 2 fresh pairs for refine round 1, then 0 fresh -> pairwise_meta in round 2).
    with pytest.raises(BudgetExceededError) as exc_info:
        ps_sync.sort(items, pairs=[(0, 1), (1, 2), (2, 3), (0, 3)])
    # Wait: fixed pairs sets budget=4 so fresh=[] in round 1; test with max_pairs=6 + pairs_per_round via active/adaptive=True!
    assert exc_info.value.partial_result is not None

    # Now exercise exact round-1 fresh + meta -> round-2 pairwise_meta BudgetExceededError (both sync & async):
    for is_async in (False, True):
        j = _MetaThenBudgetJudge()
        ps = PairSorter(
            j,
            {"q1": "Q1?", "q2": "Q2?"},
            pair_strategy="active",
            max_pairs=6,
            batch_size=2,
            min_pairs=2,
            adaptive=True,
            tau_threshold=-1.0,
            patience=1,  # stops initial loop early after 4 pairs (leaving 2 fresh pairs for refine round 1!)
            fusion="linear+meta",
            delta=0.99,
            refine_rounds=2,
            seed=0,
        )
        with pytest.raises(BudgetExceededError) as ei:
            if is_async:
                asyncio.run(ps.asort(items))
            else:
                ps.sort(items)
        partial = ei.value.partial_result
        assert partial is not None
        assert partial.fused.method == "linear+meta"
        assert partial.ids[0] == "item1"
        assert partial.scores["item1"] > 0.35  # preserved round-1 meta update (un-meta'd linear would be 0.25!)


def test_pair_count_and_calls_estimate_cap_and_validation() -> None:
    assert pair_count(0) == 0
    assert pair_count(1) == 0
    assert pair_count(4) == 6
    for bad_k in (-1, True, 2.5, None, "bad"):
        with pytest.raises(ValueError, match="non-negative integer"):
            pair_count(bad_k)  # type: ignore[arg-type]

    # Budget > pair_count(k) is capped at pair_count(k) = 6 => 6 * 1 * 2 = 12 (NOT 200!).
    assert calls_estimate(4, 1, budget=100) == 12
    assert calls_estimate(4, 2, budget=3, both_orders=False) == 6
    assert calls_estimate(4, 2, budget=None, both_orders=True) == 24
    with pytest.raises(ValueError, match="n_dims"):
        calls_estimate(4, -1)
    with pytest.raises(ValueError, match="budget"):
        calls_estimate(4, 1, budget=-1)
    with pytest.raises(ValueError, match="both_orders"):
        calls_estimate(4, 1, both_orders="yes")  # type: ignore[arg-type]
