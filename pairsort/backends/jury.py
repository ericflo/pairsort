"""Multi-judge jury / ensemble backend.

Combines multiple heterogeneous judges (e.g. Jev + Claude + Gemini + GPT, or
several open models) in parallel to reduce single-model and self-preference
bias. Supports logarithmic opinion pooling (weighted geometric mean in
calibrated log-odds space — aligned with Bradley–Terry) and linear probability
averaging, optional fault tolerance (``min_judges``), and inter-judge
Jensen–Shannon disagreement tracking.
"""

from __future__ import annotations

import asyncio
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

import numpy as np

from .base import Choice, JudgeBackend


def _entropy(p: np.ndarray) -> float:
    nz = p[p > 0.0]
    return float(-np.sum(nz * np.log(nz)))


def _jsd_normalized(dists: list[np.ndarray], weights: np.ndarray) -> float:
    """Normalized generalized Jensen–Shannon divergence in [0, 1]."""
    if len(dists) < 2:
        return 0.0
    k = len(dists[0])
    if k <= 1:
        return 0.0
    mix = sum(float(w) * d for w, d in zip(weights, dists))
    jsd = _entropy(mix) - sum(float(w) * _entropy(d) for w, d in zip(weights, dists))
    return float(np.clip(jsd / math.log(k), 0.0, 1.0))


class JuryJudge(JudgeBackend):
    """Ensemble of multiple :class:`JudgeBackend` judges queried in parallel.

    Parameters
    ----------
    judges: sequence of :class:`JudgeBackend` instances (at least one).
    weights: optional positive weights per judge (default: equal).
    combine: ``"logit"`` (logarithmic opinion pool / weighted log-odds average,
        default) or ``"mean"`` (weighted arithmetic mean of probabilities).
    temperatures: optional per-judge temperature scaling applied before pooling.
    min_judges: minimum number of judges that must succeed per call (default: all).
        Set lower than ``len(judges)`` for fault-tolerant ensembles.
    """

    name = "jury"

    def __init__(
        self,
        judges: Sequence[JudgeBackend],
        *,
        weights: Sequence[float] | None = None,
        combine: str = "logit",
        temperatures: Sequence[float] | None = None,
        min_judges: int | None = None,
        cache_dir=None,
        max_cost_usd: float | None = None,
        max_requests: int | None = None,
    ):
        super().__init__(cache_dir=cache_dir, max_cost_usd=max_cost_usd, max_requests=max_requests)
        self.judges: list[JudgeBackend] = list(judges)
        if not self.judges:
            raise ValueError("JuryJudge requires at least one judge")
        if combine not in ("logit", "mean"):
            raise ValueError(f"unknown combine mode {combine!r}; use 'logit' or 'mean'")
        self.combine = combine

        if weights is None:
            w = np.ones(len(self.judges), dtype=float)
        else:
            w = np.asarray(list(weights), dtype=float)
            if len(w) != len(self.judges) or np.any(~np.isfinite(w)) or np.any(w <= 0.0):
                raise ValueError("weights must be positive finite numbers matching the number of judges")
        self.weights = (w / w.sum()).tolist()

        if temperatures is None:
            self.temperatures = [1.0] * len(self.judges)
        else:
            temps = [float(t) for t in temperatures]
            if len(temps) != len(self.judges) or any(not math.isfinite(t) or t <= 0.0 for t in temps):
                raise ValueError("temperatures must be positive finite numbers matching the number of judges")
            self.temperatures = temps

        self.min_judges = len(self.judges) if min_judges is None else int(min_judges)
        if not (1 <= self.min_judges <= len(self.judges)):
            raise ValueError(f"min_judges must be in [1, {len(self.judges)}], got {self.min_judges}")

        self.prefers_shared_state = all(j.prefers_shared_state for j in self.judges)
        self.max_questions_per_request = max(1, min(j.max_questions_per_request for j in self.judges))
        self.max_concurrency = max(1, max(j.max_concurrency for j in self.judges))
        self._disagreements: list[float] = []
        self._disagree_lock = threading.Lock()

    @property
    def cache_id(self) -> str:
        members = ",".join(
            f"{j.cache_id}@{w:.4g}/T{t:.4g}"
            for j, w, t in zip(self.judges, self.weights, self.temperatures)
        )
        return f"jury:{self.combine}:[{members}]"

    def describe(self) -> str:
        return f"jury[{self.combine}](" + ", ".join(j.describe() for j in self.judges) + ")"

    def available(self) -> bool:
        return sum(1 for j in self.judges if j.available()) >= self.min_judges

    @property
    def mean_disagreement(self) -> float:
        """Mean normalized Jensen–Shannon divergence across answered questions (0 = consensus, 1 = max split)."""
        with self._disagree_lock:
            return float(np.mean(self._disagreements)) if self._disagreements else float("nan")

    def close(self) -> None:
        for j in self.judges:
            j.close()

    async def aclose(self) -> None:
        for j in self.judges:
            await j.aclose()

    def _pool_answers(
        self,
        questions: dict[str, Choice],
        member_results: list[tuple[int, dict[str, dict[str, float]]]],
    ) -> dict[str, dict[str, float]]:
        idxs = [i for i, _ in member_results]
        w_sub = np.array([self.weights[i] for i in idxs], dtype=float)
        w_sub = w_sub / w_sub.sum()
        temps = [self.temperatures[i] for i in idxs]

        out: dict[str, dict[str, float]] = {}
        new_jsds: list[float] = []
        for key, q in questions.items():
            opts = list(q.options)
            vecs = []
            for (_, ans_map), T in zip(member_results, temps):
                dist = ans_map[key]
                v = np.array([max(float(dist.get(o, 0.0)), 1e-6) for o in opts], dtype=float)
                v = v / v.sum()
                if T != 1.0:
                    lv = np.log(v) / T
                    lv -= lv.max()
                    v = np.exp(lv)
                    v /= v.sum()
                vecs.append(v)

            new_jsds.append(_jsd_normalized(vecs, w_sub))
            if self.combine == "logit":
                log_mix = sum(float(w) * np.log(np.maximum(v, 1e-12)) for w, v in zip(w_sub, vecs))
                log_mix -= log_mix.max()
                combined = np.exp(log_mix)
                combined /= combined.sum()
            else:
                combined = sum(float(w) * v for w, v in zip(w_sub, vecs))
                combined /= combined.sum()
            out[key] = {o: float(p) for o, p in zip(opts, combined)}

        with self._disagree_lock:
            self._disagreements.extend(new_jsds)
        return out

    def _add_member_delta(self, before: dict, after: dict) -> None:
        self.usage.add(
            requests=after["requests"] - before["requests"],
            input_tokens=after["input_tokens"] - before["input_tokens"],
            output_tokens=after["output_tokens"] - before["output_tokens"],
            cost_usd=after["cost_usd"] - before["cost_usd"],
        )

    def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        def _call(idx_and_judge):
            idx, j = idx_and_judge
            u0 = j.usage.as_dict()
            res = j.system_one(state, questions)
            u1 = j.usage.as_dict()
            self._add_member_delta(u0, u1)
            return idx, res

        successes: list[tuple[int, dict[str, dict[str, float]]]] = []
        errors: list[Exception] = []
        if len(self.judges) == 1:
            try:
                successes.append(_call((0, self.judges[0])))
            except Exception as e:  # noqa: BLE001
                errors.append(e)
        else:
            with ThreadPoolExecutor(max_workers=len(self.judges)) as ex:
                futs = [ex.submit(_call, (i, j)) for i, j in enumerate(self.judges)]
                for fut in futs:
                    try:
                        successes.append(fut.result())
                    except Exception as e:  # noqa: BLE001
                        errors.append(e)

        if len(successes) < self.min_judges:
            raise errors[0] if errors else RuntimeError("jury failed to reach min_judges")
        successes.sort(key=lambda pair: pair[0])
        return self._pool_answers(questions, successes)

    async def _aanswer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        async def _call(idx: int, j: JudgeBackend):
            u0 = j.usage.as_dict()
            res = await j.asystem_one(state, questions)
            u1 = j.usage.as_dict()
            self._add_member_delta(u0, u1)
            return idx, res

        results = await asyncio.gather(*(_call(i, j) for i, j in enumerate(self.judges)), return_exceptions=True)
        successes: list[tuple[int, dict[str, dict[str, float]]]] = []
        errors: list[BaseException] = []
        for item in results:
            if isinstance(item, BaseException):
                errors.append(item)
            else:
                successes.append(item)
        if len(successes) < self.min_judges:
            raise errors[0] if errors else RuntimeError("jury failed to reach min_judges")
        successes.sort(key=lambda pair: pair[0])
        return self._pool_answers(questions, successes)
