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
import contextvars
import math
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Sequence

import numpy as np

from .base import _SKIP_CACHE_CUR, BudgetExceededError, Choice, JudgeBackend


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
        for j in self.judges:
            if not isinstance(j, JudgeBackend):
                raise TypeError(f"JuryJudge members must be JudgeBackend instances, got {type(j).__name__}")
        if not isinstance(combine, str):
            raise ValueError(f"unknown combine mode {combine!r}; use 'logit' or 'mean'")
        combine = combine.strip().lower()
        if combine not in ("logit", "mean"):
            raise ValueError(f"unknown combine mode {combine!r}; use 'logit' or 'mean'")
        self.combine = combine

        if weights is None:
            w = np.ones(len(self.judges), dtype=float)
        else:
            if isinstance(weights, (str, bytes)):
                raise ValueError("weights must be a sequence of positive finite numbers, not str/bytes")
            raw_w = list(weights)
            if any(isinstance(x, bool) for x in raw_w):
                raise ValueError("weights must be positive finite numbers, not booleans")
            try:
                w = np.asarray(raw_w, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError("weights must be positive finite numbers matching the number of judges") from exc
            if w.ndim != 1 or len(w) != len(self.judges) or np.any(~np.isfinite(w)) or np.any(w <= 0.0):
                raise ValueError("weights must be positive finite numbers matching the number of judges")
        self.weights = (w / w.sum()).tolist()

        if temperatures is None:
            self.temperatures = [1.0] * len(self.judges)
        else:
            if isinstance(temperatures, (str, bytes)):
                raise ValueError("temperatures must be a sequence of positive finite numbers, not str/bytes")
            raw_t = list(temperatures)
            if any(isinstance(x, bool) for x in raw_t):
                raise ValueError("temperatures must be positive finite numbers, not booleans")
            try:
                temps = [float(t) for t in raw_t]
            except (TypeError, ValueError) as exc:
                raise ValueError("temperatures must be positive finite numbers matching the number of judges") from exc
            if len(temps) != len(self.judges) or any(not math.isfinite(t) or t <= 0.0 for t in temps):
                raise ValueError("temperatures must be positive finite numbers matching the number of judges")
            self.temperatures = temps

        if min_judges is not None and isinstance(min_judges, (bool, float)):
            raise ValueError(f"min_judges must be an integer in [1, {len(self.judges)}], got {min_judges!r}")
        self.min_judges = len(self.judges) if min_judges is None else int(min_judges)
        if not (1 <= self.min_judges <= len(self.judges)):
            raise ValueError(f"min_judges must be in [1, {len(self.judges)}], got {self.min_judges}")

        self.prefers_shared_state = all(j.prefers_shared_state for j in self.judges)
        self.max_questions_per_request = max(1, min(j.max_questions_per_request for j in self.judges))
        self.max_concurrency = max(1, max(j.max_concurrency for j in self.judges))
        self._disagreements: deque[float] = deque(maxlen=65536)
        self._disagree_sum: float = 0.0
        self._disagree_max: float = 0.0
        self._disagree_count: int = 0
        self._disagree_lock = threading.Lock()
        self._usage_sync_lock = threading.Lock()
        self._synced_member_usage: list[dict[str, float | int]] = [j.usage.as_dict() for j in self.judges]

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
    def _requests_per_call(self) -> int:
        return max(1, sum(max(1, int(j._requests_per_call)) for j in self.judges))

    @property
    def mean_label_mass(self) -> float | None:
        """Mean label mass across jury members that report Structured Decisions diagnostics."""
        vals = []
        for j in self.judges:
            lm = getattr(j, "mean_label_mass", None)
            if lm is not None and not isinstance(lm, bool):
                try:
                    fv = float(lm)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv):
                    vals.append(fv)
        return float(sum(vals) / len(vals)) if vals else None

    @property
    def mean_disagreement(self) -> float:
        """Mean normalized Jensen–Shannon divergence across answered questions (0 = consensus, 1 = max split)."""
        with self._disagree_lock:
            return float(self._disagree_sum / self._disagree_count) if self._disagree_count else float("nan")

    def disagreement_summary(self) -> dict[str, float | int | None]:
        """Summary statistics of inter-judge Jensen–Shannon disagreement."""
        with self._disagree_lock:
            if not self._disagree_count:
                return {"mean_jsd": None, "max_jsd": None, "p90_jsd": None, "n_questions": 0}
            arr = np.asarray(self._disagreements, dtype=float)
            return {
                "mean_jsd": round(float(self._disagree_sum / self._disagree_count), 5),
                "max_jsd": round(float(self._disagree_max), 5),
                "p90_jsd": round(float(np.quantile(arr, 0.9)), 5),
                "n_questions": int(self._disagree_count),
            }

    def per_judge_usage(self) -> dict[str, dict[str, float | int]]:
        """Snapshot of usage metrics per individual jury member."""
        out: dict[str, dict[str, float | int]] = {}
        seen: dict[str, int] = {}
        for j in self.judges:
            key = j.describe()
            if key in seen:
                seen[key] += 1
                key = f"{key}#{seen[key]}"
            else:
                seen[key] = 1
            out[key] = j.usage.as_dict()
        return out

    def close(self) -> None:
        first_err: Exception | None = None
        for j in self.judges:
            try:
                j.close()
            except Exception as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    async def aclose(self) -> None:
        first_err: Exception | None = None
        for j in self.judges:
            try:
                await j.aclose()
            except Exception as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    def _pool_answers(
        self,
        questions: dict[str, Choice],
        member_results: list[tuple[int, dict[str, dict[str, float]]]],
        *,
        record_disagreement: bool = True,
    ) -> dict[str, dict[str, float]]:
        idxs = [i for i, _ in member_results]
        w_sub = np.array([self.weights[i] for i in idxs], dtype=float)
        w_sub = w_sub / w_sub.sum()
        temps = [self.temperatures[i] for i in idxs]

        out: dict[str, dict[str, float]] = {}
        new_jsds: list[float] = []
        for key, q in questions.items():
            opts = list(q.options)
            if not opts:
                out[key] = {}
                continue
            vecs = []
            for (_, ans_map), T in zip(member_results, temps):
                dist = ans_map[key]
                raw_vals = []
                for o in opts:
                    raw_val = dist.get(o, 0.0)
                    if isinstance(raw_val, bool):
                        fv = 0.0
                    else:
                        try:
                            fv = float(raw_val)
                        except (TypeError, ValueError):
                            fv = 0.0
                    raw_vals.append(fv if (math.isfinite(fv) and fv > 1e-6) else 1e-6)
                v = np.array(raw_vals, dtype=float)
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

        if record_disagreement:
            with self._disagree_lock:
                self._disagreements.extend(new_jsds)
                if new_jsds:
                    self._disagree_sum += float(sum(new_jsds))
                    self._disagree_count += len(new_jsds)
                    cur_max = float(max(new_jsds))
                    if cur_max > self._disagree_max:
                        self._disagree_max = cur_max
        return out

    def _sync_member_usage(self, idx: int) -> None:
        """Atomically fold new usage from member ``idx`` into jury usage without concurrent double-counting."""
        with self._usage_sync_lock:
            cur = self.judges[idx].usage.as_dict()
            prev = self._synced_member_usage[idx]
            d_req = int(cur["requests"] - prev["requests"])
            d_hits = int(cur["cache_hits"] - prev["cache_hits"])
            d_in = int(cur["input_tokens"] - prev["input_tokens"])
            d_out = int(cur["output_tokens"] - prev["output_tokens"])
            d_cost = float(cur["cost_usd"] - prev["cost_usd"])
            self._synced_member_usage[idx] = cur
        if d_req or d_hits or d_in or d_out or d_cost:
            self.usage.add(requests=d_req, cache_hits=d_hits, input_tokens=d_in, output_tokens=d_out, cost_usd=d_cost)

    def _prepare_member_inputs(self, j: JudgeBackend, state, questions: dict[str, Choice]):
        if not j.prefers_shared_state:
            from .openrouter import _unpack_shared_for_pair_backend

            unpacked = _unpack_shared_for_pair_backend(state, questions)
            if unpacked is not None:
                return unpacked
        return state, questions

    def _lookup_cache_item(self, state, q: Choice) -> dict[str, float] | None:
        hit = super()._lookup_cache_item(state, q)
        if hit is not None:
            return hit
        # Fall back to pooling member-level cache hits when every member is already cached.
        member_hits: list[tuple[int, dict[str, dict[str, float]]]] = []
        for idx, j in enumerate(self.judges):
            s_m, qs_m = self._prepare_member_inputs(j, state, {"_": q})
            mh = j._lookup_cache_item(s_m, qs_m["_"])
            if mh is None:
                return None
            member_hits.append((idx, {"_": mh}))
        return self._pool_answers({"_": q}, member_hits, record_disagreement=False)["_"]

    def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        def _call(idx_and_judge):
            idx, j = idx_and_judge
            s, qs = self._prepare_member_inputs(j, state, questions)
            try:
                res = j.system_one(s, qs, _allow_pool=False)
            finally:
                self._sync_member_usage(idx)
            return idx, res

        successes: list[tuple[int, dict[str, dict[str, float]]]] = []
        errors: list[Exception] = []
        max_failures = len(self.judges) - self.min_judges
        if len(self.judges) == 1:
            try:
                successes.append(_call((0, self.judges[0])))
            except BudgetExceededError:
                raise
            except Exception as e:  # noqa: BLE001
                errors.append(e)
        else:
            with ThreadPoolExecutor(max_workers=len(self.judges)) as ex:
                futs = [ex.submit(contextvars.copy_context().run, _call, (i, j)) for i, j in enumerate(self.judges)]
                try:
                    for fut in as_completed(futs):
                        try:
                            successes.append(fut.result())
                        except BudgetExceededError:
                            for other in futs:
                                other.cancel()
                            raise
                        except Exception as e:  # noqa: BLE001
                            errors.append(e)
                            if len(errors) > max_failures:
                                for other in futs:
                                    other.cancel()
                                break
                except BaseException:
                    for other in futs:
                        other.cancel()
                    raise

        if len(successes) < self.min_judges:
            raise errors[0] if errors else RuntimeError("jury failed to reach min_judges")
        if len(successes) < len(self.judges):
            _SKIP_CACHE_CUR.set(True)  # avoid caching degraded partial-jury answers under full-jury key
        successes.sort(key=lambda pair: pair[0])
        return self._pool_answers(questions, successes)

    async def _aanswer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        async def _call(idx: int, j: JudgeBackend):
            s, qs = self._prepare_member_inputs(j, state, questions)
            try:
                res = await j.asystem_one(s, qs)
            finally:
                self._sync_member_usage(idx)
            return idx, res

        max_failures = len(self.judges) - self.min_judges
        tasks = [asyncio.create_task(_call(i, j)) for i, j in enumerate(self.judges)]
        pending = set(tasks)
        successes: list[tuple[int, dict[str, dict[str, float]]]] = []
        errors: list[Exception] = []
        try:
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                fatal: BaseException | None = None
                for t in done:
                    exc = t.exception()
                    if exc is None:
                        successes.append(t.result())
                    elif isinstance(exc, BudgetExceededError) or not isinstance(exc, Exception):
                        if fatal is None:
                            fatal = exc
                    else:
                        errors.append(exc)
                if fatal is not None:
                    raise fatal
                if len(errors) > max_failures:
                    raise errors[0]
        finally:
            if pending:
                for t in pending:
                    t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
        if len(successes) < self.min_judges:
            raise errors[0] if errors else RuntimeError("jury failed to reach min_judges")
        if len(successes) < len(self.judges):
            _SKIP_CACHE_CUR.set(True)
        successes.sort(key=lambda pair: pair[0])
        return self._pool_answers(questions, successes)
