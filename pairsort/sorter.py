"""PairSorter: sort anything with many small pairwise judgments + PKPD.

Pipeline (one call to :meth:`PairSorter.sort`):

1. **Schedule** pairs (round robin for small K, else random + Swiss/active/referee).
2. **Judge** every scheduled pair on every dimension, in *both* orders, as
   typed Choice questions. All questions that share a state go to the backend
   in one ``system_one`` call.
3. **Debias + calibrate**: symmetrize the two orders, temperature-scale per
   dimension (if a profile is loaded).
4. **Couple** each dimension's K x K matrix into posteriors (PKPD Eq.7,
   Bradley–Terry, or Wu–Lin–Weng).
5. **Fuse** dimensions (Option A linear blend; optionally Option B Jev
   meta-judge and/or Option C pairwise meta), tie-break, and decide whether
   to accept or abstain (fetching more pairs if budget allows).

Everything is logged to ``SortResult.audit``.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from statistics import NormalDist
from typing import Callable

import numpy as np

from . import blend as B
from . import schedule as S
from .backends.base import BudgetExceededError, Choice, JudgeBackend
from .calibrate import Profile, apply_temperature
from .couple import Coupled, bradley_terry, couple
from .metrics import kendall_tau, rbo
from .pairwise import EPS, PairwiseMatrix, symmetrize
from .result import (
    PAPER_DIMENSIONS,
    PRESETS,
    VALID_COUPLINGS,
    VALID_FUSIONS,
    Dimension,
    Item,
    SortResult,
    _effective_delta,
    _sanitize_json,
)


class PairSorter:
    """Sort items with a Jev-style judge, PKPD coupling and multi-dimension fusion.

    Parameters
    ----------
    backend: a :class:`~pairsort.backends.JudgeBackend`, a spec string (``"openrouter"``, ``"llm:MODEL"``...), a plain
        function ``f(question, a, b) -> P(a better)``, or None for Jev via OpenRouter.
    dimensions: what to sort by: a question string, a list of them, ``{name: question}``, dicts, :class:`Dimension`
        objects, or a preset name (``"papers"``).
    objective: the task context every judgment sees (e.g. the research objective).
    coupling: ``auto`` | ``pkpd`` | ``bt`` | ``wlw`` | ``winrate``.
    pair_strategy: ``auto`` | ``round_robin`` | ``random`` | ``swiss`` | ``active``
        | ``referee`` (Jev picks the next most-informative pair, or says STOP).
    max_pairs: hard budget of unique pairs to judge (default: all pairs for
        round robin when K <= max_round_robin, else ~K log2 K).
    focus_top_k: optional integer; when set with ``active`` scheduling, focus
        pair selection on identifying and ordering the top-k items.
    adaptive: stop early on diminishing returns — after each batch the ranking
        is re-fit and compared with the previous one; once Kendall tau between
        successive rankings is >= ``tau_threshold`` for ``patience`` batches in
        a row, stop. Default: on for every strategy except round robin.
    batch_size: pairs per round (default ~K/2; K/4 for the referee).
    min_pairs: never stop adaptively before this many pairs (default K).
    both_orders: ask (A,B) and (B,A) and symmetrize (strongly recommended).
    state_mode: ``pair`` (small state per question), ``shared`` (one state with
        every item — best for Jev servers) or ``auto`` (backend preference).
    profile: a :class:`~pairsort.calibrate.Profile` with temperatures + blend weights.
    norm: per-dimension normalizer before blending: ``z`` | ``rankgauss`` | ``none``.
    fusion: any of ``linear`` (always), ``meta`` (Option B), ``pairwise`` (Option C),
        combined with ``+`` e.g. ``"linear+meta+pairwise"``.
    tau, delta: abstain when fused top posterior < tau or top-2 gap < delta.
    refine_rounds: on abstain, fetch more pairs (within budget) or run pairwise meta this many times.
    tie_break: dimension priority for exact ties (default: dimension order).
    """

    def __init__(
        self,
        backend: JudgeBackend | str | Callable | None = None,
        dimensions=None,
        objective: str = "",
        *,
        coupling: str = "auto",
        pair_strategy: str = "auto",
        max_pairs: int | None = None,
        focus_top_k: int | None = None,
        stop_confidence: float | None = None,
        adaptive: bool | None = None,
        tau_threshold: float = 0.98,
        patience: int = 2,
        batch_size: int | None = None,
        referee_candidates: int = 12,
        min_pairs: int | None = None,
        both_orders: bool = True,
        state_mode: str = "auto",
        max_shared_chars: int = 80_000,
        profile: Profile | None = None,
        norm: str | None = None,
        fusion: str = "linear",
        meta_top_m: int = 5,
        meta_alpha: float = 0.5,
        close_margin: float = 0.12,
        tau: float = 0.0,
        delta: float | None = None,
        refine_rounds: int = 1,
        tie_break: str | list[str] | tuple[str, ...] | None = None,
        max_round_robin: int = 12,
        eps: float = EPS,
        seed: int = 0,
        progress=None,
        on_round=None,
        on_event: Callable[[dict], None] | None = None,
    ):
        from .api import as_dimensions, as_judge

        owns_backend = not isinstance(backend, JudgeBackend)
        self.backend = as_judge(backend)
        try:
            self._init_config(
                dimensions=dimensions,
                objective=objective,
                coupling=coupling,
                pair_strategy=pair_strategy,
                max_pairs=max_pairs,
                focus_top_k=focus_top_k,
                stop_confidence=stop_confidence,
                adaptive=adaptive,
                tau_threshold=tau_threshold,
                patience=patience,
                batch_size=batch_size,
                referee_candidates=referee_candidates,
                min_pairs=min_pairs,
                both_orders=both_orders,
                state_mode=state_mode,
                max_shared_chars=max_shared_chars,
                profile=profile,
                norm=norm,
                fusion=fusion,
                meta_top_m=meta_top_m,
                meta_alpha=meta_alpha,
                close_margin=close_margin,
                tau=tau,
                delta=delta,
                refine_rounds=refine_rounds,
                tie_break=tie_break,
                max_round_robin=max_round_robin,
                eps=eps,
                seed=seed,
                progress=progress,
                on_round=on_round,
                on_event=on_event,
            )
        except BaseException:
            if owns_backend:
                try:
                    self.backend.close()
                except Exception:  # noqa: BLE001
                    pass
            raise

    def _init_config(
        self,
        *,
        dimensions,
        objective: str,
        coupling: str,
        pair_strategy: str,
        max_pairs: int | None,
        focus_top_k: int | None,
        stop_confidence: float | None,
        adaptive: bool | None,
        tau_threshold: float,
        patience: int,
        batch_size: int | None,
        referee_candidates: int,
        min_pairs: int | None,
        both_orders: bool,
        state_mode: str,
        max_shared_chars: int,
        profile: Profile | None,
        norm: str | None,
        fusion: str,
        meta_top_m: int,
        meta_alpha: float,
        close_margin: float,
        tau: float,
        delta: float | None,
        refine_rounds: int,
        tie_break: str | list[str] | tuple[str, ...] | None,
        max_round_robin: int,
        eps: float,
        seed: int,
        progress,
        on_round,
        on_event: Callable[[dict], None] | None,
    ) -> None:
        from .api import as_dimensions

        self.dimensions = as_dimensions(dimensions)
        self.objective = "" if objective is None else str(objective)
        if not isinstance(coupling, str):
            raise ValueError(f"unknown coupling method {coupling!r}; valid: {sorted(VALID_COUPLINGS)}")
        coupling = coupling.strip().lower()
        if coupling not in VALID_COUPLINGS:
            raise ValueError(f"unknown coupling method {coupling!r}; valid: {sorted(VALID_COUPLINGS)}")
        self.coupling = coupling
        if not isinstance(pair_strategy, str) or pair_strategy.strip().lower().replace("-", "_") not in ("auto",) + S.STRATEGIES:
            raise ValueError(f"unknown pair strategy {pair_strategy!r}")
        self.pair_strategy = pair_strategy.strip().lower().replace("-", "_")

        def _nonbool_int(val, name: str, lo: int) -> int:
            if isinstance(val, (bool, float)):
                raise ValueError(f"{name} must be an integer >= {lo}, got {val!r}")
            try:
                iv = int(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be an integer >= {lo}, got {val!r}") from exc
            if iv < lo:
                raise ValueError(f"{name} must be >= {lo}, got {val!r}")
            return iv

        def _nonbool_float(val, name: str) -> float:
            if isinstance(val, bool):
                raise ValueError(f"{name} must be a finite number, got {val!r}")
            try:
                fv = float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be a finite number, got {val!r}") from exc
            if not math.isfinite(fv):
                raise ValueError(f"{name} must be finite, got {val!r}")
            return fv

        self.max_pairs = _nonbool_int(max_pairs, "max_pairs", 1) if max_pairs is not None else None
        self.focus_top_k = _nonbool_int(focus_top_k, "focus_top_k", 1) if focus_top_k is not None else None
        if stop_confidence is not None:
            sc = _nonbool_float(stop_confidence, "stop_confidence")
            if not (0.5 < sc < 1.0):
                raise ValueError(f"stop_confidence must be in (0.5, 1.0), got {stop_confidence!r}")
            self.stop_confidence: float | None = sc
        else:
            self.stop_confidence = None
        if adaptive is not None and not isinstance(adaptive, bool):
            raise ValueError(f"adaptive must be a bool or None, got {adaptive!r}")
        self.adaptive = adaptive
        tt = _nonbool_float(tau_threshold, "tau_threshold")
        if not (-1.0 <= tt <= 1.0):
            raise ValueError(f"tau_threshold must be in [-1, 1], got {tau_threshold!r}")
        self.tau_threshold = tt
        self.patience = _nonbool_int(patience, "patience", 1)
        self.batch_size = _nonbool_int(batch_size, "batch_size", 1) if batch_size is not None else None
        self.referee_candidates = _nonbool_int(referee_candidates, "referee_candidates", 1)
        self.min_pairs = _nonbool_int(min_pairs, "min_pairs", 0) if min_pairs is not None else None
        if not isinstance(both_orders, bool):
            raise ValueError(f"both_orders must be a bool, got {both_orders!r}")
        self.both_orders = both_orders
        if not isinstance(state_mode, str) or state_mode.strip().lower() not in ("auto", "pair", "shared"):
            raise ValueError(f"unknown state_mode {state_mode!r}; use 'auto', 'pair', or 'shared'")
        self.state_mode = state_mode.strip().lower()
        self.max_shared_chars = _nonbool_int(max_shared_chars, "max_shared_chars", 1)
        if profile is None:
            self.profile = Profile()
        elif isinstance(profile, Profile):
            self.profile = profile
        elif isinstance(profile, (str, os.PathLike)):
            self.profile = Profile.load(profile)
        else:
            raise TypeError(f"profile must be a Profile, path, or None, got {type(profile).__name__}")
        if norm is None:
            raw_prof_norm = (
                self.profile.meta.get("norm")
                if (self.profile.blend_weights and isinstance(self.profile.meta, dict))
                else None
            )
            prof_norm = raw_prof_norm.strip().lower() if isinstance(raw_prof_norm, str) else None
            norm = prof_norm if prof_norm in B.NORMALIZERS else "z"
        if not isinstance(norm, str) or norm.strip().lower() not in B.NORMALIZERS:
            raise ValueError(f"unknown normalizer {norm!r}; valid: {sorted(B.NORMALIZERS)}")
        self.norm = norm.strip().lower()
        if not isinstance(fusion, str):
            raise ValueError(f"fusion must be a string, got {fusion!r}")
        tokens = {t.strip().lower() for t in fusion.replace(",", "+").split("+") if t.strip()}
        unknown_fusions = tokens - VALID_FUSIONS
        if unknown_fusions:
            raise ValueError(f"unknown fusion stage(s) {sorted(unknown_fusions)!r}; valid: {sorted(VALID_FUSIONS)}")
        self.fusion = tokens | {"linear"}
        self.meta_top_m = _nonbool_int(meta_top_m, "meta_top_m", 1)
        ma = _nonbool_float(meta_alpha, "meta_alpha")
        if not (0.0 <= ma <= 1.0):
            raise ValueError(f"meta_alpha must be in [0, 1], got {meta_alpha!r}")
        self.meta_alpha = ma
        cm = _nonbool_float(close_margin, "close_margin")
        if not (0.0 <= cm <= 0.5):
            raise ValueError(f"close_margin must be in [0, 0.5], got {close_margin!r}")
        self.close_margin = cm
        tv = _nonbool_float(tau, "tau")
        if not (0.0 <= tv <= 1.0):
            raise ValueError(f"tau must be in [0, 1], got {tau!r}")
        self.tau = tv
        if delta is not None:
            dv = _nonbool_float(delta, "delta")
            if not (0.0 <= dv <= 1.0):
                raise ValueError(f"delta must be in [0, 1], got {delta!r}")
            self.delta: float | None = dv
        else:
            self.delta = None
        self.refine_rounds = _nonbool_int(refine_rounds, "refine_rounds", 0)
        if tie_break is None:
            self.tie_break = [d.name for d in self.dimensions]
        else:
            tb_list = [tie_break] if isinstance(tie_break, str) else list(tie_break)
            valid_dims = {d.name for d in self.dimensions}
            unknown_tb = [d for d in tb_list if d not in valid_dims]
            if unknown_tb:
                raise ValueError(f"unknown tie_break dimension(s) {unknown_tb!r}; active dimensions: {sorted(valid_dims)}")
            self.tie_break = tb_list
        self.max_round_robin = _nonbool_int(max_round_robin, "max_round_robin", 0)
        ev = _nonbool_float(eps, "eps")
        if not (0.0 < ev < 0.5):
            raise ValueError(f"eps must be finite and in (0, 0.5), got {eps!r}")
        self.eps = ev
        self.seed = _nonbool_int(seed, "seed", 0)
        if progress is not None and not callable(progress):
            raise TypeError(f"progress must be callable or None, got {type(progress).__name__}")
        if on_round is not None and not callable(on_round):
            raise TypeError(f"on_round must be callable or None, got {type(on_round).__name__}")
        if on_event is not None and not callable(on_event):
            raise TypeError(f"on_event must be callable or None, got {type(on_event).__name__}")
        self.progress = progress or (lambda msg: None)
        self.on_round = on_round  # callback(pairs_used, fused Coupled) after every batch
        self.on_event = on_event  # structured observability callback(event_dict)

    @staticmethod
    def _unwrap_backend(backend: JudgeBackend) -> JudgeBackend:
        cur = backend
        seen: set[int] = set()
        while id(cur) not in seen:
            seen.add(id(cur))
            nxt = getattr(cur, "_inner", None)
            if not isinstance(nxt, JudgeBackend):
                nxt = getattr(cur, "active", None)
            if isinstance(nxt, JudgeBackend):
                cur = nxt
            else:
                break
        return cur

    def _emit(self, event_type: str, **payload) -> None:
        if self.on_event is not None:
            self.on_event({"type": event_type, **payload})

    # ------------------------------------------------------------------
    @property
    def dims(self) -> list[str]:
        return [d.name for d in self.dimensions]

    def _shared(self, items: list[Item] | None = None) -> bool:
        if self.state_mode == "auto":
            if not bool(getattr(self.backend, "prefers_shared_state", False)):
                return False
            if items is not None:
                total_chars = len(self.objective) + sum(len(it.id) + len(it.text) for it in items)
                if total_chars > self.max_shared_chars:
                    return False
            return True
        return self.state_mode == "shared"

    def _strategy(self, k: int) -> str:
        if self.pair_strategy != "auto":
            return self.pair_strategy
        if self.max_pairs is None and k <= self.max_round_robin:
            return "round_robin"
        if self.max_pairs is not None and self.max_pairs >= k * (k - 1) // 2:
            return "round_robin"
        return "active"

    # ------------------------------------------------------------------
    def _questions(self, items: list[Item], pairs, rng):
        """Build all Choice questions for these pairs (every dimension, both orders).

        Returns ``(groups, plan)`` where ``groups`` is a list of ``(state, {key: Choice})``
        — one group per distinct state, so a backend sees each state once.
        """
        shared = self._shared(items)
        if shared:
            base = {"objective": self.objective, "items": {it.id: it.text for it in items}}

            def opt(i):
                return f"the item at `items.{items[i].id}`"

            def state_for(d):
                return base if d.context is None else {**base, "context": d.context}
        else:
            def opt(i):
                return f"[{items[i].id}] {items[i].text}"

            def state_for(d):
                if d.context is None:
                    return self.objective or "Compare the two options."
                if not self.objective:
                    return d.context
                if isinstance(d.context, str):
                    return f"{self.objective}\n\n{d.context}"
                return {"objective": self.objective, "context": d.context}

        # Precompute serialized state key once per dimension (avoids O(|pairs| * |state|) JSON dumps).
        dim_states = []
        groups: dict[str, tuple[object, dict[str, Choice]]] = {}
        for d in self.dimensions:
            st = state_for(d)
            gkey = json.dumps(st, sort_keys=True, default=str)
            dim_states.append((d, gkey))
            if gkey not in groups:
                groups[gkey] = (st, {})

        plan = {}
        for i, j in pairs:
            orders = [(i, j), (j, i)] if self.both_orders else [((i, j) if rng.random() < 0.5 else (j, i))]
            plan[(i, j)] = orders
            for d, gkey in dim_states:
                qmap = groups[gkey][1]
                for a, b in orders:
                    qmap[f"{d.name}|{a}|{b}"] = Choice(d.instructions, {"A": opt(a), "B": opt(b)})
        return list(groups.values()), plan

    def _record_judgments(self, items, plan, ans, mats, audit) -> None:
        for (i, j), orders in plan.items():
            for d in self.dims:
                T = self.profile.temperature(d)
                if self.both_orders:
                    q_ij = float(ans[f"{d}|{i}|{j}"]["A"])
                    q_ji = float(ans[f"{d}|{j}|{i}"]["A"])
                    p = float(np.clip(symmetrize(q_ij, q_ji), 0.0, 1.0))
                else:
                    a, b = orders[0]
                    q = float(ans[f"{d}|{a}|{b}"]["A"])
                    q_ij, q_ji = (q, None) if a == i else (None, q)
                    p = float(np.clip(q if a == i else 1.0 - q, 0.0, 1.0))
                p_cal = float(np.clip(apply_temperature(p, T), 0.0, 1.0)) if T != 1.0 else p
                mats[d].add(i, j, p_cal)
                audit.append({
                    "stage": "pair",
                    "dim": d,
                    "a": items[i].id,
                    "b": items[j].id,
                    "q_ab": q_ij,
                    "q_ba": q_ji,
                    "p_sym": p,
                    "p": p_cal,
                    "T": T,
                })

    def _judge(self, items, pairs, mats, audit, rng) -> None:
        if not pairs:
            return
        groups, plan = self._questions(items, pairs, rng)
        n_q = sum(len(q) for _, q in groups)
        self.progress(
            f"judging {len(pairs)} pairs x {len(self.dimensions)} question{'s' if len(self.dimensions) > 1 else ''} x "
            f"{2 if self.both_orders else 1} orders = {n_q} judgments"
        )
        self._emit("batch_start", pairs=len(pairs), judgments=n_q)
        ans = {}
        for res in self.backend.system_one_many(groups):
            ans.update(res)
        self._record_judgments(items, plan, ans, mats, audit)
        self._emit("batch_done", pairs=len(pairs), judgments=n_q)

    async def _ajudge(self, items, pairs, mats, audit, rng) -> None:
        if not pairs:
            return
        groups, plan = self._questions(items, pairs, rng)
        n_q = sum(len(q) for _, q in groups)
        self.progress(
            f"judging {len(pairs)} pairs x {len(self.dimensions)} question{'s' if len(self.dimensions) > 1 else ''} x "
            f"{2 if self.both_orders else 1} orders = {n_q} judgments"
        )
        self._emit("batch_start", pairs=len(pairs), judgments=n_q)
        ans = {}
        for res in await self.backend.asystem_one_many(groups):
            ans.update(res)
        self._record_judgments(items, plan, ans, mats, audit)
        self._emit("batch_done", pairs=len(pairs), judgments=n_q)

    def _couple_all(self, mats) -> dict[str, Coupled]:
        return {d: couple(mats[d], self.coupling, eps=self.eps, max_pkpd_k=self.max_round_robin) for d in self.dims}

    def _couple_all_safe(self, mats) -> dict[str, Coupled]:
        """Couple all dimensions, falling back from PKPD to BT on incomplete matrices (e.g. sparse budgets, insert, or partial recovery)."""
        out: dict[str, Coupled] = {}
        fell_back = False
        for d in self.dims:
            m = mats[d]
            if self.coupling == "pkpd" and not m.complete:
                meth = "bt"
                fell_back = True
            else:
                meth = self.coupling
            out[d] = couple(m, meth, eps=self.eps, max_pkpd_k=self.max_round_robin)
        if fell_back:
            self.progress("coupling='pkpd' requires a complete matrix; falling back to Bradley-Terry for incomplete pairs")
        return out

    def _fuse(self, per_dim):
        rel = {d.name: float(d.weight) for d in self.dimensions}
        has_custom_rel = len(set(rel.values())) > 1 or any(v != 1.0 for v in rel.values())
        prof_weights = self.profile.blend_weights or None
        if prof_weights and not any(d in prof_weights for d in self.dims):
            warnings.warn(
                f"Profile blend_weights {sorted(prof_weights)!r} do not match active dimensions {self.dims!r}; "
                "falling back to dimension weights instead of zeroing out rankings.",
                stacklevel=3,
            )
            prof_weights = None
        blend = B.LinearBlend(
            weights=prof_weights,
            bias=self.profile.blend_bias if prof_weights else 0.0,
            relative=rel if has_custom_rel else None,
            norm=self.norm,
        )
        return blend.fuse(per_dim, self.dims)

    def _apply_meta(self, items, per_dim, fused, audit, metas):
        if "meta" in self.fusion:
            fused, mres = B.meta_judge(
                self.backend, self.objective, items, per_dim, self.dims, fused,
                top_m=self.meta_top_m, alpha=self.meta_alpha,
            )
            metas.append(mres)
            audit.append({"stage": "meta", "candidates": [items[i].id for i in mres.candidates], "probs": mres.probs})
            self._emit("meta", kind="meta", changed=mres.changed)
        if "pairwise" in self.fusion:
            cpairs = B.close_pairs(fused, top_n=max(self.meta_top_m, 2), margin=self.close_margin)
            fused, mres, rows = B.pairwise_meta(self.backend, self.objective, items, per_dim, self.dims, fused, cpairs)
            metas.append(mres)
            audit.extend(rows)
            self._emit("meta", kind="pairwise-meta", pairs=len(cpairs), changed=mres.changed)
        return fused

    async def _aapply_meta(self, items, per_dim, fused, audit, metas):
        if "meta" in self.fusion:
            fused, mres = await B.ameta_judge(
                self.backend, self.objective, items, per_dim, self.dims, fused,
                top_m=self.meta_top_m, alpha=self.meta_alpha,
            )
            metas.append(mres)
            audit.append({"stage": "meta", "candidates": [items[i].id for i in mres.candidates], "probs": mres.probs})
            self._emit("meta", kind="meta", changed=mres.changed)
        if "pairwise" in self.fusion:
            cpairs = B.close_pairs(fused, top_n=max(self.meta_top_m, 2), margin=self.close_margin)
            fused, mres, rows = await B.apairwise_meta(
                self.backend, self.objective, items, per_dim, self.dims, fused, cpairs
            )
            metas.append(mres)
            audit.extend(rows)
            self._emit("meta", kind="pairwise-meta", pairs=len(cpairs), changed=mres.changed)
        return fused

    def _abstain(self, fused: Coupled) -> tuple[bool, str]:
        top = float(fused.posterior.max())
        g = B.gap(fused.posterior)
        eff_delta = _effective_delta(self.delta, len(fused.posterior))
        if top < self.tau:
            return True, f"top posterior {top:.3f} < tau {self.tau}"
        if g < eff_delta:
            return True, f"top-2 gap {g:.3f} < delta {eff_delta:.4g}"
        return False, f"accepted: top posterior {top:.3f}, gap {g:.3f}"

    def _warm_start_pairs(self, k: int, n_pairs: int, rng) -> list[tuple[int, int]]:
        """Initial batch for adaptive schedules: a connected path/cycle when budget allows,
        else a balanced random matching."""
        if n_pairs >= k - 1 and k >= 3:
            perm = rng.permutation(k).tolist()
            out: list[tuple[int, int]] = []
            seen: set[tuple[int, int]] = set()
            for a, b in zip(perm, perm[1:]):
                p = (a, b) if a < b else (b, a)
                if p not in seen:
                    seen.add(p)
                    out.append(p)
            if len(out) < n_pairs:
                close_edge = (perm[-1], perm[0]) if perm[-1] < perm[0] else (perm[0], perm[-1])
                if close_edge not in seen:
                    seen.add(close_edge)
                    out.append(close_edge)
            if len(out) < n_pairs:
                out.extend(S.random_pairs(k, n_pairs - len(out), seed=int(rng.integers(1 << 31)), exclude=seen))
            return out[:n_pairs]
        return S.random_pairs(k, n_pairs, seed=self.seed)

    def _build_result(
        self,
        *,
        items,
        originals,
        mats,
        per_dim,
        fused,
        Z,
        w,
        abstained,
        reason,
        audit,
        metas,
        asked,
        total,
        strategy,
        budget,
        adaptive,
        stop_reason,
        history,
        usage_before,
    ) -> SortResult:
        K = len(items)
        w_by_dim = {d: float(x) for d, x in zip(self.dims, w)}
        prio = [d for d in self.tie_break if d in per_dim]
        keys = [
            tuple(
                [-round(float(fused.log_strength[i]), 9)]
                + [(1.0 if w_by_dim.get(d, 1.0) < 0 else -1.0) * float(per_dim[d].log_strength[i]) for d in prio]
            )
            for i in range(K)
        ]
        order = sorted(range(K), key=lambda i: keys[i])

        usage_after = self.backend.usage.as_dict()
        usage = {k: usage_after[k] - usage_before[k] for k in usage_after}
        usage["pairs"] = len(asked)
        usage["pairs_possible"] = total
        n_pair_j = sum(
            (1 if a.get("q_ab") is not None else 0) + (1 if a.get("q_ba") is not None else 0)
            for a in audit
            if a.get("stage") == "pair"
        )
        n_meta_j = sum(2 for a in audit if a.get("stage") in ("meta", "pairwise-meta"))
        n_ref_j = sum(1 for a in audit if a.get("stage") == "referee")
        usage["judgments"] = n_pair_j + n_meta_j + n_ref_j

        cfg = {
            "backend": self.backend.describe(),
            "objective": self.objective,
            "dimension_specs": [
                {
                    "name": d.name,
                    "question": d.question,
                    "guidance": d.guidance,
                    "weight": float(d.weight),
                    **({"context": d.context} if isinstance(d.context, (str, int, float, bool, list, dict)) else {}),
                }
                for d in self.dimensions
            ],
            "pair_strategy": strategy,
            "max_pairs": budget,
            "focus_top_k": self.focus_top_k,
            "stop_confidence": self.stop_confidence,
            "adaptive": adaptive,
            "tau_threshold": self.tau_threshold,
            "patience": self.patience,
            "stop_reason": stop_reason,
            "history": history,
            "coupling": self.coupling,
            "norm": self.norm,
            "fusion": "+".join(sorted(self.fusion)),
            "both_orders": self.both_orders,
            "state_mode": "shared" if self._shared(items) else "pair",
            "temperatures": {d: self.profile.temperature(d) for d in self.dims},
            "tau": self.tau,
            "delta": _effective_delta(self.delta, K),
            "delta_explicit": self.delta,
        }
        if self.profile.blend_weights and any(d in self.profile.blend_weights for d in self.dims):
            cfg["profile_blend_weights"] = {d: float(self.profile.blend_weights[d]) for d in self.dims if d in self.profile.blend_weights}
            if self.profile.blend_bias:
                cfg["profile_blend_bias"] = float(self.profile.blend_bias)
        root_backend = self._unwrap_backend(self.backend)
        if hasattr(root_backend, "disagreement_summary"):
            cfg["jury_disagreement"] = root_backend.disagreement_summary()
        lm = getattr(self.backend, "mean_label_mass", None)
        if lm is None:
            lm = getattr(root_backend, "mean_label_mass", None)
        if lm is not None and not isinstance(lm, bool):
            try:
                lm_f = float(lm)
            except (TypeError, ValueError):
                lm_f = float("nan")
            if math.isfinite(lm_f):
                cfg["mean_label_mass"] = round(lm_f, 5)

        res = SortResult(
            originals=originals,
            items=items,
            dims=self.dims,
            order=order,
            fused=fused,
            per_dim=per_dim,
            matrices=mats,
            features=Z,
            weights={d: float(x) for d, x in zip(self.dims, w)},
            abstained=abstained,
            reason=reason,
            audit=audit,
            usage=usage,
            config=cfg,
            meta=metas,
        )
        self._emit("done", pairs=len(asked), abstained=abstained, cost_usd=usage.get("cost_usd", 0.0))
        return res

    def _single_item_result(self, items, originals, mats, pairs, usage_before) -> SortResult:
        strategy = "fixed" if pairs is not None else self._strategy(1)
        self._emit("start", k=1, dims=self.dims, strategy=strategy, budget=0, total_pairs=0, adaptive=False)
        per_dim = self._couple_all(mats)
        fused, Z, w = self._fuse(per_dim)
        audit = [{"stage": "stop", "reason": "single item", "pairs_used": 0, "pairs_possible": 0}]
        self._emit("stop", reason="single item", pairs_used=0, pairs_possible=0)
        return self._build_result(
            items=items,
            originals=originals,
            mats=mats,
            per_dim=per_dim,
            fused=fused,
            Z=Z,
            w=w,
            abstained=False,
            reason="single item",
            audit=audit,
            metas=[],
            asked=set(),
            total=0,
            strategy=strategy,
            budget=0,
            adaptive=False,
            stop_reason="single item",
            history=[],
            usage_before=usage_before,
        )

    def _top_k_separation_confidence(self, fused: Coupled) -> float:
        """Worst-case Laplace posterior probability that every top-k item beats every non-top-k item."""
        K = len(fused.posterior)
        if K < 2:
            return 1.0
        if getattr(fused, "component_ids", None) is not None:
            return float("nan")
        if fused.stderr is not None and not np.all(np.isfinite(fused.stderr)):
            return float("nan")
        k = min(max(1, self.focus_top_k or 1), K - 1)
        order = fused.order
        top_idx = order[:k]
        rest_idx = order[k:]
        ls = fused.log_strength
        diff = ls[top_idx, None] - ls[None, rest_idx]
        if fused.cov is not None and fused.cov.shape == (K, K) and np.all(np.isfinite(fused.cov)):
            diag = np.diag(fused.cov)
            var = np.maximum(diag[top_idx, None] + diag[None, rest_idx] - 2.0 * fused.cov[np.ix_(top_idx, rest_idx)], 1e-12)
            se = np.sqrt(var)
        elif fused.stderr is not None:
            se = np.sqrt(np.maximum(fused.stderr[top_idx, None] ** 2 + fused.stderr[None, rest_idx] ** 2, 1e-12))
        else:
            return float("nan")
        z_min = float(np.min(diff / se))
        return float(NormalDist().cdf(z_min)) if math.isfinite(z_min) else float("nan")

    @staticmethod
    def _validate_pairs(pairs, K: int) -> list[tuple[int, int]]:
        norm_pairs: list[tuple[int, int]] = []
        for entry in pairs:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ValueError(f"each pair must be a 2-tuple of item indices, got {entry!r}")
            raw_a, raw_b = entry
            if raw_a is None or raw_b is None or isinstance(raw_a, (bool, float)) or isinstance(raw_b, (bool, float)):
                raise ValueError(f"pair indices must be integers, got ({raw_a!r}, {raw_b!r})")
            try:
                ia, ib = int(raw_a), int(raw_b)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"pair indices must be integers, got ({raw_a!r}, {raw_b!r})") from exc
            if not (0 <= ia < K and 0 <= ib < K):
                raise IndexError(f"pair ({ia}, {ib}) out of range for k={K}")
            if ia == ib:
                raise ValueError(f"cannot compare item {ia} with itself in pairs")
            norm_pairs.append((min(ia, ib), max(ia, ib)))
        return norm_pairs

    def _commit_chunk_size(self, items: list[Item], default_batch: int) -> int:
        """Pairs per judge commit chunk so paid shared-state requests survive mid-batch budget caps."""
        if self._shared(items):
            per_pair_q = max(1, len(self.dims) * (2 if self.both_orders else 1))
            return max(1, self.backend.max_questions_per_request // per_pair_q)
        return max(1, int(default_batch))

    def _init_sort_plan(self, K: int, pairs, rng):
        strategy = "fixed" if pairs is not None else self._strategy(K)
        total = K * (K - 1) // 2
        if pairs is not None:
            norm_pairs = self._validate_pairs(pairs, K)
            budget = len(set(norm_pairs))
        else:
            norm_pairs = None
            budget = min(self.max_pairs if self.max_pairs is not None else S.default_budget(K, strategy), total)
        default_adaptive = (strategy != "round_robin") and (self.stop_confidence is None)
        adaptive = (self.adaptive if self.adaptive is not None else default_adaptive) and strategy != "fixed"
        batch = self.batch_size or max(2, K // 4 if strategy == "referee" else K // 2)
        min_pairs = min(self.min_pairs if self.min_pairs is not None else K, budget)
        rr_queue = S.round_robin(K) if strategy == "round_robin" else []
        if strategy == "round_robin" and budget < total:
            rng.shuffle(rr_queue)
        rnd_queue = S.random_pairs(K, budget, seed=self.seed) if strategy == "random" else []
        return {
            "strategy": strategy,
            "total": total,
            "pairs": norm_pairs,
            "budget": budget,
            "adaptive": adaptive,
            "batch": batch,
            "min_pairs": min_pairs,
            "rr_queue": rr_queue,
            "rnd_queue": rnd_queue,
        }

    def _pick_non_referee_batch(self, plan: dict, K: int, asked: set, first: bool, fused_now: Coupled | None, rng) -> list[tuple[int, int]]:
        strategy = plan["strategy"]
        budget = plan["budget"]
        batch = plan["batch"]
        if strategy == "fixed":
            return [p for p in dict.fromkeys(plan["pairs"]) if p not in asked]
        if strategy == "round_robin":
            n = (budget - len(asked)) if not plan["adaptive"] else batch
            return [p for p in plan["rr_queue"] if p not in asked][:n]
        if strategy == "random":
            return [p for p in plan["rnd_queue"] if p not in asked][:batch]
        if first:
            # Default Round 1 uses a connected Hamiltonian cycle (K pairs) so all items land in
            # 1 connected component immediately; honor explicit batch_size for fine-grained curves.
            target_init = K if self.batch_size is None else max(batch, K // 2)
            init_n = min(budget, max(batch, target_init))
            return self._warm_start_pairs(K, init_n, rng)
        assert fused_now is not None
        n = min(batch, budget - len(asked))
        if strategy == "swiss":
            nxt = S.swiss_pairs(fused_now.log_strength, asked, n, seed=int(rng.integers(1 << 31)))
        else:  # active
            nxt = S.active_pairs(fused_now, asked, n, focus_top_k=self.focus_top_k)
        return nxt or S.random_pairs(K, n, seed=int(rng.integers(1 << 31)), exclude=asked)

    def _after_round(
        self,
        mats: dict[str, PairwiseMatrix],
        asked: set,
        plan: dict,
        K: int,
        prev_ls: np.ndarray | None,
        stable: int,
        history: list[dict],
        audit: list[dict],
        prev_per_dim: dict[str, Coupled] | None = None,
    ) -> tuple[Coupled, dict[str, Coupled], np.ndarray, int, str | None]:
        per_dim_now = self._couple_all_bt(mats, init=prev_per_dim, compute_cov=(K <= 128))
        fused_now = self._fuse(per_dim_now)[0]
        ls = fused_now.log_strength
        if self.on_round:
            self.on_round(len(asked), fused_now)
        tau = kendall_tau(prev_ls, ls) if prev_ls is not None else float("nan")
        topk = min(self.focus_top_k or 3, K)
        prev_order = np.argsort(-prev_ls, kind="stable") if prev_ls is not None else None
        cur_order = np.argsort(-ls, kind="stable")
        overlap = (
            len(set(prev_order[:topk].tolist()) & set(cur_order[:topk].tolist())) / topk
            if prev_order is not None
            else float("nan")
        )
        # When focus_top_k is set, measure top-focused RBO stability instead of waiting on bottom ranks.
        stability_metric = tau
        if self.focus_top_k is not None and prev_order is not None:
            w = min(K, max(2 * self.focus_top_k, self.focus_top_k + 3))
            stability_metric = rbo(prev_order[:w].tolist(), cur_order[:w].tolist(), p=0.85)

        total = plan["total"]
        history.append({"pairs": len(asked), "tau_vs_prev": tau, "top3_overlap": overlap})
        audit.append({
            "stage": "round",
            "pairs_used": len(asked),
            "pairs_possible": total,
            "tau_vs_prev": tau,
            "top3_overlap": overlap,
        })
        self._emit("round", pairs_used=len(asked), pairs_possible=total, tau_vs_prev=tau, top3_overlap=overlap)
        self.progress(
            f"  {len(asked):>4}/{total} pairs  tau(prev)={tau:.3f}"
            if prev_ls is not None
            else f"  {len(asked):>4}/{total} pairs"
        )

        stop_reason = None
        if len(asked) >= plan["min_pairs"]:
            if self.stop_confidence is not None:
                conf = self._top_k_separation_confidence(fused_now)
                if math.isfinite(conf) and conf >= self.stop_confidence:
                    k_lbl = self.focus_top_k or 1
                    stop_reason = f"statistical confidence: top-{k_lbl} separation {conf:.1%} >= {self.stop_confidence:.1%}"
            if stop_reason is None and plan["adaptive"] and not math.isnan(stability_metric):
                stable = stable + 1 if stability_metric >= self.tau_threshold else 0
                if stable >= self.patience:
                    metric_name = f"top-{self.focus_top_k} RBO" if self.focus_top_k is not None else "Kendall tau between successive rankings"
                    stop_reason = (
                        f"diminishing returns: {metric_name} >= {self.tau_threshold} for {self.patience} rounds"
                    )
        return fused_now, per_dim_now, ls, stable, stop_reason

    def _fresh_refine_pairs(self, fused: Coupled, asked: set, budget: int) -> tuple[list[tuple[int, int]], int]:
        remaining = budget - len(asked)
        if remaining <= 0:
            return [], 0
        top = [int(x) for x in fused.order[: max(self.meta_top_m, 3)]]
        fresh = [
            (min(a, b), max(a, b))
            for n_idx, a in enumerate(top)
            for b in top[n_idx + 1 :]
            if (min(a, b), max(a, b)) not in asked
        ][:remaining]
        return fresh, len(top)

    # ------------------------------------------------------------------
    def sort(self, items, pairs=None) -> SortResult:
        """Sort ``items``. ``pairs`` (optional) fixes the exact set of (i, j) index pairs to judge —
        e.g. to have a second judge re-judge the pairs a first judge's adaptive schedule chose."""
        from .api import FunctionJudge, as_items

        items, originals, _extra = as_items(items)
        K = len(items)
        if K == 0:
            raise ValueError("need at least one item")
        usage_before = self.backend.usage.as_dict()
        mats = {d: PairwiseMatrix(K) for d in self.dims}
        if K == 1:
            if pairs is not None:
                self._validate_pairs(pairs, K)
            return self._single_item_result(items, originals, mats, pairs, usage_before)

        rng = np.random.default_rng(self.seed)
        plan = self._init_sort_plan(K, pairs, rng)
        strategy, total, budget, adaptive = plan["strategy"], plan["total"], plan["budget"], plan["adaptive"]
        audit: list[dict] = []
        asked: set[tuple[int, int]] = set()
        self.progress(
            f"{K} items, {len(self.dims)} question{'s' if len(self.dimensions) > 1 else ''}, strategy={strategy}, "
            f"max {budget}/{total} pairs, adaptive={'on' if adaptive else 'off'}"
        )
        self._emit("start", k=K, dims=self.dims, strategy=strategy, budget=budget, total_pairs=total, adaptive=adaptive)

        def run(batch_pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
            batch_pairs = [p for p in batch_pairs if p not in asked][: max(0, budget - len(asked))]
            step = self._commit_chunk_size(items, plan["batch"])
            for start in range(0, len(batch_pairs), step):
                sub = batch_pairs[start : start + step]
                self._judge(items, sub, mats, audit, rng)
                asked.update(sub)
            return batch_pairs

        history: list[dict] = []
        prev_ls = None
        prev_per_dim: dict[str, Coupled] | None = None
        fused_now: Coupled | None = None
        stable = 0
        stop_reason = None
        first = True
        try:
            while len(asked) < budget:
                if strategy == "referee" and not first:
                    assert fused_now is not None
                    n = min(plan["batch"], budget - len(asked))
                    cands = S.active_pairs(fused_now, asked, self.referee_candidates, focus_top_k=self.focus_top_k)
                    nxt, verdict = B.referee(self.backend, self.objective, items, fused_now, cands, asked, total, history, n)
                    audit.append({"stage": "referee", **verdict})
                    self._emit("referee", **verdict)
                    if verdict["stop"]:
                        stop_reason = f"referee said STOP (P={verdict['p_stop']:.2f})"
                        break
                    nxt = nxt or S.random_pairs(K, n, seed=int(rng.integers(1 << 31)), exclude=asked)
                else:
                    nxt = self._pick_non_referee_batch(plan, K, asked, first, fused_now, rng)
                first = False
                if not nxt:
                    stop_reason = "no unasked pairs left"
                    break
                run(nxt)
                fused_now, prev_per_dim, prev_ls, stable, stop_reason = self._after_round(
                    mats, asked, plan, K, prev_ls, stable, history, audit, prev_per_dim=prev_per_dim
                )
                if stop_reason is not None:
                    break
        except BudgetExceededError as exc:
            if asked:
                per_dim_p = self._couple_all_safe(mats)
                fused_p, Z_p, w_p = self._fuse(per_dim_p)
                ab_p, reas_p = self._abstain(fused_p)
                sr_p = f"budget limit reached: {exc}"
                audit.append({"stage": "stop", "reason": sr_p, "pairs_used": len(asked), "pairs_possible": total})
                self._emit("stop", reason=sr_p, pairs_used=len(asked), pairs_possible=total)
                exc.partial_result = self._build_result(
                    items=items, originals=originals, mats=mats, per_dim=per_dim_p, fused=fused_p, Z=Z_p, w=w_p,
                    abstained=ab_p, reason=reas_p, audit=audit, metas=[], asked=asked, total=total,
                    strategy=strategy, budget=budget, adaptive=adaptive, stop_reason=sr_p,
                    history=history, usage_before=usage_before,
                )
            raise

        if stop_reason is None:
            if len(asked) >= total and total > 0:
                stop_reason = "all pairs judged"
            elif strategy == "fixed":
                stop_reason = f"fixed pairs ({len(asked)}) judged"
            else:
                stop_reason = f"max_pairs budget ({budget}) reached"
        audit.append({"stage": "stop", "reason": stop_reason, "pairs_used": len(asked), "pairs_possible": total})
        self._emit("stop", reason=stop_reason, pairs_used=len(asked), pairs_possible=total)
        self.progress(f"stopped: {stop_reason} ({len(asked)}/{total} pairs)")

        per_dim = self._couple_all_safe(mats)
        fused, Z, w = self._fuse(per_dim)
        metas: list = []
        pairs_before_refine = len(asked)
        try:
            fused = self._apply_meta(items, per_dim, fused, audit, metas)

            abstained, reason = self._abstain(fused)
            rounds = 0
            root_backend = self._unwrap_backend(self.backend)
            can_pair_meta = ("pairwise" in self.fusion) or (len(self.dims) > 1 and not isinstance(root_backend, FunctionJudge))
            while abstained and rounds < self.refine_rounds:
                rounds += 1
                fresh, top_n = self._fresh_refine_pairs(fused, asked, budget)
                if fresh:
                    self.progress(f"abstain ({reason}); fetching {len(fresh)} more pairs among the top {top_n}")
                    run(fresh)
                    per_dim = self._couple_all_safe(mats)
                    fused, Z, w = self._fuse(per_dim)
                    pairs_before_refine = len(asked)
                    fused = self._apply_meta(items, per_dim, fused, audit, metas)
                elif can_pair_meta:
                    self.progress(f"abstain ({reason}); running pairwise meta on the top-2")
                    fused, mres, rows = B.pairwise_meta(
                        self.backend, self.objective, items, per_dim, self.dims, fused,
                        [(int(fused.order[0]), int(fused.order[1]))],
                    )
                    metas.append(mres)
                    audit.extend(rows)
                else:
                    break
                audit.append({"stage": "refine", "round": rounds, "reason": reason})
                abstained, reason = self._abstain(fused)
        except BudgetExceededError as exc:
            per_dim_p = self._couple_all_safe(mats)
            if not metas or len(asked) > pairs_before_refine:
                fused, Z, w = self._fuse(per_dim_p)
            ab_p, reas_p = self._abstain(fused)
            sr_p = f"budget limit reached during refinement: {exc}"
            exc.partial_result = self._build_result(
                items=items, originals=originals, mats=mats, per_dim=per_dim_p, fused=fused, Z=Z, w=w,
                abstained=ab_p, reason=reas_p, audit=audit, metas=metas, asked=asked, total=total,
                strategy=strategy, budget=budget, adaptive=adaptive, stop_reason=sr_p,
                history=history, usage_before=usage_before,
            )
            raise

        return self._build_result(
            items=items, originals=originals, mats=mats, per_dim=per_dim, fused=fused, Z=Z, w=w,
            abstained=abstained, reason=reason, audit=audit, metas=metas, asked=asked, total=total,
            strategy=strategy, budget=budget, adaptive=adaptive, stop_reason=stop_reason,
            history=history, usage_before=usage_before,
        )

    async def asort(self, items, pairs=None) -> SortResult:
        """Async counterpart to :meth:`sort` (non-blocking I/O via ``backend.asystem_one_many``)."""
        from .api import FunctionJudge, as_items

        items, originals, _extra = as_items(items)
        K = len(items)
        if K == 0:
            raise ValueError("need at least one item")
        usage_before = self.backend.usage.as_dict()
        mats = {d: PairwiseMatrix(K) for d in self.dims}
        if K == 1:
            if pairs is not None:
                self._validate_pairs(pairs, K)
            return self._single_item_result(items, originals, mats, pairs, usage_before)

        rng = np.random.default_rng(self.seed)
        plan = self._init_sort_plan(K, pairs, rng)
        strategy, total, budget, adaptive = plan["strategy"], plan["total"], plan["budget"], plan["adaptive"]
        audit: list[dict] = []
        asked: set[tuple[int, int]] = set()
        self.progress(
            f"{K} items, {len(self.dims)} question{'s' if len(self.dimensions) > 1 else ''}, strategy={strategy}, "
            f"max {budget}/{total} pairs, adaptive={'on' if adaptive else 'off'}"
        )
        self._emit("start", k=K, dims=self.dims, strategy=strategy, budget=budget, total_pairs=total, adaptive=adaptive)

        async def arun(batch_pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
            batch_pairs = [p for p in batch_pairs if p not in asked][: max(0, budget - len(asked))]
            step = self._commit_chunk_size(items, plan["batch"])
            for start in range(0, len(batch_pairs), step):
                sub = batch_pairs[start : start + step]
                await self._ajudge(items, sub, mats, audit, rng)
                asked.update(sub)
            return batch_pairs

        history: list[dict] = []
        prev_ls = None
        prev_per_dim: dict[str, Coupled] | None = None
        fused_now: Coupled | None = None
        stable = 0
        stop_reason = None
        first = True
        try:
            while len(asked) < budget:
                if strategy == "referee" and not first:
                    assert fused_now is not None
                    n = min(plan["batch"], budget - len(asked))
                    cands = S.active_pairs(fused_now, asked, self.referee_candidates, focus_top_k=self.focus_top_k)
                    nxt, verdict = await B.areferee(self.backend, self.objective, items, fused_now, cands, asked, total, history, n)
                    audit.append({"stage": "referee", **verdict})
                    self._emit("referee", **verdict)
                    if verdict["stop"]:
                        stop_reason = f"referee said STOP (P={verdict['p_stop']:.2f})"
                        break
                    nxt = nxt or S.random_pairs(K, n, seed=int(rng.integers(1 << 31)), exclude=asked)
                else:
                    nxt = self._pick_non_referee_batch(plan, K, asked, first, fused_now, rng)
                first = False
                if not nxt:
                    stop_reason = "no unasked pairs left"
                    break
                await arun(nxt)
                fused_now, prev_per_dim, prev_ls, stable, stop_reason = self._after_round(
                    mats, asked, plan, K, prev_ls, stable, history, audit, prev_per_dim=prev_per_dim
                )
                if stop_reason is not None:
                    break
        except BudgetExceededError as exc:
            if asked:
                per_dim_p = self._couple_all_safe(mats)
                fused_p, Z_p, w_p = self._fuse(per_dim_p)
                ab_p, reas_p = self._abstain(fused_p)
                sr_p = f"budget limit reached: {exc}"
                audit.append({"stage": "stop", "reason": sr_p, "pairs_used": len(asked), "pairs_possible": total})
                self._emit("stop", reason=sr_p, pairs_used=len(asked), pairs_possible=total)
                exc.partial_result = self._build_result(
                    items=items, originals=originals, mats=mats, per_dim=per_dim_p, fused=fused_p, Z=Z_p, w=w_p,
                    abstained=ab_p, reason=reas_p, audit=audit, metas=[], asked=asked, total=total,
                    strategy=strategy, budget=budget, adaptive=adaptive, stop_reason=sr_p,
                    history=history, usage_before=usage_before,
                )
            raise

        if stop_reason is None:
            if len(asked) >= total and total > 0:
                stop_reason = "all pairs judged"
            elif strategy == "fixed":
                stop_reason = f"fixed pairs ({len(asked)}) judged"
            else:
                stop_reason = f"max_pairs budget ({budget}) reached"
        audit.append({"stage": "stop", "reason": stop_reason, "pairs_used": len(asked), "pairs_possible": total})
        self._emit("stop", reason=stop_reason, pairs_used=len(asked), pairs_possible=total)
        self.progress(f"stopped: {stop_reason} ({len(asked)}/{total} pairs)")

        per_dim = self._couple_all_safe(mats)
        fused, Z, w = self._fuse(per_dim)
        metas: list = []
        pairs_before_refine = len(asked)
        try:
            fused = await self._aapply_meta(items, per_dim, fused, audit, metas)

            abstained, reason = self._abstain(fused)
            rounds = 0
            root_backend = self._unwrap_backend(self.backend)
            can_pair_meta = ("pairwise" in self.fusion) or (len(self.dims) > 1 and not isinstance(root_backend, FunctionJudge))
            while abstained and rounds < self.refine_rounds:
                rounds += 1
                fresh, top_n = self._fresh_refine_pairs(fused, asked, budget)
                if fresh:
                    self.progress(f"abstain ({reason}); fetching {len(fresh)} more pairs among the top {top_n}")
                    await arun(fresh)
                    per_dim = self._couple_all_safe(mats)
                    fused, Z, w = self._fuse(per_dim)
                    pairs_before_refine = len(asked)
                    fused = await self._aapply_meta(items, per_dim, fused, audit, metas)
                elif can_pair_meta:
                    self.progress(f"abstain ({reason}); running pairwise meta on the top-2")
                    fused, mres, rows = await B.apairwise_meta(
                        self.backend, self.objective, items, per_dim, self.dims, fused,
                        [(int(fused.order[0]), int(fused.order[1]))],
                    )
                    metas.append(mres)
                    audit.extend(rows)
                else:
                    break
                audit.append({"stage": "refine", "round": rounds, "reason": reason})
                abstained, reason = self._abstain(fused)
        except BudgetExceededError as exc:
            per_dim_p = self._couple_all_safe(mats)
            if not metas or len(asked) > pairs_before_refine:
                fused, Z, w = self._fuse(per_dim_p)
            ab_p, reas_p = self._abstain(fused)
            sr_p = f"budget limit reached during refinement: {exc}"
            exc.partial_result = self._build_result(
                items=items, originals=originals, mats=mats, per_dim=per_dim_p, fused=fused, Z=Z, w=w,
                abstained=ab_p, reason=reas_p, audit=audit, metas=metas, asked=asked, total=total,
                strategy=strategy, budget=budget, adaptive=adaptive, stop_reason=sr_p,
                history=history, usage_before=usage_before,
            )
            raise

        return self._build_result(
            items=items, originals=originals, mats=mats, per_dim=per_dim, fused=fused, Z=Z, w=w,
            abstained=abstained, reason=reason, audit=audit, metas=metas, asked=asked, total=total,
            strategy=strategy, budget=budget, adaptive=adaptive, stop_reason=stop_reason,
            history=history, usage_before=usage_before,
        )

    def _couple_all_bt(
        self,
        mats,
        *,
        init: dict[str, Coupled] | None = None,
        compute_cov: bool | None = None,
    ) -> dict[str, Coupled]:
        return {
            d: bradley_terry(
                mats[d],
                init=(init[d].log_strength if (init is not None and d in init) else None),
                compute_cov=compute_cov,
            )
            for d in self.dims
        }

    # ------------------------------------------------------------------
    def _prepare_insert(self, result: SortResult, new_items, pairs_per_item: int | None):
        from .api import as_items

        if not isinstance(result, SortResult):
            raise TypeError(f"expected SortResult, got {type(result).__name__}")
        if (
            len(result.dims) != len(self.dims)
            or set(result.dims) != set(self.dims)
            or any(d not in result.matrices for d in self.dims)
        ):
            raise ValueError(f"dimension mismatch: existing result has {result.dims}, sorter has {self.dims}")
        if not result.items:
            raise ValueError("cannot insert into an empty SortResult")
        new_its, new_origs, _ = as_items(new_items)
        if not new_its:
            raise ValueError("new_items must not be empty")
        existing_ids = {it.id for it in result.items}
        reserved_ids = existing_ids | {it.id for it in new_its}
        # Re-number auto-generated itemN ids if they collide with existing items without clobbering other incoming IDs.
        import re as _re

        dedup_new: list[Item] = []
        next_num = len(result.items) + 1
        for it in new_its:
            if it.id in existing_ids:
                if _re.fullmatch(r"item\d+", it.id):
                    while f"item{next_num}" in reserved_ids:
                        next_num += 1
                    new_id = f"item{next_num}"
                    reserved_ids.add(new_id)
                    it = Item(new_id, it.text, meta=dict(it.meta))
                else:
                    raise ValueError(f"duplicate item id {it.id!r} already exists in result")
            existing_ids.add(it.id)
            dedup_new.append(it)

        K0 = len(result.items)
        M = len(dedup_new)
        K = K0 + M
        all_items = list(result.items) + dedup_new
        base_origs = result.originals if result.originals is not None else [it.text for it in result.items]
        all_originals = list(base_origs) + list(new_origs)

        # Expand existing PairwiseMatrix objects without discarding any prior observations.
        mats: dict[str, PairwiseMatrix] = {}
        asked: set[tuple[int, int]] = set()
        for d in self.dims:
            old_m = result.matrices[d]
            m = PairwiseMatrix(K)
            m.wins[:K0, :K0] = old_m.wins
            m.n[:K0, :K0] = old_m.n
            mats[d] = m
            iu, ju = np.where(np.triu(old_m.observed, 1))
            for a, b in zip(iu.tolist(), ju.tolist()):
                asked.add((a, b))

        # Default O(log K) budget per new item (e.g. ~8 pairs/item for K=16, ~14 for K=100).
        if pairs_per_item is not None:
            if isinstance(pairs_per_item, (bool, float)):
                raise ValueError(f"pairs_per_item must be an integer >= 1, got {pairs_per_item!r}")
            try:
                ppi = int(pairs_per_item)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"pairs_per_item must be an integer >= 1, got {pairs_per_item!r}") from exc
            if ppi < 1:
                raise ValueError(f"pairs_per_item must be an integer >= 1, got {pairs_per_item!r}")
        else:
            ppi = min(K - 1, max(4, int(math.ceil(2.0 * math.log2(max(K, 2))))))
        max_new_pairs = M * K0 + M * (M - 1) // 2
        new_budget = min(max(1, int(ppi) * M), max_new_pairs)
        return all_items, all_originals, mats, asked, K0, K, new_budget

    def _insert_initial_pairs(self, existing_order: list[int], k0: int, k: int, budget: int) -> list[tuple[int, int]]:
        """Pair each new item against quantile anchors of the existing ranking."""
        if k0 <= 0 or k <= k0 or budget <= 0:
            return []
        m = k - k0
        n_anchors = min(k0, max(2, min(4, budget // max(m, 1))))
        if k0 == 1:
            anchors = [existing_order[0]]
        else:
            q_idx = np.unique(np.linspace(0, k0 - 1, n_anchors).round().astype(int))
            anchors = [int(existing_order[idx]) for idx in q_idx]
        pairs: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        # Anchor-major round-robin ordering ensures every new item gets balanced anchor
        # coverage even under tight budgets (e.g. pairs_per_item=1 or mid-round spend caps).
        for anc in anchors:
            for ni in range(k0, k):
                p = (anc, ni)
                if p not in seen:
                    seen.add(p)
                    pairs.append(p)
        return pairs[:budget]

    def _insert_active_pairs(self, fused: Coupled, asked: set[tuple[int, int]], k0: int, k: int, n_pick: int) -> list[tuple[int, int]]:
        """O(M * K) D-optimal active pairs strictly touching at least one newly inserted item."""
        if n_pick <= 0 or k <= k0:
            return []

        ls = np.asarray(fused.log_strength, dtype=float)
        # Collect ONLY candidate pairs touching a new item (old-vs-new + new-vs-new): O(M * K), never O(K0^2).
        cands: list[tuple[int, int]] = []
        for ni in range(k0, k):
            for old_i in range(k0):
                p = (old_i, ni)
                if p not in asked:
                    cands.append(p)
            for nj in range(ni + 1, k):
                p = (ni, nj)
                if p not in asked:
                    cands.append(p)
        if not cands:
            return []

        ci = np.array([p[0] for p in cands], dtype=int)
        cj = np.array([p[1] for p in cands], dtype=int)
        e_edge = np.exp(-np.abs(ls[ci] - ls[cj]))
        w_edge = e_edge / ((1.0 + e_edge) ** 2)

        cov = getattr(fused, "cov", None)
        has_cov = cov is not None and cov.shape == (k, k) and np.all(np.isfinite(cov))
        if has_cov:
            C = np.array(cov, dtype=float, copy=True)
            diag = np.diag(C)
            var_cand = np.maximum(diag[ci] + diag[cj] - 2.0 * C[ci, cj], 0.0)
            std0 = np.sqrt(np.maximum(diag, 1e-12))
        else:
            se = np.asarray(fused.stderr, dtype=float) if fused.stderr is not None else np.ones(k, dtype=float)
            var_item = np.where(np.isfinite(se), se, 100.0) ** 2
            var_cand = var_item[ci] + var_item[cj]
            std0 = np.sqrt(np.maximum(var_item, 1e-12))

        comp_ids_raw = getattr(fused, "component_ids", None)
        comp_cur = (
            np.asarray(comp_ids_raw, dtype=int).copy()
            if (comp_ids_raw is not None and len(comp_ids_raw) == k)
            else None
        )

        r_pair = None
        if self.focus_top_k is not None:
            r = S._top_k_weights(ls, std0, self.focus_top_k)
            r_pair = r[ci] * r[cj]

        out: list[tuple[int, int]] = []
        chosen = np.zeros(len(cands), dtype=bool)
        for _ in range(min(int(n_pick), len(cands))):
            if comp_cur is not None:
                is_cross = comp_cur[ci] != comp_cur[cj]
                eff_var = np.where(is_cross, var_cand + 1e4, var_cand)
                eff_w = np.where(is_cross, 0.25, w_edge)
            else:
                is_cross = None
                eff_var = var_cand
                eff_w = w_edge
            sc = np.log1p(eff_w * eff_var)
            if r_pair is not None:
                eff_r = np.where(is_cross, 1.0, r_pair) if is_cross is not None else r_pair
                sc = sc * eff_r
            sc = np.where(chosen, -1.0, sc)
            best = int(np.argmax(sc))
            if sc[best] < 0.0:
                break
            chosen[best] = True
            a, b = int(ci[best]), int(cj[best])
            out.append((a, b))
            was_cross = bool(is_cross[best]) if is_cross is not None else False
            if comp_cur is not None and comp_cur[a] != comp_cur[b]:
                old_cid = int(comp_cur[b])
                comp_cur[comp_cur == old_cid] = int(comp_cur[a])
            wb = 0.25 if was_cross else float(w_edge[best])
            if wb > 0.0:
                if has_cov:
                    v = C[:, a] - C[:, b]
                    denom = 1.0 + wb * float(v[a] - v[b])
                    if denom > 1e-12:
                        scale = wb / denom
                        C -= scale * np.outer(v, v)
                        dv = v[ci] - v[cj]
                        var_cand = np.maximum(var_cand - scale * (dv * dv), 0.0)
                else:
                    var_item[a] = var_item[a] / (1.0 + wb * var_item[a])
                    var_item[b] = var_item[b] / (1.0 + wb * var_item[b])
                    var_cand = var_item[ci] + var_item[cj]
        return out

    def insert(self, result: SortResult, new_items, *, pairs_per_item: int | None = None) -> SortResult:
        """Incrementally insert ``new_items`` into an existing :class:`SortResult` in O(M log K) pairs.

        Preserves all previously judged pairs (zero re-judging of existing items)
        and actively compares new items against informative anchors.
        """
        usage_before = self.backend.usage.as_dict()
        all_items, all_originals, mats, asked, K0, K, new_budget = self._prepare_insert(result, new_items, pairs_per_item)
        rng = np.random.default_rng(self.seed)
        audit = list(result.audit)
        new_asked = 0
        total = K * (K - 1) // 2
        batch = self.batch_size or max(2, (K - K0) * 2)
        prev_per_dim: dict[str, Coupled] | None = None
        self.progress(
            f"inserting {K - K0} item(s) into {K0} existing ({len(self.dims)} question{'s' if len(self.dims) > 1 else ''}, "
            f"budget {new_budget} new pairs)"
        )
        self._emit(
            "start", k=K, k0=K0, new_items=K - K0, dims=self.dims, strategy="insert",
            budget=new_budget, total_pairs=total, adaptive=False,
        )

        def _run_insert_chunk(chunk_pairs: list[tuple[int, int]]) -> None:
            nonlocal new_asked
            step = self._commit_chunk_size(all_items, batch)
            for start in range(0, len(chunk_pairs), step):
                sub = chunk_pairs[start : start + step]
                self._judge(all_items, sub, mats, audit, rng)
                asked.update(sub)
                new_asked += len(sub)

        stop_reason: str | None = None
        try:
            # Round 1: quantile anchor placement (chunked by commit size so mid-round budget caps preserve progress)
            init_pairs = self._insert_initial_pairs(result.order, K0, K, new_budget)
            for start in range(0, len(init_pairs), batch):
                chunk = init_pairs[start : start + batch]
                _run_insert_chunk(chunk)
                self._emit("round", strategy="insert", phase="anchors", new_pairs=new_asked, pairs_used=len(asked), budget=new_budget)

            # Subsequent rounds: active D-optimal refinement strictly touching new items
            while new_asked < new_budget:
                prev_per_dim = self._couple_all_bt(mats, init=prev_per_dim, compute_cov=(K <= 128))
                fused_now = self._fuse(prev_per_dim)[0]
                if self.stop_confidence is not None:
                    conf_now = self._top_k_separation_confidence(fused_now)
                    if math.isfinite(conf_now) and conf_now >= self.stop_confidence:
                        stop_reason = (
                            f"top-{self.focus_top_k or 1} separation confidence {conf_now:.3f} >= {self.stop_confidence} "
                            f"({new_asked} new pairs)"
                        )
                        break
                nxt = self._insert_active_pairs(fused_now, asked, K0, K, min(batch, new_budget - new_asked))
                if not nxt:
                    break
                _run_insert_chunk(nxt)
                self._emit("round", strategy="insert", phase="active", new_pairs=new_asked, pairs_used=len(asked), budget=new_budget)
        except BudgetExceededError as exc:
            if new_asked > 0:
                per_dim_p = self._couple_all_safe(mats)
                fused_p, Z_p, w_p = self._fuse(per_dim_p)
                ab_p, reas_p = self._abstain(fused_p)
                sr_p = f"budget limit reached during insert ({new_asked} new pairs): {exc}"
                audit.append({"stage": "stop", "reason": sr_p, "pairs_used": len(asked), "pairs_possible": total})
                self._emit("stop", reason=sr_p, pairs_used=len(asked), pairs_possible=total, new_pairs=new_asked)
                partial = self._build_result(
                    items=all_items, originals=all_originals, mats=mats, per_dim=per_dim_p, fused=fused_p, Z=Z_p, w=w_p,
                    abstained=ab_p, reason=reas_p, audit=audit, metas=[], asked=asked, total=total,
                    strategy="insert", budget=len(asked), adaptive=False, stop_reason=sr_p,
                    history=[], usage_before=usage_before,
                )
                partial.usage["new_pairs"] = new_asked
                exc.partial_result = partial
            raise

        if stop_reason is None:
            stop_reason = f"inserted {K - K0} item(s) with {new_asked} new pairs"
        audit.append({"stage": "stop", "reason": stop_reason, "pairs_used": len(asked), "pairs_possible": total})
        self._emit("stop", reason=stop_reason, pairs_used=len(asked), pairs_possible=total, new_pairs=new_asked)
        self.progress(stop_reason)
        per_dim = self._couple_all_safe(mats)
        fused, Z, w = self._fuse(per_dim)
        metas: list = []
        try:
            fused = self._apply_meta(all_items, per_dim, fused, audit, metas)
        except BudgetExceededError as exc:
            ab_p, reas_p = self._abstain(fused)
            sr_p = f"budget limit reached during insert meta ({new_asked} new pairs): {exc}"
            partial = self._build_result(
                items=all_items, originals=all_originals, mats=mats, per_dim=per_dim, fused=fused, Z=Z, w=w,
                abstained=ab_p, reason=reas_p, audit=audit, metas=metas, asked=asked, total=total,
                strategy="insert", budget=len(asked), adaptive=False, stop_reason=sr_p,
                history=[], usage_before=usage_before,
            )
            partial.usage["new_pairs"] = new_asked
            exc.partial_result = partial
            raise
        abstained, reason = self._abstain(fused)
        res = self._build_result(
            items=all_items, originals=all_originals, mats=mats, per_dim=per_dim, fused=fused, Z=Z, w=w,
            abstained=abstained, reason=reason, audit=audit, metas=metas, asked=asked, total=total,
            strategy="insert", budget=len(asked), adaptive=False, stop_reason=stop_reason,
            history=[], usage_before=usage_before,
        )
        res.usage["new_pairs"] = new_asked
        return res

    async def ainsert(self, result: SortResult, new_items, *, pairs_per_item: int | None = None) -> SortResult:
        """Async counterpart to :meth:`insert`."""
        usage_before = self.backend.usage.as_dict()
        all_items, all_originals, mats, asked, K0, K, new_budget = self._prepare_insert(result, new_items, pairs_per_item)
        rng = np.random.default_rng(self.seed)
        audit = list(result.audit)
        new_asked = 0
        total = K * (K - 1) // 2
        batch = self.batch_size or max(2, (K - K0) * 2)
        prev_per_dim: dict[str, Coupled] | None = None
        self.progress(
            f"inserting {K - K0} item(s) into {K0} existing ({len(self.dims)} question{'s' if len(self.dims) > 1 else ''}, "
            f"budget {new_budget} new pairs)"
        )
        self._emit(
            "start", k=K, k0=K0, new_items=K - K0, dims=self.dims, strategy="insert",
            budget=new_budget, total_pairs=total, adaptive=False,
        )

        async def _arun_insert_chunk(chunk_pairs: list[tuple[int, int]]) -> None:
            nonlocal new_asked
            step = self._commit_chunk_size(all_items, batch)
            for start in range(0, len(chunk_pairs), step):
                sub = chunk_pairs[start : start + step]
                await self._ajudge(all_items, sub, mats, audit, rng)
                asked.update(sub)
                new_asked += len(sub)

        stop_reason: str | None = None
        try:
            init_pairs = self._insert_initial_pairs(result.order, K0, K, new_budget)
            for start in range(0, len(init_pairs), batch):
                chunk = init_pairs[start : start + batch]
                await _arun_insert_chunk(chunk)
                self._emit("round", strategy="insert", phase="anchors", new_pairs=new_asked, pairs_used=len(asked), budget=new_budget)

            while new_asked < new_budget:
                prev_per_dim = self._couple_all_bt(mats, init=prev_per_dim, compute_cov=(K <= 128))
                fused_now = self._fuse(prev_per_dim)[0]
                if self.stop_confidence is not None:
                    conf_now = self._top_k_separation_confidence(fused_now)
                    if math.isfinite(conf_now) and conf_now >= self.stop_confidence:
                        stop_reason = (
                            f"top-{self.focus_top_k or 1} separation confidence {conf_now:.3f} >= {self.stop_confidence} "
                            f"({new_asked} new pairs)"
                        )
                        break
                nxt = self._insert_active_pairs(fused_now, asked, K0, K, min(batch, new_budget - new_asked))
                if not nxt:
                    break
                await _arun_insert_chunk(nxt)
                self._emit("round", strategy="insert", phase="active", new_pairs=new_asked, pairs_used=len(asked), budget=new_budget)
        except BudgetExceededError as exc:
            if new_asked > 0:
                per_dim_p = self._couple_all_safe(mats)
                fused_p, Z_p, w_p = self._fuse(per_dim_p)
                ab_p, reas_p = self._abstain(fused_p)
                sr_p = f"budget limit reached during insert ({new_asked} new pairs): {exc}"
                audit.append({"stage": "stop", "reason": sr_p, "pairs_used": len(asked), "pairs_possible": total})
                self._emit("stop", reason=sr_p, pairs_used=len(asked), pairs_possible=total, new_pairs=new_asked)
                partial = self._build_result(
                    items=all_items, originals=all_originals, mats=mats, per_dim=per_dim_p, fused=fused_p, Z=Z_p, w=w_p,
                    abstained=ab_p, reason=reas_p, audit=audit, metas=[], asked=asked, total=total,
                    strategy="insert", budget=len(asked), adaptive=False, stop_reason=sr_p,
                    history=[], usage_before=usage_before,
                )
                partial.usage["new_pairs"] = new_asked
                exc.partial_result = partial
            raise

        if stop_reason is None:
            stop_reason = f"inserted {K - K0} item(s) with {new_asked} new pairs"
        audit.append({"stage": "stop", "reason": stop_reason, "pairs_used": len(asked), "pairs_possible": total})
        self._emit("stop", reason=stop_reason, pairs_used=len(asked), pairs_possible=total, new_pairs=new_asked)
        self.progress(stop_reason)
        per_dim = self._couple_all_safe(mats)
        fused, Z, w = self._fuse(per_dim)
        metas: list = []
        try:
            fused = await self._aapply_meta(all_items, per_dim, fused, audit, metas)
        except BudgetExceededError as exc:
            ab_p, reas_p = self._abstain(fused)
            sr_p = f"budget limit reached during insert meta ({new_asked} new pairs): {exc}"
            partial = self._build_result(
                items=all_items, originals=all_originals, mats=mats, per_dim=per_dim, fused=fused, Z=Z, w=w,
                abstained=ab_p, reason=reas_p, audit=audit, metas=metas, asked=asked, total=total,
                strategy="insert", budget=len(asked), adaptive=False, stop_reason=sr_p,
                history=[], usage_before=usage_before,
            )
            partial.usage["new_pairs"] = new_asked
            exc.partial_result = partial
            raise
        abstained, reason = self._abstain(fused)
        res = self._build_result(
            items=all_items, originals=all_originals, mats=mats, per_dim=per_dim, fused=fused, Z=Z, w=w,
            abstained=abstained, reason=reason, audit=audit, metas=metas, asked=asked, total=total,
            strategy="insert", budget=len(asked), adaptive=False, stop_reason=stop_reason,
            history=[], usage_before=usage_before,
        )
        res.usage["new_pairs"] = new_asked
        return res


def pair_count(k: int) -> int:
    if isinstance(k, (bool, float)):
        raise ValueError(f"k must be a non-negative integer, got {k!r}")
    try:
        ki = int(k)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"k must be a non-negative integer, got {k!r}") from exc
    if ki < 0:
        raise ValueError(f"k must be a non-negative integer, got {k!r}")
    return ki * (ki - 1) // 2


def calls_estimate(k: int, n_dims: int, budget: int | None = None, both_orders: bool = True) -> int:
    total = pair_count(k)
    if isinstance(n_dims, (bool, float)):
        raise ValueError(f"n_dims must be a non-negative integer, got {n_dims!r}")
    try:
        di = int(n_dims)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"n_dims must be a non-negative integer, got {n_dims!r}") from exc
    if di < 0:
        raise ValueError(f"n_dims must be a non-negative integer, got {n_dims!r}")
    if not isinstance(both_orders, bool):
        raise ValueError(f"both_orders must be a bool, got {both_orders!r}")
    if budget is not None:
        if isinstance(budget, (bool, float)):
            raise ValueError(f"budget must be a non-negative integer or None, got {budget!r}")
        try:
            bi = int(budget)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"budget must be a non-negative integer or None, got {budget!r}") from exc
        if bi < 0:
            raise ValueError(f"budget must be a non-negative integer or None, got {budget!r}")
        pairs = min(bi, total)
    else:
        pairs = total
    return pairs * di * (2 if both_orders else 1)


__all__ = ["Dimension", "Item", "PairSorter", "SortResult", "PAPER_DIMENSIONS", "PRESETS", "calls_estimate"]
