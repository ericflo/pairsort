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
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Any, Callable

import numpy as np

from . import blend as B
from . import schedule as S
from .backends.base import BudgetExceededError, Choice, JudgeBackend
from .calibrate import Profile, apply_temperature
from .couple import Coupled, bradley_terry, couple
from .metrics import kendall_tau, rbo, spearman
from .pairwise import EPS, PairwiseMatrix, position_bias, symmetrize


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj

VALID_FUSIONS = frozenset({"linear", "meta", "pairwise"})
VALID_COUPLINGS = frozenset({"auto", "pkpd", "bt", "wlw", "winrate"})


@dataclass
class Dimension:
    """One judging criterion — asked as its own pairwise question."""

    name: str
    question: str
    guidance: str = ""  # evidence pointers: what to look at when deciding
    #: Optional per-dimension state for per-pair judging (e.g. the source document
    #: for "accuracy" but not for "writing quality"). Defaults to the objective.
    context: object = None
    #: How much this question counts in the blend, relative to the others (default: all equal).
    weight: float = 1.0

    @property
    def instructions(self) -> str:
        return self.question if not self.guidance else f"{self.question}\n{self.guidance}"


@dataclass
class Item:
    id: str
    text: str
    meta: dict = field(default_factory=dict)


PAPER_DIMENSIONS = [
    Dimension(
        "evidence",
        "Given the stated research objective, which paper provides stronger supporting experimental evidence?",
        "Weigh sample size, baselines and controls, ablations, statistical testing, replication, and whether "
        "the experiments actually test the claims relevant to the objective. Ignore hype and writing quality.",
    ),
    Dimension(
        "relevance",
        "Which of these papers looks more relevant or promising for the stated research objective?",
        "Judge how directly the paper addresses the objective and how likely its approach is to advance it.",
    ),
    Dimension(
        "contribution",
        "Which of these papers makes the more valid and significant scientific contribution?",
        "Weigh novelty, correctness of the reasoning, soundness of the conclusions and the size of the advance.",
    ),
]

PRESETS = {"papers": PAPER_DIMENSIONS}


def _effective_delta(delta: float | None, k: int) -> float:
    """Scale default top-2 abstention threshold with uniform 1/K (exact 0.02 for K <= 10)."""
    if delta is not None:
        return float(delta)
    return min(0.02, 0.2 / max(int(k), 1))


def _finite_or_none(v: float) -> float | None:
    return float(v) if math.isfinite(float(v)) else None


@dataclass
class SortResult:
    items: list[Item]
    dims: list[str]
    order: list[int]
    fused: Coupled
    per_dim: dict[str, Coupled]
    matrices: dict[str, PairwiseMatrix]
    features: np.ndarray
    weights: dict[str, float]
    abstained: bool
    reason: str
    audit: list[dict]
    usage: dict
    config: dict
    meta: list = field(default_factory=list)
    originals: list | None = None  # the objects the caller passed in (strings, dicts...), same order as items
    _bt_cov_cache: Coupled | None = field(default=None, init=False, repr=False, compare=False)

    # ---- easy access ----------------------------------------------------------------------------------
    @property
    def ranked(self) -> list[Item]:
        """Items, best first."""
        return [self.items[i] for i in self.order]

    @property
    def sorted(self) -> list:
        """The caller's original objects (strings stay strings), best first."""
        src = self.originals if self.originals is not None else [it.text for it in self.items]
        return [src[i] for i in self.order]

    @property
    def ids(self) -> list[str]:
        """Item ids, best first."""
        return [self.items[i].id for i in self.order]

    @property
    def scores(self) -> dict[str, float]:
        """{id: posterior probability of being best}, best first."""
        return {self.items[i].id: float(self.fused.posterior[i]) for i in self.order}

    def top(self, k: int = 1) -> list:
        """The k best, as the caller's original objects."""
        return self.sorted[:k]

    @property
    def best(self) -> Any:
        if not self.order:
            raise ValueError("SortResult is empty")
        return self.sorted[0]

    def __iter__(self):
        return iter(self.sorted)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        return self.sorted[i]

    def __repr__(self) -> str:
        head = f"<SortResult: {len(self.items)} items by {', '.join(self.dims)}; {self.usage.get('pairs', '?')} pairs>"
        return head + "\n" + self.table()

    def rows(self) -> list[dict]:
        ranks = {d: {int(i): r for r, i in enumerate(np.argsort(-self.per_dim[d].posterior, kind="stable"), 1)} for d in self.dims}
        out = []
        for rank, i in enumerate(self.order, 1):
            row = {"rank": rank, "id": self.items[i].id, "fused": float(self.fused.posterior[i])}
            for d in self.dims:
                row[d] = float(self.per_dim[d].posterior[i])
            row["ranks"] = {d: ranks[d][int(i)] for d in self.dims}
            out.append(row)
        return out

    def shares(self) -> dict[str, float]:
        """How much each question counted in the blend (fractions summing to 1)."""
        tot = sum(abs(w) for w in self.weights.values()) or 1.0
        return {d: abs(self.weights.get(d, 0.0)) / tot for d in self.dims}

    def diagnostics(self) -> dict:
        """Statistical health diagnostics: position bias, order-flip rate, intransitivity, connectivity and model fit RMSE."""
        per_dim_bias: dict[str, list[float]] = {d: [] for d in self.dims}
        per_dim_flips: dict[str, list[bool]] = {d: [] for d in self.dims}
        all_bias: list[float] = []
        all_flips: list[bool] = []
        for row in self.audit:
            if row.get("stage") == "pair" and row.get("q_ab") is not None and row.get("q_ba") is not None:
                q_ab, q_ba = float(row["q_ab"]), float(row["q_ba"])
                b = float(position_bias(q_ab, q_ba))
                if math.isfinite(b):
                    # q_ab = P(first shown wins | A first), q_ba = P(first shown wins | B first).
                    # Both > 0.5 or both < 0.5 means swapping option order flipped which item won!
                    flipped = (q_ab > 0.5 and q_ba > 0.5) or (q_ab < 0.5 and q_ba < 0.5)
                    all_bias.append(b)
                    all_flips.append(flipped)
                    if row["dim"] in per_dim_bias:
                        per_dim_bias[row["dim"]].append(b)
                        per_dim_flips[row["dim"]].append(flipped)

        def _bias_summary(vals: list[float], flips: list[bool]) -> dict:
            if not vals:
                return {"mean": None, "std": None, "order_flip_rate": None, "n_pairs": 0}
            arr = np.asarray(vals, dtype=float)
            return {
                "mean": round(float(arr.mean()), 5),
                "std": round(float(arr.std()), 5),
                "order_flip_rate": round(float(np.mean(flips)), 5),
                "n_pairs": len(vals),
            }

        intrans = {}
        comps = {}
        rmse = {}
        agreement = {}
        for d in self.dims:
            m = self.matrices[d]
            intrans[d] = _finite_or_none(m.intransitivity_rate())
            comps[d] = m.connected_components()
            obs = np.triu(m.observed, 1)
            if np.any(obs):
                imp = self.per_dim[d].implied()
                p_obs = m.P[obs]
                p_imp = imp[obs]
                diff = p_obs - p_imp
                rmse[d] = round(float(np.sqrt(np.mean(diff * diff))), 5)
                obs_dec = np.abs(p_obs - 0.5) > 1e-9
                if np.any(obs_dec):
                    po_d, pi_d = p_obs[obs_dec], p_imp[obs_dec]
                    imp_tie = np.abs(pi_d - 0.5) <= 1e-9
                    credit = np.where(imp_tie, 0.5, ((po_d > 0.5) == (pi_d > 0.5)).astype(float))
                    agreement[d] = round(float(np.mean(credit)), 5)
                else:
                    agreement[d] = None
            else:
                rmse[d] = None
                agreement[d] = None

        out = {
            "position_bias": {
                **_bias_summary(all_bias, all_flips),
                "per_dim": {d: _bias_summary(per_dim_bias[d], per_dim_flips[d]) for d in self.dims},
            },
            "intransitivity_rate": intrans,
            "connected_components": comps,
            "coupling_rmse": rmse,
            "coupling_agreement": agreement,
        }
        if self.config.get("jury_disagreement"):
            out["jury_disagreement"] = self.config["jury_disagreement"]
        if self.config.get("mean_label_mass") is not None:
            out["label_mass"] = self.config["mean_label_mass"]
        return out

    def table(self, width: int | None = None, top: int | None = None) -> str:
        """The ranking as a table: P(best) overall, each question's own rank when there are several, then the item."""
        import re as _re
        import shutil

        rows = self.rows()
        if top is not None:
            rows = rows[:top]
        show_id = not all(_re.fullmatch(r"(item|idx)?\d+", r["id"]) for r in rows)
        multi = len(self.dims) > 1
        idw = min(max((len(r["id"]) for r in rows), default=2), 14)
        cols = [f"{'#':>3}"] + ([f"{'id':<{idw}}"] if show_id else []) + [f"{'P(best)':>7}"]
        if multi:
            shares = self.shares()
            even = max(shares.values()) - min(shares.values()) < 0.02
            labels = {d: d[:12] if even else f"{d[:9]} {round(100 * shares[d])}%" for d in self.dims}
            cols += [f"{labels[d]:>{max(len(labels[d]), 4)}}" for d in self.dims]
        head = "  ".join(cols) + "  item"
        if width is None:
            width = max(24, shutil.get_terminal_size((100, 20)).columns - len(head) + 4)
        lines = [head, "-" * min(len(head) + width - 4, 120)]
        for r in rows:
            text = self.items[self.order[r["rank"] - 1]].text.split("\n")[0]
            text = text if len(text) <= width else text[: width - 1].rstrip() + "…"
            cells = [f"{r['rank']:>3}"] + ([f"{r['id'][:idw]:<{idw}}"] if show_id else []) + [f"{r['fused']:>7.1%}"]
            if multi:
                cells += [f"{'#' + str(r['ranks'][d]):>{max(len(labels[d]), 4)}}" for d in self.dims]
            lines.append("  ".join(cells) + "  " + text)
        return "\n".join(lines)

    def markdown(self, top: int | None = None) -> str:
        """Render the ranking as a GitHub-Flavored Markdown table."""
        import re as _re

        rows = self.rows()
        if top is not None:
            rows = rows[:top]
        show_id = not all(_re.fullmatch(r"(item|idx)?\d+", r["id"]) for r in rows)
        multi = len(self.dims) > 1
        headers = ["#"] + (["id"] if show_id else []) + ["P(best)"]
        if multi:
            shares = self.shares()
            even = max(shares.values()) - min(shares.values()) < 0.02
            headers += [d if even else f"{d} ({round(100 * shares[d])}%)" for d in self.dims]
        headers.append("item")
        aligns = ["---:"] + ([":---"] if show_id else []) + ["---:"] + (["---:"] * len(self.dims) if multi else []) + [":---"]
        lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(aligns) + " |"]
        for r in rows:
            text = self.items[self.order[r["rank"] - 1]].text.replace("\n", " ").replace("|", "\\|").strip()
            cells = [str(r["rank"])] + ([r["id"]] if show_id else []) + [f"{r['fused']:.1%}"]
            if multi:
                cells += [f"#{r['ranks'][d]}" for d in self.dims]
            cells.append(text)
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def _index_of(self, item_ref: str | int) -> int:
        if isinstance(item_ref, (int, np.integer)):
            idx = int(item_ref)
            if 0 <= idx < len(self.items):
                return idx
            raise IndexError(f"item index {idx} out of range")
        for idx, it in enumerate(self.items):
            if it.id == item_ref:
                return idx
        raise KeyError(f"unknown item id {item_ref!r}")

    def _bt_fallback_fused(self) -> Coupled:
        """Lazily fit and cache a BT covariance model when ``self.fused`` lacks uncertainty (e.g. PKPD/WLW)."""
        if self._bt_cov_cache is None:
            K = len(self.items)
            bt_dims = {d: bradley_terry(self.matrices[d], compute_cov=(K <= 256)) for d in self.dims}
            norm = str(self.config.get("norm", "z"))
            if norm not in B.NORMALIZERS:
                norm = "z"
            self._bt_cov_cache = B.LinearBlend(weights=self.weights or None, norm=norm).fuse(bt_dims, self.dims)[0]
        return self._bt_cov_cache

    def win_prob(self, a: str | int, b: str | int, *, ci: bool = False, level: float = 0.95) -> float | tuple[float, float, float]:
        """Coupled probability ``P(a beats b)``; with ``ci=True`` returns ``(p, lo, hi)`` via Laplace delta method."""
        from .calibrate import sigmoid

        ia, ib = self._index_of(a), self._index_of(b)
        diff = float(self.fused.log_strength[ia] - self.fused.log_strength[ib])
        p = float(sigmoid(diff))
        if not ci:
            return p
        if not (0.0 < level < 1.0):
            raise ValueError(f"level must be in (0, 1), got {level!r}")
        se = self.fused.pair_stderr(ia, ib)
        if not math.isfinite(se):
            se = self._bt_fallback_fused().pair_stderr(ia, ib)
        z = NormalDist().inv_cdf(0.5 + level / 2.0)
        return p, float(sigmoid(diff - z * se)), float(sigmoid(diff + z * se))

    def rank_intervals(self, *, level: float = 0.95, n_samples: int = 2000, seed: int = 0) -> dict[str, dict[str, float | int]]:
        """Bayesian credible rank intervals and epistemic ``p_best`` via correlated Laplace posterior sampling.

        Draws ``theta ~ N(log_strength, cov)`` capturing inter-item correlations
        and returns ``{item_id: {"rank": int, "lo": int, "hi": int, "p_best": float}}``
        ordered best-first (ranks are 1-based).
        """
        if not (0.0 < level < 1.0):
            raise ValueError(f"level must be in (0, 1), got {level!r}")
        K = len(self.items)
        if K == 0:
            return {}
        if K == 1:
            return {self.items[0].id: {"rank": 1, "lo": 1, "hi": 1, "p_best": 1.0}}

        fused = self.fused
        cov = fused.cov
        stderr = fused.stderr
        if cov is None and stderr is None:
            bt_fused = self._bt_fallback_fused()
            cov, stderr = bt_fused.cov, bt_fused.stderr

        rng = np.random.default_rng(seed)
        mu = np.asarray(fused.log_strength, dtype=float)
        if cov is not None and cov.shape == (K, K) and np.all(np.isfinite(cov)):
            eigvals, eigvecs = np.linalg.eigh(0.5 * (cov + cov.T))
            L = eigvecs * np.sqrt(np.maximum(eigvals, 0.0))[None, :]
            samples = mu[None, :] + rng.standard_normal((n_samples, K)) @ L.T
        else:
            sd = np.where(np.isfinite(stderr), stderr, 0.5) if stderr is not None else np.full(K, 0.5)
            samples = mu[None, :] + rng.standard_normal((n_samples, K)) * sd[None, :]

        # Compute 1-based rank of each item in every sample: argsort(-samples) gives order per row.
        ord_s = np.argsort(-samples, axis=1)
        ranks_s = np.empty_like(ord_s)
        row_idx = np.arange(n_samples)[:, None]
        ranks_s[row_idx, ord_s] = np.arange(1, K + 1)[None, :]

        alpha = (1.0 - level) / 2.0
        lo_q = np.quantile(ranks_s, alpha, axis=0)
        hi_q = np.quantile(ranks_s, 1.0 - alpha, axis=0)
        p_best = np.mean(ranks_s == 1, axis=0)

        out: dict[str, dict[str, float | int]] = {}
        for point_rank, idx in enumerate(self.order, 1):
            out[self.items[idx].id] = {
                "rank": point_rank,
                "lo": int(round(float(lo_q[idx]))),
                "hi": int(round(float(hi_q[idx]))),
                "p_best": round(float(p_best[idx]), 4),
            }
        return out

    def tiers(self, *, level: float = 0.95) -> list[dict[str, Any]]:
        """Group items into statistically-distinguishable equivalence tiers (Chatbot-Arena style).

        Walks the ranking best-first: items stay in the current tier as long as the
        ``level`` Laplace confidence interval on ``P(tier_leader beats item)`` overlaps
        0.5 (``lo <= 0.5``). Once ``lo > 0.5`` (statistically significant separation), a
        new tier begins.
        """
        if not (0.0 < level < 1.0):
            raise ValueError(f"level must be in (0, 1), got {level!r}")
        if not self.order:
            return []
        out: list[dict[str, Any]] = []
        leader = self.order[0]
        cur_indices = [leader]
        cur_ranks = [1]
        for rank_pos, idx in enumerate(self.order[1:], 2):
            _, lo, _ = self.win_prob(leader, idx, ci=True, level=level)
            if lo > 0.5:
                out.append({
                    "tier": len(out) + 1,
                    "ids": [self.items[i].id for i in cur_indices],
                    "ranks": list(cur_ranks),
                    "leader_posterior": round(float(self.fused.posterior[leader]), 5),
                })
                leader = idx
                cur_indices = [idx]
                cur_ranks = [rank_pos]
            else:
                cur_indices.append(idx)
                cur_ranks.append(rank_pos)
        out.append({
            "tier": len(out) + 1,
            "ids": [self.items[i].id for i in cur_indices],
            "ranks": list(cur_ranks),
            "leader_posterior": round(float(self.fused.posterior[leader]), 5),
        })
        return out

    def explain(self, item: str | int | None = None, *, top_k: int = 5) -> dict[str, Any]:
        """Structured explanation of why an item (or the overall ranking) landed where it did.

        When ``item`` is given (item id or 0-based index), returns its rank, ``P(best)``,
        95% rank credible interval, per-dimension ranks, direct win/loss record, strongest
        wins, toughest losses, and head-to-head ``win_prob`` CIs against immediate neighbors.
        When ``item`` is ``None``, summarizes the #1 vs #2 margin, diagnostics, and top upsets.
        """
        K = len(self.items)
        rank_of = {idx: r for r, idx in enumerate(self.order, 1)}
        intervals = self.rank_intervals() if K >= 1 else {}

        if item is None:
            upsets: list[dict[str, Any]] = []
            for d in self.dims:
                m = self.matrices[d]
                imp = self.per_dim[d].implied()
                iu, ju = np.where(np.triu(m.observed, 1))
                for i, j in zip(iu.tolist(), ju.tolist()):
                    p_obs = float(m.P[i, j])
                    p_imp = float(imp[i, j])
                    disc = abs(p_obs - p_imp)
                    if disc >= 0.15 or ((p_obs > 0.5) != (p_imp > 0.5) and abs(p_obs - 0.5) >= 0.05):
                        upsets.append({
                            "dim": d,
                            "a": self.items[i].id,
                            "b": self.items[j].id,
                            "a_rank": rank_of[i],
                            "b_rank": rank_of[j],
                            "p_observed": round(p_obs, 4),
                            "p_implied": round(p_imp, 4),
                            "discrepancy": round(disc, 4),
                        })
            upsets.sort(key=lambda u: u["discrepancy"], reverse=True)
            top2_info: dict[str, Any] | None = None
            if K >= 2:
                i0, i1 = self.order[0], self.order[1]
                p, lo, hi = self.win_prob(i0, i1, ci=True)
                direct = {
                    d: round(float(self.matrices[d].P[i0, i1]), 4)
                    for d in self.dims
                    if self.matrices[d].observed[i0, i1]
                }
                top2_info = {
                    "first": self.items[i0].id,
                    "second": self.items[i1].id,
                    "p_first_beats_second": round(float(p), 4),
                    "ci_95": [round(float(lo), 4), round(float(hi), 4)],
                    "direct_observed": direct,
                    "posterior_gap": round(float(self.fused.posterior[i0] - self.fused.posterior[i1]), 4),
                }
            return {
                "scope": "overall",
                "n_items": K,
                "abstained": self.abstained,
                "reason": self.reason,
                "top2": top2_info,
                "tiers_95": self.tiers(level=0.95),
                "diagnostics": self.diagnostics(),
                "biggest_upsets": upsets[:top_k],
            }

        idx = self._index_of(item)
        it = self.items[idx]
        pos = self.order.index(idx)
        dim_ranks = {
            d: int(np.argsort(-self.per_dim[d].posterior, kind="stable").tolist().index(idx) + 1)
            for d in self.dims
        }
        dim_post = {d: round(float(self.per_dim[d].posterior[idx]), 5) for d in self.dims}

        wins_list: list[dict[str, Any]] = []
        losses_list: list[dict[str, Any]] = []
        ties = 0
        compared_opps: set[int] = set()
        for opp in range(K):
            if opp == idx:
                continue
            obs_probs = [float(self.matrices[d].P[idx, opp]) for d in self.dims if self.matrices[d].observed[idx, opp]]
            if not obs_probs:
                continue
            compared_opps.add(opp)
            p_avg = float(np.mean(obs_probs))
            p_imp = float(self.win_prob(idx, opp))
            entry = {
                "opponent_id": self.items[opp].id,
                "opponent_rank": rank_of[opp],
                "opponent_text": self.items[opp].text.split("\n")[0][:80],
                "p_observed": round(p_avg, 4),
                "p_implied": round(p_imp, 4),
                "per_dim": {
                    d: round(float(self.matrices[d].P[idx, opp]), 4)
                    for d in self.dims
                    if self.matrices[d].observed[idx, opp]
                },
            }
            if p_avg > 0.52:
                wins_list.append(entry)
            elif p_avg < 0.48:
                losses_list.append(entry)
            else:
                ties += 1

        wins_list.sort(key=lambda e: (e["opponent_rank"], -e["p_observed"]))
        losses_list.sort(key=lambda e: (-e["opponent_rank"], e["p_observed"]))

        neighbors: dict[str, Any] = {}
        if pos > 0:
            above = self.order[pos - 1]
            p, lo, hi = self.win_prob(idx, above, ci=True)
            neighbors["above"] = {
                "id": self.items[above].id,
                "rank": pos,
                "p_beats_above": round(float(p), 4),
                "ci_95": [round(float(lo), 4), round(float(hi), 4)],
            }
        if pos + 1 < K:
            below = self.order[pos + 1]
            p, lo, hi = self.win_prob(idx, below, ci=True)
            neighbors["below"] = {
                "id": self.items[below].id,
                "rank": pos + 2,
                "p_beats_below": round(float(p), 4),
                "ci_95": [round(float(lo), 4), round(float(hi), 4)],
            }

        return {
            "scope": "item",
            "id": it.id,
            "text": it.text,
            "rank": pos + 1,
            "n_items": K,
            "posterior": round(float(self.fused.posterior[idx]), 5),
            "rank_interval_95": intervals.get(it.id),
            "per_dim_ranks": dim_ranks,
            "per_dim_posteriors": dim_post,
            "record": {
                "comparisons": len(compared_opps),
                "wins": len(wins_list),
                "losses": len(losses_list),
                "ties": ties,
            },
            "strongest_wins": wins_list[:top_k],
            "toughest_losses": losses_list[:top_k],
            "neighbors": neighbors,
        }

    def explain_text(self, item: str | int | None = None, *, top_k: int = 5) -> str:
        """Human-readable explanation rendered from :meth:`explain`."""
        info = self.explain(item, top_k=top_k)
        lines: list[str] = []
        if info["scope"] == "overall":
            lines.append(f"Ranking summary ({info['n_items']} items): {info['reason']}")
            t2 = info.get("top2")
            if t2:
                lo, hi = t2["ci_95"]
                lines.append(
                    f"  #1 ({t2['first']}) vs #2 ({t2['second']}): "
                    f"P(#1 > #2) = {t2['p_first_beats_second']:.1%} (95% CI {lo:.1%}–{hi:.1%})"
                )
            diag = info["diagnostics"]
            pb = diag["position_bias"]
            if pb["mean"] is not None:
                flip_txt = f", order-flip={pb['order_flip_rate']:.1%}" if pb.get("order_flip_rate") is not None else ""
                lines.append(f"  position bias: mean={pb['mean']:+.3f} (std={pb['std']:.3f}{flip_txt}, n={pb['n_pairs']} pairs)")
            intr = ", ".join(
                f"{d}={v:.1%}" if v is not None else f"{d}=n/a" for d, v in diag["intransitivity_rate"].items()
            )
            lines.append(f"  intransitivity: {intr}")
            if diag.get("coupling_agreement"):
                ag = ", ".join(
                    f"{d}={v:.1%}" if v is not None else f"{d}=n/a" for d, v in diag["coupling_agreement"].items()
                )
                lines.append(f"  coupling agreement: {ag}")
            if diag.get("label_mass") is not None:
                lm = float(diag["label_mass"])
                warn_s = " (low: probability mass leaking outside valid option labels)" if lm < 0.90 else ""
                lines.append(f"  label mass: {lm:.1%}{warn_s}")
            if info.get("tiers_95"):
                tier_str = " | ".join(f"T{t['tier']}: {', '.join(t['ids'][:5])}" + ("…" if len(t["ids"]) > 5 else "") for t in info["tiers_95"][:5])
                lines.append(f"  95% confidence tiers ({len(info['tiers_95'])}): {tier_str}")
            if info["biggest_upsets"]:
                lines.append("  biggest upsets (observed vs coupled):")
                for u in info["biggest_upsets"]:
                    lines.append(
                        f"    [{u['dim']}] {u['a']} (#{u['a_rank']}) vs {u['b']} (#{u['b_rank']}): "
                        f"obs={u['p_observed']:.2f} vs coupled={u['p_implied']:.2f}"
                    )
            return "\n".join(lines)

        ri = info.get("rank_interval_95") or {}
        ci_txt = f" (95% rank CI: #{ri['lo']}–#{ri['hi']}, P_best={ri['p_best']:.1%})" if ri else ""
        lines.append(f"{info['id']} — rank #{info['rank']}/{info['n_items']}, P(best)={info['posterior']:.1%}{ci_txt}")
        lines.append(f"  text: {info['text'].split(chr(10))[0][:100]}")
        if len(self.dims) > 1:
            dr = ", ".join(f"{d}=#{r}" for d, r in info["per_dim_ranks"].items())
            lines.append(f"  by question: {dr}")
        rec = info["record"]
        lines.append(
            f"  direct record: {rec['wins']}W-{rec['losses']}L-{rec['ties']}T "
            f"({rec['comparisons']} opponent{'s' if rec['comparisons'] != 1 else ''})"
        )
        nb = info["neighbors"]
        if "above" in nb:
            a = nb["above"]
            lines.append(
                f"  vs #{a['rank']} ({a['id']}): P(beats)={a['p_beats_above']:.1%} "
                f"(95% CI {a['ci_95'][0]:.1%}–{a['ci_95'][1]:.1%})"
            )
        if "below" in nb:
            b = nb["below"]
            lines.append(
                f"  vs #{b['rank']} ({b['id']}): P(beats)={b['p_beats_below']:.1%} "
                f"(95% CI {b['ci_95'][0]:.1%}–{b['ci_95'][1]:.1%})"
            )
        if info["strongest_wins"]:
            lines.append("  strongest wins:")
            for w in info["strongest_wins"]:
                lines.append(f"    beat #{w['opponent_rank']} {w['opponent_id']} (P={w['p_observed']:.2f}): {w['opponent_text']}")
        if info["toughest_losses"]:
            lines.append("  toughest losses:")
            for lo_e in info["toughest_losses"]:
                lines.append(f"    lost to #{lo_e['opponent_rank']} {lo_e['opponent_id']} (P={lo_e['p_observed']:.2f}): {lo_e['opponent_text']}")
        return "\n".join(lines)

    def compare_with(self, other: "SortResult", *, top_k: int = 5) -> dict[str, Any]:
        """Compare this ranking against another :class:`SortResult` over shared item IDs.

        Useful for evaluating two judges (e.g. Jev vs Claude), two prompts, or active vs round-robin.
        """
        idx_a = {it.id: i for i, it in enumerate(self.items)}
        idx_b = {it.id: i for i, it in enumerate(other.items)}
        shared_ids = [it.id for it in self.items if it.id in idx_b]
        n = len(shared_ids)
        if n < 2:
            return {
                "shared_items": n,
                "backend_a": self.config.get("backend"),
                "backend_b": other.config.get("backend"),
                "kendall_tau": None,
                "spearman": None,
                "rbo": None,
                "top_k": min(top_k, n),
                "top_k_overlap": None,
                "pairwise_agreement": None,
                "mean_prob_diff": None,
                "biggest_rank_shifts": [],
            }

        ls_a = np.array([float(self.fused.log_strength[idx_a[iid]]) for iid in shared_ids], dtype=float)
        ls_b = np.array([float(other.fused.log_strength[idx_b[iid]]) for iid in shared_ids], dtype=float)
        ord_a = [shared_ids[i] for i in np.argsort(-ls_a, kind="stable").tolist()]
        ord_b = [shared_ids[i] for i in np.argsort(-ls_b, kind="stable").tolist()]
        rank_a = {iid: r for r, iid in enumerate(ord_a, 1)}
        rank_b = {iid: r for r, iid in enumerate(ord_b, 1)}

        k_eff = min(max(1, int(top_k)), n)
        top_overlap = len(set(ord_a[:k_eff]) & set(ord_b[:k_eff])) / k_eff

        from .calibrate import sigmoid

        pa = sigmoid(ls_a[:, None] - ls_a[None, :])
        pb = sigmoid(ls_b[:, None] - ls_b[None, :])
        iu, ju = np.triu_indices(n, k=1)
        pa_u, pb_u = pa[iu, ju], pb[iu, ju]
        decisive = (np.abs(pa_u - 0.5) > 1e-9) & (np.abs(pb_u - 0.5) > 1e-9)
        pw_agree = float(np.mean((pa_u[decisive] > 0.5) == (pb_u[decisive] > 0.5))) if np.any(decisive) else None
        mean_diff = float(np.mean(np.abs(pa_u - pb_u)))

        shifts = [
            {
                "id": iid,
                "rank_a": rank_a[iid],
                "rank_b": rank_b[iid],
                "delta": rank_a[iid] - rank_b[iid],  # positive = ranked higher in B
                "text": self.items[idx_a[iid]].text.split("\n")[0][:80],
            }
            for iid in shared_ids
        ]
        shifts.sort(key=lambda s: (-abs(s["delta"]), min(s["rank_a"], s["rank_b"])))
        tau = kendall_tau(ls_a, ls_b)
        rho = spearman(ls_a, ls_b)
        rbo_val = rbo(ord_a, ord_b, p=0.9)
        return _sanitize_json({
            "shared_items": n,
            "backend_a": self.config.get("backend"),
            "backend_b": other.config.get("backend"),
            "kendall_tau": round(tau, 5) if math.isfinite(tau) else None,
            "spearman": round(rho, 5) if math.isfinite(rho) else None,
            "rbo": round(rbo_val, 5) if math.isfinite(rbo_val) else None,
            "top_k": k_eff,
            "top_k_overlap": round(top_overlap, 5),
            "pairwise_agreement": round(pw_agree, 5) if pw_agree is not None else None,
            "mean_prob_diff": round(mean_diff, 5),
            "biggest_rank_shifts": shifts[: max(1, int(top_k))],
        })

    def compare_text(self, other: "SortResult", *, top_k: int = 5) -> str:
        """Plain-English ranking comparison report rendered from :meth:`compare_with`."""
        c = self.compare_with(other, top_k=top_k)
        lines = [
            f"Ranking comparison ({c['shared_items']} shared items)",
            f"  A: {c['backend_a'] or 'result A'}",
            f"  B: {c['backend_b'] or 'result B'}",
        ]
        if c["kendall_tau"] is not None:
            lines.append(
                f"  Kendall tau={c['kendall_tau']:.3f}  Spearman={c['spearman']:.3f}  "
                f"RBO={c['rbo']:.3f}  top-{c['top_k']} overlap={c['top_k_overlap']:.1%}"
            )
        if c["pairwise_agreement"] is not None:
            lines.append(
                f"  pairwise agreement={c['pairwise_agreement']:.1%}  mean |ΔP|={c['mean_prob_diff']:.3f}"
            )
        if c["biggest_rank_shifts"]:
            lines.append("  biggest rank shifts (A -> B):")
            for s in c["biggest_rank_shifts"]:
                arrow = f"+{s['delta']}" if s["delta"] > 0 else str(s["delta"])
                lines.append(f"    {s['id']:<12} #{s['rank_a']:>3} -> #{s['rank_b']:<3} ({arrow:>4})  {s['text']}")
        return "\n".join(lines)

    def merge(self, other: "SortResult", *, weight: float = 1.0) -> "SortResult":
        """Pool pairwise observations from ``self`` and ``other`` into a re-coupled :class:`SortResult`.

        Items are aligned by ``id`` (taking the union of both item sets), observations
        across every shared dimension are summed with relative weight ``weight`` on
        ``other``, and the pooled matrices are freshly coupled and fused. Useful for
        combining sharded runs, multi-session rankings, or multiple judges.
        """
        if not isinstance(other, SortResult):
            raise TypeError(f"expected SortResult, got {type(other).__name__}")
        w = float(weight)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"weight must be positive and finite, got {weight!r}")
        shared_dims = [d for d in self.dims if d in other.matrices]
        if not shared_dims:
            raise ValueError(f"no shared dimensions to merge: {self.dims} vs {other.dims}")

        merged_items: list[Item] = list(self.items)
        merged_origs: list[Any] = list(self.originals) if self.originals is not None else [it.text for it in self.items]
        id_to_idx = {it.id: i for i, it in enumerate(merged_items)}
        other_origs = other.originals if other.originals is not None else [it.text for it in other.items]
        for it, orig in zip(other.items, other_origs):
            if it.id not in id_to_idx:
                id_to_idx[it.id] = len(merged_items)
                merged_items.append(it)
                merged_origs.append(orig)

        K = len(merged_items)
        other_map = [id_to_idx[it.id] for it in other.items]
        matrices: dict[str, PairwiseMatrix] = {}
        per_dim: dict[str, Coupled] = {}
        coupling_method = str(self.config.get("coupling", "auto"))
        if coupling_method not in VALID_COUPLINGS:
            coupling_method = "auto"

        for d in shared_dims:
            m = PairwiseMatrix(K)
            m_a = self.matrices[d]
            k_a = m_a.k
            m.wins[:k_a, :k_a] += m_a.wins
            m.n[:k_a, :k_a] += m_a.n

            m_b = other.matrices[d]
            idx_b = np.asarray(other_map, dtype=int)
            m.wins[np.ix_(idx_b, idx_b)] += w * m_b.wins
            m.n[np.ix_(idx_b, idx_b)] += w * m_b.n

            matrices[d] = m
            per_dim[d] = couple(m, coupling_method)

        norm = str(self.config.get("norm", "z"))
        if norm not in B.NORMALIZERS:
            norm = "z"
        use_weights = {d: self.weights[d] for d in shared_dims if d in self.weights}
        blend = B.LinearBlend(weights=use_weights if len(use_weights) == len(shared_dims) else None, norm=norm)
        fused, Z, w_arr = blend.fuse(per_dim, shared_dims)
        order = [int(i) for i in fused.order]

        tau = float(self.config.get("tau", 0.0))
        delta_explicit = self.config.get("delta_explicit")
        delta = _effective_delta(delta_explicit, K) if "delta_explicit" in self.config else float(self.config.get("delta", _effective_delta(None, K)))
        top_p = float(fused.posterior.max()) if K else 0.0
        g = B.gap(fused.posterior) if K >= 2 else 1.0
        if K == 1:
            abstained, reason = False, "single item"
        elif top_p < tau:
            abstained, reason = True, f"top posterior {top_p:.3f} < tau {tau}"
        elif g < delta:
            abstained, reason = True, f"top-2 gap {g:.3f} < delta {delta}"
        else:
            abstained, reason = False, f"accepted: top posterior {top_p:.3f}, gap {g:.3f}"

        total_pairs = K * (K - 1) // 2
        obs_any = np.zeros((K, K), dtype=bool)
        for m in matrices.values():
            obs_any |= m.observed
        n_pairs_obs = int(np.triu(obs_any, 1).sum())

        usage_keys = ("requests", "questions", "cache_hits", "input_tokens", "output_tokens", "cost_usd", "judgments")
        merged_usage: dict[str, Any] = {
            k: (self.usage.get(k, 0) or 0) + (other.usage.get(k, 0) or 0) for k in usage_keys
        }
        merged_usage["pairs"] = n_pairs_obs
        merged_usage["pairs_possible"] = total_pairs

        cfg = dict(self.config)
        if isinstance(cfg.get("dimension_specs"), list):
            shared_set = set(shared_dims)
            cfg["dimension_specs"] = [s for s in cfg["dimension_specs"] if isinstance(s, dict) and s.get("name") in shared_set]
        cfg["merged_from"] = [self.config.get("backend"), other.config.get("backend")]
        cfg["merge_weight"] = w
        cfg["stop_reason"] = f"merged ({n_pairs_obs}/{total_pairs} unique pairs observed)"

        return SortResult(
            items=merged_items,
            dims=shared_dims,
            order=order,
            fused=fused,
            per_dim=per_dim,
            matrices=matrices,
            features=Z,
            weights={d: float(x) for d, x in zip(shared_dims, w_arr)},
            abstained=abstained,
            reason=reason,
            audit=list(self.audit) + list(other.audit),
            usage=merged_usage,
            config=cfg,
            meta=[],
            originals=merged_origs,
        )

    def to_records(self, *, include_ci: bool = False, level: float = 0.95) -> list[dict[str, Any]]:
        """Tidy list-of-dicts table ordered best-first (ideal for Pandas, Polars, DuckDB, or CSV export)."""
        dim_ranks = {
            d: {int(i): r for r, i in enumerate(np.argsort(-self.per_dim[d].posterior, kind="stable"), 1)}
            for d in self.dims
        }
        intervals = self.rank_intervals(level=level) if include_ci else None
        tier_by_id: dict[str, int] = {}
        if include_ci:
            for t in self.tiers(level=level):
                for iid in t["ids"]:
                    tier_by_id[iid] = int(t["tier"])
        stderr = self.fused.stderr
        if stderr is None and include_ci and len(self.items) >= 2:
            stderr = self._bt_fallback_fused().stderr
        multi = len(self.dims) > 1
        records: list[dict[str, Any]] = []
        for rank, idx in enumerate(self.order, 1):
            it = self.items[idx]
            se_val = float(stderr[idx]) if (stderr is not None and math.isfinite(float(stderr[idx]))) else None
            rec: dict[str, Any] = {
                "rank": rank,
                "id": it.id,
                "text": it.text,
                "posterior": float(self.fused.posterior[idx]),
                "log_strength": float(self.fused.log_strength[idx]),
                "stderr": se_val,
            }
            if multi:
                for d in self.dims:
                    rec[f"{d}_posterior"] = float(self.per_dim[d].posterior[idx])
                    rec[f"{d}_rank"] = dim_ranks[d][int(idx)]
            if include_ci and intervals is not None:
                ri = intervals.get(it.id) or {}
                rec["rank_lo"] = ri.get("lo")
                rec["rank_hi"] = ri.get("hi")
                rec["p_best"] = ri.get("p_best")
                rec["tier"] = tier_by_id.get(it.id)
            records.append(rec)
        return records

    def to_dataframe(self, *, library: str = "auto", include_ci: bool = False, level: float = 0.95) -> Any:
        """Convert this ranking into a Pandas or Polars DataFrame without adding runtime dependencies.

        Parameters
        ----------
        library: ``"auto"`` (prefers Pandas if installed, else Polars), ``"pandas"``, or ``"polars"``.
        include_ci: include 95% credible rank bounds (``rank_lo``, ``rank_hi``, ``p_best``) and statistical ``tier``.
        """
        lib = library.strip().lower()
        if lib not in ("auto", "pandas", "polars"):
            raise ValueError(f"library must be 'auto', 'pandas', or 'polars', got {library!r}")
        records = self.to_records(include_ci=include_ci, level=level)
        if lib in ("auto", "pandas"):
            try:
                import pandas as pd  # type: ignore[import-not-found]

                return pd.DataFrame(records)
            except ImportError:
                if lib == "pandas":
                    raise ImportError("pandas is not installed — `pip install pandas` or pass library='polars'") from None
        try:
            import polars as pl  # type: ignore[import-not-found]

            return pl.DataFrame(records)
        except ImportError:
            raise ImportError(
                "neither pandas nor polars is installed — use result.to_records() or install pandas/polars"
            ) from None

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json({
            "ranking": self.rows(),
            "dimensions": self.dims,
            "coupling": {d: self.per_dim[d].method for d in self.dims},
            "fusion": self.fused.method,
            "blend_weights": self.weights,
            "abstained": self.abstained,
            "reason": self.reason,
            "diagnostics": self.diagnostics(),
            "meta": [m.__dict__ if hasattr(m, "__dict__") else m for m in self.meta],
            "usage": self.usage,
            "config": self.config,
            "pairwise": {d: np.where(np.isnan(self.matrices[d].P), None, np.round(self.matrices[d].P, 6)).tolist() for d in self.dims},
            "pairwise_counts": {d: np.round(self.matrices[d].n, 6).tolist() for d in self.dims},
            "fused_log_strength": [round(float(x), 6) for x in self.fused.log_strength],
            "items": [{"id": it.id, "text": it.text} for it in self.items],
            "audit": self.audit,
        })

    def to_json(self, **kw) -> str:
        kw.setdefault("allow_nan", False)
        return json.dumps(self.to_dict(), **kw)

    def save(self, path: str | Path, *, indent: int = 2) -> None:
        """Persist this :class:`SortResult` losslessly to JSON (reloadable with :meth:`load`)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SortResult":
        """Reconstruct a :class:`SortResult` losslessly from :meth:`to_dict` output."""
        items = [Item(str(it["id"]), str(it["text"])) for it in data["items"]]
        K = len(items)
        dims = list(data["dimensions"])
        coupling_map = data.get("coupling") or {}
        pw_map = data.get("pairwise") or {}
        cnt_map = data.get("pairwise_counts") or {}

        matrices: dict[str, PairwiseMatrix] = {}
        per_dim: dict[str, Coupled] = {}
        for d in dims:
            m = PairwiseMatrix(K)
            P_raw = pw_map.get(d)
            N_raw = cnt_map.get(d)
            if P_raw is not None:
                for i in range(K):
                    for j in range(i + 1, K):
                        val = P_raw[i][j]
                        if val is None:
                            continue
                        w_ij = float(N_raw[i][j]) if (N_raw is not None and N_raw[i][j] is not None) else 1.0
                        if w_ij > 0.0:
                            m.add(i, j, float(val), weight=w_ij)
            matrices[d] = m
            method = coupling_map.get(d, "bt")
            per_dim[d] = couple(m, method if method in VALID_COUPLINGS else "bt")

        weights = {d: float(v) for d, v in (data.get("blend_weights") or {}).items()}
        norm = (data.get("config") or {}).get("norm", "z")
        blend = B.LinearBlend(weights=weights or None, norm=norm if norm in B.NORMALIZERS else "z")
        fused, Z, w_arr = blend.fuse(per_dim, dims)
        if not weights:
            weights = {d: float(x) for d, x in zip(dims, w_arr)}

        id_to_idx = {it.id: i for i, it in enumerate(items)}
        ranking_rows = data.get("ranking") or []
        saved_ls = data.get("fused_log_strength")
        if saved_ls is not None and len(saved_ls) == K:
            ls = np.asarray(saved_ls, dtype=float)
            ls = ls - ls.mean()
            ex = np.exp(ls - ls.max())
            full_post = ex / ex.sum()
            fused = Coupled(
                full_post,
                str(data.get("fusion", fused.method)),
                log_strength=ls,
                stderr=fused.stderr,
                cov=fused.cov,
            )
        if ranking_rows and len(ranking_rows) == K and all(r.get("id") in id_to_idx for r in ranking_rows):
            order = [id_to_idx[r["id"]] for r in ranking_rows]
            # Fallback for older JSON files saved without fused_log_strength when meta changed posteriors.
            if saved_ls is None and data.get("meta"):
                post = np.array([float(r["fused"]) for r in ranking_rows], dtype=float)
                if post.sum() > 0:
                    full_post = np.empty(K, dtype=float)
                    for idx, val in zip(order, post):
                        full_post[idx] = val
                    full_post /= full_post.sum()
                    ls = np.log(np.maximum(full_post, 1e-12))
                    fused = Coupled(
                        full_post,
                        str(data.get("fusion", fused.method)),
                        log_strength=ls - ls.mean(),
                        stderr=fused.stderr,
                        cov=fused.cov,
                    )
        else:
            order = [int(i) for i in fused.order]

        metas = [B.MetaResult(**m) if isinstance(m, dict) and "kind" in m else m for m in (data.get("meta") or [])]
        return cls(
            items=items,
            dims=dims,
            order=order,
            fused=fused,
            per_dim=per_dim,
            matrices=matrices,
            features=Z,
            weights=weights,
            abstained=bool(data.get("abstained", False)),
            reason=str(data.get("reason", "")),
            audit=list(data.get("audit") or []),
            usage=dict(data.get("usage") or {}),
            config=dict(data.get("config") or {}),
            meta=metas,
            originals=[it.text for it in items],
        )

    @classmethod
    def load(cls, path: str | Path) -> "SortResult":
        """Load a :class:`SortResult` saved by :meth:`save`."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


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
        norm: str = "z",
        fusion: str = "linear",
        meta_top_m: int = 5,
        meta_alpha: float = 0.5,
        close_margin: float = 0.12,
        tau: float = 0.0,
        delta: float | None = None,
        refine_rounds: int = 1,
        tie_break: list[str] | None = None,
        max_round_robin: int = 12,
        eps: float = EPS,
        seed: int = 0,
        progress=None,
        on_round=None,
        on_event: Callable[[dict], None] | None = None,
    ):
        from .api import as_dimensions, as_judge

        self.backend = as_judge(backend)
        self.dimensions = as_dimensions(dimensions)
        self.objective = objective
        if coupling not in VALID_COUPLINGS:
            raise ValueError(f"unknown coupling method {coupling!r}; valid: {sorted(VALID_COUPLINGS)}")
        self.coupling = coupling
        if pair_strategy.replace("-", "_") not in ("auto",) + S.STRATEGIES:
            raise ValueError(f"unknown pair strategy {pair_strategy!r}")
        self.pair_strategy = pair_strategy.replace("-", "_")
        self.max_pairs = max_pairs
        if focus_top_k is not None and focus_top_k < 1:
            raise ValueError(f"focus_top_k must be >= 1, got {focus_top_k!r}")
        self.focus_top_k = focus_top_k
        if stop_confidence is not None and not (0.5 < float(stop_confidence) < 1.0):
            raise ValueError(f"stop_confidence must be in (0.5, 1.0), got {stop_confidence!r}")
        self.stop_confidence = float(stop_confidence) if stop_confidence is not None else None
        self.adaptive = adaptive
        self.tau_threshold = tau_threshold
        self.patience = patience
        self.batch_size = batch_size
        self.referee_candidates = referee_candidates
        self.min_pairs = min_pairs
        self.both_orders = both_orders
        if state_mode not in ("auto", "pair", "shared"):
            raise ValueError(f"unknown state_mode {state_mode!r}; use 'auto', 'pair', or 'shared'")
        self.state_mode = state_mode
        if max_shared_chars <= 0:
            raise ValueError(f"max_shared_chars must be > 0, got {max_shared_chars!r}")
        self.max_shared_chars = int(max_shared_chars)
        self.profile = profile or Profile()
        if norm not in B.NORMALIZERS:
            raise ValueError(f"unknown normalizer {norm!r}; valid: {sorted(B.NORMALIZERS)}")
        self.norm = norm
        tokens = {t.strip().lower() for t in fusion.replace(",", "+").split("+") if t.strip()}
        unknown_fusions = tokens - VALID_FUSIONS
        if unknown_fusions:
            raise ValueError(f"unknown fusion stage(s) {sorted(unknown_fusions)!r}; valid: {sorted(VALID_FUSIONS)}")
        self.fusion = tokens | {"linear"}
        self.meta_top_m = meta_top_m
        self.meta_alpha = meta_alpha
        self.close_margin = close_margin
        self.tau = float(tau)
        self.delta: float | None = float(delta) if delta is not None else None
        self.refine_rounds = refine_rounds
        self.tie_break = tie_break or [d.name for d in self.dimensions]
        self.max_round_robin = max_round_robin
        self.eps = eps
        self.seed = seed
        self.progress = progress or (lambda msg: None)
        self.on_round = on_round  # callback(pairs_used, fused Coupled) after every batch
        self.on_event = on_event  # structured observability callback(event_dict)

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
                return f"{self.objective}\n\n{d.context}" if self.objective else d.context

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

    def _fuse(self, per_dim):
        rel = {d.name: float(d.weight) for d in self.dimensions}
        has_custom_rel = len(set(rel.values())) > 1 or any(v != 1.0 for v in rel.values())
        blend = B.LinearBlend(
            weights=self.profile.blend_weights or None,
            bias=self.profile.blend_bias,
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
        prio = [d for d in self.tie_break if d in per_dim]
        keys = [tuple([-round(float(fused.posterior[i]), 9)] + [-float(per_dim[d].posterior[i]) for d in prio]) for i in range(K)]
        order = sorted(range(K), key=lambda i: keys[i])

        usage_after = self.backend.usage.as_dict()
        usage = {k: usage_after[k] - usage_before[k] for k in usage_after}
        usage["pairs"] = len(asked)
        usage["pairs_possible"] = total
        n_pair_j = sum(1 for a in audit if a.get("stage") == "pair") * (2 if self.both_orders else 1)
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
        root_backend = getattr(self.backend, "_inner", self.backend)
        if hasattr(root_backend, "disagreement_summary"):
            cfg["jury_disagreement"] = root_backend.disagreement_summary()
        lm = getattr(root_backend, "mean_label_mass", None)
        if lm is not None and math.isfinite(float(lm)):
            cfg["mean_label_mass"] = round(float(lm), 5)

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
        per_dim = self._couple_all(mats)
        fused, Z, w = self._fuse(per_dim)
        audit = [{"stage": "stop", "reason": "single item", "pairs_used": 0, "pairs_possible": 0}]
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
            strategy="fixed" if pairs is not None else self._strategy(1),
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
        k = min(max(1, self.focus_top_k or 1), K - 1)
        order = fused.order
        top_idx = order[:k]
        rest_idx = order[k:]
        ls = fused.log_strength
        diff = ls[top_idx, None] - ls[None, rest_idx]
        if fused.cov is not None and fused.cov.shape == (K, K):
            diag = np.diag(fused.cov)
            var = np.maximum(diag[top_idx, None] + diag[None, rest_idx] - 2.0 * fused.cov[np.ix_(top_idx, rest_idx)], 1e-12)
            se = np.sqrt(var)
        elif fused.stderr is not None:
            se = np.sqrt(np.maximum(fused.stderr[top_idx, None] ** 2 + fused.stderr[None, rest_idx] ** 2, 1e-12))
        else:
            return float("nan")
        z_min = float(np.min(diff / se))
        return float(NormalDist().cdf(z_min)) if math.isfinite(z_min) else float("nan")

    def _init_sort_plan(self, K: int, pairs, rng):
        strategy = "fixed" if pairs is not None else self._strategy(K)
        total = K * (K - 1) // 2
        if pairs is not None:
            norm_pairs = [(min(a, b), max(a, b)) for a, b in pairs]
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

        def _commit_chunk_size() -> int:
            if self._shared(items):
                per_pair_q = max(1, len(self.dims) * (2 if self.both_orders else 1))
                return max(1, self.backend.max_questions_per_request // per_pair_q)
            return max(1, plan["batch"])

        def run(batch_pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
            batch_pairs = [p for p in batch_pairs if p not in asked][: max(0, budget - len(asked))]
            step = _commit_chunk_size()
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
                per_dim_p = self._couple_all(mats)
                fused_p, Z_p, w_p = self._fuse(per_dim_p)
                ab_p, reas_p = self._abstain(fused_p)
                sr_p = f"budget limit reached: {exc}"
                audit.append({"stage": "stop", "reason": sr_p, "pairs_used": len(asked), "pairs_possible": total})
                exc.partial_result = self._build_result(
                    items=items, originals=originals, mats=mats, per_dim=per_dim_p, fused=fused_p, Z=Z_p, w=w_p,
                    abstained=ab_p, reason=reas_p, audit=audit, metas=[], asked=asked, total=total,
                    strategy=strategy, budget=budget, adaptive=adaptive, stop_reason=sr_p,
                    history=history, usage_before=usage_before,
                )
            raise

        if stop_reason is None:
            stop_reason = "all pairs judged" if len(asked) >= total else f"max_pairs budget ({budget}) reached"
        audit.append({"stage": "stop", "reason": stop_reason, "pairs_used": len(asked), "pairs_possible": total})
        self._emit("stop", reason=stop_reason, pairs_used=len(asked), pairs_possible=total)
        self.progress(f"stopped: {stop_reason} ({len(asked)}/{total} pairs)")

        per_dim = self._couple_all(mats)
        fused, Z, w = self._fuse(per_dim)
        metas: list = []
        fused = self._apply_meta(items, per_dim, fused, audit, metas)

        abstained, reason = self._abstain(fused)
        rounds = 0
        root_backend = getattr(self.backend, "_inner", self.backend)
        can_pair_meta = ("pairwise" in self.fusion) or (len(self.dims) > 1 and not isinstance(root_backend, FunctionJudge))
        while abstained and rounds < self.refine_rounds:
            rounds += 1
            fresh, top_n = self._fresh_refine_pairs(fused, asked, budget)
            if fresh:
                self.progress(f"abstain ({reason}); fetching {len(fresh)} more pairs among the top {top_n}")
                run(fresh)
                per_dim = self._couple_all(mats)
                fused, Z, w = self._fuse(per_dim)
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

        def _commit_chunk_size() -> int:
            if self._shared(items):
                per_pair_q = max(1, len(self.dims) * (2 if self.both_orders else 1))
                return max(1, self.backend.max_questions_per_request // per_pair_q)
            return max(1, plan["batch"])

        async def arun(batch_pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
            batch_pairs = [p for p in batch_pairs if p not in asked][: max(0, budget - len(asked))]
            step = _commit_chunk_size()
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
                per_dim_p = self._couple_all(mats)
                fused_p, Z_p, w_p = self._fuse(per_dim_p)
                ab_p, reas_p = self._abstain(fused_p)
                sr_p = f"budget limit reached: {exc}"
                audit.append({"stage": "stop", "reason": sr_p, "pairs_used": len(asked), "pairs_possible": total})
                exc.partial_result = self._build_result(
                    items=items, originals=originals, mats=mats, per_dim=per_dim_p, fused=fused_p, Z=Z_p, w=w_p,
                    abstained=ab_p, reason=reas_p, audit=audit, metas=[], asked=asked, total=total,
                    strategy=strategy, budget=budget, adaptive=adaptive, stop_reason=sr_p,
                    history=history, usage_before=usage_before,
                )
            raise

        if stop_reason is None:
            stop_reason = "all pairs judged" if len(asked) >= total else f"max_pairs budget ({budget}) reached"
        audit.append({"stage": "stop", "reason": stop_reason, "pairs_used": len(asked), "pairs_possible": total})
        self._emit("stop", reason=stop_reason, pairs_used=len(asked), pairs_possible=total)
        self.progress(f"stopped: {stop_reason} ({len(asked)}/{total} pairs)")

        per_dim = self._couple_all(mats)
        fused, Z, w = self._fuse(per_dim)
        metas: list = []
        fused = await self._aapply_meta(items, per_dim, fused, audit, metas)

        abstained, reason = self._abstain(fused)
        rounds = 0
        root_backend = getattr(self.backend, "_inner", self.backend)
        can_pair_meta = ("pairwise" in self.fusion) or (len(self.dims) > 1 and not isinstance(root_backend, FunctionJudge))
        while abstained and rounds < self.refine_rounds:
            rounds += 1
            fresh, top_n = self._fresh_refine_pairs(fused, asked, budget)
            if fresh:
                self.progress(f"abstain ({reason}); fetching {len(fresh)} more pairs among the top {top_n}")
                await arun(fresh)
                per_dim = self._couple_all(mats)
                fused, Z, w = self._fuse(per_dim)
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

        if result.dims != self.dims:
            raise ValueError(f"dimension mismatch: existing result has {result.dims}, sorter has {self.dims}")
        new_its, new_origs, _ = as_items(new_items)
        if not new_its:
            raise ValueError("new_items must not be empty")
        existing_ids = {it.id for it in result.items}
        # Re-number auto-generated itemN ids if they collide with existing items.
        import re as _re

        dedup_new: list[Item] = []
        next_num = len(result.items) + 1
        for it in new_its:
            if it.id in existing_ids:
                if _re.fullmatch(r"item\d+", it.id):
                    while f"item{next_num}" in existing_ids:
                        next_num += 1
                    it = Item(f"item{next_num}", it.text, meta=dict(it.meta))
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
        ppi = pairs_per_item if pairs_per_item is not None else min(K - 1, max(4, int(math.ceil(2.0 * math.log2(max(K, 2))))))
        max_new_pairs = M * K0 + M * (M - 1) // 2
        new_budget = min(max(1, int(ppi) * M), max_new_pairs)
        return all_items, all_originals, mats, asked, K0, K, new_budget

    def _insert_initial_pairs(self, existing_order: list[int], k0: int, k: int, budget: int) -> list[tuple[int, int]]:
        """Pair each new item against quantile anchors of the existing ranking."""
        m = k - k0
        n_anchors = min(k0, max(2, min(4, budget // max(m, 1))))
        if k0 == 1:
            anchors = [existing_order[0]]
        else:
            q_idx = np.unique(np.linspace(0, k0 - 1, n_anchors).round().astype(int))
            anchors = [int(existing_order[idx]) for idx in q_idx]
        pairs: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for ni in range(k0, k):
            for anc in anchors:
                p = (anc, ni)
                if p not in seen:
                    seen.add(p)
                    pairs.append(p)
        return pairs[:budget]

    def _insert_active_pairs(self, fused: Coupled, asked: set[tuple[int, int]], k0: int, k: int, n_pick: int) -> list[tuple[int, int]]:
        """O(M * K) D-optimal active pairs strictly touching at least one newly inserted item."""
        if n_pick <= 0 or k <= k0:
            return []
        from .calibrate import sigmoid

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
        pr = sigmoid(ls[ci] - ls[cj])
        w_edge = pr * (1.0 - pr)

        cov = getattr(fused, "cov", None)
        has_cov = cov is not None and cov.shape == (k, k) and np.all(np.isfinite(cov))
        if has_cov:
            C = np.array(cov, dtype=float, copy=True)
            diag = np.diag(C)
            var_cand = np.maximum(diag[ci] + diag[cj] - 2.0 * C[ci, cj], 0.0)
            std0 = np.sqrt(np.maximum(diag, 1e-12))
        else:
            se = np.asarray(fused.stderr, dtype=float) if fused.stderr is not None else np.ones(k, dtype=float)
            var_item = np.where(np.isfinite(se), se, 1.0) ** 2
            var_cand = var_item[ci] + var_item[cj]
            std0 = np.sqrt(np.maximum(var_item, 1e-12))

        r_pair = None
        if self.focus_top_k is not None:
            r = S._top_k_weights(ls, std0, self.focus_top_k)
            r_pair = r[ci] * r[cj]

        out: list[tuple[int, int]] = []
        chosen = np.zeros(len(cands), dtype=bool)
        for _ in range(min(int(n_pick), len(cands))):
            sc = np.log1p(w_edge * var_cand)
            if r_pair is not None:
                sc = sc * r_pair
            sc = np.where(chosen, -1.0, sc)
            best = int(np.argmax(sc))
            if sc[best] < 0.0:
                break
            chosen[best] = True
            a, b = int(ci[best]), int(cj[best])
            out.append((a, b))
            wb = float(w_edge[best])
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

        try:
            # Round 1: quantile anchor placement (chunked by batch so mid-round budget caps preserve progress)
            init_pairs = self._insert_initial_pairs(result.order, K0, K, new_budget)
            for start in range(0, len(init_pairs), batch):
                chunk = init_pairs[start : start + batch]
                self._judge(all_items, chunk, mats, audit, rng)
                asked.update(chunk)
                new_asked += len(chunk)
                self._emit("round", strategy="insert", phase="anchors", new_pairs=new_asked, pairs_used=len(asked), budget=new_budget)

            # Subsequent rounds: active D-optimal refinement strictly touching new items
            while new_asked < new_budget:
                prev_per_dim = self._couple_all_bt(mats, init=prev_per_dim, compute_cov=(K <= 128))
                fused_now = self._fuse(prev_per_dim)[0]
                nxt = self._insert_active_pairs(fused_now, asked, K0, K, min(batch, new_budget - new_asked))
                if not nxt:
                    break
                self._judge(all_items, nxt, mats, audit, rng)
                asked.update(nxt)
                new_asked += len(nxt)
                self._emit("round", strategy="insert", phase="active", new_pairs=new_asked, pairs_used=len(asked), budget=new_budget)
        except BudgetExceededError as exc:
            if new_asked > 0:
                per_dim_p = self._couple_all(mats)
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

        stop_reason = f"inserted {K - K0} item(s) with {new_asked} new pairs"
        audit.append({"stage": "stop", "reason": stop_reason, "pairs_used": len(asked), "pairs_possible": total})
        self._emit("stop", reason=stop_reason, pairs_used=len(asked), pairs_possible=total, new_pairs=new_asked)
        self.progress(stop_reason)
        per_dim = self._couple_all(mats)
        fused, Z, w = self._fuse(per_dim)
        metas: list = []
        fused = self._apply_meta(all_items, per_dim, fused, audit, metas)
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

        try:
            init_pairs = self._insert_initial_pairs(result.order, K0, K, new_budget)
            for start in range(0, len(init_pairs), batch):
                chunk = init_pairs[start : start + batch]
                await self._ajudge(all_items, chunk, mats, audit, rng)
                asked.update(chunk)
                new_asked += len(chunk)
                self._emit("round", strategy="insert", phase="anchors", new_pairs=new_asked, pairs_used=len(asked), budget=new_budget)

            while new_asked < new_budget:
                prev_per_dim = self._couple_all_bt(mats, init=prev_per_dim, compute_cov=(K <= 128))
                fused_now = self._fuse(prev_per_dim)[0]
                nxt = self._insert_active_pairs(fused_now, asked, K0, K, min(batch, new_budget - new_asked))
                if not nxt:
                    break
                await self._ajudge(all_items, nxt, mats, audit, rng)
                asked.update(nxt)
                new_asked += len(nxt)
                self._emit("round", strategy="insert", phase="active", new_pairs=new_asked, pairs_used=len(asked), budget=new_budget)
        except BudgetExceededError as exc:
            if new_asked > 0:
                per_dim_p = self._couple_all(mats)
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

        stop_reason = f"inserted {K - K0} item(s) with {new_asked} new pairs"
        audit.append({"stage": "stop", "reason": stop_reason, "pairs_used": len(asked), "pairs_possible": total})
        self._emit("stop", reason=stop_reason, pairs_used=len(asked), pairs_possible=total, new_pairs=new_asked)
        self.progress(stop_reason)
        per_dim = self._couple_all(mats)
        fused, Z, w = self._fuse(per_dim)
        metas: list = []
        fused = await self._aapply_meta(all_items, per_dim, fused, audit, metas)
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
    return k * (k - 1) // 2


def calls_estimate(k: int, n_dims: int, budget: int | None = None, both_orders: bool = True) -> int:
    pairs = budget if budget is not None else pair_count(k)
    return pairs * n_dims * (2 if both_orders else 1)


__all__ = ["Dimension", "Item", "PairSorter", "SortResult", "PAPER_DIMENSIONS", "PRESETS", "calls_estimate"]
