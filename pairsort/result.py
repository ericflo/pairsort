"""Data types and post-hoc analytics for pairwise ranking (:class:`SortResult`, :class:`Item`, :class:`Dimension`)."""

from __future__ import annotations

import json
import math
import os
import uuid
from dataclasses import dataclass, field, fields
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

from . import blend as B
from .couple import Coupled, bradley_terry, couple
from .metrics import kendall_tau, rbo, spearman
from .pairwise import PairwiseMatrix, position_bias


def _atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via a unique sibling temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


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

    def __post_init__(self) -> None:
        if isinstance(self.weight, bool):
            raise ValueError(f"Dimension {self.name!r} weight must be finite, got {self.weight!r}")
        try:
            w = float(self.weight)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Dimension {self.name!r} weight must be finite, got {self.weight!r}") from exc
        if not math.isfinite(w):
            raise ValueError(f"Dimension {self.name!r} weight must be finite, got {self.weight!r}")
        self.weight = w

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


def _config_prior(cfg: Any) -> float | None:
    """Extract an explicit non-negative finite ``prior`` from a SortResult config dict, if present."""
    if not isinstance(cfg, dict):
        return None
    raw = cfg.get("prior")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def _preview_line(text: str, limit: int | None = None) -> str:
    """Return the first non-empty line stripped of CR/LF control characters."""
    cleaned = str(text).replace("\r\n", "\n").replace("\r", "\n")
    line = ""
    for part in cleaned.split("\n"):
        if part.strip():
            line = part
            break
    return line[:limit] if limit is not None else line


def _safe_num(val: Any, default: float = 0.0) -> float:
    """Coerce a JSON-loaded numeric value to a finite float, ignoring booleans and invalid types."""
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


_SAFE_SCALAR_TYPES = (float, int, type(None))


def _contains_bool(obj: Any) -> bool:
    t = type(obj)
    if t in _SAFE_SCALAR_TYPES:
        return False
    if t is bool or isinstance(obj, np.bool_):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_ or (obj.dtype == object and any(_contains_bool(x) for x in obj.flat))
    if isinstance(obj, (list, tuple)):
        return any(_contains_bool(x) for x in obj)
    return False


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
        if isinstance(k, (bool, float)):
            raise ValueError(f"k must be an integer >= 0, got {k!r}")
        ki = int(k)
        if ki < 0:
            raise ValueError(f"k must be >= 0, got {k!r}")
        return self.sorted[:ki]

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

    _RESERVED_ROW_KEYS = frozenset({"rank", "id", "fused", "ranks"})

    def rows(self) -> list[dict]:
        ranks = {d: {int(i): r for r, i in enumerate(self.per_dim[d].order, 1)} for d in self.dims}
        dim_keys: list[tuple[str, str]] = []
        used: set[str] = set(self._RESERVED_ROW_KEYS)
        for d in self.dims:
            k = d
            if k in used:
                k = f"dim_{d}"
                n = 2
                while k in used:
                    k = f"dim_{d}_{n}"
                    n += 1
            used.add(k)
            dim_keys.append((d, k))
        out = []
        for rank, i in enumerate(self.order, 1):
            row: dict[str, Any] = {"rank": rank, "id": self.items[i].id, "fused": float(self.fused.posterior[i])}
            for d, k in dim_keys:
                row[k] = float(self.per_dim[d].posterior[i])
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
            if not isinstance(row, dict):
                continue
            raw_ab, raw_ba = row.get("q_ab"), row.get("q_ba")
            if (
                row.get("stage") == "pair"
                and raw_ab is not None
                and raw_ba is not None
                and not isinstance(raw_ab, bool)
                and not isinstance(raw_ba, bool)
            ):
                try:
                    q_ab, q_ba = float(raw_ab), float(raw_ba)
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(q_ab) and math.isfinite(q_ba) and 0.0 <= q_ab <= 1.0 and 0.0 <= q_ba <= 1.0):
                    continue
                b = float(position_bias(q_ab, q_ba))
                if math.isfinite(b):
                    # q_ab = P(first shown wins | A first), q_ba = P(first shown wins | B first).
                    # Both > 0.5 or both < 0.5 means swapping option order flipped which item won!
                    flipped = (q_ab > 0.5 and q_ba > 0.5) or (q_ab < 0.5 and q_ba < 0.5)
                    all_bias.append(b)
                    all_flips.append(flipped)
                    dim_k = row.get("dim")
                    if dim_k in per_dim_bias:
                        per_dim_bias[dim_k].append(b)
                        per_dim_flips[dim_k].append(flipped)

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

        from .calibrate import sigmoid

        intrans = {}
        comps = {}
        rmse = {}
        agreement = {}
        for d in self.dims:
            m = self.matrices[d]
            intrans[d] = _finite_or_none(m.intransitivity_rate())
            comps[d] = m.connected_components()
            iu, ju = np.where(np.triu(m.n > 0, 1))
            if iu.size > 0:
                ls_d = self.per_dim[d].log_strength
                p_obs = m.wins[iu, ju] / m.n[iu, ju]
                p_imp = sigmoid(ls_d[iu] - ls_d[ju])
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
        raw_lm = self.config.get("mean_label_mass")
        if raw_lm is not None and not isinstance(raw_lm, bool):
            try:
                lm_f = float(raw_lm)
            except (TypeError, ValueError):
                lm_f = float("nan")
            if math.isfinite(lm_f):
                out["label_mass"] = lm_f
        return out

    def table(self, width: int | None = None, top: int | None = None) -> str:
        """The ranking as a table: P(best) overall, each question's own rank when there are several, then the item."""
        import re as _re
        import shutil

        rows = self.rows()
        if top is not None:
            if isinstance(top, (bool, float)) or int(top) < 0:
                raise ValueError(f"top must be an integer >= 0, got {top!r}")
            rows = rows[: int(top)]
        if width is not None:
            if isinstance(width, (bool, float)) or int(width) < 4:
                raise ValueError(f"width must be an integer >= 4, got {width!r}")
            width = int(width)
        show_id = not all(_re.fullmatch(r"(item|idx)?\d+", r["id"]) for r in rows)
        multi = len(self.dims) > 1
        idw = min(max((len(r["id"]) for r in rows), default=2), 14)
        cols = [f"{'#':>3}"] + ([f"{'id':<{idw}}"] if show_id else []) + [f"{'P(best)':>7}"]
        if multi:
            shares = self.shares()
            even = max(shares.values()) - min(shares.values()) < 0.02
            labels = {}
            for d in self.dims:
                neg = self.weights.get(d, 0.0) < 0
                sign = "-" if neg else ""
                if even:
                    labels[d] = f"{sign}{d[:11 if neg else 12]}"
                else:
                    labels[d] = f"{d[:8 if neg else 9]} {sign}{round(100 * shares[d])}%"
            cols += [f"{labels[d]:>{max(len(labels[d]), 4)}}" for d in self.dims]
        head = "  ".join(cols) + "  item"
        if width is None:
            width = max(24, shutil.get_terminal_size((100, 20)).columns - len(head) + 4)
        lines = [head, "-" * min(len(head) + width - 4, 120)]
        for r in rows:
            text = _preview_line(self.items[self.order[r["rank"] - 1]].text)
            text = text if len(text) <= width else text[: width - 1].rstrip() + "…"
            cells = [f"{r['rank']:>3}"] + ([f"{r['id'][:idw]:<{idw}}"] if show_id else []) + [f"{r['fused']:>7.1%}"]
            if multi:
                cells += [f"{'#' + str(r['ranks'][d]):>{max(len(labels[d]), 4)}}" for d in self.dims]
            lines.append("  ".join(cells) + "  " + text)
        return "\n".join(lines)

    def markdown(self, top: int | None = None) -> str:
        """Render the ranking as a GitHub-Flavored Markdown table."""
        import re as _re

        def _md_esc(s: str) -> str:
            return s.replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()

        rows = self.rows()
        if top is not None:
            if isinstance(top, (bool, float)) or int(top) < 0:
                raise ValueError(f"top must be an integer >= 0, got {top!r}")
            rows = rows[: int(top)]
        show_id = not all(_re.fullmatch(r"(item|idx)?\d+", r["id"]) for r in rows)
        multi = len(self.dims) > 1
        headers = ["#"] + (["id"] if show_id else []) + ["P(best)"]
        if multi:
            shares = self.shares()
            even = max(shares.values()) - min(shares.values()) < 0.02
            for d in self.dims:
                neg = self.weights.get(d, 0.0) < 0
                sign = "-" if neg else ""
                lbl = f"{sign}{d}" if even else f"{d} ({sign}{round(100 * shares[d])}%)"
                headers.append(_md_esc(lbl))
        headers.append("item")
        aligns = ["---:"] + ([":---"] if show_id else []) + ["---:"] + (["---:"] * len(self.dims) if multi else []) + [":---"]
        lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(aligns) + " |"]
        for r in rows:
            text = _md_esc(self.items[self.order[r["rank"] - 1]].text)
            cells = [str(r["rank"])] + ([_md_esc(r["id"])] if show_id else []) + [f"{r['fused']:.1%}"]
            if multi:
                cells += [f"#{r['ranks'][d]}" for d in self.dims]
            cells.append(text)
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def _index_of(self, item_ref: str | int) -> int:
        if isinstance(item_ref, bool):
            raise TypeError(f"item reference must be an item id string or integer index, got {item_ref!r}")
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
            cfg_prior = _config_prior(self.config)
            prior_kw = {"prior": cfg_prior} if cfg_prior is not None else {}
            bt_dims = {d: bradley_terry(self.matrices[d], compute_cov=(K <= 256), **prior_kw) for d in self.dims}
            raw_norm = self.config.get("norm", "z")
            norm = raw_norm.strip().lower() if isinstance(raw_norm, str) else "z"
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
        if not isinstance(ci, bool):
            raise ValueError(f"ci must be a boolean, got {ci!r}")
        if not ci:
            return p
        if isinstance(level, bool) or not (0.0 < level < 1.0):
            raise ValueError(f"level must be in (0, 1), got {level!r}")
        se = self.fused.pair_stderr(ia, ib)
        if math.isnan(se):
            se = self._bt_fallback_fused().pair_stderr(ia, ib)
        if not math.isfinite(se):
            return p, 0.0, 1.0
        z = NormalDist().inv_cdf(0.5 + level / 2.0)
        return p, float(sigmoid(diff - z * se)), float(sigmoid(diff + z * se))

    def rank_intervals(self, *, level: float = 0.95, n_samples: int = 2000, seed: int = 0) -> dict[str, dict[str, float | int]]:
        """Bayesian credible rank intervals and epistemic ``p_best`` via correlated Laplace posterior sampling.

        Draws ``theta ~ N(log_strength, cov)`` capturing inter-item correlations
        and returns ``{item_id: {"rank": int, "lo": int, "hi": int, "p_best": float}}``
        ordered best-first (ranks are 1-based).
        """
        if isinstance(level, bool) or not (0.0 < level < 1.0):
            raise ValueError(f"level must be in (0, 1), got {level!r}")
        if isinstance(n_samples, (bool, float)) or int(n_samples) < 1:
            raise ValueError(f"n_samples must be an integer >= 1, got {n_samples!r}")
        if isinstance(seed, (bool, float)) or int(seed) < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
        n_samples = int(n_samples)
        seed = int(seed)
        K = len(self.items)
        if K == 0:
            return {}
        if K == 1:
            return {self.items[0].id: {"rank": 1, "lo": 1, "hi": 1, "p_best": 1.0}}

        fused = self.fused
        cov = fused.cov
        stderr = fused.stderr
        bt_fused: Coupled | None = None
        if cov is None and stderr is None:
            bt_fused = self._bt_fallback_fused()
            cov, stderr = bt_fused.cov, bt_fused.stderr

        comp_ids = getattr(fused, "component_ids", None)
        if comp_ids is None and bt_fused is not None:
            comp_ids = getattr(bt_fused, "component_ids", None)

        rng = np.random.default_rng(seed)
        mu = np.asarray(fused.log_strength, dtype=float)
        fin_mu = mu[np.isfinite(mu)]
        mu_span = float(np.ptp(fin_mu)) if fin_mu.size >= 2 else 0.0
        if cov is not None and cov.shape == (K, K) and np.all(np.isfinite(cov)):
            cov_use = np.array(cov, dtype=float, copy=True)
            unobs = (
                ~np.isfinite(np.asarray(stderr, dtype=float))
                if stderr is not None and len(stderr) == K
                else np.zeros(K, dtype=bool)
            )
            fin_diag = np.diag(cov_use)[~unobs] if np.any(~unobs) else np.empty(0, dtype=float)
            fin_diag = fin_diag[np.isfinite(fin_diag)]
            base_var = float(np.max(fin_diag)) if fin_diag.size else 1.0
            lift_sd = max(5.0, 5.0 * mu_span, math.sqrt(10.0 * max(base_var, 1.0)))
            if np.any(unobs):
                idx_u = np.flatnonzero(unobs)
                cov_use[idx_u, :] = 0.0
                cov_use[:, idx_u] = 0.0
                cov_use[idx_u, idx_u] = lift_sd * lift_sd
            cov_sym = 0.5 * (cov_use + cov_use.T)
            # Ranking is invariant to a shared scalar shift c*1, so adding (lam/K)*11^T lifts
            # the centered translation nullspace to make Cholesky exact on pairwise differences
            # while running ~100x faster than eigh; fall back to eigh if still rank-deficient.
            lam = max(float(np.trace(cov_sym)) / K, 1e-6)
            try:
                L = np.linalg.cholesky(cov_sym + (lam / K))
            except np.linalg.LinAlgError:
                eigvals, eigvecs = np.linalg.eigh(cov_sym)
                L = eigvecs * np.sqrt(np.maximum(eigvals, 0.0))[None, :]
            samples = mu[None, :] + rng.standard_normal((n_samples, K)) @ L.T
            if comp_ids is not None and len(comp_ids) == K:
                uniq_c, inv_c = np.unique(comp_ids, return_inverse=True)
                if len(uniq_c) > 1:
                    # Apply independent per-component gauge shifts AFTER Cholesky so intra-component
                    # covariance blocks never lose conditioning and wide intra-component spreads
                    # cannot bias cross-component p_best.
                    samples = samples + rng.standard_normal((n_samples, len(uniq_c)))[:, inv_c] * lift_sd
        else:
            sd = np.where(np.isfinite(stderr), stderr, 5.0) if stderr is not None else np.full(K, 0.5)
            samples = mu[None, :] + rng.standard_normal((n_samples, K)) * sd[None, :]
            if comp_ids is not None and len(comp_ids) == K:
                uniq_c, inv_c = np.unique(comp_ids, return_inverse=True)
                if len(uniq_c) > 1:
                    comp_sd = max(5.0, 5.0 * mu_span, 3.0 * float(np.max(sd)))
                    samples = samples + rng.standard_normal((n_samples, len(uniq_c)))[:, inv_c] * comp_sd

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
        if isinstance(level, bool) or not (0.0 < level < 1.0):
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
        if isinstance(top_k, (bool, float)):
            raise ValueError(f"top_k must be an integer >= 0, got {top_k!r}")
        top_k = int(top_k)
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k!r}")
        K = len(self.items)
        rank_of = {idx: r for r, idx in enumerate(self.order, 1)}

        if item is None:
            from .calibrate import sigmoid

            upsets: list[dict[str, Any]] = []
            for d in self.dims:
                m = self.matrices[d]
                iu, ju = np.where(np.triu(m.n > 0, 1))
                if iu.size == 0:
                    continue
                ls_d = self.per_dim[d].log_strength
                p_obs_arr = m.wins[iu, ju] / m.n[iu, ju]
                p_imp_arr = sigmoid(ls_d[iu] - ls_d[ju])
                disc_arr = np.abs(p_obs_arr - p_imp_arr)
                mask = (disc_arr >= 0.15) | (((p_obs_arr > 0.5) != (p_imp_arr > 0.5)) & (np.abs(p_obs_arr - 0.5) >= 0.05))
                for idx_hit in np.flatnonzero(mask).tolist():
                    i = int(iu[idx_hit])
                    j = int(ju[idx_hit])
                    upsets.append({
                        "dim": d,
                        "a": self.items[i].id,
                        "b": self.items[j].id,
                        "a_rank": rank_of[i],
                        "b_rank": rank_of[j],
                        "p_observed": round(float(p_obs_arr[idx_hit]), 4),
                        "p_implied": round(float(p_imp_arr[idx_hit]), 4),
                        "discrepancy": round(float(disc_arr[idx_hit]), 4),
                    })
            upsets.sort(key=lambda u: u["discrepancy"], reverse=True)
            top2_info: dict[str, Any] | None = None
            if K >= 2:
                i0, i1 = self.order[0], self.order[1]
                p, lo, hi = self.win_prob(i0, i1, ci=True)
                direct = {
                    d: round(float(self.matrices[d].wins[i0, i1] / self.matrices[d].n[i0, i1]), 4)
                    for d in self.dims
                    if self.matrices[d].n[i0, i1] > 0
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
        intervals = self.rank_intervals() if K >= 1 else {}
        it = self.items[idx]
        pos = self.order.index(idx)
        dim_ranks = {
            d: int(self.per_dim[d].ranks[idx]) + 1
            for d in self.dims
        }
        dim_post = {d: round(float(self.per_dim[d].posterior[idx]), 5) for d in self.dims}

        wins_list: list[dict[str, Any]] = []
        losses_list: list[dict[str, Any]] = []
        ties = 0
        compared_opps: set[int] = set()
        obs_opps = sorted(
            {
                int(o)
                for d in self.dims
                for o in np.flatnonzero(self.matrices[d].n[idx] > 0)
                if int(o) != idx
            }
        )
        for opp in obs_opps:
            obs_dims = [d for d in self.dims if self.matrices[d].n[idx, opp] > 0]
            if not obs_dims:
                continue
            compared_opps.add(opp)
            aligned_probs: list[float] = []
            dim_weights: list[float] = []
            per_dim_raw: dict[str, float] = {}
            for d in obs_dims:
                m_d = self.matrices[d]
                p_raw = float(m_d.wins[idx, opp] / m_d.n[idx, opp])
                per_dim_raw[d] = round(p_raw, 4)
                w_d = float(self.weights.get(d, 1.0))
                aligned_probs.append(1.0 - p_raw if w_d < 0 else p_raw)
                dim_weights.append(abs(w_d))
            w_sum = sum(dim_weights)
            if w_sum > 0.0:
                p_avg = float(sum(p * w for p, w in zip(aligned_probs, dim_weights)) / w_sum)
            else:
                p_avg = float(np.mean(aligned_probs))
            p_imp = float(self.win_prob(idx, opp))
            entry = {
                "opponent_id": self.items[opp].id,
                "opponent_rank": rank_of[opp],
                "opponent_text": _preview_line(self.items[opp].text, 80),
                "p_observed": round(p_avg, 4),
                "p_implied": round(p_imp, 4),
                "per_dim": per_dim_raw,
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
        lines.append(f"  text: {_preview_line(info['text'], 100)}")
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
        if not isinstance(other, SortResult):
            raise TypeError(f"expected SortResult, got {type(other).__name__}")
        if isinstance(top_k, (bool, float)):
            raise ValueError(f"top_k must be an integer >= 1, got {top_k!r}")
        tk = int(top_k)
        if tk < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k!r}")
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
                "top_k": min(tk, n),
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

        if n <= 512:
            pa = sigmoid(ls_a[:, None] - ls_a[None, :])
            pb = sigmoid(ls_b[:, None] - ls_b[None, :])
            iu, ju = np.triu_indices(n, k=1)
            pa_u, pb_u = pa[iu, ju], pb[iu, ju]
            decisive = (np.abs(pa_u - 0.5) > 1e-9) & (np.abs(pb_u - 0.5) > 1e-9)
            pw_agree = float(np.mean((pa_u[decisive] > 0.5) == (pb_u[decisive] > 0.5))) if np.any(decisive) else None
            mean_diff = float(np.mean(np.abs(pa_u - pb_u)))
        else:
            # Exact block-tiled upper-triangle reduction avoids allocating O(n^2) temporary matrices.
            block = 256
            agree_hits = 0
            decisive_n = 0
            abs_diff_sum = 0.0
            total_pairs = n * (n - 1) // 2
            for i0 in range(0, n, block):
                i1 = min(i0 + block, n)
                bi = i1 - i0
                if bi > 1:
                    da = sigmoid(ls_a[i0:i1, None] - ls_a[None, i0:i1])
                    db = sigmoid(ls_b[i0:i1, None] - ls_b[None, i0:i1])
                    ti, tj = np.triu_indices(bi, k=1)
                    pa_t, pb_t = da[ti, tj], db[ti, tj]
                    dec = (np.abs(pa_t - 0.5) > 1e-9) & (np.abs(pb_t - 0.5) > 1e-9)
                    decisive_n += int(dec.sum())
                    if np.any(dec):
                        agree_hits += int(((pa_t[dec] > 0.5) == (pb_t[dec] > 0.5)).sum())
                    abs_diff_sum += float(np.abs(pa_t - pb_t).sum())
                if i1 < n:
                    pa_s = sigmoid(ls_a[i0:i1, None] - ls_a[None, i1:])
                    pb_s = sigmoid(ls_b[i0:i1, None] - ls_b[None, i1:])
                    dec = (np.abs(pa_s - 0.5) > 1e-9) & (np.abs(pb_s - 0.5) > 1e-9)
                    decisive_n += int(dec.sum())
                    if np.any(dec):
                        agree_hits += int(((pa_s[dec] > 0.5) == (pb_s[dec] > 0.5)).sum())
                    abs_diff_sum += float(np.abs(pa_s - pb_s).sum())
            pw_agree = float(agree_hits / decisive_n) if decisive_n > 0 else None
            mean_diff = float(abs_diff_sum / total_pairs)

        shifts = [
            {
                "id": iid,
                "rank_a": rank_a[iid],
                "rank_b": rank_b[iid],
                "delta": rank_a[iid] - rank_b[iid],  # positive = ranked higher in B
                "text": _preview_line(self.items[idx_a[iid]].text, 80),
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
        stat_parts: list[str] = []
        if c["kendall_tau"] is not None:
            stat_parts.append(f"Kendall tau={c['kendall_tau']:.3f}")
        if c["spearman"] is not None:
            stat_parts.append(f"Spearman={c['spearman']:.3f}")
        if c["rbo"] is not None:
            stat_parts.append(f"RBO={c['rbo']:.3f}")
        if c["top_k_overlap"] is not None:
            stat_parts.append(f"top-{c['top_k']} overlap={c['top_k_overlap']:.1%}")
        if stat_parts:
            lines.append("  " + "  ".join(stat_parts))
        pw_parts: list[str] = []
        if c["pairwise_agreement"] is not None:
            pw_parts.append(f"pairwise agreement={c['pairwise_agreement']:.1%}")
        if c["mean_prob_diff"] is not None:
            pw_parts.append(f"mean |ΔP|={c['mean_prob_diff']:.3f}")
        if pw_parts:
            lines.append("  " + "  ".join(pw_parts))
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
        if isinstance(weight, bool):
            raise ValueError(f"weight must be positive and finite, got {weight!r}")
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
        cfg_in = self.config if isinstance(self.config, dict) else {}
        other_cfg = other.config if isinstance(other.config, dict) else {}
        raw_cm = cfg_in.get("coupling")
        coupling_method = raw_cm.strip().lower() if isinstance(raw_cm, str) else "auto"
        if coupling_method not in VALID_COUPLINGS:
            coupling_method = "auto"
        cfg_prior = _config_prior(cfg_in)
        prior_kw = {"prior": cfg_prior} if cfg_prior is not None else {}

        for d in shared_dims:
            m = PairwiseMatrix(K)
            m_a = self.matrices[d]
            k_a = m_a.k
            if k_a > 0:
                m.wins[:k_a, :k_a] += m_a.wins
                m.n[:k_a, :k_a] += m_a.n

            m_b = other.matrices[d]
            if m_b.k > 0:
                idx_b = np.asarray(other_map, dtype=int)
                m.wins[np.ix_(idx_b, idx_b)] += w * m_b.wins
                m.n[np.ix_(idx_b, idx_b)] += w * m_b.n

            matrices[d] = m
            eff_coupling = "bt" if (coupling_method == "pkpd" and not m.complete) else coupling_method
            if K == 0:
                per_dim[d] = Coupled(np.empty(0, dtype=float), eff_coupling, log_strength=np.empty(0, dtype=float))
            else:
                per_dim[d] = couple(m, eff_coupling, **prior_kw)

        raw_norm = cfg_in.get("norm")
        norm = raw_norm.strip().lower() if isinstance(raw_norm, str) else "z"
        if norm not in B.NORMALIZERS:
            norm = "z"
        use_weights = {d: self.weights[d] for d in shared_dims if d in self.weights}
        if K == 0:
            Z = np.empty((0, len(shared_dims)), dtype=float)
            w_arr = np.array(
                [float(use_weights.get(d, 1.0 / len(shared_dims))) for d in shared_dims], dtype=float
            )
            fused = Coupled(np.empty(0, dtype=float), "linear", log_strength=np.empty(0, dtype=float))
        else:
            blend = B.LinearBlend(weights=use_weights if len(use_weights) == len(shared_dims) else None, norm=norm)
            fused, Z, w_arr = blend.fuse(per_dim, shared_dims)
        order = [int(i) for i in fused.order]

        tau = _safe_num(cfg_in.get("tau"), 0.0)
        delta_explicit = cfg_in.get("delta_explicit")
        raw_delta = cfg_in.get("delta")
        if "delta_explicit" in cfg_in:
            de_val = None if (delta_explicit is None or isinstance(delta_explicit, bool)) else _safe_num(delta_explicit, -1.0)
            delta = _effective_delta(de_val if (de_val is not None and de_val >= 0.0) else None, K)
        else:
            rd_val = None if (raw_delta is None or isinstance(raw_delta, bool)) else _safe_num(raw_delta, -1.0)
            delta = _effective_delta(None, K) if (rd_val is None or rd_val < 0.0) else rd_val
        top_p = float(fused.posterior.max()) if K else 0.0
        g = B.gap(fused.posterior) if K >= 2 else 1.0
        if K == 0:
            abstained, reason = False, "empty"
        elif K == 1:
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

        int_usage_keys = ("requests", "questions", "cache_hits", "input_tokens", "output_tokens", "judgments")
        u_self = self.usage if isinstance(self.usage, dict) else {}
        u_other = other.usage if isinstance(other.usage, dict) else {}
        merged_usage: dict[str, Any] = {
            k: int(_safe_num(u_self.get(k), 0.0)) + int(_safe_num(u_other.get(k), 0.0)) for k in int_usage_keys
        }
        merged_usage["cost_usd"] = _safe_num(u_self.get("cost_usd"), 0.0) + _safe_num(u_other.get("cost_usd"), 0.0)
        merged_usage["pairs"] = n_pairs_obs
        merged_usage["pairs_possible"] = total_pairs

        cfg = dict(cfg_in)
        if isinstance(cfg.get("dimension_specs"), list):
            shared_set = set(shared_dims)
            cfg["dimension_specs"] = [s for s in cfg["dimension_specs"] if isinstance(s, dict) and s.get("name") in shared_set]
        cfg["delta"] = delta
        cfg["fusion"] = "linear"
        cfg["merged_from"] = [cfg_in.get("backend"), other_cfg.get("backend")]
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
        if not isinstance(include_ci, bool):
            raise ValueError(f"include_ci must be a boolean, got {include_ci!r}")
        if isinstance(level, bool) or not (0.0 < level < 1.0):
            raise ValueError(f"level must be in (0, 1), got {level!r}")
        dim_ranks = {
            d: {int(i): r for r, i in enumerate(self.per_dim[d].order, 1)}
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
        if not isinstance(library, str):
            raise ValueError(f"library must be 'auto', 'pandas', or 'polars', got {library!r}")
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

    def to_dict(self, *, compact: bool | None = None) -> dict[str, Any]:
        """Serialize this ranking to a strict RFC-8259 JSON-compatible dictionary.

        When ``compact`` is ``None`` (default), slates with ``K <= 128`` emit dense
        ``pairwise`` / ``pairwise_counts`` matrices for compatibility while larger slates
        automatically emit lossless sparse ``pairwise_edges`` (``[[i, j, p, n], ...]``)
        to avoid multi-megabyte ``null``-padded arrays. Pass ``compact=True`` or
        ``compact=False`` to force either representation.
        """
        if compact is not None and not isinstance(compact, bool):
            raise ValueError(f"compact must be a boolean or None, got {compact!r}")
        use_compact = (len(self.items) > 128) if compact is None else compact
        out = _sanitize_json({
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
            "fused_log_strength": [round(float(x), 6) for x in self.fused.log_strength],
            "items": [{"id": it.id, "text": it.text} for it in self.items],
            "audit": self.audit,
        })
        if use_compact:
            edges: dict[str, list[list[int | float]]] = {}
            for d in self.dims:
                m = self.matrices[d]
                iu, ju = np.where(np.triu(m.n > 0, 1))
                if iu.size:
                    p_vals = np.round(m.wins[iu, ju] / m.n[iu, ju], 6)
                    n_vals = np.round(m.n[iu, ju], 6)
                    edges[d] = [
                        [int(i), int(j), float(p), float(cnt)]
                        for i, j, p, cnt in zip(iu.tolist(), ju.tolist(), p_vals.tolist(), n_vals.tolist())
                    ]
                else:
                    edges[d] = []
            out["pairwise_edges"] = edges
        else:
            out["pairwise"] = {
                d: np.where(np.isfinite(self.matrices[d].P), np.round(self.matrices[d].P, 6), None).tolist()
                for d in self.dims
            }
            out["pairwise_counts"] = {
                d: np.where(np.isfinite(self.matrices[d].n), np.round(self.matrices[d].n, 6), 0.0).tolist()
                for d in self.dims
            }
        return out

    def to_json(self, *, compact: bool | None = None, **kw) -> str:
        kw.setdefault("allow_nan", False)
        return json.dumps(self.to_dict(compact=compact), **kw)

    def save(self, path: str | Path, *, indent: int = 2, compact: bool | None = None) -> None:
        """Persist this :class:`SortResult` losslessly to JSON (reloadable with :meth:`load`)."""
        payload = self.to_json(compact=compact, indent=indent) + "\n"
        _atomic_write_text(Path(path), payload)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SortResult":
        """Reconstruct a :class:`SortResult` losslessly from :meth:`to_dict` output."""
        if not isinstance(data, dict):
            raise ValueError(f"SortResult data must be a JSON object, got {type(data).__name__}")
        raw_items = data.get("items")
        raw_dims = data.get("dimensions")
        if not isinstance(raw_items, list) or not isinstance(raw_dims, list):
            raise ValueError("SortResult JSON must contain 'items' and 'dimensions' lists")
        items: list[Item] = []
        seen_ids: set[str] = set()
        for idx, it in enumerate(raw_items):
            if not isinstance(it, dict) or "id" not in it or "text" not in it:
                raise ValueError(f"items[{idx}] must be a JSON object with 'id' and 'text' fields")
            raw_id = it["id"]
            if isinstance(raw_id, bool) or not isinstance(raw_id, (str, int, np.integer)):
                raise ValueError(f"items[{idx}]['id'] must be a non-empty string or integer, got {raw_id!r}")
            iid = str(raw_id)
            if not iid.strip():
                raise ValueError(f"items[{idx}]['id'] must be non-empty")
            raw_text = it["text"]
            if raw_text is None or isinstance(raw_text, (bool, dict, list)):
                raise ValueError(f"items[{idx}]['text'] must be a string, got {type(raw_text).__name__}")
            if iid in seen_ids:
                raise ValueError(f"duplicate item id {iid!r} in SortResult JSON")
            seen_ids.add(iid)
            items.append(Item(iid, str(raw_text)))
        K = len(items)
        dims: list[str] = []
        for idx_d, d in enumerate(raw_dims):
            if not isinstance(d, str) or not d.strip():
                raise ValueError(f"dimensions[{idx_d}] must be a non-empty string, got {d!r}")
            dims.append(d)
        if not dims:
            raise ValueError("SortResult JSON 'dimensions' must be non-empty")
        if len(set(dims)) != len(dims):
            raise ValueError("duplicate dimension names in SortResult JSON")
        def _opt_dict(key: str) -> dict[str, Any]:
            val = data.get(key)
            if val is None:
                return {}
            if not isinstance(val, dict):
                raise ValueError(f"SortResult JSON {key!r} must be an object, got {type(val).__name__}")
            return val

        def _opt_list(key: str) -> list[Any]:
            val = data.get(key)
            if val is None:
                return []
            if not isinstance(val, list):
                raise ValueError(f"SortResult JSON {key!r} must be a list, got {type(val).__name__}")
            return val

        coupling_map = _opt_dict("coupling")
        pw_map = _opt_dict("pairwise")
        cnt_map = _opt_dict("pairwise_counts")
        edges_map = _opt_dict("pairwise_edges")
        raw_bw = _opt_dict("blend_weights")
        cfg_map = _opt_dict("config")
        usage_map = _opt_dict("usage")
        ranking_rows = _opt_list("ranking")
        audit_rows = _opt_list("audit")
        raw_meta = _opt_list("meta")

        cfg_prior = _config_prior(cfg_map)
        prior_kw = {"prior": cfg_prior} if cfg_prior is not None else {}

        matrices: dict[str, PairwiseMatrix] = {}
        per_dim: dict[str, Coupled] = {}
        for d in dims:
            m = PairwiseMatrix(K)
            P_raw = pw_map.get(d)
            N_raw = cnt_map.get(d)
            if P_raw is not None:
                if _contains_bool(P_raw):
                    raise ValueError(f"pairwise matrix for {d!r} must contain numbers or null, not booleans")
                if K == 0 and isinstance(P_raw, list) and len(P_raw) == 0:
                    P_arr = np.empty((0, 0), dtype=float)
                else:
                    try:
                        P_arr = np.array(P_raw, dtype=float)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"pairwise matrix for {d!r} must be a {K}x{K} numeric array") from exc
                if P_arr.shape != (K, K):
                    raise ValueError(f"pairwise matrix for {d!r} has shape {P_arr.shape}, expected ({K}, {K})")
                if N_raw is not None:
                    if _contains_bool(N_raw):
                        raise ValueError(f"pairwise_counts for {d!r} must contain numbers, not booleans")
                    if K == 0 and isinstance(N_raw, list) and len(N_raw) == 0:
                        N_arr = np.empty((0, 0), dtype=float)
                    else:
                        try:
                            N_arr = np.array(N_raw, dtype=float)
                        except (TypeError, ValueError) as exc:
                            raise ValueError(f"pairwise_counts for {d!r} must be a {K}x{K} numeric array") from exc
                    if N_arr.shape != (K, K):
                        raise ValueError(f"pairwise_counts for {d!r} has shape {N_arr.shape}, expected ({K}, {K})")
                    if np.any(np.isinf(N_arr)) or np.any(N_arr < 0.0):
                        raise ValueError(f"pairwise_counts for {d!r} must be finite and >= 0")
                    N_arr = np.where(np.isfinite(N_arr) & (N_arr > 0.0), N_arr, 0.0)
                else:
                    N_arr = np.ones((K, K), dtype=float)
                iu, ju = np.triu_indices(K, k=1)
                p_u = P_arr[iu, ju]
                w_u = N_arr[iu, ju]
                obs = np.isfinite(p_u) & (w_u > 0.0)
                if np.any(obs):
                    oi, oj = iu[obs], ju[obs]
                    pv = p_u[obs]
                    wv = w_u[obs]
                    if np.any((pv < 0.0) | (pv > 1.0)):
                        raise ValueError(f"pairwise probabilities for {d!r} must lie in [0, 1]")
                    m.wins[oi, oj] = wv * pv
                    m.wins[oj, oi] = wv * (1.0 - pv)
                    m.n[oi, oj] = wv
                    m.n[oj, oi] = wv
            elif edges_map.get(d) is not None:
                raw_edges = edges_map[d]
                if not isinstance(raw_edges, list):
                    raise ValueError(f"pairwise_edges for {d!r} must be a list of [i, j, p, n] entries")
                for e_idx, edge in enumerate(raw_edges):
                    if not isinstance(edge, (list, tuple)) or len(edge) not in (3, 4):
                        raise ValueError(f"pairwise_edges[{d!r}][{e_idx}] must be [i, j, p] or [i, j, p, n]")
                    raw_i, raw_j, raw_p = edge[0], edge[1], edge[2]
                    raw_n = edge[3] if len(edge) == 4 else 1.0
                    if isinstance(raw_i, (bool, float)) or isinstance(raw_j, (bool, float)):
                        raise ValueError(f"pairwise_edges[{d!r}][{e_idx}] indices must be integers")
                    try:
                        ei, ej = int(raw_i), int(raw_j)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"pairwise_edges[{d!r}][{e_idx}] indices must be integers") from exc
                    if not (0 <= ei < K and 0 <= ej < K) or ei == ej:
                        raise ValueError(f"pairwise_edges[{d!r}][{e_idx}] pair ({ei}, {ej}) out of range for K={K}")
                    if isinstance(raw_p, (bool, np.bool_)) or isinstance(raw_n, (bool, np.bool_)):
                        raise ValueError(f"pairwise_edges[{d!r}][{e_idx}] probabilities and counts must be numbers, not booleans")
                    try:
                        pv, wv = float(raw_p), float(raw_n)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"pairwise_edges[{d!r}][{e_idx}] probability and count must be numeric") from exc
                    if not math.isfinite(pv) or pv < 0.0 or pv > 1.0:
                        raise ValueError(f"pairwise probabilities for {d!r} must lie in [0, 1]")
                    if not math.isfinite(wv) or wv < 0.0:
                        raise ValueError(f"pairwise_counts for {d!r} must be finite and >= 0")
                    if wv > 0.0:
                        m.wins[ei, ej] += wv * pv
                        m.wins[ej, ei] += wv * (1.0 - pv)
                        m.n[ei, ej] += wv
                        m.n[ej, ei] += wv
            matrices[d] = m
            method = coupling_map.get(d, "bt")
            norm_method = method.strip().lower() if isinstance(method, str) else "bt"
            eff_method = norm_method if norm_method in VALID_COUPLINGS else "bt"
            if eff_method == "pkpd" and not m.complete:
                eff_method = "bt"
            if K == 0:
                per_dim[d] = Coupled(np.empty(0, dtype=float), eff_method, log_strength=np.empty(0, dtype=float))
            else:
                per_dim[d] = couple(m, eff_method, **prior_kw)

        weights: dict[str, float] = {}
        for d, v in raw_bw.items():
            if isinstance(v, bool):
                raise ValueError(f"blend_weights[{d!r}] must be a finite number, got {v!r}")
            try:
                fv = float(v)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"blend_weights[{d!r}] must be a finite number, got {v!r}") from exc
            if not math.isfinite(fv):
                raise ValueError(f"blend_weights[{d!r}] must be a finite number, got {v!r}")
            weights[str(d)] = fv
        raw_norm = cfg_map.get("norm", "z")
        norm = raw_norm.strip().lower() if isinstance(raw_norm, str) else "z"
        if K == 0:
            Z = np.empty((0, len(dims)), dtype=float)
            w_arr = np.array([weights.get(d, 1.0 / len(dims)) for d in dims], dtype=float)
            fused = Coupled(np.empty(0, dtype=float), str(data.get("fusion", "linear")), log_strength=np.empty(0, dtype=float))
        else:
            blend = B.LinearBlend(weights=weights or None, norm=norm if norm in B.NORMALIZERS else "z")
            fused, Z, w_arr = blend.fuse(per_dim, dims)
        if not weights:
            weights = {d: float(x) for d, x in zip(dims, w_arr)}

        meta_fields = {f.name for f in fields(B.MetaResult)}
        metas: list[Any] = []
        meta_pairs: list[tuple[int, int]] = []
        for m in raw_meta:
            if isinstance(m, dict) and isinstance(m.get("kind"), str):
                kw_m = {k: v for k, v in m.items() if k in meta_fields}
                for list_field in ("candidates", "probs", "raw"):
                    if list_field in kw_m and not isinstance(kw_m[list_field], list):
                        kw_m[list_field] = []
                if "changed" in kw_m:
                    kw_m["changed"] = bool(kw_m["changed"])
                m_obj = B.MetaResult(**kw_m)
                metas.append(m_obj)
            elif isinstance(m, B.MetaResult):
                m_obj = m
                metas.append(m_obj)
            else:
                continue
            if m_obj.kind == "pairwise-meta":
                for pair in m_obj.candidates:
                    if (
                        isinstance(pair, (list, tuple))
                        and len(pair) == 2
                        and not isinstance(pair[0], (bool, float))
                        and not isinstance(pair[1], (bool, float))
                    ):
                        try:
                            pa, pb = int(pair[0]), int(pair[1])
                        except (TypeError, ValueError):
                            continue
                        if 0 <= pa < K and 0 <= pb < K and pa != pb:
                            meta_pairs.append((pa, pb))
            elif m_obj.kind == "meta" and len(m_obj.candidates) >= 2:
                valid_c = []
                for c_idx in m_obj.candidates:
                    if not isinstance(c_idx, (bool, float)):
                        try:
                            ci = int(c_idx)
                        except (TypeError, ValueError):
                            continue
                        if 0 <= ci < K:
                            valid_c.append(ci)
                if len(valid_c) >= 2:
                    meta_pairs.extend((valid_c[0], o) for o in valid_c[1:])

        fused_cids = B._merge_component_ids(fused.component_ids, meta_pairs) if meta_pairs else fused.component_ids
        if fused_cids is not fused.component_ids:
            fused = Coupled(
                fused.posterior,
                fused.method,
                log_strength=fused.log_strength,
                stderr=fused.stderr,
                cov=fused.cov,
                component_ids=fused_cids,
            )

        id_to_idx = {it.id: i for i, it in enumerate(items)}
        saved_ls = data.get("fused_log_strength")
        if saved_ls is not None:
            if not isinstance(saved_ls, list) or len(saved_ls) != K:
                raise ValueError(f"fused_log_strength must be a list of length {K}")
            if any(isinstance(x, bool) for x in saved_ls):
                raise ValueError("fused_log_strength entries must be finite numbers, not booleans")
            try:
                ls = np.asarray(saved_ls, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError("fused_log_strength entries must be finite numbers") from exc
            if ls.ndim != 1 or not np.all(np.isfinite(ls)):
                raise ValueError("fused_log_strength entries must be finite numbers")
            if K > 0:
                ls = ls - ls.mean()
                ex = np.exp(ls - ls.max())
                full_post = ex / ex.sum()
            else:
                full_post = np.empty(0, dtype=float)
            fused = Coupled(
                full_post,
                str(data.get("fusion", fused.method)),
                log_strength=ls,
                stderr=fused.stderr,
                cov=fused.cov,
                component_ids=fused.component_ids,
            )
        valid_ranking = (
            len(ranking_rows) == K
            and all(isinstance(r, dict) and r.get("id") in id_to_idx for r in ranking_rows)
            and len({r["id"] for r in ranking_rows}) == K
        )
        if valid_ranking and K > 0:
            order = [id_to_idx[r["id"]] for r in ranking_rows]
            # Fallback for older JSON files saved without fused_log_strength when meta changed posteriors.
            if saved_ls is None and raw_meta:
                try:
                    post = np.array([float(r["fused"]) for r in ranking_rows], dtype=float)
                except (KeyError, TypeError, ValueError):
                    post = np.empty(0, dtype=float)
                if len(post) == K and np.all(np.isfinite(post)) and np.all(post >= 0.0) and float(post.sum()) > 0.0:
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
                        component_ids=fused.component_ids,
                    )
        else:
            order = [int(i) for i in fused.order]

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
            audit=list(audit_rows),
            usage=dict(usage_map),
            config=dict(cfg_map),
            meta=metas,
            originals=[it.text for it in items],
        )

    @classmethod
    def load(cls, path: str | Path) -> "SortResult":
        """Load a :class:`SortResult` saved by :meth:`save`."""
        p = Path(path)
        try:
            raw = p.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{p}: not valid UTF-8 ({exc.reason})") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}: invalid JSON ({exc.msg})") from exc
        return cls.from_dict(data)

__all__ = [
    "VALID_FUSIONS",
    "VALID_COUPLINGS",
    "Dimension",
    "Item",
    "PAPER_DIMENSIONS",
    "PRESETS",
    "SortResult",
    "_sanitize_json",
    "_effective_delta",
]
