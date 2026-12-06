"""Calibration: temperature scaling, reliability diagrams and calibration metrics.

A judge that says 0.95 should be right 95% of the time. LLM judges usually are
not — they are overconfident. Temperature scaling fixes that with a single
parameter per dimension, fit on a labeled calibration split::

    p' = sigmoid( logit(p) / T )

T > 1 softens an overconfident judge, T < 1 sharpens a timid one.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields
from pathlib import Path

from typing import Any

import numpy as np

from .pairwise import clip


def logit(p, eps: float = 1e-6) -> np.ndarray:
    if isinstance(eps, bool):
        raise ValueError(f"eps must be finite and in (0, 0.5), got {eps!r}")
    e = float(eps)
    if not math.isfinite(e) or not (0.0 < e < 0.5):
        raise ValueError(f"eps must be finite and in (0, 0.5), got {eps!r}")
    p = np.clip(np.asarray(p, dtype=float), e, 1.0 - e)
    return np.log(p) - np.log1p(-p)


def sigmoid(x) -> np.ndarray | float:
    """Overflow-safe logistic sigmoid."""
    x = np.asarray(x, dtype=float)
    pos = x >= 0
    out = np.empty_like(x, dtype=float)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out if out.ndim > 0 else float(out)


def _check_temperature(T: float) -> float:
    if isinstance(T, bool):
        raise ValueError(f"temperature T must be finite and positive, got {T!r}")
    try:
        t = float(T)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"temperature T must be finite and positive, got {T!r}") from exc
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature T must be finite and positive, got {T!r}")
    return t


def apply_temperature(p, T: float) -> np.ndarray | float:
    """Temperature-scale binary probabilities."""
    T = _check_temperature(T)
    return sigmoid(logit(p) / T)


def apply_temperature_multi(p, T: float) -> np.ndarray:
    """Temperature-scale a categorical distribution (last axis)."""
    T = _check_temperature(T)
    arr = np.asarray(p, dtype=float)
    if arr.ndim == 0:
        raise ValueError("apply_temperature_multi requires at least a 1D probability array; use apply_temperature() for scalars")
    if arr.size == 0:
        return arr.copy()
    lp = np.log(np.clip(arr, 1e-12, 1.0)) / T
    lp -= lp.max(axis=-1, keepdims=True)
    e = np.exp(lp)
    return e / e.sum(axis=-1, keepdims=True)


def nll(p, y) -> float:
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    if p.shape != y.shape:
        raise ValueError(f"shape mismatch: p {p.shape} vs y {y.shape}")
    valid = np.isfinite(p) & np.isfinite(y)
    if not np.any(valid):
        return float("nan")
    pv = clip(p[valid], 1e-6)
    yv = y[valid]
    return float(-np.mean(yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv)))


def brier(p, y) -> float:
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    if p.shape != y.shape:
        raise ValueError(f"shape mismatch: p {p.shape} vs y {y.shape}")
    valid = np.isfinite(p) & np.isfinite(y)
    if not np.any(valid):
        return float("nan")
    return float(np.mean((p[valid] - y[valid]) ** 2))


def brier_skill_score(p, y) -> float:
    """Brier skill score relative to the climatology baseline ``mean(y)``."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    if p.shape != y.shape:
        raise ValueError(f"shape mismatch: p {p.shape} vs y {y.shape}")
    valid = np.isfinite(p) & np.isfinite(y)
    if not np.any(valid):
        return float("nan")
    pv, yv = p[valid], y[valid]
    ref = float(np.var(yv))
    if ref <= 1e-15:
        return float("nan")
    return float(1.0 - np.mean((pv - yv) ** 2) / ref)


def fit_temperature(p, y, lo: float = 0.05, hi: float = 20.0, iters: int = 80) -> float:
    """Fit T minimizing NLL over ``[lo, hi]``.

    Minimizes the strictly convex NLL in inverse-temperature ``beta = 1 / T``
    via safeguarded Newton steps with golden-section fallback on ``log T``.
    """
    lo_f, hi_f = float(lo), float(hi)
    if isinstance(lo, bool) or isinstance(hi, bool) or not (math.isfinite(lo_f) and math.isfinite(hi_f) and 0.0 < lo_f < hi_f):
        raise ValueError(f"require finite 0 < lo < hi, got lo={lo!r}, hi={hi!r}")
    if isinstance(iters, (bool, float)) or int(iters) < 1:
        raise ValueError(f"iters must be an integer >= 1, got {iters!r}")
    lo, hi, iters = lo_f, hi_f, int(iters)
    p_arr = np.asarray(p, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if p_arr.shape != y_arr.shape:
        raise ValueError(f"shape mismatch: p {p_arr.shape} vs y {y_arr.shape}")
    p = p_arr.ravel()
    y = y_arr.ravel()
    valid = np.isfinite(p) & np.isfinite(y)
    p, y = p[valid], y[valid]
    if len(p) == 0:
        return 1.0
    if np.any((y < 0.0) | (y > 1.0)):
        raise ValueError("fit_temperature targets y must lie in [0, 1]")
    z = logit(p)
    if np.all(np.abs(z) < 1e-12):
        return 1.0

    # Strictly convex optimization in beta = 1 / T in [1/hi, 1/lo].
    b_lo, b_hi = 1.0 / hi, 1.0 / lo
    beta = float(np.clip(1.0, b_lo, b_hi))

    def obj(b: float) -> float:
        zb = z * b
        # Cancellation-free logistic loss: exact down to ~1e-308 even when |zb| > 37.
        return float(np.mean(np.log1p(np.exp(-np.abs(zb))) + np.where(zb >= 0.0, (1.0 - y) * zb, -y * zb)))

    best_b, best_loss = beta, obj(beta)
    for _ in range(30):
        zb = z * beta
        e = np.exp(-np.abs(zb))
        inv = 1.0 / (1.0 + e)
        # Cancellation-free (sigmoid(zb) - y) and overflow-free sigmoid(zb) * sigmoid(-zb).
        pr_minus_y = np.where(zb >= 0.0, (1.0 - y) - y * e, (1.0 - y) * e - y) * inv
        grad = float(np.mean(pr_minus_y * z))
        hess = float(np.mean((e * inv * inv) * z * z))
        if hess < 1e-15:
            break
        # Check boundary optimality
        if (beta <= b_lo + 1e-12 and grad >= 0.0) or (beta >= b_hi - 1e-12 and grad <= 0.0):
            break
        step = grad / hess
        cand = float(np.clip(beta - step, b_lo, b_hi))
        # Armijo backtracking inside the bracket
        t = 1.0
        cur_loss = obj(beta)
        while t > 1e-8:
            c = float(np.clip(beta - t * step, b_lo, b_hi))
            c_loss = obj(c)
            if c_loss <= cur_loss - 1e-4 * grad * (beta - c) + 1e-15:
                cand = c
                cur_loss = c_loss
                break
            t *= 0.5
        if cur_loss < best_loss:
            best_b, best_loss = cand, cur_loss
        if abs(cand - beta) < 1e-10 * max(1.0, beta):
            beta = cand
            break
        beta = cand

    # Check endpoints too in case curvature vanished near boundary.
    for edge in (b_lo, b_hi):
        el = obj(edge)
        if el < best_loss:
            best_b, best_loss = edge, el

    # Fallback polish with golden section only if gradient is still non-negligible in interior.
    zb = z * best_b
    e = np.exp(-np.abs(zb))
    inv = 1.0 / (1.0 + e)
    grad = float(np.mean(np.where(zb >= 0.0, (1.0 - y) - y * e, (1.0 - y) * e - y) * inv * z))
    if b_lo + 1e-9 < best_b < b_hi - 1e-9 and abs(grad) > 1e-6:
        a, b = math.log(lo), math.log(hi)
        g = (math.sqrt(5) - 1) / 2
        c, d = b - g * (b - a), a + g * (b - a)
        fc, fd = obj(math.exp(-c)), obj(math.exp(-d))
        for _ in range(iters):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - g * (b - a)
                fc = obj(math.exp(-c))
            else:
                a, c, fc = c, d, fd
                d = a + g * (b - a)
                fd = obj(math.exp(-d))
        gs_b = math.exp(-(a + b) / 2)
        if obj(gs_b) < best_loss:
            best_b = gs_b

    return float(np.clip(1.0 / best_b, lo, hi))


@dataclass
class Reliability:
    """Reliability-diagram data."""

    bin_edges: np.ndarray
    mean_pred: np.ndarray  # mean predicted P per bin (NaN if empty)
    frac_pos: np.ndarray  # empirical frequency per bin (NaN if empty)
    counts: np.ndarray
    ece: float


def reliability(p, y, n_bins: int = 10, strategy: str = "uniform") -> Reliability:
    """Reliability bins + ECE (count-weighted |acc - conf|).

    ``strategy="uniform"`` uses equal-width bins in ``[0, 1]``;
    ``strategy="quantile"`` uses equal-mass adaptive bins with tie-averaged
    outcomes across identical probabilities so results are permutation-invariant.
    """
    p_arr = np.asarray(p, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if p_arr.shape != y_arr.shape:
        raise ValueError(f"shape mismatch: p {p_arr.shape} vs y {y_arr.shape}")
    p = p_arr.ravel()
    y = y_arr.ravel()
    valid = np.isfinite(p) & np.isfinite(y)
    p, y = p[valid], y[valid]
    if isinstance(n_bins, (bool, float)) or int(n_bins) < 1:
        raise ValueError(f"n_bins must be an integer >= 1, got {n_bins!r}")
    n_bins = int(n_bins)

    if not isinstance(strategy, str):
        raise ValueError(f"unknown binning strategy {strategy!r}; use 'uniform' or 'quantile'")
    strategy = strategy.strip().lower()
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        if len(p) == 0:
            edges = np.linspace(0.0, 1.0, n_bins + 1)
        else:
            edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
            edges[0], edges[-1] = 0.0, 1.0
    else:
        raise ValueError(f"unknown binning strategy {strategy!r}; use 'uniform' or 'quantile'")

    if strategy == "quantile" and len(p) > 0:
        order = np.argsort(p, kind="stable")
        p_s = p[order]
        y_s = y[order].astype(float, copy=True)
        # Average outcomes across tied probabilities so quantile ECE is strictly permutation-invariant.
        n_pts = len(p_s)
        i = 0
        while i < n_pts:
            j = i
            while j + 1 < n_pts and p_s[j + 1] == p_s[i]:
                j += 1
            if j > i:
                y_s[i : j + 1] = float(np.mean(y_s[i : j + 1]))
            i = j + 1
        splits = np.array_split(np.arange(n_pts), min(n_bins, n_pts))
        mean_pred = np.full(n_bins, np.nan)
        frac_pos = np.full(n_bins, np.nan)
        counts = np.zeros(n_bins, dtype=int)
        for b, sel in enumerate(splits):
            counts[b] = len(sel)
            if counts[b]:
                mean_pred[b] = p_s[sel].mean()
                frac_pos[b] = y_s[sel].mean()
    else:
        idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
        mean_pred = np.full(n_bins, np.nan)
        frac_pos = np.full(n_bins, np.nan)
        counts = np.zeros(n_bins, dtype=int)
        for b in range(n_bins):
            sel = idx == b
            counts[b] = int(sel.sum())
            if counts[b]:
                mean_pred[b] = p[sel].mean()
                frac_pos[b] = y[sel].mean()

    nz = counts > 0
    ece_val = float(np.sum(counts[nz] * np.abs(frac_pos[nz] - mean_pred[nz])) / max(len(p), 1)) if len(p) else float("nan")
    return Reliability(edges, mean_pred, frac_pos, counts, ece_val)


def ece(p, y, n_bins: int = 10) -> float:
    return reliability(p, y, n_bins, strategy="uniform").ece


def adaptive_ece(p, y, n_bins: int = 10) -> float:
    """Equal-mass (quantile-binned) Expected Calibration Error."""
    return reliability(p, y, n_bins, strategy="quantile").ece


@dataclass
class Profile:
    """A saved calibration profile: per-dimension temperatures + blend weights.

    Produced by ``pairsort calibrate`` and consumed by ``pairsort sort --profile``.
    """

    temperatures: dict = field(default_factory=dict)
    blend_weights: dict = field(default_factory=dict)
    blend_bias: float = 0.0
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.temperatures, dict):
            raise ValueError("profile 'temperatures' must be a JSON object")
        for dim, val in list(self.temperatures.items()):
            self.temperatures[dim] = _check_temperature(val)
        if not isinstance(self.blend_weights, dict):
            raise ValueError("profile 'blend_weights' must be a JSON object")
        for dim, val in list(self.blend_weights.items()):
            if isinstance(val, bool):
                raise ValueError(f"profile blend_weight for {dim!r} must be finite, got {val!r}")
            try:
                w = float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"profile blend_weight for {dim!r} must be finite, got {val!r}") from exc
            if not math.isfinite(w):
                raise ValueError(f"profile blend_weight for {dim!r} must be finite, got {val!r}")
            self.blend_weights[dim] = w
        if isinstance(self.blend_bias, bool):
            raise ValueError(f"profile 'blend_bias' must be finite, got {self.blend_bias!r}")
        try:
            bias = float(self.blend_bias)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"profile 'blend_bias' must be finite, got {self.blend_bias!r}") from exc
        if not math.isfinite(bias):
            raise ValueError(f"profile 'blend_bias' must be finite, got {self.blend_bias!r}")
        self.blend_bias = bias
        if not isinstance(self.meta, dict):
            raise ValueError("profile 'meta' must be a JSON object")

    def temperature(self, dim: str) -> float:
        return float(self.temperatures.get(dim, 1.0))

    def to_json(self) -> str:
        from .sorter import _sanitize_json

        return json.dumps(_sanitize_json(self.__dict__), indent=2, allow_nan=False)

    def save(self, path) -> None:
        from .result import _atomic_write_text

        _atomic_write_text(Path(path), self.to_json() + "\n")

    @classmethod
    def load(cls, path) -> "Profile":
        p = Path(path)
        try:
            raw = p.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{p}: not valid UTF-8 ({exc.reason})") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}: invalid JSON ({exc.msg})") from exc
        if not isinstance(data, dict):
            raise ValueError(f"profile JSON must be an object, got {type(data).__name__}")
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known and v is not None}
        return cls(**filtered)


def calibrate_profile(
    result,
    labels_by_dim: dict[str, Any],
    overall=None,
    *,
    cv_folds: int = 2,
    seed: int = 0,
    meta: dict | None = None,
) -> tuple[Profile, dict[str, Any]]:
    """Fit per-dimension temperatures & blend weights with honest out-of-fold CV diagnostics.

    Parameters
    ----------
    result: a :class:`~pairsort.sorter.SortResult` (typically from a round-robin run).
    labels_by_dim: mapping ``{dim_name: array_of_K_truth_values}`` (NaNs allowed).
    overall: optional array of K overall ground-truth values for fitting Option-A blend weights.
    cv_folds: item-level folds for out-of-fold ECE / NLL / Brier reporting (default 2).

    Returns ``(Profile, report)``.
    """
    from .blend import LinearBlend
    from .couple import couple
    from .pairwise import PairwiseMatrix
    from .result import SortResult

    if isinstance(cv_folds, (bool, float)) or int(cv_folds) < 1:
        raise ValueError(f"cv_folds must be an integer >= 1, got {cv_folds!r}")
    if isinstance(seed, (bool, float)) or int(seed) < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    if not isinstance(result, SortResult):
        raise TypeError(f"expected SortResult, got {type(result).__name__}")
    if not isinstance(labels_by_dim, dict):
        raise TypeError(f"labels_by_dim must be a dict, got {type(labels_by_dim).__name__}")
    K = len(result.items)
    idx_map = {it.id: n for n, it in enumerate(result.items)}
    rng = np.random.default_rng(int(seed))
    n_folds = 1 if (int(cv_folds) == 1 or K < 4) else min(int(cv_folds), K)
    fold_of = np.zeros(K, dtype=int)
    if n_folds > 1:
        perm = rng.permutation(K)
        for rank_pos, item_idx in enumerate(perm):
            fold_of[item_idx] = rank_pos % n_folds

    prof = Profile(meta=dict(meta or {"k": K, "backend": result.config.get("backend")}))
    report: dict[str, Any] = {"cv_folds": n_folds, "per_dim": {}, "blend_weights": {}}
    coupled = {}

    def _to_label_array(raw, *, name: str = "labels") -> np.ndarray:
        if raw is None:
            return np.full(K, np.nan, dtype=float)
        if isinstance(raw, (str, bytes)):
            raise ValueError(f"{name} must be a 1D sequence or dict, got {type(raw).__name__}")
        if isinstance(raw, dict):
            arr = np.full(K, np.nan, dtype=float)
            for item_id, val in raw.items():
                if item_id in idx_map and val is not None and not isinstance(val, bool):
                    if isinstance(val, str) and not val.strip():
                        continue
                    try:
                        fv = float(val)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fv):
                        arr[idx_map[item_id]] = fv
            return arr
        raw_arr = np.asarray(raw, dtype=object)
        if raw_arr.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {raw_arr.shape}")
        if len(raw_arr) != K:
            raise ValueError(f"{name} length {len(raw_arr)} does not match number of items {K}")
        vals: list[float] = []
        for v in raw_arr.tolist():
            if isinstance(v, (bool, np.bool_)):
                raise ValueError(f"{name} must be numeric, not booleans")
            if v is None or (isinstance(v, str) and not v.strip()):
                vals.append(float("nan"))
            else:
                try:
                    fv = float(v)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{name} contains non-numeric value {v!r}") from exc
                vals.append(fv if math.isfinite(fv) else float("nan"))
        return np.array(vals, dtype=float)

    for d in result.dims:
        # Prefer raw symmetrized probabilities from audit log, falling back to matrix P.
        recs: list[tuple[int, int, float]] = []
        for a in result.audit:
            if (
                isinstance(a, dict)
                and a.get("stage") == "pair"
                and a.get("dim") == d
                and a.get("a") in idx_map
                and a.get("b") in idx_map
                and a.get("p_sym") is not None
                and not isinstance(a.get("p_sym"), bool)
            ):
                ia, ib = idx_map[a["a"]], idx_map[a["b"]]
                if ia == ib:
                    continue
                try:
                    ps = float(a["p_sym"])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(ps) and 0.0 <= ps <= 1.0:
                    recs.append((ia, ib, ps))
        if not recs:
            m_orig = result.matrices[d]
            iu, ju = np.where(np.triu(m_orig.n > 0, 1))
            for i, j in zip(iu.tolist(), ju.tolist()):
                recs.append((i, j, float(m_orig.wins[i, j] / m_orig.n[i, j])))

        t = _to_label_array(labels_by_dim.get(d), name=f"labels[{d!r}]")
        raw_valid = [(i, j, p) for i, j, p in recs if np.isfinite(t[i]) and np.isfinite(t[j]) and t[i] != t[j]]
        # Alternate pair orientation so class balance is ~50/50 even when input items are pre-sorted.
        valid_recs = [
            (j, i, 1.0 - p) if (idx % 2) else (i, j, p)
            for idx, (i, j, p) in enumerate(raw_valid)
        ]
        p_all = np.array([p for _, _, p in valid_recs], dtype=float)
        y_all = np.array([float(t[i] > t[j]) for i, j, _ in valid_recs], dtype=float)
        T_all = fit_temperature(p_all, y_all)
        prof.temperatures[d] = T_all

        # Out-of-fold calibrated predictions (items split into disjoint folds so no pair leaks).
        if n_folds > 1 and len(valid_recs) > 0:
            fold_T: dict[int, float] = {}
            for f in range(n_folds):
                tr = [(i, j, p) for i, j, p in valid_recs if fold_of[i] != f and fold_of[j] != f]
                fold_T[f] = fit_temperature([p for _, _, p in tr], [float(t[i] > t[j]) for i, j, _ in tr]) if tr else T_all
            p_cv = np.array(
                [
                    float(
                        apply_temperature(
                            p,
                            fold_T[int(fold_of[i])]
                            if fold_of[i] == fold_of[j]
                            else math.sqrt(fold_T[int(fold_of[i])] * fold_T[int(fold_of[j])]),
                        )
                    )
                    for i, j, p in valid_recs
                ],
                dtype=float,
            )
        else:
            p_cv = np.asarray(apply_temperature(p_all, T_all), dtype=float) if len(p_all) else np.empty(0, dtype=float)

        report["per_dim"][d] = {
            "T": T_all,
            "n_pairs": len(valid_recs),
            "raw": {
                "ece": ece(p_all, y_all) if len(p_all) else float("nan"),
                "adaptive_ece": adaptive_ece(p_all, y_all) if len(p_all) else float("nan"),
                "nll": nll(p_all, y_all) if len(p_all) else float("nan"),
                "brier": brier(p_all, y_all) if len(p_all) else float("nan"),
            },
            "calibrated_cv": {
                "ece": ece(p_cv, y_all) if len(p_cv) else float("nan"),
                "adaptive_ece": adaptive_ece(p_cv, y_all) if len(p_cv) else float("nan"),
                "nll": nll(p_cv, y_all) if len(p_cv) else float("nan"),
                "brier": brier(p_cv, y_all) if len(p_cv) else float("nan"),
            },
        }

        m_cal = PairwiseMatrix(K)
        for i, j, p_sym in recs:
            m_cal.add(i, j, float(apply_temperature(p_sym, T_all)))
        coupled[d] = couple(m_cal, "bt")

    if overall is not None:
        ov = _to_label_array(overall, name="overall")
        if int(np.isfinite(ov).sum()) >= 2:
            norm = str(result.config.get("norm", "z"))
            from .blend import NORMALIZERS

            if norm not in NORMALIZERS:
                norm = "z"
            blend = LinearBlend(norm=norm).fit_pairwise(coupled, list(result.dims), ov)
            prof.blend_weights = blend.weights or {}
            prof.meta["norm"] = norm
            report["blend_weights"] = dict(prof.blend_weights)
    return prof, report
