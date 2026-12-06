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

import numpy as np

from .pairwise import clip


def logit(p, eps: float = 1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


def sigmoid(x):
    """Overflow-safe logistic sigmoid."""
    x = np.asarray(x, dtype=float)
    pos = x >= 0
    out = np.empty_like(x, dtype=float)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out if out.ndim > 0 else float(out)


def _check_temperature(T: float) -> float:
    T = float(T)
    if not math.isfinite(T) or T <= 0.0:
        raise ValueError(f"temperature T must be finite and positive, got {T!r}")
    return T


def apply_temperature(p, T: float):
    """Temperature-scale binary probabilities."""
    T = _check_temperature(T)
    return sigmoid(logit(p) / T)


def apply_temperature_multi(p, T: float):
    """Temperature-scale a categorical distribution (last axis)."""
    T = _check_temperature(T)
    lp = np.log(np.clip(np.asarray(p, dtype=float), 1e-12, 1.0)) / T
    lp -= lp.max(axis=-1, keepdims=True)
    e = np.exp(lp)
    return e / e.sum(axis=-1, keepdims=True)


def nll(p, y) -> float:
    p = clip(np.asarray(p, dtype=float), 1e-6)
    y = np.asarray(y, dtype=float)
    if p.shape != y.shape:
        raise ValueError(f"shape mismatch: p {p.shape} vs y {y.shape}")
    if p.size == 0:
        return float("nan")
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier(p, y) -> float:
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    if p.shape != y.shape:
        raise ValueError(f"shape mismatch: p {p.shape} vs y {y.shape}")
    if p.size == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def brier_skill_score(p, y) -> float:
    """Brier skill score relative to the climatology baseline ``mean(y)``."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    if p.shape != y.shape:
        raise ValueError(f"shape mismatch: p {p.shape} vs y {y.shape}")
    if p.size == 0:
        return float("nan")
    ref = float(np.var(y))
    if ref <= 1e-15:
        return float("nan")
    return float(1.0 - np.mean((p - y) ** 2) / ref)


def fit_temperature(p, y, lo: float = 0.05, hi: float = 20.0, iters: int = 80) -> float:
    """Fit T minimizing NLL over ``[lo, hi]``.

    Minimizes the strictly convex NLL in inverse-temperature ``beta = 1 / T``
    via safeguarded Newton steps with golden-section fallback on ``log T``.
    """
    if lo <= 0 or hi <= lo:
        raise ValueError(f"require 0 < lo < hi, got lo={lo}, hi={hi}")
    p = np.asarray(p, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if p.shape != y.shape:
        raise ValueError(f"length mismatch: len(p)={len(p)} vs len(y)={len(y)}")
    valid = np.isfinite(p) & np.isfinite(y)
    p, y = p[valid], y[valid]
    if len(p) == 0:
        return 1.0
    z = logit(p)
    if np.all(np.abs(z) < 1e-12):
        return 1.0

    # Strictly convex optimization in beta = 1 / T in [1/hi, 1/lo].
    b_lo, b_hi = 1.0 / hi, 1.0 / lo
    beta = float(np.clip(1.0, b_lo, b_hi))

    def obj(b: float) -> float:
        zb = z * b
        return float(np.mean(np.logaddexp(0.0, zb) - y * zb))

    best_b, best_loss = beta, obj(beta)
    for _ in range(30):
        pr = sigmoid(z * beta)
        grad = float(np.mean((pr - y) * z))
        hess = float(np.mean(pr * (1.0 - pr) * z * z))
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
    pr = sigmoid(z * best_b)
    grad = float(np.mean((pr - y) * z))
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
    ``strategy="quantile"`` uses equal-mass adaptive bins (more robust when
    probabilities cluster near 0 and 1).
    """
    p = np.asarray(p, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if p.shape != y.shape:
        raise ValueError(f"shape mismatch: p {p.shape} vs y {y.shape}")
    valid = np.isfinite(p) & np.isfinite(y)
    p, y = p[valid], y[valid]
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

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
        splits = np.array_split(order, min(n_bins, len(p)))
        mean_pred = np.full(n_bins, np.nan)
        frac_pos = np.full(n_bins, np.nan)
        counts = np.zeros(n_bins, dtype=int)
        for b, sel in enumerate(splits):
            counts[b] = len(sel)
            if counts[b]:
                mean_pred[b] = p[sel].mean()
                frac_pos[b] = y[sel].mean()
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

    def temperature(self, dim: str) -> float:
        return float(self.temperatures.get(dim, 1.0))

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2)

    def save(self, path) -> None:
        Path(path).write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path) -> "Profile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)
