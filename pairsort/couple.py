"""Coupling pairwise posteriors into global posteriors.

Couplers:

* :func:`pkpd` — Price, Knerr, Personnaz & Dreyfus (NeurIPS 1994), Eq. 7::

      P_i = 1 / ( sum_{j != i} 1 / P_ij  -  (K - 2) )

  Exact when the pairwise posteriors are consistent
  (``P_ij = P_i / (P_i + P_j)``), needs every pair, best for small K with a
  calibrated judge.

* :func:`bradley_terry` — ``P(i beats j) = s_i / (s_i + s_j)`` fit by
  safeguarded damped Newton–Raphson with a matrix-free ``O(K + |E|)``
  sparse-edge Jacobi-PCG solver across all K, returning the full Laplace
  covariance matrix ``cov`` and standard errors ``stderr``. Handles missing
  pairs, repeated and hard votes, and intransitive cycles gracefully. The
  default for large K, sparse schedules, or hard votes.

* :func:`wlw` — Wu, Lin & Weng (JMLR 2004, Eq. 14) linear-system pairwise
  coupling. Exact on consistent matrices, handles sparse graphs, and never
  produces negative posteriors on inconsistent cycles.

All couplers return a :class:`Coupled` whose ``posterior`` sums to one and
whose ``implied(i, j)`` gives the coupled pairwise probability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

from .calibrate import sigmoid
from .pairwise import EPS, PairwiseMatrix, clip


@dataclass
class Coupled:
    """Global posteriors from one coupling run."""

    posterior: np.ndarray  # P_i, sums to 1
    method: str
    log_strength: np.ndarray = field(default=None)  # centred log P_i (BT log-scale)
    stderr: np.ndarray | None = None  # std. error of centred log_strength
    iterations: int = 0
    cov: np.ndarray | None = field(default=None, repr=False)  # Laplace covariance of centred log_strength
    component_ids: np.ndarray | None = field(default=None, repr=False, compare=False)  # set on disconnected prior=0 fits

    def __post_init__(self):
        self.posterior = np.asarray(self.posterior, dtype=float)
        if self.posterior.ndim != 1:
            raise ValueError(f"posterior must be 1D, got shape {self.posterior.shape}")
        if self.log_strength is None:
            if len(self.posterior) == 0:
                self.log_strength = np.empty(0, dtype=float)
            else:
                ls = np.log(np.maximum(self.posterior, 1e-300))
                self.log_strength = ls - ls.mean()
        else:
            self.log_strength = np.asarray(self.log_strength, dtype=float)
            if self.log_strength.ndim != 1 or len(self.log_strength) != len(self.posterior):
                raise ValueError(
                    f"log_strength shape {self.log_strength.shape} must match posterior shape {self.posterior.shape}"
                )
        k = len(self.posterior)
        if self.cov is not None:
            self.cov = np.asarray(self.cov, dtype=float)
            if self.cov.shape != (k, k):
                raise ValueError(f"cov shape {self.cov.shape} must match ({k}, {k})")
            if self.stderr is None:
                self.stderr = np.sqrt(np.maximum(np.diag(self.cov), 0.0))
        if self.stderr is not None:
            self.stderr = np.asarray(self.stderr, dtype=float)
            if self.stderr.shape != (k,):
                raise ValueError(f"stderr shape {self.stderr.shape} must match ({k},)")
        if self.component_ids is not None:
            self.component_ids = np.asarray(self.component_ids, dtype=int)
            if self.component_ids.shape != (k,):
                raise ValueError(f"component_ids shape {self.component_ids.shape} must match ({k},)")

    @property
    def order(self) -> np.ndarray:
        """Indices sorted best-first (in log-strength space to avoid softmax-underflow ties)."""
        return np.argsort(-self.log_strength, kind="stable")

    @property
    def ranks(self) -> np.ndarray:
        """Rank of each item (0 = best)."""
        r = np.empty(len(self.posterior), dtype=int)
        r[self.order] = np.arange(len(self.posterior))
        return r

    def implied(self, i=None, j=None) -> np.ndarray | float:
        """Coupled pairwise probabilities ``P_i / (P_i + P_j)``."""
        if isinstance(i, (bool, float)) or isinstance(j, (bool, float)):
            raise ValueError(f"pair indices must be integers or None, got ({i!r}, {j!r})")
        ls = self.log_strength
        if i is not None and j is not None:
            return sigmoid(ls[i] - ls[j])
        if i is not None:
            return sigmoid(ls[i] - ls)
        return sigmoid(ls[:, None] - ls[None, :])

    def pair_stderr(self, i: int, j: int) -> float:
        """Laplace standard error of the log-strength difference ``ls[i] - ls[j]``."""
        if isinstance(i, (bool, float)) or isinstance(j, (bool, float)):
            raise ValueError(f"pair indices must be integers, got ({i!r}, {j!r})")
        k = len(self.log_strength)
        ii, jj = int(i), int(j)
        if ii < 0:
            ii += k
        if jj < 0:
            jj += k
        if not (0 <= ii < k and 0 <= jj < k):
            raise IndexError(f"pair ({i}, {j}) out of range for k={k}")
        if ii == jj:
            return 0.0
        if self.component_ids is not None and int(self.component_ids[ii]) != int(self.component_ids[jj]):
            return float("inf")
        if self.stderr is not None and (
            not math.isfinite(float(self.stderr[ii])) or not math.isfinite(float(self.stderr[jj]))
        ):
            return float("inf")
        if self.cov is not None:
            var = float(self.cov[ii, ii] + self.cov[jj, jj] - 2.0 * self.cov[ii, jj])
            return math.sqrt(max(var, 0.0))
        if self.stderr is not None:
            return float(math.hypot(float(self.stderr[ii]), float(self.stderr[jj])))
        return float("nan")

    def ci(self, level: float = 0.95) -> tuple[np.ndarray, np.ndarray] | None:
        """Symmetric Wald/Laplace confidence intervals on ``log_strength``."""
        if self.stderr is None:
            return None
        if isinstance(level, bool) or not (0.0 < level < 1.0):
            raise ValueError(f"level must be in (0, 1), got {level!r}")
        z = NormalDist().inv_cdf(0.5 + level / 2.0)
        return (self.log_strength - z * self.stderr, self.log_strength + z * self.stderr)


def _as_matrix(m) -> PairwiseMatrix:
    if isinstance(m, PairwiseMatrix):
        return m
    P = np.asarray(m, dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError(f"expected square 2D probability matrix, got shape {P.shape}")
    mask = np.isfinite(P)
    np.fill_diagonal(mask, False)
    return PairwiseMatrix.from_probabilities(np.nan_to_num(P, nan=0.5), mask=mask)


def pkpd(P, eps: float = EPS) -> Coupled:
    """PKPD coupling (paper Eq. 7) of a complete pairwise matrix.

    ``P[i, j]`` = P(i beats j). Only the off-diagonal entries are read. Negative
    or non-finite posteriors (possible for badly inconsistent estimates) are set
    to zero before renormalizing, as the paper prescribes.
    """
    if isinstance(P, PairwiseMatrix):
        if P.k == 0:
            raise ValueError("cannot couple an empty matrix")
        if P.k == 1:
            return Coupled(np.ones(1), "pkpd")
        if not P.complete:
            raise ValueError("PKPD Eq.7 needs every pair; use bradley_terry for sparse schedules")
        P = P.P
    P = np.array(P, dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError(f"expected square 2D probability matrix, got shape {P.shape}")
    K = P.shape[0]
    if K == 0:
        raise ValueError("cannot couple an empty matrix")
    if K == 1:
        return Coupled(np.ones(1), "pkpd")
    off = ~np.eye(K, dtype=bool)
    if not np.isfinite(P[off]).all():
        raise ValueError("PKPD Eq.7 needs every pair; use bradley_terry for sparse schedules")
    if np.any((P[off] < 0.0) | (P[off] > 1.0)):
        raise ValueError("PKPD probabilities must lie in [0, 1]")
    P = clip(P, eps)
    inv = np.where(off, 1.0 / P, 0.0)
    S = inv.sum(axis=1)
    with np.errstate(divide="ignore"):
        post = 1.0 / (S - (K - 2))
    post = np.where(np.isfinite(post) & (post > 0), post, 0.0)
    total = post.sum()
    post = post / total if total > 0 else np.full(K, 1.0 / K)
    return Coupled(post, "pkpd")


def _center_cov(cov_raw: np.ndarray) -> np.ndarray:
    """Project covariance matrix onto the zero-sum subspace ``1^T theta = 0`` in O(K^2)."""
    row_mean = cov_raw.mean(axis=1, keepdims=True)
    col_mean = cov_raw.mean(axis=0, keepdims=True)
    tot_mean = cov_raw.mean()
    cov = cov_raw - row_mean - col_mean + tot_mean
    return 0.5 * (cov + cov.T)


def _psd_pinv(H: np.ndarray, rcond: float = 1e-10) -> np.ndarray:
    """Symmetric positive semi-definite Moore–Penrose pseudoinverse via eigendecomposition."""
    H_sym = 0.5 * (H + H.T)
    eigvals, eigvecs = np.linalg.eigh(H_sym)
    max_ev = float(eigvals[-1]) if eigvals.size else 0.0
    if max_ev <= 0.0:
        return np.zeros_like(H_sym)
    cutoff = rcond * max_ev
    inv_ev = np.where(eigvals > cutoff, 1.0 / np.maximum(eigvals, cutoff), 0.0)
    cov = (eigvecs * inv_ev[None, :]) @ eigvecs.T
    return 0.5 * (cov + cov.T)


def _jacobi_spd_inv(
    H: np.ndarray,
    rcond: float = 1e-13,
    *,
    edges: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    prior_diag: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Jacobi-preconditioned inverse of a symmetric positive-(semi)definite matrix.

    Scaling ``S = D^{-1/2} H D^{-1/2}`` eliminates diagonal scale disparities
    (e.g. heavily voted pairs alongside unobserved items under small ``prior > 0``).
    When ``edges`` and ``prior_diag`` are supplied, tiny eigenvalues are polished via
    the cancellation-free sum-of-squares Rayleigh quotient
    ``sum w_u (u_a - u_b)^2 + sum prior_diag u_i^2``, preserving accuracy even at
    condition numbers exceeding ``1e18``. Returns ``(inv, collapsed_mask)``.
    """
    k = H.shape[0]
    if k == 0:
        return np.zeros((0, 0), dtype=float), np.zeros(0, dtype=bool)
    H_sym = 0.5 * (H + H.T)
    d = np.diag(H_sym)
    pos_d = np.isfinite(d) & (d > 0.0)
    if not np.any(pos_d):
        return np.zeros((k, k), dtype=float), np.ones(k, dtype=bool)
    H_sub = H_sym[np.ix_(pos_d, pos_d)]
    inv_sqrt_d = 1.0 / np.sqrt(d[pos_d])
    S = (H_sub * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    S = 0.5 * (S + S.T)
    eigvals, eigvecs = np.linalg.eigh(S)
    max_ev = float(eigvals[-1]) if eigvals.size else 0.0
    if max_ev <= 0.0:
        return np.zeros((k, k), dtype=float), np.ones(k, dtype=bool)
    ev = eigvals.copy()
    if edges is not None and prior_diag is not None and bool(np.all(pos_d)):
        u_r, u_c, w_u = edges
        for m in range(len(ev)):
            if ev[m] <= 1e-8 * max_ev:
                u = eigvecs[:, m] * inv_sqrt_d
                val = float(np.dot(prior_diag, u * u))
                if w_u.size:
                    diff = u[u_r] - u[u_c]
                    val += float(np.dot(w_u, diff * diff))
                ev[m] = val
        ok_ev = ev > 1e-300
    else:
        cutoff = rcond * max_ev
        ok_ev = ev > cutoff
    inv_ev = np.where(ok_ev, 1.0 / np.where(ok_ev, ev, 1.0), 0.0)
    S_pinv = (eigvecs * inv_ev[None, :]) @ eigvecs.T
    inv_sub = (S_pinv * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    out = np.zeros((k, k), dtype=float)
    out[np.ix_(pos_d, pos_d)] = 0.5 * (inv_sub + inv_sub.T)
    collapsed = ~pos_d
    if not np.all(ok_ev):
        collapsed[pos_d] = np.any(np.abs(eigvecs[:, ~ok_ev]) > 1e-8, axis=1)
    return out, collapsed


def _jacobi_laplacian_pinv(
    A: np.ndarray,
    rcond: float = 1e-13,
    *,
    edges: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Jacobi-preconditioned Moore–Penrose pseudoinverse on a single connected Laplacian block.

    Uses the exact identity ``A^+ = P D^{-1/2} L^+ D^{-1/2} P`` where
    ``L = D^{-1/2} A D^{-1/2}`` has analytical gauge nullvector ``v0 = d^{1/2} / ||d^{1/2}||``.
    Deflating ``v0`` upward before ``eigh`` prevents it from ever mixing with tiny
    non-gauge cut modes; when ``edges`` are supplied, tiny non-gauge eigenvalues are
    polished via the cancellation-free Rayleigh sum ``sum w_u (u_a - u_b)^2``.
    """
    k = A.shape[0]
    if k <= 1:
        return np.zeros((k, k), dtype=float), np.ones(k, dtype=bool)
    A_sym = 0.5 * (A + A.T)
    d = np.diag(A_sym)
    pos_d = np.isfinite(d) & (d > 0.0)
    if not np.all(pos_d):
        if int(pos_d.sum()) <= 1:
            return np.zeros((k, k), dtype=float), np.ones(k, dtype=bool)
        sub_inv, sub_bad = _jacobi_laplacian_pinv(A_sym[np.ix_(pos_d, pos_d)], rcond=rcond)
        out = np.zeros((k, k), dtype=float)
        out[np.ix_(pos_d, pos_d)] = sub_inv
        bad = np.ones(k, dtype=bool)
        bad[pos_d] = sub_bad
        return out, bad
    sqrt_d = np.sqrt(d)
    inv_sqrt_d = 1.0 / sqrt_d
    L = (A_sym * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    L = 0.5 * (L + L.T)
    v0 = sqrt_d / float(np.linalg.norm(sqrt_d))
    # Shift exact gauge nullmode strictly above L's spectrum so it never mixes with tiny cuts.
    shift = max(3.0, 2.0 * float(np.max(np.sum(np.abs(L), axis=1))))
    L_shifted = L + shift * np.outer(v0, v0)
    eigvals, eigvecs = np.linalg.eigh(L_shifted)
    gauge_idx = int(np.argmax(np.abs(eigvecs.T @ v0)))
    non_gauge = np.arange(k) != gauge_idx
    if not np.any(non_gauge):
        return np.zeros((k, k), dtype=float), np.ones(k, dtype=bool)
    max_ev = float(np.max(eigvals[non_gauge]))
    if max_ev <= 0.0:
        return np.zeros((k, k), dtype=float), np.ones(k, dtype=bool)
    ev = eigvals.copy()
    if edges is not None:
        u_r, u_c, w_u = edges
        for m in range(k):
            if m == gauge_idx:
                continue
            if ev[m] <= 1e-8 * max_ev:
                u = eigvecs[:, m] * inv_sqrt_d
                ev[m] = float(np.dot(w_u, (u[u_r] - u[u_c]) ** 2)) if w_u.size else 0.0
        ok_ng = ev[non_gauge] > 1e-300
    else:
        cutoff = rcond * max_ev
        ok_ng = ev[non_gauge] > cutoff
    inv_ev = np.zeros(k, dtype=float)
    ng_idx = np.flatnonzero(non_gauge)
    inv_ev[ng_idx] = np.where(ok_ng, 1.0 / np.where(ok_ng, ev[ng_idx], 1.0), 0.0)
    L_pinv = (eigvecs * inv_ev[None, :]) @ eigvecs.T
    G = (L_pinv * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    out = _center_cov(G)
    bad = np.zeros(k, dtype=bool)
    if not np.all(ok_ng):
        bad = np.any(np.abs(eigvecs[:, ng_idx[~ok_ng]]) > 1e-8, axis=1)
    return out, bad


def _bt_loglik_edges(
    theta: np.ndarray,
    w_r: np.ndarray,
    w_c: np.ndarray,
    w_v: np.ndarray,
    prior: float,
) -> float:
    """Exact cancellation-free regularized Bradley–Terry log-likelihood on nonzero win edges.

    Uses ``sum_{i,j} W_ij * (theta_i - logaddexp(theta_i, theta_j)) = -sum W_ij * softplus(theta_j - theta_i)``
    and ``prior * sum_i (theta_i - 2 * logaddexp(theta_i, 0)) = -prior * sum_i (|theta_i| + 2 * log1p(exp(-|theta_i|)))``.
    Every term is non-positive, eliminating IEEE-754 subtraction cancellation even on separable data.
    """
    if w_v.size:
        diff = theta[w_c] - theta[w_r]
        sp = np.maximum(diff, 0.0) + np.log1p(np.exp(-np.abs(diff)))
        ll = -float(np.dot(w_v, sp))
    else:
        ll = 0.0
    if prior > 0.0:
        abs_t = np.abs(theta)
        ll -= prior * float(np.sum(abs_t + 2.0 * np.log1p(np.exp(-abs_t))))
    return ll


def _bt_loglik(theta: np.ndarray, W_sum: np.ndarray, N: np.ndarray, prior: float) -> float:
    """Exact regularized Bradley–Terry log-likelihood in log-strength coordinates."""
    ll = float(np.dot(W_sum, theta)) - 0.5 * float(np.sum(N * np.logaddexp(theta[:, None], theta[None, :])))
    if prior > 0.0:
        abs_t = np.abs(theta)
        ll -= prior * float(np.sum(abs_t + 2.0 * np.log1p(np.exp(-abs_t))))
    return ll


def _bt_grad_hess_edges(
    theta: np.ndarray,
    w_r: np.ndarray,
    w_c: np.ndarray,
    w_v: np.ndarray,
    n_r: np.ndarray,
    n_c: np.ndarray,
    n_v: np.ndarray,
    prior: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Cancellation-free sparse-edge gradient and negative Hessian of regularized BT log-likelihood."""
    K = theta.shape[0]
    if w_v.size:
        r_v = w_v * sigmoid(theta[w_c] - theta[w_r])
        g = np.bincount(w_r, weights=r_v, minlength=K) - np.bincount(w_c, weights=r_v, minlength=K)
    else:
        g = np.zeros(K, dtype=float)
    H = np.zeros((K, K), dtype=float)
    if n_v.size:
        e_n = np.exp(-np.abs(theta[n_r] - theta[n_c]))
        w_edge = n_v * (e_n / ((1.0 + e_n) ** 2))
        H[n_r, n_c] = -w_edge
        diag = np.bincount(n_r, weights=w_edge, minlength=K)
    else:
        diag = np.zeros(K, dtype=float)
    if prior > 0.0:
        g = g - prior * np.tanh(0.5 * theta)
        e0 = np.exp(-np.abs(theta))
        diag = diag + 2.0 * prior * (e0 / ((1.0 + e0) ** 2))
    np.fill_diagonal(H, diag)
    return g, H


def _bt_grad_hess(theta: np.ndarray, W_sum: np.ndarray, N: np.ndarray, prior: float):
    """Gradient and negative Hessian of the regularized BT log-likelihood."""
    diff = theta[:, None] - theta[None, :]
    P = sigmoid(diff)
    np.fill_diagonal(P, 0.0)
    g = W_sum - (N * P).sum(axis=1)
    e = np.exp(-np.abs(diff))
    W_edge = N * (e / ((1.0 + e) ** 2))
    np.fill_diagonal(W_edge, 0.0)
    H = -W_edge
    diag = W_edge.sum(axis=1)
    if prior > 0.0:
        g = g - prior * np.tanh(0.5 * theta)
        e0 = np.exp(-np.abs(theta))
        diag = diag + 2.0 * prior * (e0 / ((1.0 + e0) ** 2))
    np.fill_diagonal(H, diag)
    return g, H


def _bt_grad_diag_edges(
    theta: np.ndarray,
    w_r: np.ndarray,
    w_c: np.ndarray,
    w_v: np.ndarray,
    u_r: np.ndarray,
    u_c: np.ndarray,
    u_v: np.ndarray,
    prior: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """O(K + |E|) gradient, undirected Hessian edge weights, prior diagonal, and total diagonal."""
    K = theta.shape[0]
    if w_v.size:
        r_v = w_v * sigmoid(theta[w_c] - theta[w_r])
        g = np.bincount(w_r, weights=r_v, minlength=K) - np.bincount(w_c, weights=r_v, minlength=K)
    else:
        g = np.zeros(K, dtype=float)
    if u_v.size:
        e_u = np.exp(-np.abs(theta[u_r] - theta[u_c]))
        w_u = u_v * (e_u / ((1.0 + e_u) ** 2))
        diag = np.bincount(u_r, weights=w_u, minlength=K) + np.bincount(u_c, weights=w_u, minlength=K)
    else:
        w_u = np.empty(0, dtype=float)
        diag = np.zeros(K, dtype=float)
    if prior > 0.0:
        g = g - prior * np.tanh(0.5 * theta)
        e0 = np.exp(-np.abs(theta))
        prior_diag = 2.0 * prior * (e0 / ((1.0 + e0) ** 2))
        diag = diag + prior_diag
    else:
        prior_diag = np.zeros(K, dtype=float)
    return g, w_u, prior_diag, diag


def _pcg_solve_edges(
    u_r: np.ndarray,
    u_c: np.ndarray,
    w_u: np.ndarray,
    extra_diag: np.ndarray | float,
    diag_sys: np.ndarray,
    b: np.ndarray,
    *,
    pin: float = 0.0,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> tuple[np.ndarray, bool]:
    """Matrix-free O(K + |E|) Jacobi-PCG for sparse Bradley–Terry Laplacian Hessians."""
    K = b.shape[0]
    inv_d = 1.0 / np.maximum(diag_sys, 1e-12)
    x = np.zeros(K, dtype=float)
    r = b.astype(float, copy=True)
    bnorm = float(np.linalg.norm(r))
    if bnorm <= 1e-15:
        return x, True
    z = inv_d * r
    p = z.copy()
    rz = float(np.dot(r, z))
    target = tol * bnorm
    has_edges = w_u.size > 0
    for _ in range(max_iter):
        Hp = extra_diag * p if isinstance(extra_diag, np.ndarray) else (extra_diag * p if extra_diag else np.zeros(K, dtype=float))
        if has_edges:
            dp = w_u * (p[u_r] - p[u_c])
            Hp = Hp + np.bincount(u_r, weights=dp, minlength=K) - np.bincount(u_c, weights=dp, minlength=K)
        if pin > 0.0:
            Hp = Hp + pin * float(np.mean(p))
        denom = float(np.dot(p, Hp))
        if denom <= 1e-30:
            break
        alpha = rz / denom
        x += alpha * p
        r -= alpha * Hp
        if float(np.linalg.norm(r)) <= target:
            return x, True
        z = inv_d * r
        rz_new = float(np.dot(r, z))
        if rz_new <= 1e-30:
            break
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, float(np.linalg.norm(r)) <= 1e-5 * bnorm


def _assemble_bt_hess(K: int, u_r: np.ndarray, u_c: np.ndarray, w_u: np.ndarray, diag: np.ndarray) -> np.ndarray:
    """Assemble dense K x K BT Hessian once (for small K < 64 or post-convergence covariance)."""
    H = np.zeros((K, K), dtype=float)
    if w_u.size:
        H[u_r, u_c] = -w_u
        H[u_c, u_r] = -w_u
    np.fill_diagonal(H, diag)
    return H


def _pcg_solve(H: np.ndarray, b: np.ndarray, tol: float = 1e-10, max_iter: int = 120) -> tuple[np.ndarray, bool]:
    """Jacobi-preconditioned Conjugate Gradient for symmetric positive-definite BT Hessians."""
    inv_d = 1.0 / np.maximum(np.diag(H), 1e-12)
    x = np.zeros_like(b, dtype=float)
    r = b.astype(float, copy=True)
    bnorm = float(np.linalg.norm(r))
    if bnorm <= 1e-15:
        return x, True
    z = inv_d * r
    p = z.copy()
    rz = float(np.dot(r, z))
    target = tol * bnorm
    for _ in range(max_iter):
        Hp = H @ p
        denom = float(np.dot(p, Hp))
        if denom <= 1e-30:
            break
        alpha = rz / denom
        x += alpha * p
        r -= alpha * Hp
        if float(np.linalg.norm(r)) <= target:
            return x, True
        z = inv_d * r
        rz_new = float(np.dot(r, z))
        if rz_new <= 1e-30:
            break
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, float(np.linalg.norm(r)) <= 1e-5 * bnorm


def bradley_terry(
    m,
    prior: float = 0.5,
    max_iter: int = 2000,
    tol: float = 1e-9,
    *,
    init: np.ndarray | None = None,
    compute_cov: bool | None = None,
) -> Coupled:
    """Fit Bradley–Terry strengths by safeguarded damped Newton–Raphson.

    ``m`` is a :class:`PairwiseMatrix` (soft win counts) or a K x K probability
    matrix (NaN = unobserved, each observed pair counts once).

    ``prior`` adds that many virtual wins *and* losses for every item against a
    reference item of strength 1 — a light regularizer that keeps undefeated or
    winless items finite and makes disconnected comparison graphs identifiable.

    ``init`` optionally warm-starts ``theta`` (e.g. from the previous active round).
    ``compute_cov`` defaults to ``True`` for ``K <= 256`` (exact full Laplace
    covariance) and ``False`` for larger ``K`` (diagonal Laplace standard errors).
    """
    if isinstance(prior, bool) or not math.isfinite(float(prior)) or float(prior) < 0.0:
        raise ValueError(f"prior must be finite and non-negative, got {prior!r}")
    if isinstance(max_iter, (bool, float)) or int(max_iter) < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter!r}")
    if isinstance(tol, bool) or not math.isfinite(float(tol)) or float(tol) <= 0.0:
        raise ValueError(f"tol must be finite and positive, got {tol!r}")
    if compute_cov is not None and not isinstance(compute_cov, bool):
        raise ValueError(f"compute_cov must be a bool or None, got {compute_cov!r}")
    prior, max_iter, tol = float(prior), int(max_iter), float(tol)
    m = _as_matrix(m)
    K = m.k
    if K == 0:
        raise ValueError("cannot couple an empty matrix")
    if K == 1:
        return Coupled(
            np.ones(1),
            "bt",
            log_strength=np.zeros(1),
            stderr=np.zeros(1),
            iterations=0,
            cov=np.zeros((1, 1)),
        )

    W, N = m.wins, m.n
    w_r, w_c = np.nonzero(W)
    w_v = W[w_r, w_c]
    n_r, n_c = np.nonzero(N)
    mask_u = n_r < n_c
    u_r, u_c = n_r[mask_u], n_c[mask_u]
    u_v = N[u_r, u_c]
    init_arr = np.asarray(init, dtype=float) if init is not None else None
    if init_arr is not None and init_arr.ndim == 1 and len(init_arr) == K and np.all(np.isfinite(init_arr)):
        theta = init_arr.copy()
        if prior == 0.0:
            theta = np.clip(theta - theta.mean(), -35.0, 35.0)
    else:
        theta = np.zeros(K, dtype=float)
    it = 0
    want_cov = (K <= 256) if compute_cov is None else bool(compute_cov)
    comp_ids_out: np.ndarray | None = None
    if prior == 0.0:
        cids = m.component_ids()
        if int(cids.max()) > 0:
            comp_ids_out = cids

    # Safeguarded damped Newton–Raphson across all K: quadratic convergence (~2-10 iters).
    # For K >= 64, solve Newton steps matrix-free in O(K + |E|) via undirected-edge Laplacian PCG
    # (zero dense K x K Hessian allocations during optimization; only assemble H once if compute_cov=True).
    eye = np.eye(K, dtype=float) if K < 64 else None
    ones_mat = np.full((K, K), 1.0 / K, dtype=float) if (K < 64 and prior == 0.0) else None
    disconnected_zero_prior = comp_ids_out is not None
    ll_cur = _bt_loglik_edges(theta, w_r, w_c, w_v, prior)
    n_iters = min(max_iter, 200)
    for it in range(1, n_iters + 1):
        g, w_u, prior_diag, diag = _bt_grad_diag_edges(theta, w_r, w_c, w_v, u_r, u_c, u_v, prior)
        if prior == 0.0:
            g = g - g.mean()
        if float(np.max(np.abs(g))) < tol:
            break
        step = None
        if K >= 64:
            pin = 0.0 if prior > 0.0 else max(float(np.mean(diag)), 1e-6)
            base_extra = prior_diag + (1e-8 * pin if disconnected_zero_prior else 0.0)
            base_diag_sys = diag + (1e-8 * pin if disconnected_zero_prior else 0.0) + (pin / K)
            pcg_max = min(200, K)
            cand_step, ok = _pcg_solve_edges(
                u_r, u_c, w_u, base_extra, base_diag_sys, g, pin=pin, tol=1e-10, max_iter=pcg_max
            )
            if ok and np.all(np.isfinite(cand_step)) and float(np.dot(g, cand_step)) > 0.0:
                step = cand_step
            else:
                # Matrix-free Levenberg–Marquardt damping for ill-conditioned / nearly separable systems
                scale_d = max(float(np.mean(diag)), 1e-6)
                for mult in (1e-6, 1e-4, 1e-2, 1.0):
                    r_val = mult * scale_d
                    cand_step, ok = _pcg_solve_edges(
                        u_r, u_c, w_u, base_extra + r_val, base_diag_sys + r_val, g, pin=pin, tol=1e-8, max_iter=pcg_max
                    )
                    if ok and np.all(np.isfinite(cand_step)) and float(np.dot(g, cand_step)) > 0.0:
                        step = cand_step
                        break
            if step is None and K <= 512:
                H_sys = _assemble_bt_hess(K, u_r, u_c, w_u, diag)
                if prior == 0.0:
                    H_sys = H_sys + (pin / K)
                    if disconnected_zero_prior:
                        H_sys[np.arange(K), np.arange(K)] += 1e-8 * pin
                eye_fb = np.eye(K, dtype=float)
                ridge = 0.0
                for _ in range(8):
                    try:
                        cand_step = np.linalg.solve(H_sys + ridge * eye_fb, g)
                        if np.all(np.isfinite(cand_step)) and float(np.dot(g, cand_step)) > 0.0:
                            step = cand_step
                            break
                    except np.linalg.LinAlgError:
                        pass
                    ridge = 1e-8 if ridge == 0.0 else ridge * 100.0
            if step is None:
                # Guaranteed O(K) positive-ascent diagonal Jacobi fallback
                cand_step = g / np.maximum(base_diag_sys, 1e-12)
                if np.all(np.isfinite(cand_step)) and float(np.dot(g, cand_step)) > 0.0:
                    step = cand_step
        else:
            H = _assemble_bt_hess(K, u_r, u_c, w_u, diag)
            if prior > 0.0:
                H_sys = H
            else:
                pin = max(float(np.mean(diag)), 1e-6)
                H_sys = H + pin * ones_mat
                if disconnected_zero_prior:
                    # Pin disconnected component nullspaces without biasing intra-component steps.
                    H_sys = H_sys + (1e-8 * pin) * eye
            ridge = 0.0
            for _ in range(8):
                try:
                    cand_step = np.linalg.solve(H_sys + ridge * eye, g)
                    if np.all(np.isfinite(cand_step)) and float(np.dot(g, cand_step)) > 0.0:
                        step = cand_step
                        break
                except np.linalg.LinAlgError:
                    pass
                ridge = 1e-8 if ridge == 0.0 else ridge * 100.0
        if step is None:
            break
        if prior == 0.0:
            step = step - step.mean()
        # Cap extreme step sizes (e.g. separable data with prior == 0)
        max_step = float(np.max(np.abs(step)))
        if max_step > 10.0:
            step = step * (10.0 / max_step)
        # Armijo backtracking line search on the exact concave log-likelihood.
        g_dot_s = float(np.dot(g, step))
        alpha = 1.0
        accepted = False
        while alpha > 1e-10:
            cand = theta + alpha * step
            if prior == 0.0:
                cand = np.clip(cand - cand.mean(), -35.0, 35.0)
            ll_new = _bt_loglik_edges(cand, w_r, w_c, w_v, prior)
            if ll_new >= ll_cur + 1e-4 * alpha * g_dot_s - 1e-14:
                theta = cand
                ll_cur = ll_new
                accepted = True
                break
            alpha *= 0.5
        if not accepted or float(np.max(np.abs(alpha * step))) < tol:
            break

    # Laplace uncertainty at the MAP optimum (O(K + |E|) when compute_cov=False; single dense assembly when True).
    _, w_u, prior_diag, h_diag = _bt_grad_diag_edges(theta, w_r, w_c, w_v, u_r, u_c, u_v, prior)
    if want_cov:
        H_final = _assemble_bt_hess(K, u_r, u_c, w_u, h_diag)
        if prior > 0.0:
            cov_raw, collapsed = _jacobi_spd_inv(
                H_final, rcond=1e-13, edges=(u_r, u_c, w_u), prior_diag=prior_diag
            )
            cov = _center_cov(cov_raw)
            stderr = np.where(collapsed, np.inf, np.sqrt(np.maximum(np.diag(cov), 1e-12)))
        else:
            cov = np.zeros((K, K), dtype=float)
            stderr = np.full(K, np.inf, dtype=float)
            cids_cov = comp_ids_out if comp_ids_out is not None else np.zeros(K, dtype=int)
            n_comp_cov = int(cids_cov.max()) + 1
            for cid in range(n_comp_cov):
                idx = np.flatnonzero(cids_cov == cid)
                if len(idx) < 2:
                    continue
                if n_comp_cov == 1:
                    sub_edges = (u_r, u_c, w_u)
                else:
                    local = np.full(K, -1, dtype=int)
                    local[idx] = np.arange(len(idx), dtype=int)
                    em = (cids_cov[u_r] == cid) if u_r.size else np.zeros(0, dtype=bool)
                    sub_edges = (local[u_r[em]], local[u_c[em]], w_u[em])
                cov_c, collapsed_c = _jacobi_laplacian_pinv(H_final[np.ix_(idx, idx)], rcond=1e-13, edges=sub_edges)
                cov[np.ix_(idx, idx)] = cov_c
                stderr[idx] = np.where(collapsed_c, np.inf, np.sqrt(np.maximum(np.diag(cov_c), 1e-12)))
    else:
        cov = None
        stderr = np.where(h_diag > 1e-15, 1.0 / np.sqrt(np.maximum(h_diag, 1e-15)), np.inf)

    ls = theta - theta.mean()
    post = np.exp(ls - ls.max())
    post /= post.sum()
    return Coupled(post, "bt", log_strength=ls, stderr=stderr, iterations=it, cov=cov, component_ids=comp_ids_out)


def _solve_wlw_kkt(R: np.ndarray, N: np.ndarray) -> np.ndarray:
    """Solve the Wu–Lin–Weng (Eq. 14) KKT linear system on a single connected block."""
    k = R.shape[0]
    if k == 1:
        return np.ones(1, dtype=float)
    RT = R.T
    Q = -N * R * RT
    np.fill_diagonal(Q, (N * (RT ** 2)).sum(axis=1))

    # KKT linear system: [[Q, 1], [1^T, 0]] [p, b]^T = [0, 1]^T
    A = np.zeros((k + 1, k + 1), dtype=float)
    A[:k, :k] = Q
    A[:k, k] = 1.0
    A[k, :k] = 1.0
    rhs = np.zeros(k + 1, dtype=float)
    rhs[k] = 1.0
    try:
        sol = np.linalg.solve(A, rhs)
        post = sol[:k]
    except np.linalg.LinAlgError:
        A[:k, :k] += 1e-9 * np.eye(k)
        post = np.linalg.lstsq(A, rhs, rcond=None)[0][:k]

    post = np.where(np.isfinite(post) & (post > 0.0), post, 0.0)
    total = float(post.sum())
    return post / total if total > 0.0 else np.full(k, 1.0 / k)


def _solve_wlw_sparse(
    k: int,
    u_r: np.ndarray,
    u_c: np.ndarray,
    n_u: np.ndarray,
    r_ij: np.ndarray,
    *,
    prior_all: float = 0.0,
    tol: float = 1e-12,
) -> tuple[np.ndarray, bool]:
    """Matrix-free O(k + |E|) Wu–Lin–Weng (Eq. 14) solver via exact SPD-shifted PCG.

    Since every nullvector of a connected WLW matrix ``Q`` has uniform strict sign
    (``1^T v != 0``), ``M = Q + lam * 1 1^T`` is strictly SPD for any ``lam > 0``,
    and ``p = x / sum(x)`` where ``M x = 1`` satisfies the exact KKT system
    ``Q p + b 1 = 0, 1^T p = 1`` with ``b = lam - 1 / sum(x)``.
    """
    if k == 1:
        return np.ones(1, dtype=float), True
    r_ji = 1.0 - r_ij
    if prior_all > 0.0:
        n_eff = n_u + prior_all
        base = 0.25 * prior_all
        q_off = n_eff * r_ij * r_ji - base
        q_diag = np.full(k, base * (k - 1), dtype=float)
        if u_r.size:
            q_diag += np.bincount(u_r, weights=n_eff * (r_ji ** 2) - base, minlength=k)
            q_diag += np.bincount(u_c, weights=n_eff * (r_ij ** 2) - base, minlength=k)
        rank1_coeff = -base
    else:
        q_off = n_u * r_ij * r_ji
        if u_r.size:
            q_diag = (
                np.bincount(u_r, weights=n_u * (r_ji ** 2), minlength=k)
                + np.bincount(u_c, weights=n_u * (r_ij ** 2), minlength=k)
            )
        else:
            q_diag = np.zeros(k, dtype=float)
        rank1_coeff = 0.0

    lam = max(float(np.mean(q_diag)), 1e-6) / k
    shift = lam + rank1_coeff
    diag_mv = q_diag - rank1_coeff
    diag_sys = q_diag + lam
    inv_d = 1.0 / np.maximum(diag_sys, 1e-12)
    b = np.ones(k, dtype=float)
    x = inv_d.copy()
    has_edges = q_off.size > 0

    def _matvec(v: np.ndarray) -> np.ndarray:
        y = diag_mv * v
        if shift != 0.0:
            y = y + shift * float(np.sum(v))
        if has_edges:
            y = y - np.bincount(u_r, weights=q_off * v[u_c], minlength=k)
            y = y - np.bincount(u_c, weights=q_off * v[u_r], minlength=k)
        return y

    r = b - _matvec(x)
    bnorm = float(np.linalg.norm(b))
    target = tol * bnorm
    z = inv_d * r
    p = z.copy()
    rz = float(np.dot(r, z))
    max_iter = min(600, max(200, 2 * k))
    converged = float(np.linalg.norm(r)) <= target
    for _ in range(max_iter):
        if converged:
            break
        Mp = _matvec(p)
        denom = float(np.dot(p, Mp))
        if denom <= 1e-30:
            break
        alpha = rz / denom
        x += alpha * p
        r -= alpha * Mp
        if float(np.linalg.norm(r)) <= target:
            converged = True
            break
        z = inv_d * r
        rz_new = float(np.dot(r, z))
        if rz_new <= 1e-30:
            break
        p = z + (rz_new / rz) * p
        rz = rz_new

    ok = converged or (float(np.linalg.norm(r)) <= 1e-7 * bnorm)
    post = np.where(np.isfinite(x) & (x > 0.0), x, 0.0)
    total = float(post.sum())
    if total <= 0.0:
        return np.full(k, 1.0 / k, dtype=float), False
    return post / total, ok


def wlw(m, eps: float = EPS, prior: float = 1e-6) -> Coupled:
    """Wu, Lin & Weng (JMLR 2004, Eq. 14) linear-system pairwise coupler.

    Solves ``min_p sum_{i,j} n_ij (r_ji p_i - r_ij p_j)^2`` subject to
    ``sum_i p_i = 1``. Exact on consistent matrices (complete or sparse) and
    strictly positive even on strongly inconsistent cycles. When ``prior == 0``
    on a disconnected graph, solves each connected component independently
    (preserving exact intra-component ratios with mass ``|c| / K``) and sets
    ``component_ids`` so cross-component uncertainty is marked infinite.
    """
    if isinstance(prior, bool) or not math.isfinite(float(prior)) or float(prior) < 0.0:
        raise ValueError(f"prior must be finite and non-negative, got {prior!r}")
    _ = clip(0.5, eps)
    prior = float(prior)
    m = _as_matrix(m)
    K = m.k
    if K == 0:
        raise ValueError("cannot couple an empty matrix")
    if K == 1:
        return Coupled(np.ones(1), "wlw", log_strength=np.zeros(1))
    if float(m.n.sum()) <= 0.0:
        cids_empty = np.arange(K, dtype=int) if prior == 0.0 else None
        return Coupled(np.full(K, 1.0 / K), "wlw", log_strength=np.zeros(K), component_ids=cids_empty)

    cids = m.component_ids()
    n_comp = int(cids.max()) + 1
    comp_ids_out: np.ndarray | None = None

    if K >= 64:
        obs = m.observed
        n_r, n_c = np.nonzero(obs)
        mask_u = n_r < n_c
        u_r, u_c = n_r[mask_u], n_c[mask_u]
        n_u = m.n[u_r, u_c]
        r_ij = clip(m.wins[u_r, u_c] / n_u, eps) if u_r.size else np.empty(0, dtype=float)

        if n_comp == 1 or prior > 0.0:
            post, ok = _solve_wlw_sparse(K, u_r, u_c, n_u, r_ij, prior_all=(prior if n_comp > 1 else 0.0))
            if ok or K > 512:
                return Coupled(post, "wlw", component_ids=None)
        else:
            comp_ids_out = cids
            post = np.zeros(K, dtype=float)
            all_ok = True
            for cid in range(n_comp):
                idx = np.flatnonzero(cids == cid)
                kc = len(idx)
                if kc == 1:
                    p_sub = np.ones(1, dtype=float)
                elif kc >= 64:
                    local = np.full(K, -1, dtype=int)
                    local[idx] = np.arange(kc, dtype=int)
                    em = (cids[u_r] == cid)
                    p_sub, ok_c = _solve_wlw_sparse(kc, local[u_r[em]], local[u_c[em]], n_u[em], r_ij[em])
                    if not ok_c and kc <= 512:
                        all_ok = False
                        break
                else:
                    sub_n = m.n[np.ix_(idx, idx)]
                    sub_obs = sub_n > 0
                    np.fill_diagonal(sub_obs, False)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        sub_p = np.where(sub_obs, m.wins[np.ix_(idx, idx)] / np.where(sub_obs, sub_n, 1.0), 0.5)
                    sub_r = np.where(sub_obs, clip(sub_p, eps), 0.5)
                    p_sub = _solve_wlw_kkt(sub_r, sub_n)
                post[idx] = p_sub * (kc / K)
            if all_ok:
                total = float(post.sum())
                post = post / total if total > 0.0 else np.full(K, 1.0 / K)
                return Coupled(post, "wlw", component_ids=comp_ids_out)

    P = m.P
    N = m.n.copy()
    obs = m.observed
    # Replace unobserved entries with 0.5; only add tiny prior edges if graph is disconnected.
    R = np.where(obs, clip(np.nan_to_num(P, nan=0.5), eps), 0.5)
    if n_comp > 1 and prior > 0.0:
        off = ~np.eye(K, dtype=bool)
        N = N + prior * off
        post = _solve_wlw_kkt(R, N)
    elif n_comp > 1:
        comp_ids_out = cids
        post = np.zeros(K, dtype=float)
        for cid in range(n_comp):
            idx = np.flatnonzero(cids == cid)
            p_sub = _solve_wlw_kkt(R[np.ix_(idx, idx)], N[np.ix_(idx, idx)])
            post[idx] = p_sub * (len(idx) / K)
        total = float(post.sum())
        post = post / total if total > 0.0 else np.full(K, 1.0 / K)
    else:
        post = _solve_wlw_kkt(R, N)
    return Coupled(post, "wlw", component_ids=comp_ids_out)


def win_rate(m) -> Coupled:
    """Naive baseline: rank by mean soft win rate. Kept for comparisons only —
    raw win counts are not robust to intransitivity or uneven schedules."""
    m = _as_matrix(m)
    if m.k == 0:
        raise ValueError("cannot couple an empty matrix")
    if m.k == 1:
        return Coupled(np.ones(1), "winrate", log_strength=np.zeros(1))
    totals = m.n.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(totals > 0, m.wins.sum(axis=1) / np.where(totals > 0, totals, 1.0), 0.5)
    r = np.clip(r, 1e-6, None)
    return Coupled(r / r.sum(), "winrate")


def couple(m, method: str = "auto", eps: float = EPS, max_pkpd_k: int = 12, **kw) -> Coupled:
    """Couple with the requested method.

    ``auto`` uses PKPD Eq.7 when the matrix is complete and K <= ``max_pkpd_k``
    (the paper's regime) and the judge's answers are not mostly near-certain;
    Bradley–Terry otherwise (sparse schedules, large K, or hard votes, where
    Eq.7 saturates).
    """
    if not isinstance(method, str):
        raise ValueError(f"unknown coupling method {method!r}")
    method = method.strip().lower()
    if isinstance(max_pkpd_k, (bool, float)) or int(max_pkpd_k) < 0:
        raise ValueError(f"max_pkpd_k must be a non-negative integer, got {max_pkpd_k!r}")
    max_pkpd_k = int(max_pkpd_k)
    m = _as_matrix(m)
    if method == "auto":
        if m.k <= max_pkpd_k and m.complete:
            P = m.P[m.observed]
            hard = P.size and float(np.mean((P < 0.02) | (P > 0.98))) > 0.5  # mostly near-certain votes: Eq. 7 saturates
            method = "bt" if hard else "pkpd"
        else:
            method = "bt"
    if method == "pkpd":
        return pkpd(m, eps=eps)
    if method == "bt":
        return bradley_terry(m, **kw)
    if method == "wlw":
        return wlw(m, eps=eps, **kw)
    if method == "winrate":
        return win_rate(m)
    raise ValueError(f"unknown coupling method {method!r}")
