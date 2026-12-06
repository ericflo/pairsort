"""Pairwise posterior matrices: P_ij = P(item i beats item j).

The judge is asked about pairs; each answer lands here. Guards from the PKPD
recipe live in this module:

* :func:`symmetrize` cancels position bias by asking both orders,
  ``P_ij = (q(i,j) + 1 - q(j,i)) / 2``.
* :func:`position_bias` estimates the constant slot bias ``b`` directly from
  both orders, ``(q(i,j) + q(j,i)) / 2 - 0.5``.
* :func:`clip` keeps every entry in ``[eps, 1 - eps]`` so Eq.7 never divides
  by zero.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

EPS = 1e-3


def clip(p, eps: float = EPS) -> np.ndarray | float:
    """Clip probabilities to ``[eps, 1 - eps]``."""
    if isinstance(eps, bool):
        raise ValueError(f"eps must be finite and in [0, 0.5), got {eps!r}")
    e = float(eps)
    if not math.isfinite(e) or not (0.0 <= e < 0.5):
        raise ValueError(f"eps must be finite and in [0, 0.5), got {eps!r}")
    return np.clip(p, e, 1.0 - e)


def symmetrize(q_ij, q_ji) -> np.ndarray | float:
    """Debias a pair asked in both orders.

    ``q_ij`` is the judge's P(first-shown wins) when i is shown first, ``q_ji``
    the same when j is shown first. A judge with a constant position bias b
    reports ``q_ij = p + b`` and ``q_ji = 1 - p + b``; the average below
    recovers ``p`` exactly.
    """
    return (np.asarray(q_ij, dtype=float) + 1.0 - np.asarray(q_ji, dtype=float)) / 2.0


def position_bias(q_ij, q_ji) -> np.ndarray | float:
    """Estimate first-slot position bias ``b`` from both orders.

    When ``q_ij = p + b`` and ``q_ji = (1 - p) + b``, returns ``b`` exactly
    (positive = favours first-shown option, negative = favours second-shown).
    """
    return (np.asarray(q_ij, dtype=float) + np.asarray(q_ji, dtype=float)) / 2.0 - 0.5


class PairwiseMatrix:
    """Accumulates (possibly repeated, possibly soft) pairwise judgments.

    ``wins[i, j]`` is the soft number of times i beat j and ``n[i, j]`` the
    number of comparisons, so ``P = wins / n`` wherever ``n > 0``. The matrix
    is kept antisymmetric by construction: ``P[j, i] == 1 - P[i, j]``.
    """

    def __init__(self, k: int):
        if isinstance(k, (bool, float)):
            raise ValueError(f"k must be a non-negative integer, got {k!r}")
        k = int(k)
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")
        self.k = k
        self.wins = np.zeros((self.k, self.k), dtype=float)
        self.n = np.zeros((self.k, self.k), dtype=float)

    @classmethod
    def from_probabilities(cls, P, mask=None) -> "PairwiseMatrix":
        """Build from a K x K probability matrix.

        Reads observed upper-triangle entries, and also falls back to observed
        lower-triangle entries ``1 - P[j, i]`` when the upper entry is missing.
        When both ``(i, j)`` and ``(j, i)`` are observed and finite, uses the
        upper-triangle value if ``mask is None`` and ``P[j, i]`` is zero/unfilled,
        or averages ``P[i, j]`` with ``1 - P[j, i]`` when antisymmetrically populated.
        """
        P = np.asarray(P, dtype=float)
        if P.ndim != 2 or P.shape[0] != P.shape[1]:
            raise ValueError(f"expected square 2D probability matrix, got shape {P.shape}")
        k = P.shape[0]
        m = cls(k)
        if k < 2:
            return m
        finite = np.isfinite(P)
        if mask is not None:
            mask_arr = np.asarray(mask, dtype=bool)
            if mask_arr.shape != P.shape:
                raise ValueError(f"mask shape {mask_arr.shape} does not match P shape {P.shape}")
            obs = mask_arr & finite
        else:
            obs = finite
        np.fill_diagonal(obs, False)

        iu, ju = np.triu_indices(k, k=1)
        obs_u = obs[iu, ju]
        obs_l = obs[ju, iu]
        any_obs = obs_u | obs_l
        if not np.any(any_obs):
            return m

        iu, ju = iu[any_obs], ju[any_obs]
        obs_u, obs_l = obs_u[any_obs], obs_l[any_obs]
        pu = P[iu, ju]
        raw_l = P[ju, iu]
        if np.any((pu[obs_u] < 0.0) | (pu[obs_u] > 1.0)) or np.any((raw_l[obs_l] < 0.0) | (raw_l[obs_l] > 1.0)):
            raise ValueError("probabilities must lie in [0, 1]")
        pl = 1.0 - raw_l

        # If both sides are observed, average them unless lower triangle looks like
        # an unfilled zero placeholder while mask was omitted.
        both = obs_u & obs_l
        if mask is None and np.any(both) and np.all(raw_l[both] == 0.0) and not np.all(pu[both] == 1.0):
            p_vals = np.where(obs_u, pu, pl)
        else:
            p_vals = np.where(both, 0.5 * (pu + pl), np.where(obs_u, pu, pl))

        m.wins[iu, ju] = p_vals
        m.wins[ju, iu] = 1.0 - p_vals
        m.n[iu, ju] = 1.0
        m.n[ju, iu] = 1.0
        return m

    def add(self, i: int, j: int, p_ij: float, weight: float = 1.0) -> None:
        """Record one judgment that i beats j with probability ``p_ij``."""
        if isinstance(i, (bool, float)) or isinstance(j, (bool, float)):
            raise ValueError(f"pair indices must be integers, got ({i!r}, {j!r})")
        if isinstance(p_ij, bool):
            raise ValueError(f"p_ij must be finite and in [0, 1], got {p_ij!r}")
        if isinstance(weight, bool):
            raise ValueError(f"weight must be finite and positive, got {weight!r}")
        i, j = int(i), int(j)
        if not (0 <= i < self.k and 0 <= j < self.k):
            raise IndexError(f"pair ({i}, {j}) out of range for k={self.k}")
        if i == j:
            raise ValueError("cannot compare an item with itself")
        p_ij = float(p_ij)
        weight = float(weight)
        if not np.isfinite(p_ij) or p_ij < 0.0 or p_ij > 1.0:
            raise ValueError(f"p_ij must be finite and in [0, 1], got {p_ij!r}")
        if not np.isfinite(weight) or weight <= 0.0:
            raise ValueError(f"weight must be finite and positive, got {weight!r}")
        self.wins[i, j] += weight * p_ij
        self.wins[j, i] += weight * (1.0 - p_ij)
        self.n[i, j] += weight
        self.n[j, i] += weight

    def add_both_orders(self, i: int, j: int, q_ij: float, q_ji: float, weight: float = 1.0) -> float:
        """Record a symmetrized judgment; returns the debiased ``P_ij``."""
        if isinstance(q_ij, bool) or isinstance(q_ji, bool):
            raise ValueError(f"q_ij and q_ji must be finite and in [0, 1], got ({q_ij!r}, {q_ji!r})")
        qa, qb = float(q_ij), float(q_ji)
        if not (math.isfinite(qa) and 0.0 <= qa <= 1.0 and math.isfinite(qb) and 0.0 <= qb <= 1.0):
            raise ValueError(f"q_ij and q_ji must be finite and in [0, 1], got ({q_ij!r}, {q_ji!r})")
        p = float(symmetrize(qa, qb))
        p = float(np.clip(p, 0.0, 1.0))
        self.add(i, j, p, weight)
        return p

    def add_choice(self, indices, probs, weight: float = 1.0) -> None:
        """Record an m-way choice distribution (Luce / Plackett–Luce exact pairwise projection).

        Given candidate indices ``[i_0, ..., i_{m-1}]`` and non-negative choice
        probabilities ``probs`` (auto-normalized to sum to 1), adds soft win counts
        ``wins[a, b] += weight * q_a`` and ``n[a, b] += weight * (q_a + q_b)`` for
        every unordered pair in the subset.

        * For ``m = 2``, reduces identically to ``add(i_0, i_1, q_0, weight)``.
        * For one-hot top-1 picks (``q_w = 1``), records exact Luce rank-breaking
          (winner beats each loser with weight ``weight``, zero phantom weight between losers).
        * For exact Luce probabilities ``q_a ∝ exp(theta_a)``, ``wins[a, b] / n[a, b]``
          recovers ``sigmoid(theta_a - theta_b)`` identically.
        """
        raw_idxs = list(indices)
        if any(isinstance(i, (bool, float)) for i in raw_idxs):
            raise ValueError("add_choice indices must be integers, not booleans or floats")
        idxs = [int(i) for i in raw_idxs]
        q_raw = np.asarray(probs)
        if q_raw.ndim != 1:
            raise ValueError(f"probs must be 1D, got shape {q_raw.shape}")
        if q_raw.dtype == bool or any(isinstance(v, bool) for v in q_raw.tolist()):
            raise ValueError("probs must be finite non-negative numbers, not booleans")
        q = q_raw.astype(float)
        if len(idxs) != len(q):
            raise ValueError(f"indices length {len(idxs)} != probs length {len(q)}")
        if len(idxs) < 2:
            raise ValueError("add_choice requires at least 2 candidates")
        if len(set(idxs)) != len(idxs):
            raise ValueError("add_choice indices must be distinct")
        for idx in idxs:
            if not (0 <= idx < self.k):
                raise IndexError(f"item index {idx} out of range for k={self.k}")
        if not np.all(np.isfinite(q)) or np.any(q < 0.0):
            raise ValueError("probs must be finite and non-negative")
        total = float(q.sum())
        if total <= 0.0:
            raise ValueError("probs must have positive sum")
        if isinstance(weight, bool):
            raise ValueError(f"weight must be finite and positive, got {weight!r}")
        w = float(weight)
        if not np.isfinite(w) or w <= 0.0:
            raise ValueError(f"weight must be finite and positive, got {weight!r}")
        q = q / total
        idx_arr = np.asarray(idxs, dtype=int)
        mass = q[:, None] + q[None, :]
        np.fill_diagonal(mass, 0.0)
        win_add = np.where(mass > 0.0, w * q[:, None], 0.0)
        n_add = np.where(mass > 0.0, w * mass, 0.0)
        np.fill_diagonal(win_add, 0.0)
        np.fill_diagonal(n_add, 0.0)
        self.wins[np.ix_(idx_arr, idx_arr)] += win_add
        self.n[np.ix_(idx_arr, idx_arr)] += n_add

    def add_ranking(self, order, weight: float = 1.0) -> None:
        """Record a (full or partial) strict ranking ``order`` (best-first) via pairwise rank-breaking."""
        raw_order = list(order)
        if any(isinstance(i, (bool, float)) for i in raw_order):
            raise ValueError("add_ranking indices must be integers, not booleans or floats")
        idxs = [int(i) for i in raw_order]
        if len(idxs) < 2:
            raise ValueError("add_ranking requires at least 2 items")
        if len(set(idxs)) != len(idxs):
            raise ValueError("add_ranking indices must be distinct")
        for idx in idxs:
            if not (0 <= idx < self.k):
                raise IndexError(f"item index {idx} out of range for k={self.k}")
        if isinstance(weight, bool):
            raise ValueError(f"weight must be finite and positive, got {weight!r}")
        w = float(weight)
        if not np.isfinite(w) or w <= 0.0:
            raise ValueError(f"weight must be finite and positive, got {weight!r}")
        idx_arr = np.asarray(idxs, dtype=int)
        m = len(idxs)
        upper = np.triu(np.ones((m, m), dtype=float), k=1)
        self.wins[np.ix_(idx_arr, idx_arr)] += w * upper
        self.n[np.ix_(idx_arr, idx_arr)] += w * (upper + upper.T)

    @property
    def P(self) -> np.ndarray:
        """Mean pairwise probabilities; NaN where unobserved and on the diagonal."""
        with np.errstate(invalid="ignore", divide="ignore"):
            P = np.where(self.n > 0, self.wins / np.where(self.n > 0, self.n, 1.0), np.nan)
        np.fill_diagonal(P, np.nan)
        return P

    @property
    def observed(self) -> np.ndarray:
        obs = self.n > 0
        np.fill_diagonal(obs, False)
        return obs

    @property
    def complete(self) -> bool:
        """True when every off-diagonal pair has at least one judgment."""
        return bool(self.observed.sum() == self.k * (self.k - 1))

    @property
    def n_pairs(self) -> int:
        return int(np.triu(self.observed, 1).sum())

    def component_ids(self) -> np.ndarray:
        """Connected-component index ``0..C-1`` for each item in the comparison graph."""
        if self.k == 0:
            return np.empty(0, dtype=int)
        obs = self.observed
        comp = np.full(self.k, -1, dtype=int)
        cid = 0
        for start in range(self.k):
            if comp[start] >= 0:
                continue
            comp[start] = cid
            q = deque([start])
            while q:
                u = q.popleft()
                for v in np.flatnonzero(obs[u]):
                    iv = int(v)
                    if comp[iv] < 0:
                        comp[iv] = cid
                        q.append(iv)
            cid += 1
        return comp

    def connected_components(self) -> int:
        """Number of connected components in the comparison graph."""
        if self.k == 0:
            return 0
        return int(self.component_ids().max()) + 1

    def intransitivity_rate(self) -> float:
        """Fraction of completely observed decisive triples that form a 3-cycle.

        Uses the exact adjacency-trace identity: directed 3-cycles = tr(A^3)/3
        divided by total decisive triangles = tr(U^3)/6. Returns NaN if no
        decisive observed triangles exist.
        """
        if self.k < 3:
            return float("nan")
        if self.k > 400:
            # Subsample before allocating P/A/U so diagnostics stay O(1) memory on very large K.
            idx = np.linspace(0, self.k - 1, 400, dtype=int)
            W = self.wins[np.ix_(idx, idx)]
            N = self.n[np.ix_(idx, idx)]
        else:
            W = self.wins
            N = self.n
        obs = N > 0
        np.fill_diagonal(obs, False)
        # Use exact antisymmetric margin (W - W.T) with relative tolerance so IEEE-754 drift
        # on 50/50 ties never breaks U-symmetry or fabricates phantom 3-cycles.
        margin = W - W.T
        decisive = obs & (np.abs(margin) > 1e-12 * N)
        A = (decisive & (margin > 0.0)).astype(float)
        U = decisive.astype(float)
        # tr(M^3) = sum((M @ M) * M.T) — O(K^3) without forming M^3 explicitly.
        triangles = float(np.sum((U @ U) * U)) / 6.0
        if triangles < 0.5:
            return float("nan")
        cycles = float(np.sum((A @ A) * A.T)) / 3.0
        return float(np.clip(cycles / triangles, 0.0, 1.0))

    def copy(self) -> "PairwiseMatrix":
        m = PairwiseMatrix(self.k)
        m.wins = self.wins.copy()
        m.n = self.n.copy()
        return m

    def merge(self, other: "PairwiseMatrix", *, weight: float = 1.0) -> "PairwiseMatrix":
        """Return a new :class:`PairwiseMatrix` pooling observations from ``self`` and ``other``."""
        if not isinstance(other, PairwiseMatrix):
            raise TypeError(f"expected PairwiseMatrix, got {type(other).__name__}")
        if other.k != self.k:
            raise ValueError(f"dimension mismatch: {self.k} vs {other.k}")
        if isinstance(weight, bool):
            raise ValueError(f"weight must be positive and finite, got {weight!r}")
        w = float(weight)
        if not np.isfinite(w) or w <= 0.0:
            raise ValueError(f"weight must be positive and finite, got {weight!r}")
        out = self.copy()
        out.wins += w * other.wins
        out.n += w * other.n
        return out
