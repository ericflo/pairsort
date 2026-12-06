"""Ranking + classification metrics (numpy only)."""

from __future__ import annotations

import itertools
import math

import numpy as np


def _rankdata(x):
    """Average ranks (1-based), ties get the mean rank."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    xs = x[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def roc_auc(scores, labels) -> float:
    """AUC-ROC via the Mann–Whitney U statistic (ties count half; non-finite scores are ignored)."""
    scores = np.asarray(scores, dtype=float).ravel()
    labels = np.asarray(labels).astype(bool).ravel()
    if len(scores) != len(labels):
        raise ValueError(f"length mismatch: len(scores)={len(scores)} vs len(labels)={len(labels)}")
    valid = np.isfinite(scores)
    scores, labels = scores[valid], labels[valid]
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _rankdata(scores)
    return float((r[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def roc_curve(scores, labels) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(fpr, tpr, thresholds), thresholds descending, starting at (0, 0) (non-finite scores ignored)."""
    scores = np.asarray(scores, dtype=float).ravel()
    labels = np.asarray(labels).astype(bool).ravel()
    if len(scores) != len(labels):
        raise ValueError(f"length mismatch: len(scores)={len(scores)} vs len(labels)={len(labels)}")
    valid = np.isfinite(scores)
    scores, labels = scores[valid], labels[valid]
    if len(scores) == 0:
        return np.array([0.0]), np.array([0.0]), np.array([np.inf])
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    distinct = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tps = np.cumsum(y)[distinct]
    fps = (1 + distinct) - tps
    P, N = max(int(y.sum()), 1), max(int((~y).sum()), 1)
    tpr = np.r_[0.0, tps / P]
    fpr = np.r_[0.0, fps / N]
    return fpr, tpr, np.r_[np.inf, s[distinct]]


def _tie_pairs(sorted_arr: np.ndarray) -> int:
    n = len(sorted_arr)
    if n < 2:
        return 0
    breaks = np.flatnonzero(np.diff(sorted_arr) != 0)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks + 1, n]
    counts = ends - starts
    return int(np.sum(counts * (counts - 1) // 2))


def _count_inversions(ranks: np.ndarray, max_rank: int) -> int:
    """Count strict inversions (i < j, ranks[i] > ranks[j]) in O(n log n)."""
    bit = [0] * (max_rank + 1)
    inv = 0
    for seen, r in enumerate(ranks.tolist()):
        s = 0
        idx = r
        while idx > 0:
            s += bit[idx]
            idx -= idx & -idx
        inv += seen - s
        idx = r
        while idx <= max_rank:
            bit[idx] += 1
            idx += idx & -idx
    return inv


def kendall_tau(a, b) -> float:
    """Exact Kendall's tau-b between two score vectors in O(n log n) (Knight 1966)."""
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if len(a) != len(b):
        raise ValueError(f"length mismatch: len(a)={len(a)} vs len(b)={len(b)}")
    n = len(a)
    if n < 2 or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("nan")

    order = np.lexsort((b, a))
    a_s = a[order]
    b_s = b[order]

    total = n * (n - 1) // 2
    t_a = _tie_pairs(a_s)
    t_b = _tie_pairs(np.sort(b_s))
    joint_breaks = np.flatnonzero((np.diff(a_s) != 0) | (np.diff(b_s) != 0))
    j_starts = np.r_[0, joint_breaks + 1]
    j_ends = np.r_[joint_breaks + 1, n]
    j_counts = j_ends - j_starts
    t_ab = int(np.sum(j_counts * (j_counts - 1) // 2))

    # Within equal-a groups, b_s is non-decreasing, so every strict inversion in b_s
    # corresponds 1-to-1 with a discordant pair.
    uniq_b, inv_idx = np.unique(b_s, return_inverse=True)
    disc = _count_inversions(inv_idx + 1, len(uniq_b))

    num = total - t_a - t_b + t_ab - 2 * disc
    den_a = total - t_a
    den_b = total - t_b
    if den_a <= 0 or den_b <= 0:
        return float("nan")
    return float(num / math.sqrt(den_a * den_b))


def spearman(a, b) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if len(a) != len(b):
        raise ValueError(f"length mismatch: len(a)={len(a)} vs len(b)={len(b)}")
    if len(a) < 2 or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("nan")
    ra, rb = _rankdata(a), _rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    d = float(np.sqrt((ra**2).sum() * (rb**2).sum()))
    return float((ra * rb).sum() / d) if d else float("nan")


def pairwise_accuracy(P, truth) -> float:
    """Fraction of strictly-ordered true pairs where P[i, j] agrees (exact 0.5 ties earn 0.5 credit)."""
    P = np.asarray(P, dtype=float)
    truth = np.asarray(truth, dtype=float).ravel()
    n = len(truth)
    if P.ndim != 2 or P.shape != (n, n):
        raise ValueError(f"shape mismatch: P {P.shape} does not match truth length {n}")
    if n < 2:
        return float("nan")
    iu, ju = np.triu_indices(n, k=1)
    ti, tj = truth[iu], truth[ju]
    pij = P[iu, ju]
    valid = np.isfinite(ti) & np.isfinite(tj) & (ti != tj) & np.isfinite(pij)
    if not np.any(valid):
        return float("nan")
    p_v = pij[valid]
    t_gt = ti[valid] > tj[valid]
    is_tie = np.abs(p_v - 0.5) <= 1e-12
    credit = np.where(is_tie, 0.5, ((p_v > 0.5) == t_gt).astype(float))
    return float(np.mean(credit))


def pair_scores_labels(P, truth, pairs=None) -> tuple[np.ndarray, np.ndarray]:
    """Flatten a pairwise matrix into (score, label) for ROC analysis.

    For every unordered pair with a strict finite true order, emits ``P[i, j]``
    with label ``truth[i] > truth[j]`` — once per orientation is redundant, so
    we alternate orientation to balance classes.
    """
    P = np.asarray(P, dtype=float)
    truth = np.asarray(truth, dtype=float).ravel()
    n_items = len(truth)
    if P.ndim != 2 or P.shape != (n_items, n_items):
        raise ValueError(f"shape mismatch: P {P.shape} does not match truth length {n_items}")
    it = pairs if pairs is not None else itertools.combinations(range(n_items), 2)
    s, y = [], []
    for n, (i, j) in enumerate(it):
        if not (np.isfinite(truth[i]) and np.isfinite(truth[j])) or truth[i] == truth[j]:
            continue
        p_ij = P[i, j]
        p_ji = P[j, i]
        if n % 2:  # alternate orientation so both classes are populated
            if np.isfinite(p_ji):
                score = float(p_ji)
            elif np.isfinite(p_ij):
                score = 1.0 - float(p_ij)
            else:
                continue
            label = truth[j] > truth[i]
        else:
            if np.isfinite(p_ij):
                score = float(p_ij)
            elif np.isfinite(p_ji):
                score = 1.0 - float(p_ji)
            else:
                continue
            label = truth[i] > truth[j]
        s.append(score)
        y.append(label)
    return np.array(s, dtype=float), np.array(y, dtype=bool)


def top_k_recall(pred_scores, truth, k: int) -> float:
    if isinstance(k, bool):
        raise ValueError(f"k must be an integer, got {k!r}")
    pred_scores = np.asarray(pred_scores, dtype=float).ravel()
    truth = np.asarray(truth, dtype=float).ravel()
    if len(pred_scores) != len(truth):
        raise ValueError(f"length mismatch: len(pred_scores)={len(pred_scores)} vs len(truth)={len(truth)}")
    valid = np.isfinite(pred_scores) & np.isfinite(truth)
    pred_scores, truth = pred_scores[valid], truth[valid]
    if k <= 0 or len(truth) == 0:
        return float("nan")
    k = min(int(k), len(truth))
    pred = set(np.argsort(-pred_scores, kind="stable")[:k].tolist())
    # Include ties at the k-th true cutoff so ties don't arbitrarily penalize recall.
    sorted_truth = np.sort(truth)[::-1]
    cutoff = sorted_truth[k - 1]
    strictly_above = set(np.flatnonzero(truth > cutoff).tolist())
    at_cutoff = set(np.flatnonzero(truth == cutoff).tolist())
    hits = len(pred & strictly_above) + min(k - len(strictly_above), len(pred & at_cutoff))
    return float(hits / k)


def ndcg(pred_scores, truth, k: int | None = None, exponential: bool = False) -> float:
    """Normalized Discounted Cumulative Gain (at top ``k``, or full list)."""
    if isinstance(k, bool):
        raise ValueError(f"k must be an integer or None, got {k!r}")
    pred_scores = np.asarray(pred_scores, dtype=float).ravel()
    truth = np.asarray(truth, dtype=float).ravel()
    if len(pred_scores) != len(truth):
        raise ValueError(f"length mismatch: len(pred_scores)={len(pred_scores)} vs len(truth)={len(truth)}")
    if len(truth) == 0 or not (np.all(np.isfinite(pred_scores)) and np.all(np.isfinite(truth))):
        return float("nan")
    k = len(truth) if k is None else min(int(k), len(truth))
    if k <= 0:
        return float("nan")
    rel = truth - np.min(truth) if np.min(truth) < 0 else truth
    if exponential:
        max_rel = float(np.max(rel))
        if max_rel * math.log(2.0) > 700.0:
            # Overflow-safe scale-invariant form for huge relevance ranges (exact to <1e-300).
            gains = np.exp((rel - max_rel) * math.log(2.0))
        else:
            gains = np.expm1(rel * math.log(2.0))
    else:
        gains = rel
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=float))
    order = np.argsort(-pred_scores, kind="stable")[:k]
    ideal_order = np.argsort(-gains, kind="stable")[:k]
    dcg = float(np.sum(gains[order] * discounts))
    idcg = float(np.sum(gains[ideal_order] * discounts))
    return float(dcg / idcg) if idcg > 0.0 else 1.0


def rbo(order_a, order_b, p: float = 0.9) -> float:
    """Rank-Biased Overlap (Webber, Moffat & Zobel 2010), extrapolated form.

    Measures top-weighted agreement between two ranked sequences (item IDs or
    indices). ``p`` in ``(0, 1)`` controls top-heaviness (smaller ``p`` puts
    more weight on the top positions; ``p=0.9`` gives ~86% weight to the top 10).
    """
    if not (0.0 < p < 1.0):
        raise ValueError(f"persistence p must be in (0, 1), got {p!r}")
    a, b = list(order_a), list(order_b)
    k = min(len(a), len(b))
    if k == 0:
        return float("nan")
    seen_a, seen_b = set(), set()
    overlap = 0
    acc = 0.0
    pw = p
    for d in range(1, k + 1):
        xa, xb = a[d - 1], b[d - 1]
        if xa not in seen_a:
            seen_a.add(xa)
            if xa in seen_b:
                overlap += 1
        if xb not in seen_b:
            seen_b.add(xb)
            if xb in seen_a:
                overlap += 1
        a_d = overlap / d
        acc += a_d * pw
        pw *= p
    a_k = overlap / k
    return float(((1.0 - p) / p) * acc + a_k * (p**k))
