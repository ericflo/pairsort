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


def _check_matching_shapes(a: np.ndarray, b: np.ndarray, name_a: str, name_b: str) -> None:
    if a.shape != b.shape:
        if a.ndim == 1 and b.ndim == 1:
            raise ValueError(f"length mismatch: len({name_a})={len(a)} vs len({name_b})={len(b)}")
        raise ValueError(f"shape mismatch: {name_a} {a.shape} vs {name_b} {b.shape}")


def _clean_roc_inputs(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    s_arr = np.asarray(scores, dtype=float)
    l_raw = np.asarray(labels)
    _check_matching_shapes(s_arr, l_raw, "scores", "labels")
    s_flat = s_arr.ravel()
    if l_raw.dtype == bool:
        valid = np.isfinite(s_flat)
        return s_flat[valid], l_raw.ravel()[valid]
    l_flt = l_raw.astype(float).ravel()
    valid = np.isfinite(s_flat) & np.isfinite(l_flt)
    return s_flat[valid], l_flt[valid].astype(bool)


def roc_auc(scores, labels) -> float:
    """AUC-ROC via the Mann–Whitney U statistic (ties count half; non-finite scores/labels are ignored)."""
    scores, labels = _clean_roc_inputs(scores, labels)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _rankdata(scores)
    return float((r[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def roc_curve(scores, labels) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(fpr, tpr, thresholds), thresholds descending, starting at (0, 0) (non-finite scores/labels ignored)."""
    scores, labels = _clean_roc_inputs(scores, labels)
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
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    _check_matching_shapes(a_arr, b_arr, "a", "b")
    a = a_arr.ravel()
    b = b_arr.ravel()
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
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    _check_matching_shapes(a_arr, b_arr, "a", "b")
    a = a_arr.ravel()
    b = b_arr.ravel()
    if len(a) < 2 or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("nan")
    ra, rb = _rankdata(a), _rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    d = float(np.sqrt((ra**2).sum() * (rb**2).sum()))
    return float((ra * rb).sum() / d) if d else float("nan")


def pairwise_accuracy(P, truth) -> float:
    """Fraction of strictly-ordered true pairs where P[i, j] agrees (exact 0.5 ties earn 0.5 credit)."""
    P = np.asarray(P, dtype=float)
    truth_arr = np.asarray(truth, dtype=float)
    if truth_arr.ndim != 1:
        raise ValueError(f"truth must be 1D, got shape {truth_arr.shape}")
    truth = truth_arr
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
    truth_arr = np.asarray(truth, dtype=float)
    if truth_arr.ndim != 1:
        raise ValueError(f"truth must be 1D, got shape {truth_arr.shape}")
    truth = truth_arr
    n_items = len(truth)
    if P.ndim != 2 or P.shape != (n_items, n_items):
        raise ValueError(f"shape mismatch: P {P.shape} does not match truth length {n_items}")
    it = pairs if pairs is not None else itertools.combinations(range(n_items), 2)
    s, y = [], []
    for i, j in it:
        if not (np.isfinite(truth[i]) and np.isfinite(truth[j])) or truth[i] == truth[j]:
            continue
        p_ij = P[i, j]
        p_ji = P[j, i]
        if len(s) % 2:  # alternate on kept pairs so both classes stay balanced across ties/NaNs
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


def _expected_capped_hypergeom(pop: int, successes: int, draws: int, cap: int) -> float:
    """Exact ``E[min(cap, X)]`` for ``X ~ Hypergeometric(pop, successes, draws)``."""
    if cap <= 0 or successes <= 0 or draws <= 0 or pop <= 0:
        return 0.0
    if cap >= min(draws, successes):
        return float(draws * successes / pop)
    lo = max(0, draws - (pop - successes))
    hi = min(draws, successes)
    if pop <= 200:
        denom = math.comb(pop, draws)
        num = 0
        for x in range(lo, hi + 1):
            num += min(cap, x) * math.comb(successes, x) * math.comb(pop - successes, draws - x)
        return float(num / denom)
    lg = math.lgamma
    log_denom = lg(pop + 1) - lg(draws + 1) - lg(pop - draws + 1)
    log_s = lg(successes + 1)
    log_f = lg(pop - successes + 1)
    acc = 0.0
    for x in range(lo, hi + 1):
        lp = (
            (log_s - lg(x + 1) - lg(successes - x + 1))
            + (log_f - lg(draws - x + 1) - lg(pop - successes - draws + x + 1))
            - log_denom
        )
        acc += min(cap, x) * math.exp(lp)
    return float(acc)


def top_k_recall(pred_scores, truth, k: int) -> float:
    """Expected top-``k`` recall (tie-aware across both ``truth`` and ``pred_scores``)."""
    if isinstance(k, (bool, float)):
        raise ValueError(f"k must be an integer, got {k!r}")
    p_arr = np.asarray(pred_scores, dtype=float)
    t_arr = np.asarray(truth, dtype=float)
    _check_matching_shapes(p_arr, t_arr, "pred_scores", "truth")
    pred_scores = p_arr.ravel()
    truth = t_arr.ravel()
    valid = np.isfinite(pred_scores) & np.isfinite(truth)
    pred_scores, truth = pred_scores[valid], truth[valid]
    if k <= 0 or len(truth) == 0:
        return float("nan")
    k = min(int(k), len(truth))
    # Include ties at the k-th true cutoff so truth ties don't arbitrarily penalize recall.
    sorted_truth = np.sort(truth)[::-1]
    cutoff = sorted_truth[k - 1]
    strictly_above = set(np.flatnonzero(truth > cutoff).tolist())
    at_cutoff = set(np.flatnonzero(truth == cutoff).tolist())
    rem_cap = k - len(strictly_above)

    order = np.argsort(-pred_scores, kind="stable")
    ps = pred_scores[order]
    if k == len(truth) or ps[k - 1] > ps[k]:
        pred = set(order[:k].tolist())
        hits = len(pred & strictly_above) + min(rem_cap, len(pred & at_cutoff))
        return float(hits / k)

    # Prediction tie straddles position k: compute exact expected hits over uniform tie-breaking.
    pred_cut = ps[k - 1]
    pred_above = set(np.flatnonzero(pred_scores > pred_cut).tolist())
    pred_tie = set(np.flatnonzero(pred_scores == pred_cut).tolist())
    r = k - len(pred_above)
    m_tie = len(pred_tie)
    hits_strict = len(pred_above & strictly_above) + r * len(pred_tie & strictly_above) / m_tie
    above_cut = len(pred_above & at_cutoff)
    rem_after_above = max(0, rem_cap - above_cut)
    hits_cut = min(rem_cap, above_cut) + _expected_capped_hypergeom(
        m_tie, len(pred_tie & at_cutoff), r, rem_after_above
    )
    return float((hits_strict + hits_cut) / k)


def ndcg(pred_scores, truth, k: int | None = None, exponential: bool = False) -> float:
    """Tie-aware Normalized Discounted Cumulative Gain (at top ``k``, or full list).

    Ties in ``pred_scores`` are averaged over all uniform permutations of each tie
    group (McSherry & Najork 2008), so constant or tied predictions are invariant
    to input order.
    """
    if isinstance(k, (bool, float)):
        raise ValueError(f"k must be an integer or None, got {k!r}")
    if not isinstance(exponential, bool):
        raise ValueError(f"exponential must be a bool, got {exponential!r}")
    p_arr = np.asarray(pred_scores, dtype=float)
    t_arr = np.asarray(truth, dtype=float)
    _check_matching_shapes(p_arr, t_arr, "pred_scores", "truth")
    pred_scores = p_arr.ravel()
    truth = t_arr.ravel()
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
    order = np.argsort(-pred_scores, kind="stable")
    ps = pred_scores[order]
    gs = gains[order].astype(float, copy=True)
    n_items = len(ps)
    i = 0
    while i < k:
        j = i
        while j + 1 < n_items and ps[j + 1] == ps[i]:
            j += 1
        if j > i:
            gs[i : j + 1] = float(np.mean(gs[i : j + 1]))
        i = j + 1
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=float))
    ideal_order = np.argsort(-gains, kind="stable")[:k]
    dcg = float(np.sum(gs[:k] * discounts))
    idcg = float(np.sum(gains[ideal_order] * discounts))
    return float(dcg / idcg) if idcg > 0.0 else 1.0


def rbo(order_a, order_b, p: float = 0.9) -> float:
    """Rank-Biased Overlap (Webber, Moffat & Zobel 2010), extrapolated form.

    Measures top-weighted agreement between two ranked sequences (item IDs or
    indices). ``p`` in ``(0, 1)`` controls top-heaviness (smaller ``p`` puts
    more weight on the top positions; ``p=0.9`` gives ~86% weight to the top 10).
    """
    if isinstance(p, bool):
        raise ValueError(f"persistence p must be in (0, 1), got {p!r}")
    try:
        pf = float(p)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"persistence p must be in (0, 1), got {p!r}") from exc
    if not math.isfinite(pf) or not (0.0 < pf < 1.0):
        raise ValueError(f"persistence p must be in (0, 1), got {p!r}")
    p = pf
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
