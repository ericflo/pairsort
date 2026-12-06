"""Pair scheduling: which pairs to ask the judge about.

* ``round_robin``   — all K(K-1)/2 pairs. The PKPD regime; use for K <= ~12.
* ``random``        — balanced random pairs (every item appears about equally
                      often) + Bradley–Terry. Cheap and robust.
* ``swiss``         — Swiss-tournament rounds: sort by current strength, pair
                      neighbours that have not met. ~O(K log K) pairs to a good
                      ranking, concentrates effort where order is uncertain.
* ``active``        — batch Bayesian D-optimal design: pick unasked pairs with
                      the highest expected information gain
                      ``log(1 + p(1-p) * Var(theta_i - theta_j))`` under the
                      full BT Laplace covariance, with sequential Sherman–Morrison
                      rank-1 covariance updates within each batch so pairs spread
                      across the graph and bridge disconnected components.
                      Optionally focus budget on the top-k boundary.
* ``referee``       — Jev as referee: the judge itself sees the current
                      posteriors + a shortlist of informative candidate pairs
                      and picks the next pair(s), or answers STOP
                      (see :func:`pairsort.blend.referee`).

Every strategy except full round robin runs in batches with adaptive stopping
on diminishing returns (Kendall tau between successive rankings).
"""

from __future__ import annotations

import itertools

import numpy as np

from .calibrate import sigmoid


def _as_int(val, name: str, *, min_val: int | None = None) -> int:
    if val is None or isinstance(val, (bool, float)):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    try:
        iv = int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {val!r}") from exc
    if min_val is not None and iv < min_val:
        if min_val == 0:
            raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
        raise ValueError(f"{name} must be an integer >= {min_val}, got {val!r}")
    return iv


def _graph_components(k: int, edges: set[tuple[int, int]]) -> np.ndarray:
    """Compute connected-component ids in O(K + |E|) via Union-Find with path compression."""
    parent = list(range(k))
    for a, b in edges:
        if 0 <= a < k and 0 <= b < k:
            ra, rb = a, b
            while parent[ra] != ra:
                parent[ra] = parent[parent[ra]]
                ra = parent[ra]
            while parent[rb] != rb:
                parent[rb] = parent[parent[rb]]
                rb = parent[rb]
            if ra != rb:
                parent[rb] = ra
    out = np.empty(k, dtype=int)
    for i in range(k):
        r = i
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        out[i] = r
    return out


def round_robin(k: int) -> list[tuple[int, int]]:
    k_i = _as_int(k, "k", min_val=0)
    return list(itertools.combinations(range(k_i), 2))


def _norm(i: int, j: int) -> tuple[int, int]:
    i, j = int(i), int(j)
    return (i, j) if i < j else (j, i)


def _valid_pair_set(pairs, k: int) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    for a, b in pairs:
        ia, ib = int(a), int(b)
        if 0 <= ia < k and 0 <= ib < k and ia != ib:
            out.add((ia, ib) if ia < ib else (ib, ia))
    return out


def random_pairs(k: int, n_pairs: int, seed=None, exclude=()) -> list[tuple[int, int]]:
    """Balanced random pairs: repeated random perfect matchings, no repeats."""
    k = _as_int(k, "k", min_val=0)
    n_pairs = _as_int(n_pairs, "n_pairs")
    if seed is not None and isinstance(seed, (bool, float)):
        raise ValueError(f"seed must be an integer, SeedSequence, Generator, or None, got {seed!r}")
    if k < 2 or n_pairs <= 0:
        return []
    rng = np.random.default_rng(seed)
    seen = _valid_pair_set(exclude, k)
    total = k * (k - 1) // 2
    n_pairs = min(int(n_pairs), total - len(seen))
    if n_pairs <= 0:
        return []
    out: list[tuple[int, int]] = []
    stale = 0
    while len(out) < n_pairs and stale < 50:
        perm = rng.permutation(k)
        added = 0
        for a in range(0, k - 1, 2):
            p = _norm(int(perm[a]), int(perm[a + 1]))
            if p not in seen:
                seen.add(p)
                out.append(p)
                added += 1
                if len(out) >= n_pairs:
                    break
        stale = 0 if added else stale + 1
    if len(out) < n_pairs:  # top up from whatever remains
        rest = [p for p in round_robin(k) if p not in seen]
        rng.shuffle(rest)
        out.extend(rest[: n_pairs - len(out)])
    return out


def swiss_pairs(strength, asked, n_pairs: int | None = None, seed=None) -> list[tuple[int, int]]:
    """One Swiss round: sort by strength, pair each item with its nearest
    not-yet-met neighbour below it."""
    if n_pairs is not None:
        n_pairs = _as_int(n_pairs, "n_pairs")
    if seed is not None and isinstance(seed, (bool, float)):
        raise ValueError(f"seed must be an integer, SeedSequence, Generator, or None, got {seed!r}")
    rng = np.random.default_rng(seed)
    strength = np.asarray(strength, dtype=float)
    if strength.ndim != 1:
        raise ValueError(f"strength must be a 1D array, got shape {strength.shape}")
    k = len(strength)
    if k < 2 or (n_pairs is not None and n_pairs <= 0):
        return []
    # Scale-invariant random tie-breaking via lexsort (primary: -strength, secondary: uniform random).
    order = np.lexsort((rng.random(k), -strength)).tolist()
    asked_set = _valid_pair_set(asked, k)
    used: set[int] = set()
    out: list[tuple[int, int]] = []
    for pos, i in enumerate(order):
        if i in used:
            continue
        for j in order[pos + 1 :]:
            if j in used or _norm(i, j) in asked_set:
                continue
            out.append(_norm(i, j))
            used.update((i, j))
            break
        if n_pairs is not None and len(out) >= n_pairs:
            break
    return out


def _top_k_weights(ls: np.ndarray, std: np.ndarray, focus_top_k: int) -> np.ndarray:
    """Per-item relevance weights focusing acquisition on the top-k boundary."""
    k = len(ls)
    m = max(1, min(int(focus_top_k), k - 1))
    sorted_ls = np.sort(ls)[::-1]
    threshold = 0.5 * (sorted_ls[m - 1] + sorted_ls[m])
    scale = np.maximum(std, 0.25)
    # Items inside top-k or within ~1.5 sigma below the boundary get high weight;
    # items far below the boundary decay smoothly toward a small floor.
    r = sigmoid((ls - threshold) / scale + 1.5)
    return np.maximum(r, 1e-2)


def _active_pairs_large(
    ls: np.ndarray,
    se: np.ndarray,
    asked_set: set[tuple[int, int]],
    n_pairs: int,
    pool: list[int],
    focus_top_k: int | None,
    comp_ids: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """O(K log K) candidate-pool fallback for large K (> 800 or without full covariance).

    When ``comp_ids`` indicates disconnected components (e.g. ``prior=0.0``), seeds
    O(C) representative bridge candidates and tracks component merges via Union-Find
    so C disconnected components are bridged in C - 1 picks.
    """
    order = sorted(pool, key=lambda idx: -ls[idx])
    m = len(order)
    window = min(m - 1, max(16, int(np.ceil(2.0 * n_pairs / max(m, 1))) + 12))
    cands_set: set[tuple[int, int]] = set()
    for pos, i in enumerate(order):
        for off in range(1, min(window + 1, m - pos)):
            p = _norm(i, order[pos + off])
            if p not in asked_set:
                cands_set.add(p)
    se_fin = np.where(np.isfinite(se), se, 100.0)
    # Also include high-uncertainty items paired with neighbors + median anchors.
    top_se = sorted(pool, key=lambda idx: -se_fin[idx])[: min(64, m)]
    anchors = order[:: max(1, m // 16)]
    for i in top_se:
        for j in anchors:
            if i != j:
                p = _norm(i, j)
                if p not in asked_set:
                    cands_set.add(p)

    # Disconnected-component bridge seeding (O(C) pairs for large C, full reps for small C <= 32).
    # When prior > 0 (comp_ids is None), infer disconnected graph components from asked_set if
    # high-uncertainty/unanchored nodes exist so floating islands are bridged into one graph.
    if comp_ids is None and m > 1 and (asked_set or float(np.max(se_fin[order])) >= 10.0):
        inferred = _graph_components(len(ls), asked_set)
        if len({int(inferred[idx]) for idx in order}) > 1:
            comp_ids = inferred
    comp_cur: np.ndarray | None = None
    n_rem_comps = 1
    if comp_ids is not None and len(comp_ids) == len(ls):
        comp_members: dict[int, list[int]] = {}
        for idx in order:
            comp_members.setdefault(int(comp_ids[idx]), []).append(idx)
        if len(comp_members) > 1:
            comps = sorted(comp_members)
            reps = [comp_members[c][len(comp_members[c]) // 2] for c in comps]
            n_c = len(reps)
            if n_c <= 32:
                for a_pos in range(n_c):
                    for b_pos in range(a_pos + 1, n_c):
                        p = _norm(reps[a_pos], reps[b_pos])
                        if p not in asked_set:
                            cands_set.add(p)
            else:
                for c_pos in range(n_c):
                    for target in (reps[(c_pos + 1) % n_c], reps[0]):
                        if reps[c_pos] != target:
                            p = _norm(reps[c_pos], target)
                            if p not in asked_set:
                                cands_set.add(p)
            comp_cur = np.asarray(comp_ids, dtype=int).copy()
            n_rem_comps = n_c

    # If the narrow neighbor window + anchors ran dry (e.g. dense budget), widen outward progressively.
    target_cands = max(n_pairs, min(2 * n_pairs, m * (m - 1) // 2))
    if len(cands_set) < n_pairs:
        for off in range(window + 1, m):
            for pos in range(m - off):
                p = _norm(order[pos], order[pos + off])
                if p not in asked_set:
                    cands_set.add(p)
                    if len(cands_set) >= target_cands:
                        break
            if len(cands_set) >= target_cands:
                break
    if not cands_set:
        return []

    cands = sorted(cands_set)
    ci = np.array([p[0] for p in cands], dtype=int)
    cj = np.array([p[1] for p in cands], dtype=int)
    e_edge = np.exp(-np.abs(ls[ci] - ls[cj]))
    w_edge = e_edge / ((1.0 + e_edge) ** 2)
    var_item = se_fin.copy() ** 2
    r_item = _top_k_weights(ls, se_fin, focus_top_k) if focus_top_k is not None else None
    r_pair = (r_item[ci] * r_item[cj]) if r_item is not None else None

    cross_comp: np.ndarray | None = (comp_cur[ci] != comp_cur[cj]) if (comp_cur is not None and n_rem_comps > 1) else None

    out: list[tuple[int, int]] = []
    chosen = np.zeros(len(cands), dtype=bool)
    for _ in range(min(n_pairs, len(cands))):
        var_diff = var_item[ci] + var_item[cj]
        if cross_comp is not None and n_rem_comps > 1:
            var_diff = var_diff + np.where(cross_comp, 2e4, 0.0)
            eff_w = np.where(cross_comp, 0.25, w_edge)
        else:
            eff_w = w_edge
        scores = np.log1p(eff_w * var_diff)
        if r_pair is not None:
            eff_r = np.where(cross_comp, 1.0, r_pair) if (cross_comp is not None and n_rem_comps > 1) else r_pair
            scores = scores * eff_r
        scores = np.where(chosen, -1.0, scores)
        best = int(np.argmax(scores))
        if scores[best] < 0.0:
            break
        chosen[best] = True
        a, b = int(ci[best]), int(cj[best])
        out.append((a, b))
        was_cross = bool(cross_comp[best]) if (cross_comp is not None and n_rem_comps > 1) else False
        if comp_cur is not None and n_rem_comps > 1:
            ra, rb = int(comp_cur[a]), int(comp_cur[b])
            if ra != rb:
                comp_cur[comp_cur == rb] = ra
                n_rem_comps -= 1
                cross_comp = (comp_cur[ci] != comp_cur[cj]) if n_rem_comps > 1 else None
        wb = 0.25 if was_cross else float(w_edge[best])
        if wb > 0.0:
            var_item[a] = var_item[a] / (1.0 + wb * var_item[a])
            var_item[b] = var_item[b] / (1.0 + wb * var_item[b])
    return out


def active_pairs(
    coupled,
    asked,
    n_pairs: int,
    top_m: int | None = None,
    focus_top_k: int | None = None,
) -> list[tuple[int, int]]:
    """Most informative unasked pairs under the current BT Laplace fit.

    Uses exact D-optimal expected information gain
    ``log(1 + p(1-p) * (C_ii + C_jj - 2 C_ij))`` with sequential rank-1
    Sherman–Morrison covariance updates within the batch so selections spread
    across items and bridge weakly-connected components.
    """
    ls = np.asarray(coupled.log_strength, dtype=float)
    k = len(ls)
    n_pairs = _as_int(n_pairs, "n_pairs")
    if top_m is not None:
        top_m = _as_int(top_m, "top_m")
    if focus_top_k is not None:
        focus_top_k = _as_int(focus_top_k, "focus_top_k", min_val=1)
    if k < 2 or n_pairs <= 0:
        return []
    asked_set = _valid_pair_set(asked, k)
    if top_m is not None:
        if int(top_m) < 2:
            return []
        pool = [int(x) for x in np.argsort(-ls, kind="stable")[: min(int(top_m), k)]]
    else:
        pool = list(range(k))
    if len(pool) < 2:
        return []

    cov = getattr(coupled, "cov", None)
    se = np.asarray(coupled.stderr, dtype=float) if coupled.stderr is not None else np.ones(k, dtype=float)
    has_full_cov = cov is not None and cov.shape == (k, k) and np.all(np.isfinite(cov))
    comp_ids = getattr(coupled, "component_ids", None)
    if k > 800 or (k > 128 and not has_full_cov):
        return _active_pairs_large(ls, se, asked_set, int(n_pairs), pool, focus_top_k, comp_ids=comp_ids)

    # Compute per-item standard errors BEFORE applying the +1e4 cross-component lift so
    # focus_top_k keeps true within-component sharpness even on disconnected graphs.
    if has_full_cov:
        std0 = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        unobs_se = ~np.isfinite(se)
        if np.any(unobs_se):
            std0 = np.where(unobs_se, 100.0, std0)
    else:
        std0 = np.where(np.isfinite(se), np.maximum(se, 1e-6), 100.0)

    # Working Laplace covariance matrix (updated via Sherman–Morrison per batch pick).
    if has_full_cov:
        C = np.array(cov, dtype=float, copy=True)
        if comp_ids is not None and len(comp_ids) == k:
            # Lift each disconnected component independently by 1e4 * (1_c 1_c^T): preserves
            # within-component variances identically while prioritizing bridge edges between components.
            for cid in np.unique(comp_ids):
                idx_c = np.flatnonzero(comp_ids == cid)
                C[np.ix_(idx_c, idx_c)] += 1e4
        else:
            # Unobserved items under prior=0 have pinv diagonal 0 but stderr=inf; lift their working variance
            # so D-optimal scheduling immediately bridges them instead of treating them as zero-uncertainty.
            unobs = ~np.isfinite(se)
            if np.any(unobs):
                idx_u = np.flatnonzero(unobs)
                C[idx_u, :] = 0.0
                C[:, idx_u] = 0.0
                C[idx_u, idx_u] = 1e4
    else:
        C = np.diag(np.where(np.isfinite(se), se, 100.0) ** 2)
        if comp_ids is not None and len(comp_ids) == k:
            for cid in np.unique(comp_ids):
                idx_c = np.flatnonzero(comp_ids == cid)
                C[np.ix_(idx_c, idx_c)] += 1e4

    e_mat = np.exp(-np.abs(ls[:, None] - ls[None, :]))
    W = e_mat / ((1.0 + e_mat) ** 2)

    avail = np.zeros((k, k), dtype=bool)
    if top_m is None:
        iu, ju = np.triu_indices(k, k=1)
        avail[iu, ju] = True
    else:
        in_pool = np.zeros(k, dtype=bool)
        in_pool[pool] = True
        avail = np.triu(in_pool[:, None] & in_pool[None, :], k=1)
    for i, j in asked_set:
        if 0 <= i < k and 0 <= j < k:
            avail[i, j] = False

    n_avail = int(avail.sum())
    if n_avail == 0:
        return []

    R = None
    if focus_top_k is not None:
        r = _top_k_weights(ls, std0, focus_top_k)
        R = np.outer(r, r)

    out: list[tuple[int, int]] = []
    limit = min(int(n_pairs), n_avail)
    comp_cur: np.ndarray | None = None
    n_rem_comps = 1
    if comp_ids is not None and len(comp_ids) == k:
        uniq_c = np.unique(comp_ids)
        if len(uniq_c) > 1:
            comp_cur = np.asarray(comp_ids, dtype=int).copy()
            n_rem_comps = len(uniq_c)

    # For larger K (>128), maintain Sherman–Morrison updates on a 1D shortlist of top candidate pairs.
    if k > 128 and n_avail > max(2048, 24 * limit):
        diag0 = np.diag(C)
        var0 = np.maximum(diag0[:, None] + diag0[None, :] - 2.0 * C, 0.0)
        if comp_cur is not None and n_rem_comps > 1:
            cross0 = comp_cur[:, None] != comp_cur[None, :]
            W0 = np.where(cross0, 0.25, W)
            init_score = np.log1p(W0 * var0)
            if R is not None:
                init_score = init_score * np.where(cross0, 1.0, R)
        else:
            init_score = np.log1p(W * var0)
            if R is not None:
                init_score = init_score * R
        ci_all, cj_all = np.nonzero(avail)
        s_all = init_score[ci_all, cj_all]
        m_keep = min(len(s_all), max(3072, 24 * limit))
        if comp_ids is not None and len(comp_ids) == k:
            same_comp = comp_ids[ci_all] == comp_ids[cj_all]
            idx_cross = np.flatnonzero(~same_comp)
            idx_same = np.flatnonzero(same_comp)
            if idx_cross.size > 0 and idx_same.size > 0:
                m_cross = min(idx_cross.size, max(256, m_keep // 4))
                m_same = min(idx_same.size, m_keep - m_cross)
                if m_cross + m_same < m_keep and idx_cross.size > m_cross:
                    m_cross = min(idx_cross.size, m_keep - m_same)
                sub_c = (
                    idx_cross[np.argpartition(s_all[idx_cross], -m_cross)[-m_cross:]]
                    if idx_cross.size > m_cross
                    else idx_cross
                )
                sub_s = (
                    idx_same[np.argpartition(s_all[idx_same], -m_same)[-m_same:]]
                    if idx_same.size > m_same
                    else idx_same
                )
                top_idx = np.concatenate([sub_c, sub_s])
            elif len(s_all) > m_keep:
                top_idx = np.argpartition(s_all, -m_keep)[-m_keep:]
            else:
                top_idx = np.arange(len(s_all), dtype=int)
        elif len(s_all) > m_keep:
            top_idx = np.argpartition(s_all, -m_keep)[-m_keep:]
        else:
            top_idx = np.arange(len(s_all), dtype=int)
        # Augment global top-m_keep shortlist with a guaranteed O(K log K) per-item dyadic cover
        # + per-node best incident pair + anchor bridges so flat/tied high-variance scores never
        # starve untouched items or leave floating components unbridged.
        keep_mask = np.zeros((k, k), dtype=bool)
        keep_mask[ci_all[top_idx], cj_all[top_idx]] = True
        ord_p = np.array(
            sorted(pool, key=lambda idx: (-float(diag0[idx]), -float(ls[idx]), idx)),
            dtype=int,
        )
        m_p = len(ord_p)
        step = 1
        while step < m_p:
            v_arr = np.roll(ord_p, -step)
            keep_mask[np.minimum(ord_p, v_arr), np.maximum(ord_p, v_arr)] = True
            step <<= 1
        if m_p > 1:
            anchor = int(ord_p[-1])
            others_arr = ord_p[:-1]
            keep_mask[np.minimum(others_arr, anchor), np.maximum(others_arr, anchor)] = True
        sym_score = np.where(avail | avail.T, np.maximum(init_score, init_score.T), -1.0)
        best_nb = np.argmax(sym_score, axis=1)
        row_idx = np.arange(k, dtype=int)
        valid_nb = sym_score[row_idx, best_nb] >= 0.0
        if np.any(valid_nb):
            u_nb = row_idx[valid_nb]
            v_nb = best_nb[valid_nb]
            keep_mask[np.minimum(u_nb, v_nb), np.maximum(u_nb, v_nb)] = True
        if comp_cur is not None and n_rem_comps > 1:
            comp_reps: dict[int, int] = {}
            for idx in ord_p.tolist():
                cid = int(comp_cur[idx])
                if cid not in comp_reps:
                    comp_reps[cid] = idx
            reps = list(comp_reps.values())
            n_r = len(reps)
            if n_r > 1:
                for c_pos in range(n_r):
                    for target in (reps[(c_pos + 1) % n_r], reps[0]):
                        if reps[c_pos] != target:
                            a_r, b_r = _norm(reps[c_pos], target)
                            keep_mask[a_r, b_r] = True
        keep_mask &= avail
        ci, cj = np.nonzero(keep_mask)
        w_cand = W[ci, cj]
        r_cand = R[ci, cj] if R is not None else None
        var_cand = var0[ci, cj].copy()
        chosen = np.zeros(len(ci), dtype=bool)
        cross_cand = (comp_cur[ci] != comp_cur[cj]) if (comp_cur is not None and n_rem_comps > 1) else None

        for _ in range(limit):
            eff_w = np.where(cross_cand, 0.25, w_cand) if (cross_cand is not None and n_rem_comps > 1) else w_cand
            sc = np.log1p(eff_w * var_cand)
            if r_cand is not None:
                eff_r = np.where(cross_cand, 1.0, r_cand) if (cross_cand is not None and n_rem_comps > 1) else r_cand
                sc = sc * eff_r
            sc = np.where(chosen, -1.0, sc)
            best = int(np.argmax(sc))
            if sc[best] < 0.0:
                break
            chosen[best] = True
            i, j = int(ci[best]), int(cj[best])
            out.append((i, j))
            was_cross = bool(cross_cand[best]) if (cross_cand is not None and n_rem_comps > 1) else False
            if comp_cur is not None and n_rem_comps > 1:
                ri, rj = int(comp_cur[i]), int(comp_cur[j])
                if ri != rj:
                    comp_cur[comp_cur == rj] = ri
                    n_rem_comps -= 1
                    cross_cand = (comp_cur[ci] != comp_cur[cj]) if n_rem_comps > 1 else None
            wij = 0.25 if was_cross else float(w_cand[best])
            if wij > 0.0:
                v = C[:, i] - C[:, j]
                denom = 1.0 + wij * float(v[i] - v[j])
                if denom > 1e-12:
                    scale = wij / denom
                    C -= scale * np.outer(v, v)
                    # Exact rank-1 update to candidate pairwise variances:
                    # (C - scale * v v^T)_{aa} + ... - 2(...) = var_{ab} - scale * (v_a - v_b)^2
                    dv = v[ci] - v[cj]
                    var_cand = np.maximum(var_cand - scale * (dv * dv), 0.0)
        return out

    cross_mat = (comp_cur[:, None] != comp_cur[None, :]) if (comp_cur is not None and n_rem_comps > 1) else None
    for _ in range(limit):
        diag = np.diag(C)
        var_diff = np.maximum(diag[:, None] + diag[None, :] - 2.0 * C, 0.0)
        eff_W = np.where(cross_mat, 0.25, W) if (cross_mat is not None and n_rem_comps > 1) else W
        score = np.log1p(eff_W * var_diff)
        if R is not None:
            eff_R = np.where(cross_mat, 1.0, R) if (cross_mat is not None and n_rem_comps > 1) else R
            score = score * eff_R
        score = np.where(avail, score, -1.0)
        flat = int(np.argmax(score))
        i, j = divmod(flat, k)
        if not avail[i, j] or score[i, j] < 0.0:
            break
        out.append((i, j))
        avail[i, j] = False
        was_cross = bool(cross_mat[i, j]) if (cross_mat is not None and n_rem_comps > 1) else False
        if comp_cur is not None and n_rem_comps > 1:
            ri, rj = int(comp_cur[i]), int(comp_cur[j])
            if ri != rj:
                comp_cur[comp_cur == rj] = ri
                n_rem_comps -= 1
                cross_mat = (comp_cur[:, None] != comp_cur[None, :]) if n_rem_comps > 1 else None
        # Hallucinated Laplace posterior update (rank-1 Sherman–Morrison):
        # C_new = C - (w / (1 + w * e^T C e)) * (C e)(C e)^T, where e = e_i - e_j.
        wij = 0.25 if was_cross else float(W[i, j])
        if wij > 0.0:
            v = C[:, i] - C[:, j]
            denom = 1.0 + wij * float(v[i] - v[j])
            if denom > 1e-12:
                C -= (wij / denom) * np.outer(v, v)
    return out


STRATEGIES = ("round_robin", "random", "swiss", "active", "referee")


def default_budget(k: int, strategy: str) -> int:
    """Unique-pair budget used when the caller does not pass one."""
    k = _as_int(k, "k", min_val=0)
    if not isinstance(strategy, str):
        raise ValueError(f"unknown pair strategy {strategy!r}")
    strat = strategy.strip().replace("-", "_")
    if strat not in ("auto",) + STRATEGIES:
        raise ValueError(f"unknown pair strategy {strategy!r}")
    if k < 2:
        return 0
    total = k * (k - 1) // 2
    if strat == "round_robin":
        return total
    # ~ K log2 K comparisons, like a merge sort, but at least 2 per item.
    return int(min(total, max(2 * k, round(k * np.log2(max(k, 2))))))
