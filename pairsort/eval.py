"""Evaluation harness: AUC-ROC, calibration, Kendall tau vs #pairs, cost.

Two modes:

* ``synthetic_suite()`` — no API key needed. A :class:`SyntheticJudge` with
  known latent qualities, realistic flaws (overconfidence, position bias,
  persistent intransitive errors) and a separate calibration split.
* ``real_suite()`` — any backend on a labeled dataset (e.g.
  ``examples/data/papers.json``). Temperatures and blend weights are
  cross-fitted over two item folds so nothing is evaluated on data it was fit on.

Both return plain JSON-able dicts that ``examples/make_plots.py`` turns into
figures. Run ``pairsort eval --synthetic`` or ``pairsort eval --data FILE``.
"""

from __future__ import annotations

import itertools
import os
import time

import numpy as np

from .backends.mock import SyntheticJudge
from .blend import LinearBlend
from .calibrate import apply_temperature, fit_temperature, reliability, sigmoid
from .couple import couple
from .metrics import kendall_tau, pair_scores_labels, pairwise_accuracy, roc_auc, roc_curve, spearman, top_k_recall
from .pairwise import PairwiseMatrix
from .sorter import PAPER_DIMENSIONS, Item, PairSorter

DIMS = [d.name for d in PAPER_DIMENSIONS]


# ----------------------------------------------------------------------------
# helpers


def _masked_corr(fn, scores, truth) -> float:
    """Compute rank correlation over items with finite ground-truth labels."""
    s = np.asarray(scores, dtype=float).ravel()
    t = np.asarray(truth, dtype=float).ravel()
    valid = np.isfinite(s) & np.isfinite(t)
    if int(valid.sum()) < 2:
        return float("nan")
    return fn(s[valid], t[valid])


def _curve(scores, labels, max_points: int = 300) -> dict:
    fpr, tpr, _ = roc_curve(scores, labels)
    if len(fpr) > max_points:
        idx = np.unique(np.r_[np.linspace(0, len(fpr) - 1, max_points).astype(int), len(fpr) - 1])
        fpr, tpr = fpr[idx], tpr[idx]
    return {"auc": roc_auc(scores, labels), "fpr": [round(float(x), 5) for x in fpr],
            "tpr": [round(float(x), 5) for x in tpr], "n": int(len(scores))}


def _rel(p, y, n_bins=10) -> dict:
    r = reliability(p, y, n_bins)
    return {"mean_pred": [None if np.isnan(x) else float(x) for x in r.mean_pred],
            "frac_pos": [None if np.isnan(x) else float(x) for x in r.frac_pos],
            "counts": r.counts.tolist(), "ece": r.ece}


def pair_records(result, dim: str) -> list[tuple[int, int, float, float, float]]:
    """(i, j, q_ab, q_ba, p_sym) for every judged pair in one dimension."""
    idx = {it.id: n for n, it in enumerate(result.items)}
    out = []
    for a in result.audit:
        if not isinstance(a, dict):
            continue
        if a.get("stage") == "pair" and a.get("dim") == dim:
            ia = idx.get(a.get("a"))
            ib = idx.get(a.get("b"))
            p_sym = a.get("p_sym")
            if ia is None or ib is None or ia == ib or p_sym is None or isinstance(p_sym, bool):
                continue
            out.append((ia, ib, a.get("q_ab"), a.get("q_ba"), p_sym))
    return out


def _oriented(records, truth, which: str, T: float = 1.0):
    """Scores/labels for ROC from pair records, alternating orientation."""
    s, y = [], []
    kept = 0
    for i, j, q_ab, q_ba, p_sym in records:
        if not (np.isfinite(truth[i]) and np.isfinite(truth[j])) or truth[i] == truth[j]:
            continue
        if which == "raw":  # single order: P(first shown wins), i shown first
            if q_ab is not None:
                p = float(q_ab)
            elif q_ba is not None:
                p = 1.0 - float(q_ba)
            else:
                continue
        elif which == "sym":
            p = p_sym
        else:  # "cal"
            p = float(apply_temperature(p_sym, T))
        if kept % 2:
            p, lab = 1 - p, truth[j] > truth[i]
        else:
            lab = truth[i] > truth[j]
        kept += 1
        s.append(p)
        y.append(lab)
    return np.array(s), np.array(y, dtype=bool)


def _cal_pairs(records, truth, outcomes=None):
    """(p_sym, label) pairs with balanced alternating orientation; labels from a
    sampled outcome matrix when given, else from the (deterministic) truth ordering."""
    p, y = [], []
    for i, j, _, _, p_sym in records:
        if outcomes is not None:
            if len(p) % 2:
                p.append(1.0 - p_sym)
                y.append(bool(outcomes[j, i]))
            else:
                p.append(p_sym)
                y.append(bool(outcomes[i, j]))
        elif np.isfinite(truth[i]) and np.isfinite(truth[j]) and truth[i] != truth[j]:
            if len(p) % 2:
                p.append(1.0 - p_sym)
                y.append(truth[j] > truth[i])
            else:
                p.append(p_sym)
                y.append(truth[i] > truth[j])
    return np.array(p), np.array(y, dtype=float)


def _matrix(records, k, T=1.0):
    m = PairwiseMatrix(k)
    for i, j, _, _, p_sym in records:
        m.add(i, j, float(apply_temperature(p_sym, T)) if T != 1 else p_sym)
    return m


# ----------------------------------------------------------------------------
# synthetic world


def synthetic_world(k: int, rho: float = 0.55, seed: int = 0, w_true=(0.5, 0.3, 0.2), prefix: str = "s") -> tuple[list[Item], dict, dict, np.ndarray, np.ndarray]:
    """K items with 3 correlated latent dimensions; overall = w_true . latent."""
    if k is None or isinstance(k, (bool, float)):
        raise ValueError(f"k must be an integer >= 2, got {k!r}")
    try:
        k = int(k)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"k must be an integer >= 2, got {k!r}") from exc
    if k < 2:
        raise ValueError(f"k must be an integer >= 2, got {k!r}")
    if seed is None or isinstance(seed, (bool, float)):
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    try:
        seed = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}") from exc
    if seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    if rho is None or isinstance(rho, bool):
        raise ValueError(f"rho must be finite and in [-1, 1], got {rho!r}")
    try:
        rho = float(rho)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"rho must be finite and in [-1, 1], got {rho!r}") from exc
    if not np.isfinite(rho) or abs(rho) > 1.0:
        raise ValueError(f"rho must be finite and in [-1, 1], got {rho!r}")
    raw_w = list(w_true)
    if any(isinstance(x, bool) for x in raw_w):
        raise ValueError(f"w_true entries must be finite numbers, not booleans: {w_true!r}")
    w_arr = np.asarray(raw_w, dtype=float).ravel()
    if len(w_arr) != len(DIMS) or not np.all(np.isfinite(w_arr)):
        raise ValueError(f"w_true must have {len(DIMS)} finite weights, got {w_true!r}")
    rng = np.random.default_rng(seed)
    g = rng.normal(size=k)
    lat = np.column_stack([rho * g + np.sqrt(1 - rho**2) * rng.normal(size=k) for _ in DIMS])
    overall = lat @ w_arr
    items = [Item(f"{prefix}{n:03d}", f"[{prefix}{n:03d}] synthetic item") for n in range(k)]
    latent = {it.id: {d: float(lat[n, c]) for c, d in enumerate(DIMS)} for n, it in enumerate(items)}
    ov = {it.id: float(overall[n]) for n, it in enumerate(items)}
    return items, latent, ov, lat, overall


def sampled_outcomes(lat, seed: int = 0) -> np.ndarray:
    """Stochastic 'human preference' labels per dimension: for each pair,
    y_ij ~ Bernoulli(sigmoid(x_i - x_j)). Calibration is measured against these
    (a perfectly calibrated judge reports exactly sigmoid(x_i - x_j))."""
    if seed is None or isinstance(seed, (bool, float)):
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    try:
        seed = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}") from exc
    if seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    lat_arr = np.asarray(lat, dtype=float)
    if lat_arr.ndim != 2:
        raise ValueError(f"lat must be a 2D array of shape (K, D), got shape {lat_arr.shape}")
    k, D = lat_arr.shape
    rng = np.random.default_rng(int(seed))
    Y = np.zeros((D, k, k), dtype=bool)
    if k >= 2 and D >= 1:
        iu, ju = np.triu_indices(k, k=1)
        probs = np.asarray(sigmoid(lat_arr[iu, :].T - lat_arr[ju, :].T), dtype=float)
        draws = rng.random(probs.shape) < probs
        Y[:, iu, ju] = draws
        Y[:, ju, iu] = ~draws
    return Y


def synthetic_judge(latent, overall, seed=0, **kw) -> SyntheticJudge:
    return SyntheticJudge(latent, {d.name: d.question for d in PAPER_DIMENSIONS}, overall=overall, seed=seed, **kw)


def _roc_suite(test_res, test_truth, test_overall, calib_res, calib_truth, calib_overall, Y_test=None, Y_cal=None):
    """ROC / calibration blocks shared by the synthetic and real suites."""
    K = len(test_res.items)
    out = {"per_dim": {}, "fused": {}, "reliability": {}, "temperatures": {}}
    coupled_cal, coupled_test = {}, {}
    for c, d in enumerate(DIMS):
        rec_c = pair_records(calib_res, d)
        rec_t = pair_records(test_res, d)
        p_c, y_c = _cal_pairs(rec_c, calib_truth[:, c], None if Y_cal is None else Y_cal[c])
        T = fit_temperature(p_c, y_c)
        out["temperatures"][d] = T
        truth = test_truth[:, c]
        blk = {}
        for which in ("raw", "sym", "cal"):
            s, y = _oriented(rec_t, truth, which, T)
            blk[which] = _curve(s, y)
        coupled = couple(_matrix(rec_t, K, T), "bt")
        coupled_test[d] = coupled
        coupled_cal[d] = couple(_matrix(rec_c, len(calib_res.items), T), "bt")
        s, y = pair_scores_labels(coupled.implied(), truth)
        blk["coupled"] = _curve(s, y)
        blk["kendall_tau"] = kendall_tau(coupled.log_strength, truth)
        blk["spearman"] = spearman(coupled.log_strength, truth)
        out["per_dim"][d] = blk
        p_t, y_t = _cal_pairs(rec_t, truth, None if Y_test is None else Y_test[c])
        out["reliability"][d] = {"raw": _rel(p_t, y_t), "calibrated": _rel(apply_temperature(p_t, T), y_t)}
    # pooled reliability across dimensions
    P_raw, P_cal, Y = [], [], []
    for c, d in enumerate(DIMS):
        p_t, y_t = _cal_pairs(pair_records(test_res, d), test_truth[:, c], None if Y_test is None else Y_test[c])
        P_raw.append(p_t)
        P_cal.append(apply_temperature(p_t, out["temperatures"][d]))
        Y.append(y_t)
    out["reliability"]["pooled"] = {"raw": _rel(np.concatenate(P_raw), np.concatenate(Y)),
                                    "calibrated": _rel(np.concatenate(P_cal), np.concatenate(Y))}
    # fusion against the overall truth
    eq = LinearBlend()
    fused_eq, _, w_eq = eq.fuse(coupled_test, DIMS)
    fit = LinearBlend().fit_pairwise(coupled_cal, DIMS, calib_overall)
    fused_fit, _, w_fit = fit.fuse(coupled_test, DIMS)
    for name, fz in (("equal", fused_eq), ("learned", fused_fit)):
        s, y = pair_scores_labels(fz.implied(), test_overall)
        out["fused"][name] = _curve(s, y)
        out["fused"][name]["kendall_tau"] = kendall_tau(fz.log_strength, test_overall)
        out["fused"][name]["top3_recall"] = top_k_recall(fz.log_strength, test_overall, 3)
    for d in DIMS:  # single-dimension baselines against the overall truth
        s, y = pair_scores_labels(coupled_test[d].implied(), test_overall)
        out["fused"][f"only_{d}"] = {"auc": roc_auc(s, y), "kendall_tau": kendall_tau(coupled_test[d].log_strength, test_overall)}
    out["blend_weights"] = {"equal": dict(zip(DIMS, map(float, w_eq))), "learned": fit.weights}
    return out, coupled_test


def synthetic_suite(k: int = 40, seed: int = 7, n_seeds: int = 5, judge_kw: dict | None = None, quick: bool = False) -> dict:
    """Everything the figures need, offline. ~1 minute on a laptop."""
    if k is None or isinstance(k, (bool, float)):
        raise ValueError(f"k must be an integer >= 2, got {k!r}")
    try:
        k = int(k)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"k must be an integer >= 2, got {k!r}") from exc
    if k < 2:
        raise ValueError(f"k must be an integer >= 2, got {k!r}")
    if n_seeds is None or isinstance(n_seeds, (bool, float)):
        raise ValueError(f"n_seeds must be an integer >= 1, got {n_seeds!r}")
    try:
        n_seeds = int(n_seeds)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"n_seeds must be an integer >= 1, got {n_seeds!r}") from exc
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be an integer >= 1, got {n_seeds!r}")
    if seed is None or isinstance(seed, (bool, float)):
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    try:
        seed = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}") from exc
    if seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    if not isinstance(quick, bool):
        raise ValueError(f"quick must be a bool, got {quick!r}")
    t0 = time.time()
    # a realistically noisy judge: 3x overconfident, position-biased, with
    # persistent per-pair errors (intransitivity) and per-call noise
    judge_kw = {"opinion_noise": 1.0, "call_noise": 0.8, **(judge_kw or {})}
    res: dict = {"mode": "synthetic", "k": k, "judge": {"overconfidence": 3.0, "position_bias": 0.6, **judge_kw}}
    # 1) ROC + calibration: round robin on a test split, temperatures/blend on a calibration split
    items_c, lat_c, ov_c, L_c, O_c = synthetic_world(k, seed=seed + 1000, prefix="c")
    items_t, lat_t, ov_t, L_t, O_t = synthetic_world(k, seed=seed, prefix="t")
    j_c = synthetic_judge(lat_c, ov_c, seed=seed + 1, **judge_kw)
    j_t = synthetic_judge(lat_t, ov_t, seed=seed + 2, **judge_kw)
    r_c = PairSorter(j_c, "papers", pair_strategy="round_robin").sort(items_c)
    r_t = PairSorter(j_t, "papers", pair_strategy="round_robin").sort(items_t)
    roc, _ = _roc_suite(r_t, L_t, O_t, r_c, L_c, O_c,
                        Y_test=sampled_outcomes(L_t, seed + 3), Y_cal=sampled_outcomes(L_c, seed + 4))
    res.update(roc)

    # 2) cost/quality: Kendall tau (vs true overall) as a function of #pairs, per strategy
    strategies = ["random", "swiss", "active", "referee"]
    seeds = range(2 if quick else n_seeds)
    total = k * (k - 1) // 2
    traj: dict = {s: [] for s in strategies}
    stops: dict = {s: [] for s in strategies + ["active_adaptive"]}
    full_tau = []
    for sd in seeds:
        items, lat, ov, L, O = synthetic_world(k, seed=100 + sd, prefix="x")
        for strat in strategies:
            j = synthetic_judge(lat, ov, seed=200 + sd, **judge_kw)
            curve = []

            def cb(n, fused, curve=curve, O=O):
                curve.append((n, kendall_tau(fused.log_strength, O)))

            adaptive = strat == "referee"
            r = PairSorter(j, "papers", pair_strategy=strat, max_pairs=total, adaptive=adaptive,
                          batch_size=max(2, k // 4), on_round=cb, seed=sd).sort(items)
            traj[strat].append(curve)
            if adaptive:
                stops[strat].append({"pairs": r.usage["pairs"], "tau": kendall_tau(r.fused.log_strength, O),
                                     "reason": r.config["stop_reason"]})
        # adaptive stopping with the plain active strategy
        j = synthetic_judge(lat, ov, seed=200 + sd, **judge_kw)
        r = PairSorter(j, "papers", pair_strategy="active", max_pairs=total, adaptive=True, seed=sd).sort(items)
        stops["active_adaptive"].append({"pairs": r.usage["pairs"], "tau": kendall_tau(r.fused.log_strength, O),
                                         "reason": r.config["stop_reason"]})
        j = synthetic_judge(lat, ov, seed=200 + sd, **judge_kw)
        r = PairSorter(j, "papers", pair_strategy="round_robin").sort(items)
        full_tau.append(kendall_tau(r.fused.log_strength, O))
    grid = np.unique(np.linspace(k // 2, total, 40).astype(int))
    res["tau_vs_pairs"] = {"grid": grid.tolist(), "total_pairs": total, "round_robin_tau": float(np.mean(full_tau)),
                           "round_robin_tau_std": float(np.std(full_tau)), "strategies": {}, "stops": stops}
    for strat, curves in traj.items():
        G = []
        for curve in curves:
            xs = np.array([c[0] for c in curve])
            ys = np.array([c[1] for c in curve])
            # step-interpolate: tau at the largest judged count <= g (NaN before first)
            G.append([ys[xs <= g][-1] if (xs <= g).any() else np.nan for g in grid])
        G = np.array(G, dtype=float)
        means, stds = [], []
        for col in range(G.shape[1]):
            vals = G[:, col]
            fin = vals[np.isfinite(vals)]
            if len(fin) == 0:
                means.append(float("nan"))
                stds.append(float("nan"))
            else:
                means.append(float(np.mean(fin)))
                stds.append(float(np.std(fin)))
        res["tau_vs_pairs"]["strategies"][strat] = {"mean": means, "std": stds}

    # 3) coupling under intransitive noise: PKPD Eq.7 / BT on full round robin (K=12),
    #    and BT vs naive win-rate on a sparse, uneven schedule (35% of pairs)
    noise = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    rob = {"noise": noise, "k": 12, "sparse_frac": 0.35,
           "pkpd_full": [], "bt_full": [], "wlw_full": [], "bt_sparse": [], "wlw_sparse": [], "winrate_sparse": []}
    for nz in noise:
        acc = {key: [] for key in ("pkpd_full", "bt_full", "wlw_full", "bt_sparse", "wlw_sparse", "winrate_sparse")}
        for sd in range(12 if quick else 40):
            items, lat, ov, L, O = synthetic_world(12, seed=500 + sd, prefix="r")
            j = synthetic_judge(lat, ov, seed=600 + sd, opinion_noise=nz, overconfidence=1.0, call_noise=0.3)
            r = PairSorter(j, "papers", pair_strategy="round_robin").sort(items)
            m = r.matrices["evidence"]
            acc["pkpd_full"].append(kendall_tau(couple(m, "pkpd").log_strength, L[:, 0]))
            acc["bt_full"].append(kendall_tau(couple(m, "bt").log_strength, L[:, 0]))
            acc["wlw_full"].append(kendall_tau(couple(m, "wlw").log_strength, L[:, 0]))
            # uneven sparse schedule: strong items meet strong opponents more often (like a Swiss draw)
            rs = np.random.default_rng(700 + sd)
            pairs = list(itertools.combinations(range(12), 2))
            w = np.array([np.exp(-abs(L[a, 0] - L[b, 0])) for a, b in pairs])
            keep = rs.choice(len(pairs), size=int(0.35 * len(pairs)), replace=False, p=w / w.sum())
            sm = PairwiseMatrix(12)
            P_m = m.P
            for n in keep:
                a, b = pairs[n]
                sm.add(a, b, P_m[a, b])
            acc["bt_sparse"].append(kendall_tau(couple(sm, "bt").log_strength, L[:, 0]))
            acc["wlw_sparse"].append(kendall_tau(couple(sm, "wlw").log_strength, L[:, 0]))
            acc["winrate_sparse"].append(kendall_tau(couple(sm, "winrate").log_strength, L[:, 0]))
        for key in acc:
            rob[key].append(float(np.mean(acc[key])))
    res["coupling_robustness"] = rob

    # 4) position bias: single order vs both orders, AUC vs bias magnitude
    biases = [0.0, 0.5, 1.0, 1.5, 2.0]
    pb = {"bias": biases, "one_order": [], "both_orders": []}
    items, lat, ov, L, O = synthetic_world(24, seed=900, prefix="b")
    for b in biases:
        for both, key in ((False, "one_order"), (True, "both_orders")):
            j = synthetic_judge(lat, ov, seed=901, position_bias=b)
            r = PairSorter(j, "papers", pair_strategy="round_robin", both_orders=both, seed=3).sort(items)
            s, y = pair_scores_labels(r.matrices["evidence"].P, L[:, 0])
            pb[key].append(roc_auc(s, y))
    res["position_bias"] = pb

    # 5) Eq.7 sanity: exact recovery on a consistent matrix
    p_true = np.random.default_rng(1).dirichlet(np.ones(8))
    P = p_true[:, None] / (p_true[:, None] + p_true[None, :])
    res["eq7_max_abs_err"] = float(np.max(np.abs(couple(P, "pkpd").posterior - p_true)))
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ----------------------------------------------------------------------------
# real judge


def real_suite(items: list[Item], objective: str, backend, progress=None, meta: bool = True, referee: bool = True) -> dict:
    """Round-robin a labeled dataset with a real judge and measure everything.

    Temperatures + blend weights are cross-fitted: items are split into two
    folds; each fold's pairs are evaluated with parameters fit on the other.
    """
    from .io import labels_of

    t0 = time.time()
    if objective is None:
        objective = ""
    if not isinstance(meta, bool):
        raise ValueError(f"meta must be a bool, got {meta!r}")
    if not isinstance(referee, bool):
        raise ValueError(f"referee must be a bool, got {referee!r}")
    K = len(items)
    if K < 2:
        raise ValueError(f"real_suite requires at least 2 items, got {K}")
    truth = np.column_stack([labels_of(items, d) for d in DIMS])
    overall = labels_of(items, "overall")
    sorter = PairSorter(backend, "papers", objective, pair_strategy="round_robin", progress=progress)
    full = sorter.sort(items)
    usage_full = dict(full.usage)

    # --- ROC per dimension (raw / symmetrized / calibrated / coupled) with 2-fold cross-fitting of T
    rng = np.random.default_rng(0)
    fold = np.zeros(K, dtype=int)
    fold[rng.permutation(K)[: K // 2]] = 1
    out = {"mode": "real", "backend": backend.describe(), "k": K, "objective": objective,
           "per_dim": {}, "fused": {}, "reliability": {}, "temperatures": {}}
    coupled = {}
    P_raw, P_cal, Y = [], [], []
    for c, d in enumerate(DIMS):
        rec = pair_records(full, d)
        t = truth[:, c]
        Ts = {}
        for f in (0, 1):  # fit on pairs fully inside fold f, apply to the rest
            p, y = _cal_pairs([r for r in rec if fold[r[0]] == f and fold[r[1]] == f], t)
            Ts[f] = fit_temperature(p, y)
        T_all = fit_temperature(*_cal_pairs(rec, t))
        out["temperatures"][d] = {"fold0": Ts[0], "fold1": Ts[1], "all": T_all}
        blk = {}
        for which in ("raw", "sym"):
            s, y = _oriented(rec, t, which)
            blk[which] = _curve(s, y)
        # calibrated: every pair scored with the temperature of the *other* fold (alternating orientation for class balance)
        s, y = [], []
        kept = 0
        for i, j, q_ab, q_ba, p_sym in rec:
            if not (np.isfinite(t[i]) and np.isfinite(t[j])) or t[i] == t[j]:
                continue
            if kept % 2:
                i, j = j, i
                p_sym = 1.0 - p_sym
            kept += 1
            T = Ts[1 - fold[i]] if fold[i] == fold[j] else (Ts[0] * Ts[1]) ** 0.5
            p = float(apply_temperature(p_sym, T))
            s.append(p)
            y.append(t[i] > t[j])
            P_raw.append(p_sym)
            P_cal.append(p)
            Y.append(float(t[i] > t[j]))
        blk["cal"] = _curve(np.array(s), np.array(y))
        coupled[d] = couple(full.matrices[d], "auto")
        s, y = pair_scores_labels(coupled[d].implied(), t)
        blk["coupled"] = _curve(s, y)
        blk["coupling"] = coupled[d].method
        blk["kendall_tau"] = _masked_corr(kendall_tau, coupled[d].log_strength, t)
        blk["spearman"] = _masked_corr(spearman, coupled[d].log_strength, t)
        out["per_dim"][d] = blk
        pr, yr = _cal_pairs(rec, t)
        out["reliability"][d] = {"raw": _rel(pr, yr, 5)}
    out["reliability"]["pooled"] = {"raw": _rel(np.array(P_raw), np.array(Y), 10),
                                    "calibrated": _rel(np.array(P_cal), np.array(Y), 10)}

    # --- fusion
    fused_eq, _, w_eq = LinearBlend().fuse(coupled, DIMS)
    s, y = pair_scores_labels(fused_eq.implied(), overall)
    out["fused"]["equal"] = {**_curve(s, y), "kendall_tau": _masked_corr(kendall_tau, fused_eq.log_strength, overall),
                             "top3_recall": top_k_recall(fused_eq.log_strength, overall, 3)}
    for d in DIMS:
        s, y = pair_scores_labels(coupled[d].implied(), overall)
        out["fused"][f"only_{d}"] = {"auc": roc_auc(s, y), "kendall_tau": _masked_corr(kendall_tau, coupled[d].log_strength, overall)}
    fit = LinearBlend().fit_pairwise(coupled, DIMS, overall)  # in-sample, reported as weights only
    out["blend_weights"] = {"equal": dict(zip(DIMS, map(float, w_eq))), "learned_in_sample": fit.weights}

    # --- meta stages (Option B + C) on top of the same judgments
    if meta:
        n0 = backend.usage.questions
        r_meta = PairSorter(backend, "papers", objective, pair_strategy="round_robin", fusion="linear+meta+pairwise",
                           progress=progress).sort(items)
        out["fused"]["meta"] = {"kendall_tau": _masked_corr(kendall_tau, r_meta.fused.log_strength, overall),
                                "top3_recall": top_k_recall(r_meta.fused.log_strength, overall, 3),
                                "extra_questions": backend.usage.questions - n0,
                                **_curve(*pair_scores_labels(r_meta.fused.implied(), overall))}
        out["meta_ranking"] = r_meta.rows()

    # --- cost/quality on the real judge: adaptive strategies reuse cached judgments
    total = K * (K - 1) // 2
    out["tau_vs_pairs"] = {"total_pairs": total, "round_robin_tau": _masked_corr(kendall_tau, fused_eq.log_strength, overall),
                           "runs": {}}
    strategies = ["random", "active"] + (["referee"] if referee else [])
    for strat in strategies:
        curve = []

        def cb(n, fused, curve=curve):
            curve.append([n, _masked_corr(kendall_tau, fused.log_strength, overall)])

        r = PairSorter(backend, "papers", objective, pair_strategy=strat, max_pairs=total, adaptive=True,
                      batch_size=4, on_round=cb, progress=progress).sort(items)
        out["tau_vs_pairs"]["runs"][strat] = {"curve": curve, "stop_pairs": r.usage["pairs"],
                                              "stop_tau": _masked_corr(kendall_tau, r.fused.log_strength, overall),
                                              "reason": r.config["stop_reason"]}
    out["ranking"] = full.rows()
    out["truth_overall"] = {it.id: (float(v) if np.isfinite(v) else None) for it, v in zip(items, overall)}
    out["pairwise"] = {d: np.where(np.isnan(full.matrices[d].P), None, np.round(full.matrices[d].P, 4)).tolist() for d in DIMS}
    out["ids"] = [it.id for it in items]
    out["titles"] = {it.id: it.text.split("\n")[0] for it in items}
    out["usage"] = {"round_robin": usage_full, "total": backend.usage.as_dict()}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _fmt_num(val, fmt: str = ".3f", width: int = 0) -> str:
    if val is None or isinstance(val, bool):
        return f"{'n/a':>{width}}" if width else "n/a"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return f"{'n/a':>{width}}" if width else "n/a"
    if not np.isfinite(fv):
        return f"{'n/a':>{width}}" if width else "n/a"
    s = format(fv, fmt)
    return f"{s:>{width}}" if width else s


def summarize(res: dict) -> str:
    """Human-readable summary table of a suite result."""
    lines = [f"mode: {res['mode']}  K={res['k']}" + (f"  backend: {res['backend']}" if "backend" in res else "")]
    lines.append(f"{'dimension':<14}{'AUC raw':>9}{'AUC sym':>9}{'AUC cal':>9}{'AUC coupled':>13}{'tau':>8}   T")
    for d, b in res["per_dim"].items():
        T = res["temperatures"][d]
        T = T["all"] if isinstance(T, dict) else T
        lines.append(
            f"{d:<14}{_fmt_num(b['raw']['auc'], '.3f', 9)}{_fmt_num(b['sym']['auc'], '.3f', 9)}"
            f"{_fmt_num(b['cal']['auc'], '.3f', 9)}{_fmt_num(b['coupled']['auc'], '.3f', 13)}"
            f"{_fmt_num(b['kendall_tau'], '.3f', 8)}   {_fmt_num(T, '.2f')}"
        )
    for name, b in res["fused"].items():
        extra = f"  tau={_fmt_num(b['kendall_tau'], '.3f')}" if "kendall_tau" in b else ""
        lines.append(f"fused[{name}] AUC={_fmt_num(b['auc'], '.3f')}{extra}")
    rel = res["reliability"]["pooled"]
    lines.append(f"ECE raw={_fmt_num(rel['raw']['ece'], '.3f')}  calibrated={_fmt_num(rel['calibrated']['ece'], '.3f')}")
    tvp = res.get("tau_vs_pairs", {})
    rr_tau = _fmt_num(tvp.get("round_robin_tau"), ".3f")
    if "stops" in tvp:
        for s, v in tvp["stops"].items():
            if v:
                taus = [x["tau"] for x in v if x.get("tau") is not None and np.isfinite(float(x["tau"]))]
                t_mean = float(np.mean(taus)) if taus else float("nan")
                lines.append(f"adaptive[{s}]: {np.mean([x['pairs'] for x in v]):.0f}/{tvp['total_pairs']} pairs, "
                             f"tau={_fmt_num(t_mean, '.3f')} (round robin tau={rr_tau})")
    if "runs" in tvp:
        for s, v in tvp["runs"].items():
            lines.append(f"adaptive[{s}]: {v['stop_pairs']}/{tvp['total_pairs']} pairs, tau={_fmt_num(v.get('stop_tau'), '.3f')} "
                         f"(round robin tau={rr_tau}) — {v['reason']}")
    return "\n".join(lines)


_AUDIT_ITEMS = [
    Item(
        "A_best",
        "Binary search finds a target in a sorted array in O(log n) time by comparing the target to the middle element "
        "and discarding the half that cannot contain it until the element is found or the search range is empty.",
    ),
    Item(
        "B_good",
        "Binary search repeatedly splits the list in half and checks the middle value to narrow down where the target is.",
    ),
    Item(
        "C_weak",
        "Binary search is a searching method that uses the number two to check elements faster than usual.",
    ),
    Item(
        "D_wrong",
        "Binary search scans every element of an unsorted list one by one from left to right in O(n^2) time.",
    ),
]
_AUDIT_TRUTH = {"A_best": 3.0, "B_good": 2.0, "C_weak": 1.0, "D_wrong": 0.0}
_AUDIT_QUESTION = "Which explanation of binary search is more accurate and helpful?"


def _parse_audit_truth(truth, audit_items: list[Item]) -> np.ndarray:
    from .io import _try_float

    if isinstance(truth, dict):
        vals = []
        for it in audit_items:
            raw_v = truth.get(it.id)
            if isinstance(raw_v, bool):
                vals.append(1.0 if raw_v else 0.0)
            else:
                fv = _try_float(raw_v)
                vals.append(float("nan") if fv is None else fv)
        return np.array(vals, dtype=float)
    if isinstance(truth, (str, bytes)):
        raise ValueError(f"truth must be a 1D sequence of length {len(audit_items)} or dict, got {type(truth).__name__}")
    raw_arr = np.asarray(truth, dtype=object)
    if raw_arr.ndim != 1 or len(raw_arr) != len(audit_items):
        raise ValueError(f"truth must be a 1D sequence of length {len(audit_items)}, got shape {raw_arr.shape}")
    parsed = []
    for raw_v in raw_arr.tolist():
        if isinstance(raw_v, bool):
            parsed.append(1.0 if raw_v else 0.0)
        elif raw_v is None or (isinstance(raw_v, str) and not raw_v.strip()):
            parsed.append(float("nan"))
        else:
            try:
                parsed.append(float(raw_v))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"truth contains non-numeric value {raw_v!r}") from exc
    return np.array(parsed, dtype=float)


def audit_judge(
    judge=None,
    *,
    model: str | None = None,
    items=None,
    question: str | None = None,
    truth=None,
    objective: str = "",
    cache: bool | str | os.PathLike | None = False,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
) -> dict:
    """Run a fast pre-flight diagnostic on any judge backend (accuracy, position bias, order-flip rate, calibration spread, speed).

    Defaults to a 4-item unambiguous quality ladder (6 pairs x 2 orders = 12 judgments).
    Supply custom ``items``, ``question``, and optional ``truth`` to audit a judge on your own rubric.
    """
    from .api import as_items, as_judge
    from .backends.base import JudgeBackend
    from .sorter import Dimension, _sanitize_json

    if question is not None and not isinstance(question, str):
        raise ValueError(f"question must be a string or None, got {question!r}")
    if objective is None:
        objective = ""
    elif not isinstance(objective, str):
        raise ValueError(f"objective must be a string or None, got {objective!r}")
    q_clean = question.strip() if isinstance(question, str) else ""
    if items is None:
        audit_items = list(_AUDIT_ITEMS)
        q = q_clean or _AUDIT_QUESTION
        if truth is None:
            truth_arr: np.ndarray | None = np.array([_AUDIT_TRUTH[it.id] for it in audit_items], dtype=float)
        else:
            truth_arr = _parse_audit_truth(truth, audit_items)
    else:
        audit_items, _, _ = as_items(items)
        if len(audit_items) < 2:
            raise ValueError("audit_judge requires at least 2 items")
        q = q_clean or "Which is better?"
        truth_arr = None if truth is None else _parse_audit_truth(truth, audit_items)

    owns_backend = not isinstance(judge, JudgeBackend)
    backend = as_judge(judge, model=model, cache=cache, max_cost_usd=max_cost_usd, max_requests=max_requests)
    try:
        t0 = time.perf_counter()
        res = PairSorter(
            backend,
            [Dimension("quality", q)],
            objective=objective,
            pair_strategy="round_robin",
            both_orders=True,
            refine_rounds=0,
        ).sort(audit_items)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        if owns_backend:
            backend.close()

    diag = res.diagnostics()
    pb = diag["position_bias"]
    raw_probs: list[float] = []
    for row in res.audit:
        if isinstance(row, dict) and row.get("stage") == "pair":
            for key in ("q_ab", "q_ba"):
                v = row.get(key)
                if v is not None and not isinstance(v, bool):
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(fv):
                        raw_probs.append(fv)

    if raw_probs:
        rp = np.clip(np.asarray(raw_probs, dtype=float), 1e-12, 1.0 - 1e-12)
        mean_margin = float(np.mean(np.abs(rp - 0.5)))
        extreme_rate = float(np.mean((rp >= 0.99) | (rp <= 0.01)))
        mean_entropy = float(np.mean(-(rp * np.log2(rp) + (1.0 - rp) * np.log2(1.0 - rp))))
    else:
        mean_margin = extreme_rate = mean_entropy = float("nan")

    tau = _masked_corr(kendall_tau, res.fused.log_strength, truth_arr) if truth_arr is not None else float("nan")
    pw_acc = pairwise_accuracy(res.matrices["quality"].P, truth_arr) if truth_arr is not None else float("nan")

    n_q = max(1, int(res.usage.get("questions") or len(raw_probs) or 1))
    warns: list[str] = []
    failed = False
    if np.isfinite(tau) and tau < 0.5:
        failed = True
        warns.append(f"Low ranking accuracy (Kendall tau={tau:.2f}): try a stronger judge or sharper question.")
    elif np.isfinite(tau) and tau < 0.85:
        warns.append(f"Moderate ranking accuracy (Kendall tau={tau:.2f}): consider a multi-judge jury or clearer guidance.")
    flip_rate = pb.get("order_flip_rate")
    if flip_rate is not None and flip_rate >= 0.5:
        failed = True
        warns.append(f"Severe order-flip rate ({flip_rate:.0%}): judge frequently reverses verdicts when A/B swap.")
    elif flip_rate is not None and flip_rate >= 0.2:
        warns.append(f"Noticeable order-flip rate ({flip_rate:.0%}): keep both_orders=True enabled.")
    bias_mean = pb.get("mean")
    if bias_mean is not None and abs(bias_mean) >= 0.12:
        side = "first (A)" if bias_mean > 0 else "second (B)"
        warns.append(f"Position bias toward {side} option (mean={bias_mean:+.3f}): keep both_orders=True enabled.")
    if np.isfinite(extreme_rate) and extreme_rate >= 0.85:
        warns.append(
            f"Overconfident outputs ({extreme_rate:.0%} of calls >=0.99/<=0.01): consider temperature calibration (`pairsort calibrate`)."
        )
    if np.isfinite(mean_margin) and mean_margin < 0.05:
        failed = True
        warns.append(f"Near-uniform probabilities (mean |p-0.5|={mean_margin:.3f}): judge may not be differentiating candidates.")
    intr = diag["intransitivity_rate"].get("quality")
    if intr is not None and intr > 0.15:
        warns.append(f"High intransitivity ({intr:.0%} cyclic triples): question may bundle conflicting criteria; split into multiple dimensions.")
    lm = diag.get("label_mass")
    if lm is not None and float(lm) < 0.90:
        warns.append(f"Low label mass ({float(lm):.1%}): model probability mass leaked outside valid option labels.")

    verdict = "fail" if failed else ("warn" if warns else "pass")
    return _sanitize_json({
        "backend": backend.describe(),
        "verdict": verdict,
        "warnings": warns,
        "n_items": len(audit_items),
        "n_pairs": int(res.usage.get("pairs", 0)),
        "elapsed_ms": round(elapsed_ms, 1),
        "ms_per_question": round(elapsed_ms / n_q, 1),
        "kendall_tau": round(float(tau), 4) if np.isfinite(tau) else None,
        "pairwise_accuracy": round(float(pw_acc), 4) if np.isfinite(pw_acc) else None,
        "position_bias": pb,
        "intransitivity_rate": intr,
        "coupling_rmse": diag["coupling_rmse"].get("quality"),
        "coupling_agreement": diag["coupling_agreement"].get("quality"),
        "label_mass": lm,
        "confidence": {
            "mean_margin": round(mean_margin, 4) if np.isfinite(mean_margin) else None,
            "extreme_rate": round(extreme_rate, 4) if np.isfinite(extreme_rate) else None,
            "mean_entropy_bits": round(mean_entropy, 4) if np.isfinite(mean_entropy) else None,
        },
        "ranking_ids": res.ids,
        "usage": res.usage,
    })


def format_audit(report: dict) -> str:
    """Plain-English diagnostic summary rendered from :func:`audit_judge`."""
    verdict_s = str(report.get("verdict") or "unknown").upper()
    elapsed_s = _fmt_num(report.get("elapsed_ms"), ".1f")
    ms_q_s = _fmt_num(report.get("ms_per_question"), ".1f")
    lines = [
        f"Judge audit: {report.get('backend', '?')}  [{verdict_s}]",
        f"  latency: {elapsed_s} ms total ({ms_q_s} ms/judgment, {report.get('n_pairs', 0)} pairs)",
    ]
    tau_s = _fmt_num(report.get("kendall_tau"), ".3f")
    pw_s = _fmt_num(report.get("pairwise_accuracy"), ".1%")
    if tau_s != "n/a" or pw_s != "n/a":
        lines.append(f"  accuracy: Kendall tau={tau_s}  pairwise={pw_s}")
    pb = report.get("position_bias") if isinstance(report.get("position_bias"), dict) else {}
    mean_s = _fmt_num(pb.get("mean"), "+.3f")
    if mean_s != "n/a":
        std_s = _fmt_num(pb.get("std"), ".3f")
        flip_s = _fmt_num(pb.get("order_flip_rate"), ".1%")
        lines.append(
            f"  position bias: mean={mean_s} (std={std_s}, order-flip={flip_s})"
        )
    conf = report.get("confidence") if isinstance(report.get("confidence"), dict) else {}
    margin_s = _fmt_num(conf.get("mean_margin"), ".3f")
    if margin_s != "n/a":
        ext_s = _fmt_num(conf.get("extreme_rate"), ".0%")
        ent_raw = _fmt_num(conf.get("mean_entropy_bits"), ".2f")
        ent_s = f"{ent_raw} bits" if ent_raw != "n/a" else "n/a"
        lines.append(
            f"  calibration spread: mean |p-0.5|={margin_s}, "
            f"extreme(>=0.99)={ext_s}, entropy={ent_s}"
        )
    intr_s = _fmt_num(report.get("intransitivity_rate"), ".1%")
    ag_s = _fmt_num(report.get("coupling_agreement"), ".1%")
    if intr_s != "n/a" or ag_s != "n/a":
        lines.append(f"  consistency: intransitivity={intr_s}, coupling agreement={ag_s}")
    lm_s = _fmt_num(report.get("label_mass"), ".1%")
    if lm_s != "n/a":
        lm = float(report["label_mass"])
        warn_s = " (low: mass leaking outside valid labels)" if lm < 0.90 else ""
        lines.append(f"  label mass: {lm_s}{warn_s}")
    u = report.get("usage") if isinstance(report.get("usage"), dict) else {}
    raw_cost = u.get("cost_usd")
    if raw_cost is not None and not isinstance(raw_cost, bool):
        try:
            cost = float(raw_cost)
        except (TypeError, ValueError):
            cost = 0.0
        if np.isfinite(cost) and cost > 0:
            lines.append(f"  usage: {u.get('requests', 0)} requests, ${cost:.5f}")
    if report.get("warnings"):
        lines.append("  notes:")
        for w in report["warnings"]:
            lines.append(f"    - {w}")
    return "\n".join(lines)


__all__ = ["synthetic_suite", "real_suite", "summarize", "synthetic_world", "synthetic_judge", "audit_judge", "format_audit"]
