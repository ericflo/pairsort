"""Hierarchical PKPD: fuse per-dimension posteriors into one ranking.

Each dimension d (e.g. evidence, relevance, contribution) is coupled
separately into posteriors ``P_i^(d)``. Fusion options, in the order the brief
prescribes:

* **Option A — learned linear blend** (default)::

      l_i = sum_d w_d * z_d( logit P_i^(d) ) + b

  ``z_d`` normalizes each dimension (z-score or rank-gauss) so raw probabilities
  from different scales are never averaged. ``w`` is fit by logistic
  regression on labeled pairs (``pairsort calibrate``); without labels, equal
  weights are used, scaled so the fused log-strengths stay on the coupled
  (Bradley–Terry) scale. The fused posterior is ``softmax(l)``.

* **Option B — Jev as meta-judge.** A second-stage Choice call: state = the
  objective + every dimension's scores + the top-m items, question = "which
  item is best overall", candidates = the top-m. Asked in forward and reversed
  option order to cancel position bias, then blended with the fused posterior.

* **Option C — pairwise meta.** For *close* adjacent pairs in the fused
  ranking, ask "A vs B overall, given the dimension assessments", both orders,
  and perform a Bayesian MAP update of the fused log-strengths weighted by
  ``meta_weight``. Only a handful of extra calls, spent exactly where the
  ranking is unsure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

from .backends.base import Choice
from .couple import Coupled, _center_cov, _jacobi_laplacian_pinv, _jacobi_spd_inv
from .metrics import _rankdata
from .pairwise import clip, symmetrize

# ----------------------------------------------------------------------------
# normalization


def zscore(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x.copy()
    sd = float(x.std())
    return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)


def rank_gauss(x) -> np.ndarray:
    """Map average midranks to standard-normal quantiles (tie-preserving, robust to outliers/scale)."""
    x = np.asarray(x, dtype=float)
    k = len(x)
    if k == 0:
        return np.empty(0, dtype=float)
    ranks = _rankdata(x)  # 1-based midranks, ties share exact average rank
    nd = NormalDist()
    return np.array([nd.inv_cdf((float(r) - 0.5) / k) for r in ranks], dtype=float)


NORMALIZERS = {"z": zscore, "rankgauss": rank_gauss, "none": lambda x: np.asarray(x, dtype=float)}


def dimension_features(coupled: dict[str, Coupled], dims: list[str], norm: str = "z") -> np.ndarray:
    """K x D matrix of normalized per-dimension log-strengths (= logit/log P_i^(d))."""
    if not dims:
        raise ValueError("dims must be non-empty")
    if not isinstance(norm, str):
        raise ValueError(f"unknown normalizer {norm!r}; valid: {sorted(NORMALIZERS)}")
    norm_key = norm.strip().lower()
    if norm_key not in NORMALIZERS:
        raise ValueError(f"unknown normalizer {norm!r}; valid: {sorted(NORMALIZERS)}")
    f = NORMALIZERS[norm_key]
    return np.column_stack([f(coupled[d].log_strength) for d in dims])


# ----------------------------------------------------------------------------
# Option A: learned linear blend


def _logreg(X, y, l2: float = 1e-2, fit_intercept: bool = False, iters: int = 100):
    """L2-regularized logistic regression by Armijo-damped Newton / IRLS."""
    if isinstance(l2, bool) or not math.isfinite(float(l2)) or float(l2) < 0.0:
        raise ValueError(f"l2 must be finite and non-negative, got {l2!r}")
    if isinstance(iters, (bool, float)) or int(iters) < 1:
        raise ValueError(f"iters must be an integer >= 1, got {iters!r}")
    if not isinstance(fit_intercept, bool):
        raise ValueError(f"fit_intercept must be a bool, got {fit_intercept!r}")
    iters = int(iters)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"expected 2D design matrix, got shape {X.shape}")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError(f"y must be a 1D array of length {len(X)}, got shape {y.shape}")
    n_feat = X.shape[1]
    if len(X) == 0 or n_feat == 0:
        return np.zeros(n_feat, dtype=float), 0.0
    if not np.all(np.isfinite(X)):
        raise ValueError("design matrix X must contain only finite values")
    if not np.all(np.isfinite(y)) or np.any((y < 0.0) | (y > 1.0)):
        raise ValueError("logistic regression targets y must be finite and lie in [0, 1]")
    if fit_intercept:
        X = np.column_stack([X, np.ones(len(X), dtype=float)])
    w = np.zeros(X.shape[1], dtype=float)
    reg = np.full(X.shape[1], float(l2), dtype=float)
    if fit_intercept:
        reg[-1] = 0.0
    eye = np.eye(len(w), dtype=float)

    def loss(wv: np.ndarray) -> float:
        z = X @ wv
        nll_terms = np.log1p(np.exp(-np.abs(z))) + np.where(z >= 0.0, (1.0 - y) * z, -y * z)
        return float(np.sum(nll_terms) + 0.5 * np.sum(reg * wv * wv))

    cur_loss = loss(w)
    for _ in range(iters):
        z = X @ w
        e = np.exp(-np.abs(z))
        inv = 1.0 / (1.0 + e)
        # Cancellation-free (sigmoid(z) - y) and overflow-free sigmoid(z) * sigmoid(-z).
        p_minus_y = np.where(z >= 0.0, (1.0 - y) - y * e, (1.0 - y) * e - y) * inv
        g = X.T @ p_minus_y + reg * w
        if float(np.max(np.abs(g))) < 1e-10:
            break
        H = (X * (e * inv * inv)[:, None]).T @ X + np.diag(reg) + 1e-9 * eye
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        g_dot_s = float(np.dot(g, step))
        if g_dot_s <= 0.0:
            break
        alpha = 1.0
        while alpha > 1e-8:
            cand = w - alpha * step
            cand_loss = loss(cand)
            if cand_loss <= cur_loss - 1e-4 * alpha * g_dot_s + 1e-14:
                w = cand
                cur_loss = cand_loss
                break
            alpha *= 0.5
        else:
            break
        if float(np.max(np.abs(alpha * step))) < 1e-10:
            break
    if fit_intercept:
        return w[:-1], float(w[-1])
    return w, 0.0


def _fuse_component_ids(coupled: dict[str, Coupled], dims: list[str], mult: np.ndarray, k: int) -> np.ndarray | None:
    """Compute exact connected components across the union of active (non-zero weight) dimensions."""
    if k < 2:
        return None
    active_cids: list[np.ndarray] = []
    for c, d in zip(mult, dims):
        if float(c) == 0.0:
            continue
        cid = getattr(coupled[d], "component_ids", None)
        if cid is None or len(cid) != k:
            return None
        active_cids.append(np.asarray(cid, dtype=int))
    if not active_cids:
        return None
    if len(active_cids) == 1:
        c0 = active_cids[0]
        return c0.copy() if int(c0.max()) > 0 else None
    parent = list(range(k))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for cid in active_cids:
        first_seen: dict[int, int] = {}
        for idx, g in enumerate(cid.tolist()):
            rep = first_seen.get(g)
            if rep is None:
                first_seen[g] = idx
            else:
                ra, rb = _find(rep), _find(idx)
                if ra != rb:
                    parent[rb] = ra
    remap: dict[int, int] = {}
    out = np.empty(k, dtype=int)
    for i in range(k):
        r = _find(i)
        if r not in remap:
            remap[r] = len(remap)
        out[i] = remap[r]
    return out if len(remap) > 1 else None


def _merge_component_ids(comp_ids: np.ndarray | None, pairs: list[tuple[int, int]]) -> np.ndarray | None:
    """Update ``component_ids`` after adding direct connecting ``pairs``."""
    if comp_ids is None:
        return None
    k = len(comp_ids)
    if k < 2:
        return None
    parent = list(range(k))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first_seen: dict[int, int] = {}
    for idx, g in enumerate(np.asarray(comp_ids, dtype=int).tolist()):
        rep = first_seen.get(g)
        if rep is None:
            first_seen[g] = idx
        else:
            ra, rb = _find(rep), _find(idx)
            if ra != rb:
                parent[rb] = ra
    for a, b in pairs:
        ra, rb = _find(int(a)), _find(int(b))
        if ra != rb:
            parent[rb] = ra
    remap: dict[int, int] = {}
    out = np.empty(k, dtype=int)
    for i in range(k):
        r = _find(i)
        if r not in remap:
            remap[r] = len(remap)
        out[i] = remap[r]
    return out if len(remap) > 1 else None


@dataclass
class LinearBlend:
    """Option A. ``weights`` maps dimension -> w_d (None = equal weights)."""

    weights: dict | None = None
    bias: float = 0.0
    #: relative importance per dimension (e.g. {"useful": 2, "easy": 1}); used only when ``weights`` is unset
    relative: dict | None = None
    norm: str = "z"
    fitted: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.norm, str):
            raise ValueError(f"unknown normalizer {self.norm!r}; valid: {sorted(NORMALIZERS)}")
        norm_key = self.norm.strip().lower()
        if norm_key not in NORMALIZERS:
            raise ValueError(f"unknown normalizer {self.norm!r}; valid: {sorted(NORMALIZERS)}")
        self.norm = norm_key
        if isinstance(self.bias, bool) or not math.isfinite(float(self.bias)):
            raise ValueError(f"bias must be finite, got {self.bias!r}")
        self.bias = float(self.bias)
        for fname in ("weights", "relative"):
            mapping = getattr(self, fname)
            if mapping is not None:
                if not isinstance(mapping, dict):
                    raise TypeError(f"{fname} must be a dict or None, got {type(mapping).__name__}")
                for k, v in mapping.items():
                    if isinstance(v, bool) or not math.isfinite(float(v)):
                        raise ValueError(f"{fname}[{k!r}] must be finite, got {v!r}")

    def resolve_weights(self, coupled: dict[str, Coupled], dims: list[str]) -> np.ndarray:
        if self.weights:
            return np.array([float(self.weights.get(d, 0.0)) for d in dims], dtype=float)
        if not dims:
            return np.zeros(0, dtype=float)
        # Scale normalized features back to the coupled (Bradley–Terry) log-strength scale,
        # so when every dimension agrees exactly, the fused log-strength equals the per-dimension
        # log-strength. For norm="none", features are already on the log-strength scale.
        if self.norm == "none":
            scale = 1.0
        else:
            sd = float(np.mean([np.std(coupled[d].log_strength) for d in dims]))
            scale = sd if sd > 1e-9 else 1.0
        if self.relative:
            r = np.array([float(self.relative.get(d, 1.0)) for d in dims], dtype=float)
            tot = float(np.sum(np.abs(r)))
            return scale * r / tot if tot > 0.0 else np.zeros(len(dims), dtype=float)
        return np.full(len(dims), scale / len(dims), dtype=float)

    def _effective_multipliers(self, coupled: dict[str, Coupled], dims: list[str], w: np.ndarray) -> np.ndarray:
        """Linear sensitivity d(lin)/d(log_strength_d) for propagating covariance."""
        mult = np.zeros(len(dims), dtype=float)
        for idx, d in enumerate(dims):
            if self.norm == "none":
                mult[idx] = w[idx]
            else:
                sd = float(np.std(coupled[d].log_strength))
                # When log_strength is flat (e.g. all 0.5 ties or symmetric cycle), resolve_weights
                # falls back to scale=1.0 on the raw log-strength scale — preserve Laplace covariance
                # instead of collapsing uncertainty to zero.
                mult[idx] = (w[idx] / sd) if sd > 1e-9 else w[idx]
        return mult

    def fuse(self, coupled: dict[str, Coupled], dims: list[str]) -> tuple[Coupled, np.ndarray, np.ndarray]:
        Z = dimension_features(coupled, dims, self.norm)
        w = self.resolve_weights(coupled, dims)
        lin = Z @ w + self.bias
        K = len(lin)
        if K == 0:
            return Coupled(np.empty(0, dtype=float), "linear", log_strength=np.empty(0, dtype=float)), Z, w
        ls = lin - lin.mean()
        post = np.exp(ls - ls.max())
        post /= post.sum()

        # Propagate Laplace covariance / standard errors across active (non-zero weight)
        # dimensions cleanly, so zero-weighted non-BT dimensions never discard active BT
        # covariance and 0.0 * inf never yields NaN.
        mult = self._effective_multipliers(coupled, dims, w)
        cov = None
        stderr = None
        active = [(float(c), d) for c, d in zip(mult, dims) if float(c) != 0.0]
        check_dims = [d for _, d in active] if active else list(dims)
        if check_dims and all(coupled[d].cov is not None for d in check_dims):
            cov = np.zeros((K, K), dtype=float)
            unobs = np.zeros(K, dtype=bool)
            for cf, d in active:
                cov = cov + (cf * cf) * coupled[d].cov
                if coupled[d].stderr is not None:
                    unobs |= ~np.isfinite(np.asarray(coupled[d].stderr, dtype=float))
            cov = 0.5 * (cov + cov.T)
            stderr = np.where(unobs, np.inf, np.sqrt(np.maximum(np.diag(cov), 0.0)))
        elif check_dims and all(coupled[d].stderr is not None for d in check_dims):
            var = np.zeros(K, dtype=float)
            for cf, d in active:
                var = var + (cf * cf) * (coupled[d].stderr ** 2)
            stderr = np.sqrt(np.maximum(var, 0.0))

        comp_ids = _fuse_component_ids(coupled, dims, mult, K)
        return Coupled(post, "linear", log_strength=ls, stderr=stderr, cov=cov, component_ids=comp_ids), Z, w

    # -- fitting -------------------------------------------------------------
    def fit_pairwise(self, coupled: dict[str, Coupled], dims: list[str], truth, l2: float = 1e-2) -> "LinearBlend":
        """Fit w on labeled pairs: P(i beats j) = sigmoid(w . (z_i - z_j))."""
        Z = dimension_features(coupled, dims, self.norm)
        truth = np.asarray(truth, dtype=float)
        K = len(Z)
        if truth.ndim != 1:
            raise ValueError(f"truth must be a 1D array of length {K}, got shape {truth.shape}")
        if len(truth) != K:
            raise ValueError(f"truth length ({len(truth)}) must match item count ({K})")
        iu, ju = np.triu_indices(K, k=1)
        ti, tj = truth[iu], truth[ju]
        valid = np.isfinite(ti) & np.isfinite(tj) & (ti != tj)
        if not np.any(valid):
            self.weights = {d: 0.0 for d in dims}
            self.bias = 0.0
            self.fitted = True
            return self
        vi, vj = iu[valid], ju[valid]
        diff = Z[vi] - Z[vj]
        y_fwd = (truth[vi] > truth[vj]).astype(float)
        X = np.vstack([diff, -diff])
        y = np.concatenate([y_fwd, 1.0 - y_fwd])
        w, _ = _logreg(X, y, l2=l2)
        self.weights = {d: float(v) for d, v in zip(dims, w)}
        self.bias = 0.0
        self.fitted = True
        return self

    def fit_pointwise(self, coupled: dict[str, Coupled], dims: list[str], labels, l2: float = 1e-2) -> "LinearBlend":
        """Fit w, b on binary item labels (e.g. accepted / rejected)."""
        Z = dimension_features(coupled, dims, self.norm)
        labels = np.asarray(labels, dtype=float)
        if labels.ndim != 1:
            raise ValueError(f"labels must be a 1D array of length {len(Z)}, got shape {labels.shape}")
        if len(labels) != len(Z):
            raise ValueError(f"labels length ({len(labels)}) must match item count ({len(Z)})")
        valid = np.isfinite(labels)
        if not np.any(valid):
            self.weights = {d: 0.0 for d in dims}
            self.bias = 0.0
            self.fitted = True
            return self
        y_val = labels[valid]
        if np.any((y_val < 0.0) | (y_val > 1.0)):
            raise ValueError(
                "fit_pointwise expects binary/probability labels in [0, 1] "
                "(use fit_pairwise for continuous scores)"
            )
        w, b = _logreg(Z[valid], y_val, l2=l2, fit_intercept=True)
        self.weights = {d: float(v) for d, v in zip(dims, w)}
        self.bias = b
        self.fitted = True
        return self


# ----------------------------------------------------------------------------
# Option B: Jev as meta-judge

META_QUESTION = (
    "Considering the objective and all of the per-dimension assessments in the state, "
    "which item is the best overall?"
)
PAIR_META_QUESTION = (
    "Considering the objective and the per-dimension assessments in the state, "
    "which of these two items is better overall?"
)


def _assessments(items, idx, coupled, dims) -> dict:
    out = {}
    for i in idx:
        row = {}
        for d in dims:
            c = coupled[d]
            row[d] = {"posterior": round(float(c.posterior[i]), 4), "rank": int(c.ranks[i]) + 1, "of": len(c.posterior)}
        out[items[i].id] = row
    return out


@dataclass
class MetaResult:
    kind: str
    candidates: list = field(default_factory=list)  # item indices asked about
    probs: list = field(default_factory=list)  # meta-judge probabilities (debiased)
    raw: list = field(default_factory=list)
    changed: bool = False


def _meta_judge_post(order, items, fused: Coupled, ans: dict, alpha: float, meta_temperature: float):
    p = np.array([(ans["meta_fwd"][items[i].id] + ans["meta_rev"][items[i].id]) / 2.0 for i in order], dtype=float)
    p = np.where(np.isfinite(p) & (p > 0.0), p, 0.0)
    p_tot = float(p.sum())
    p = (p / p_tot) if p_tot > 0.0 else np.full(len(order), 1.0 / len(order), dtype=float)
    # Bayesian logarithmic opinion pool directly in log-strength space preserving total mass on
    # the top-m subset: exact identity at alpha=0 at any separation, without 1e-12/1e-300 underflow.
    new_ls = np.array(fused.log_strength, dtype=float, copy=True)
    sub_ls = new_ls[order]
    sub_max = float(sub_ls.max())
    log_sum_order = sub_max + math.log(float(np.sum(np.exp(sub_ls - sub_max))))
    log_prior = sub_ls - log_sum_order
    if alpha == 0.0:
        score = log_prior
    else:
        log_pm_raw = np.log(np.maximum(p, 1e-12)) / meta_temperature
        pm_max = float(log_pm_raw.max())
        log_pm = log_pm_raw - (pm_max + math.log(float(np.sum(np.exp(log_pm_raw - pm_max)))))
        score = (1.0 - alpha) * log_prior + alpha * log_pm
    sc_max = float(score.max())
    log_sub_post = score - (sc_max + math.log(float(np.sum(np.exp(score - sc_max)))))
    new_ls[order] = log_sum_order + log_sub_post
    new_ls = new_ls - new_ls.mean()
    post = np.exp(new_ls - new_ls.max())
    post = post / post.sum()
    meta_pairs = [(int(order[0]), int(o)) for o in order[1:]] if len(order) >= 2 else []
    new_cids = _merge_component_ids(getattr(fused, "component_ids", None), meta_pairs)
    new = Coupled(post, "linear+meta", log_strength=new_ls, stderr=fused.stderr, cov=fused.cov, component_ids=new_cids)
    res = MetaResult(
        "meta",
        candidates=[int(i) for i in order],
        probs=[float(x) for x in p],
        raw=[ans["meta_fwd"], ans["meta_rev"]],
        changed=bool(new.order[0] != fused.order[0]),
    )
    return new, res


def _validate_meta_params(alpha: float, meta_temperature: float) -> tuple[float, float]:
    if isinstance(alpha, bool) or isinstance(meta_temperature, bool):
        raise ValueError(f"meta parameters must be numeric, not booleans: alpha={alpha!r}, meta_temperature={meta_temperature!r}")
    a = float(alpha)
    t = float(meta_temperature)
    if not math.isfinite(a) or not (0.0 <= a <= 1.0):
        raise ValueError(f"meta alpha must be in [0, 1], got {alpha!r}")
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"meta_temperature must be positive and finite, got {meta_temperature!r}")
    return a, t


def meta_judge(backend, objective, items, coupled, dims, fused: Coupled, top_m: int = 5, alpha: float = 0.5,
               meta_temperature: float = 2.0) -> tuple[Coupled, MetaResult]:
    """Option B. Returns (new fused Coupled, MetaResult)."""
    if top_m is None or isinstance(top_m, (bool, float)):
        raise ValueError(f"top_m must be an integer, got {top_m!r}")
    try:
        top_m_i = int(top_m)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"top_m must be an integer, got {top_m!r}") from exc
    a, t = _validate_meta_params(alpha, meta_temperature)
    order = list(fused.order[: min(max(0, top_m_i), len(items), 26)])
    if len(order) < 2:
        return fused, MetaResult("meta")
    state = {
        "objective": objective,
        "dimensions": dims,
        "assessments": _assessments(items, order, coupled, dims),
    }
    fwd = {items[i].id: f"[{items[i].id}] {items[i].text}" for i in order}
    rev = dict(reversed(list(fwd.items())))
    ans = backend.system_one(state, {"meta_fwd": Choice(META_QUESTION, fwd), "meta_rev": Choice(META_QUESTION, rev)})
    return _meta_judge_post(order, items, fused, ans, a, t)


async def ameta_judge(backend, objective, items, coupled, dims, fused: Coupled, top_m: int = 5, alpha: float = 0.5,
                      meta_temperature: float = 2.0) -> tuple[Coupled, MetaResult]:
    """Async counterpart to :func:`meta_judge`."""
    if top_m is None or isinstance(top_m, (bool, float)):
        raise ValueError(f"top_m must be an integer, got {top_m!r}")
    try:
        top_m_i = int(top_m)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"top_m must be an integer, got {top_m!r}") from exc
    a, t = _validate_meta_params(alpha, meta_temperature)
    order = list(fused.order[: min(max(0, top_m_i), len(items), 26)])
    if len(order) < 2:
        return fused, MetaResult("meta")
    state = {
        "objective": objective,
        "dimensions": dims,
        "assessments": _assessments(items, order, coupled, dims),
    }
    fwd = {items[i].id: f"[{items[i].id}] {items[i].text}" for i in order}
    rev = dict(reversed(list(fwd.items())))
    ans = await backend.asystem_one(state, {"meta_fwd": Choice(META_QUESTION, fwd), "meta_rev": Choice(META_QUESTION, rev)})
    return _meta_judge_post(order, items, fused, ans, a, t)


# ----------------------------------------------------------------------------
# Option C: pairwise meta on close pairs


def close_pairs(fused: Coupled, top_n: int, margin: float) -> list[tuple[int, int]]:
    """Adjacent pairs in the fused ranking (within the top-n) whose implied
    probability is within ``margin`` of a coin flip."""
    if top_n is None or isinstance(top_n, (bool, float)):
        raise ValueError(f"top_n must be an integer (not booleans or floats), got {top_n!r}")
    if margin is None or isinstance(margin, bool):
        raise ValueError(f"close_pairs margin must be numeric (not booleans), got {margin!r}")
    try:
        n_top = max(0, int(top_n))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"top_n must be an integer, got {top_n!r}") from exc
    try:
        mf = float(margin)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"close_pairs margin must be numeric, got {margin!r}") from exc
    if not math.isfinite(mf) or mf < 0.0:
        raise ValueError(f"margin must be finite and >= 0, got {margin!r}")
    if n_top < 2:
        return []
    order = list(fused.order[:n_top])
    out = []
    for a, b in zip(order, order[1:]):
        if abs(float(fused.implied(a, b)) - 0.5) < mf:
            out.append((int(a), int(b)))
    return out


def _laplace_pairwise_update(theta0: np.ndarray, obs: list[tuple[int, int, float]], weight: float) -> np.ndarray:
    """Strictly concave MAP update of log-strengths with Gaussian prior at ``theta0``.

    Maximizes:
        -0.5 * ||theta - theta0||^2 + weight * sum_{(a,b,p)} [p*(theta_a - theta_b) - log(1 + exp(theta_a - theta_b))]

    Only items appearing in ``obs`` are perturbed; overlapping pairs are resolved
    jointly and transitively without corrupting non-adjacent ranks.
    """
    if not obs or weight <= 0.0:
        return theta0.copy()
    involved = sorted({idx for a, b, _ in obs for idx in (a, b)})
    pos = {idx: n for n, idx in enumerate(involved)}
    m = len(involved)
    t0 = theta0[involved].copy()
    t = t0.copy()
    eye = np.eye(m, dtype=float)
    local_obs = [(pos[a], pos[b], float(clip(p, 1e-4))) for a, b, p in obs]

    def objective(tv: np.ndarray) -> float:
        val = -0.5 * float(np.sum((tv - t0) ** 2))
        for ia, ib, p in local_obs:
            d = float(tv[ia] - tv[ib])
            # Exact non-positive cancellation-free form of p*d - log(1 + exp(d)).
            loss = math.log1p(math.exp(-abs(d))) + ((1.0 - p) * d if d >= 0.0 else -p * d)
            val -= weight * loss
        return val

    cur_obj = objective(t)
    for _ in range(30):
        g = -(t - t0)
        H = eye.copy()
        for ia, ib, p in local_obs:
            d = float(t[ia] - t[ib])
            e = math.exp(-abs(d))
            inv_1pe = 1.0 / (1.0 + e)
            # Cancellation-free (p - sigmoid(d)) and sigmoid(d) * sigmoid(-d).
            if d >= 0.0:
                p_minus_pr = (p * e - (1.0 - p)) * inv_1pe
            else:
                p_minus_pr = (p - (1.0 - p) * e) * inv_1pe
            diff = weight * p_minus_pr
            g[ia] += diff
            g[ib] -= diff
            w_curv = weight * (e * inv_1pe * inv_1pe)
            H[ia, ia] += w_curv
            H[ib, ib] += w_curv
            H[ia, ib] -= w_curv
            H[ib, ia] -= w_curv
        if float(np.max(np.abs(g))) < 1e-10:
            break
        step = np.linalg.solve(H, g)
        g_dot_s = float(np.dot(g, step))
        alpha = 1.0
        while alpha > 1e-8:
            cand = t + alpha * step
            cand_obj = objective(cand)
            if cand_obj >= cur_obj + 1e-4 * alpha * g_dot_s - 1e-14:
                t = cand
                cur_obj = cand_obj
                break
            alpha *= 0.5
        else:
            break
        if float(np.max(np.abs(alpha * step))) < 1e-10:
            break

    out = theta0.copy()
    out[involved] = t
    return out - out.mean()


def _pairwise_meta_prep(objective, items, coupled, dims, pairs):
    reqs = []
    for a, b in pairs:
        state = {"objective": objective, "dimensions": dims, "assessments": _assessments(items, [a, b], coupled, dims)}
        A = f"[{items[a].id}] {items[a].text}"
        B = f"[{items[b].id}] {items[b].text}"
        reqs.append((state, {"ab": Choice(PAIR_META_QUESTION, {"A": A, "B": B}), "ba": Choice(PAIR_META_QUESTION, {"A": B, "B": A})}))
    return reqs


def _update_meta_cov_precision(
    fused_cov: np.ndarray,
    prev_unobs: np.ndarray,
    fused_cids: np.ndarray | None,
    obs_curv: list[tuple[int, int, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact precision-space Laplace covariance update when ``fused`` has unobserved or disconnected modes."""
    K = fused_cov.shape[0]
    H_post = np.zeros((K, K), dtype=float)
    parent = list(range(K))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _invert_prior_block(idx: np.ndarray) -> None:
        if len(idx) == 1:
            i0 = int(idx[0])
            v0 = float(fused_cov[i0, i0])
            if v0 > 0.0:
                H_post[i0, i0] = 1.0 / v0
            return
        blk = 0.5 * (fused_cov[np.ix_(idx, idx)] + fused_cov[np.ix_(idx, idx)].T)
        scale = max(float(np.max(np.abs(blk))), 1e-30)
        if float(np.max(np.abs(blk.sum(axis=1)))) <= 1e-7 * scale:
            H_blk, _ = _jacobi_laplacian_pinv(blk, rcond=1e-13)
        else:
            H_blk, _ = _jacobi_spd_inv(blk, rcond=1e-13)
        H_post[np.ix_(idx, idx)] = H_blk

    if fused_cids is None:
        obs_idx = np.flatnonzero(~prev_unobs)
        if len(obs_idx) >= 1:
            _invert_prior_block(obs_idx)
            r0 = _find(int(obs_idx[0]))
            for u in obs_idx[1:].tolist():
                parent[_find(int(u))] = r0
    else:
        for cid in np.unique(fused_cids).tolist():
            idx = np.flatnonzero((fused_cids == cid) & (~prev_unobs))
            if len(idx) >= 1:
                _invert_prior_block(idx)
                r0 = _find(int(idx[0]))
                for u in idx[1:].tolist():
                    parent[_find(int(u))] = r0

    for a, b, w_curv in obs_curv:
        if w_curv > 0.0:
            H_post[a, a] += w_curv
            H_post[b, b] += w_curv
            H_post[a, b] -= w_curv
            H_post[b, a] -= w_curv
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

    groups: dict[int, list[int]] = {}
    for i in range(K):
        groups.setdefault(_find(i), []).append(i)

    cov_post = np.zeros((K, K), dtype=float)
    stderr_post = np.full(K, np.inf, dtype=float)
    for nodes in groups.values():
        idx = np.array(nodes, dtype=int)
        if len(idx) == 1:
            i0 = int(idx[0])
            if not prev_unobs[i0] and H_post[i0, i0] > 0.0:
                v0 = 1.0 / float(H_post[i0, i0])
                cov_post[i0, i0] = v0
                stderr_post[i0] = math.sqrt(v0)
            continue
        H_c = 0.5 * (H_post[np.ix_(idx, idx)] + H_post[np.ix_(idx, idx)].T)
        scale = max(float(np.max(np.abs(H_c))), 1e-30)
        if float(np.max(np.abs(H_c.sum(axis=1)))) <= 1e-7 * scale:
            cov_c, bad_c = _jacobi_laplacian_pinv(H_c, rcond=1e-13)
        else:
            cov_raw_c, bad_c = _jacobi_spd_inv(H_c, rcond=1e-13)
            cov_c = _center_cov(cov_raw_c)
        cov_post[np.ix_(idx, idx)] = cov_c
        stderr_post[idx] = np.where(bad_c, np.inf, np.sqrt(np.maximum(np.diag(cov_c), 1e-12)))
    return cov_post, stderr_post


def _pairwise_meta_post(items, fused: Coupled, pairs, answers, meta_weight: float):
    w_meta = _check_meta_weight(meta_weight)
    obs: list[tuple[int, int, float]] = []
    probs: list[float] = []
    raw_rows = []
    for (a, b), ans in zip(pairs, answers):
        q_ab, q_ba = float(ans["ab"]["A"]), float(ans["ba"]["A"])
        p = float(symmetrize(q_ab, q_ba))  # P(a beats b) overall, debiased
        probs.append(p)
        obs.append((a, b, p))
        raw_rows.append((a, b, q_ab, q_ba, p))

    new_ls = _laplace_pairwise_update(fused.log_strength, obs, weight=w_meta)
    post = np.exp(new_ls - new_ls.max())
    post /= post.sum()

    # Propagate new direct pairwise evidence into the Laplace posterior covariance.
    cov_post = fused.cov
    stderr_post = fused.stderr
    if w_meta > 0.0 and obs:
        obs_curv: list[tuple[int, int, float]] = []
        for a, b, _ in obs:
            e = math.exp(-abs(float(new_ls[a] - new_ls[b])))
            obs_curv.append((a, b, w_meta * (e / ((1.0 + e) ** 2))))
        if fused.cov is not None and np.all(np.isfinite(fused.cov)):
            prev_unobs = (
                ~np.isfinite(np.asarray(fused.stderr, dtype=float))
                if fused.stderr is not None
                else np.zeros(len(fused.cov), dtype=bool)
            )
            fused_cids = getattr(fused, "component_ids", None)
            if fused_cids is not None or bool(np.any(prev_unobs)):
                # Exact precision-space update avoids pinning unobserved items or disconnected
                # component means to zero variance (which Sherman-Morrison on singular cov would do).
                cov_post, stderr_post = _update_meta_cov_precision(fused.cov, prev_unobs, fused_cids, obs_curv)
            else:
                cov_post = np.array(fused.cov, dtype=float, copy=True)
                for a, b, w_curv in obs_curv:
                    if w_curv > 0.0:
                        v = cov_post[:, a] - cov_post[:, b]
                        denom = 1.0 + w_curv * float(v[a] - v[b])
                        if denom > 1e-12:
                            cov_post -= (w_curv / denom) * np.outer(v, v)
                cov_post = 0.5 * (cov_post + cov_post.T)
                stderr_post = np.sqrt(np.maximum(np.diag(cov_post), 0.0))
        elif fused.stderr is not None:
            se_arr = np.asarray(fused.stderr, dtype=float)
            valid_se = np.isfinite(se_arr) & (se_arr > 0.0)
            safe_var = np.where(valid_se, se_arr * se_arr, 1.0)
            prec = np.where(valid_se, 1.0 / safe_var, 0.0)
            for a, b, w_curv in obs_curv:
                prec[a] += w_curv
                prec[b] += w_curv
            stderr_post = np.where(prec > 1e-15, 1.0 / np.sqrt(np.maximum(prec, 1e-15)), np.inf)

    new_cids = _merge_component_ids(getattr(fused, "component_ids", None), [(a, b) for a, b, _ in obs])
    new = Coupled(post, fused.method + "+pairmeta", log_strength=new_ls, stderr=stderr_post, cov=cov_post, component_ids=new_cids)

    old_ranks = fused.ranks
    new_ranks = new.ranks
    audit = []
    for a, b, q_ab, q_ba, p in raw_rows:
        swapped = bool((old_ranks[a] < old_ranks[b]) != (new_ranks[a] < new_ranks[b]))
        audit.append({
            "stage": "pairwise-meta",
            "a": items[a].id,
            "b": items[b].id,
            "q_ab": q_ab,
            "q_ba": q_ba,
            "p": p,
            "fused_implied": float(fused.implied(a, b)),
            "swapped": swapped,
        })
    res = MetaResult(
        "pairwise-meta",
        candidates=[[int(a), int(b)] for a, b in pairs],
        probs=probs,
        changed=bool(list(new.order) != list(fused.order)),
    )
    return new, res, audit


def _check_meta_weight(meta_weight: float) -> float:
    if meta_weight is None or isinstance(meta_weight, bool):
        raise ValueError(f"meta_weight must be finite and non-negative, got {meta_weight!r}")
    try:
        w_meta = float(meta_weight)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"meta_weight must be finite and non-negative, got {meta_weight!r}") from exc
    if not math.isfinite(w_meta) or w_meta < 0.0:
        raise ValueError(f"meta_weight must be finite and non-negative, got {meta_weight!r}")
    return w_meta


def pairwise_meta(
    backend,
    objective,
    items,
    coupled,
    dims,
    fused: Coupled,
    pairs: list[tuple[int, int]],
    meta_weight: float = 3.0,
) -> tuple[Coupled, MetaResult, list[dict]]:
    """Option C. Returns (re-coupled Coupled, MetaResult, audit rows)."""
    w_meta = _check_meta_weight(meta_weight)
    if not pairs:
        return fused, MetaResult("pairwise-meta"), []
    reqs = _pairwise_meta_prep(objective, items, coupled, dims, pairs)
    answers = backend.system_one_many(reqs)
    return _pairwise_meta_post(items, fused, pairs, answers, w_meta)


async def apairwise_meta(
    backend,
    objective,
    items,
    coupled,
    dims,
    fused: Coupled,
    pairs: list[tuple[int, int]],
    meta_weight: float = 3.0,
) -> tuple[Coupled, MetaResult, list[dict]]:
    """Async counterpart to :func:`pairwise_meta`."""
    w_meta = _check_meta_weight(meta_weight)
    if not pairs:
        return fused, MetaResult("pairwise-meta"), []
    reqs = _pairwise_meta_prep(objective, items, coupled, dims, pairs)
    answers = await backend.asystem_one_many(reqs)
    return _pairwise_meta_post(items, fused, pairs, answers, w_meta)


def gap(post) -> float:
    arr = np.asarray(post, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"gap requires a 1D posterior vector, got shape {arr.shape}")
    s = np.sort(arr)[::-1]
    return float(s[0] - s[1]) if len(s) > 1 else math.inf


# ----------------------------------------------------------------------------
# Jev as referee: pick the next most-informative pair(s), or say STOP.

REFEREE_QUESTION = (
    "You are refereeing a pairwise ranking. Given the current ranking (with posteriors and uncertainty), "
    "the comparisons already made, and the recent stability of the ranking, which candidate comparison "
    "would most reduce uncertainty about the final ordering — especially near the top? If further "
    "comparisons would have diminishing returns because the ranking is already stable, choose STOP."
)


def _referee_prep(objective, items, fused: Coupled, candidates, asked, total: int, history):
    # Cap at 25 candidate pairs so candidate options + STOP <= 26 (fits A..Z for LLM judges).
    candidates = list(candidates)[:25]
    order = list(fused.order)
    rank_pos = {i: r + 1 for r, i in enumerate(order)}
    se = fused.stderr if fused.stderr is not None else np.full(len(items), float("nan"))
    # On large K (>30), keep the top 20 items plus every item referenced by candidates to avoid prompt bloat.
    if len(order) > 30:
        cand_items = {idx for a, b in candidates for idx in (a, b)}
        keep_order = [i for r, i in enumerate(order) if r < 20 or i in cand_items]
        truncated = True
    else:
        keep_order = order
        truncated = False
    ranking = [
        {
            "rank": rank_pos[i],
            "id": items[i].id,
            "posterior": round(float(fused.posterior[i]), 4),
            "uncertainty": round(float(se[i]), 3) if math.isfinite(float(se[i])) else None,
            "summary": items[i].text.split("\n")[0][:120],
        }
        for i in keep_order
    ]
    info = {}
    options = {}
    for n, (i, j) in enumerate(candidates, 1):
        p = float(fused.implied(i, j))
        pair_se = fused.pair_stderr(i, j)
        e_ij = math.exp(-abs(float(fused.log_strength[i] - fused.log_strength[j])))
        pq = e_ij / ((1.0 + e_ij) ** 2)
        if math.isinf(pair_se):
            info_str = "high (unobserved/bridge)"
        else:
            score = pq * (pair_se ** 2) if math.isfinite(pair_se) else pq
            info_str = f"{score:.4f}"
        info[f"pair_{n}"] = (i, j)
        options[f"pair_{n}"] = (
            f"compare [{items[i].id}] (rank {rank_pos[i]}) vs [{items[j].id}] "
            f"(rank {rank_pos[j]}); current P(first wins)={p:.2f}; info={info_str}"
        )
    options["STOP"] = "STOP: the ranking is stable enough; more comparisons have diminishing returns"
    state = {
        "objective": objective,
        "n_items": len(items),
        "pairs_used": len(asked),
        "pairs_possible": total,
        "stability": [
            {
                "pairs": h["pairs"],
                "kendall_tau_vs_previous": None if (h["tau_vs_prev"] is None or not math.isfinite(h["tau_vs_prev"])) else round(float(h["tau_vs_prev"]), 4),
            }
            for h in history[-6:]
        ],
        "ranking": ranking,
    }
    if truncated:
        state["ranking_note"] = f"showing top 20 and candidate items out of {len(items)} total"
    return state, options, info


def _referee_post(items, ans: dict, info: dict, n_pick: int):
    if isinstance(n_pick, (bool, float)):
        raise ValueError(f"n_pick must be an integer, got {n_pick!r}")
    p_stop = float(ans.get("STOP", 0.0))
    ranked = sorted((k for k in info), key=lambda k: -ans.get(k, 0.0))
    k_pick = max(0, int(n_pick))
    stop = p_stop >= 0.5 or not ranked or k_pick == 0
    picks = [] if stop else [info[k] for k in ranked[:k_pick]]
    verdict = {
        "p_stop": p_stop,
        "stop": stop,
        "picked": [[items[i].id, items[j].id] for i, j in picks],
        "probs": {k: round(float(v), 4) for k, v in ans.items()},
    }
    return picks, verdict


def referee(backend, objective, items, fused: Coupled, candidates, asked, total: int, history, n_pick: int) -> tuple[list[tuple[int, int]], dict]:
    """One referee call. Returns (chosen pairs, verdict dict for the audit log)."""
    state, options, info = _referee_prep(objective, items, fused, candidates, asked, total, history)
    ans = backend.system_one(state, {"referee": Choice(REFEREE_QUESTION, options)})["referee"]
    return _referee_post(items, ans, info, n_pick)


async def areferee(backend, objective, items, fused: Coupled, candidates, asked, total: int, history, n_pick: int) -> tuple[list[tuple[int, int]], dict]:
    """Async counterpart to :func:`referee`."""
    state, options, info = _referee_prep(objective, items, fused, candidates, asked, total, history)
    ans = (await backend.asystem_one(state, {"referee": Choice(REFEREE_QUESTION, options)}))["referee"]
    return _referee_post(items, ans, info, n_pick)
