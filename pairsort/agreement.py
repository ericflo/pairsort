"""Human-vs-judge agreement from pairwise ballots.

Visitors of the Summary Showdown site judge pairs of summaries themselves
(A / B / skip on one dimension at a time). Their ballots come back as JSON —
attached to a GitHub issue created from the ``human-ballot`` template, or as
files — and this module turns them into the **human-agreement graph**:

* per-judge **agreement rate** with humans (with a 95% Wilson interval),
* per-judge **Cohen's kappa** (agreement corrected for chance and for a
  judge's or voter's tendency to favour one slot),
* **rank correlation** (Kendall tau, Spearman) between the Bradley–Terry
  ranking fit to *human* votes and each judge's ranking,
* the same, judge-vs-judge, as a baseline.

A judge's pick on any pair is read from its coupled ranking:
``P(a beats b) = sigmoid(log_strength[a] - log_strength[b])`` — so a judge
"votes" on every pair a human saw, even pairs it never compared directly.

Ballot format (``v`` = 1)::

    {"v": 1, "ballot_id": "...", "created": "2026-09-22T...Z", "site_version": "...",
     "votes": [{"a": "S1A2B3", "b": "S4C5D6", "dim": "accuracy", "pick": "A", "ms": 5120}, ...]}

``pick`` is ``"A"`` (the summary shown first/left), ``"B"`` or ``"skip"``.

CLI::

    pairsort agreement --judges docs/data/showdown.json --github ericflo/pairsort \\
                      --out docs/data/agreement.json
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .calibrate import sigmoid
from .couple import Coupled, bradley_terry
from .metrics import kendall_tau, spearman
from .pairwise import PairwiseMatrix

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


# ----------------------------------------------------------------------------
# ballots


@dataclass
class Vote:
    ballot: str
    a: str
    b: str
    dim: str
    a_wins: bool


def parse_ballot(text: str) -> dict | None:
    """Parse a ballot from raw JSON, a markdown ```json block, or JSON embedded in prose."""
    if not isinstance(text, str):
        return None
    text = text.strip()
    for cand in [text] + [m.group(1) for m in _JSON_BLOCK.finditer(text)]:
        try:
            obj = json.loads(cand)
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get("votes"), list):
            return obj
    decoder = json.JSONDecoder()
    pos = 0
    while pos < len(text):
        brace = text.find("{", pos)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
            pos = end
        except ValueError:
            pos = brace + 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get("votes"), list):
            return obj
    return None


def ballots_from_files(patterns) -> list[dict]:
    if isinstance(patterns, (str, os.PathLike)):
        patterns = [patterns]
    out = []
    for pat in patterns:
        for path in sorted(glob.glob(os.fspath(pat))):
            p = Path(path)
            if not p.is_file():
                continue
            try:
                raw_txt = p.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError):
                continue
            b = parse_ballot(raw_txt)
            if b:
                b.setdefault("ballot_id", p.stem)
                out.append(b)
    return out


def ballots_from_github(repo: str, label: str = "human-ballot", limit: int = 1000) -> list[dict]:
    """Read ballots from issues with ``label`` (open or closed) using the gh CLI."""
    if not isinstance(repo, str) or not repo.strip() or repo.strip().startswith("-"):
        raise ValueError(f"repo must be a non-empty 'owner/repo' string, got {repo!r}")
    if not isinstance(label, str) or not label.strip() or label.strip().startswith("-"):
        raise ValueError(f"label must be a non-empty string, got {label!r}")
    repo = repo.strip()
    label = label.strip()
    if limit is None or isinstance(limit, (bool, float)):
        raise ValueError(f"limit must be an integer >= 1, got {limit!r}")
    try:
        limit = int(limit)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"limit must be an integer >= 1, got {limit!r}") from exc
    if limit < 1:
        raise ValueError(f"limit must be an integer >= 1, got {limit!r}")
    raw = subprocess.run(
        ["gh", "issue", "list", "--repo", repo, "--label", label, "--state", "all", "--limit", str(limit),
         "--json", "number,body,author,createdAt"],
        check=True, capture_output=True, text=True,
    ).stdout
    try:
        issues = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"invalid JSON from gh issue list: {exc}") from None
    if not isinstance(issues, list):
        raise ValueError(f"expected JSON list from gh issue list, got {type(issues).__name__}")
    out = []
    for idx, issue in enumerate(issues):
        if not isinstance(issue, dict):
            continue
        body = issue.get("body")
        b = parse_ballot(body if isinstance(body, str) else "")
        if b:
            num = issue.get("number")
            valid_num = num is not None and not isinstance(num, (bool, dict, list, tuple, set))
            b.setdefault("ballot_id", f"issue-{num}" if valid_num else f"issue-idx-{idx}")
            b["source"] = f"{repo}#{num}" if valid_num else repo
            out.append(b)
    return out


def _clean_vote_field(val) -> str:
    if val is None or isinstance(val, (bool, dict, list, tuple, set)):
        return ""
    return str(val).strip()


def votes_from_ballots(ballots: list[dict], valid_ids: set[str] | None = None, dims: set[str] | None = None) -> list[Vote]:
    """Flatten ballots into decisive votes; drops skips, unknown ids and duplicate ballots."""
    seen, out = set(), []
    for b in ballots:
        if not isinstance(b, dict):
            continue
        bid = _clean_vote_field(b.get("ballot_id")) or str(id(b))
        if bid in seen:
            continue
        seen.add(bid)
        raw_votes = b.get("votes")
        if not isinstance(raw_votes, list):
            continue
        for v in raw_votes:
            if not isinstance(v, dict):
                continue
            raw_pick = v.get("pick")
            if not isinstance(raw_pick, str):
                continue
            pick = raw_pick.strip().upper()
            if pick not in ("A", "B"):
                continue
            a = _clean_vote_field(v.get("a"))
            bb = _clean_vote_field(v.get("b"))
            d = _clean_vote_field(v.get("dim"))
            if not a or not bb or not d or a == bb:
                continue
            if (valid_ids is not None and (a not in valid_ids or bb not in valid_ids)) or (dims is not None and d not in dims):
                continue
            out.append(Vote(bid, a, bb, d, pick == "A"))
    return out


# ----------------------------------------------------------------------------
# statistics


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if k is None or n is None or z is None or isinstance(k, (bool, float)) or isinstance(n, (bool, float)) or isinstance(z, bool):
        raise ValueError(f"wilson requires integer k, n and numeric z (not booleans), got k={k!r}, n={n!r}, z={z!r}")
    try:
        n_i, k_i = int(n), int(k)
        zf = float(z)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"wilson requires integer k, n and numeric z, got k={k!r}, n={n!r}, z={z!r}") from exc
    if n_i < 0 or k_i < 0 or k_i > n_i:
        raise ValueError(f"wilson requires 0 <= k <= n, got k={k!r}, n={n!r}")
    if not math.isfinite(zf) or zf < 0.0:
        raise ValueError(f"z must be finite and >= 0, got {z!r}")
    if n_i == 0:
        return (float("nan"), float("nan"))
    p = k_i / n_i
    den = 1.0 + zf * zf / n_i
    c = (p + zf * zf / (2.0 * n_i)) / den
    h = zf * math.sqrt(max(0.0, p * (1.0 - p) / n_i + zf * zf / (4.0 * n_i * n_i))) / den
    return (max(0.0, c - h), min(1.0, c + h))


def cohen_kappa(x, y) -> float:
    """Cohen's kappa for two binary raters."""
    x_raw, y_raw = np.asarray(x), np.asarray(y)
    if x_raw.ndim != 1 or y_raw.ndim != 1:
        raise ValueError(f"cohen_kappa requires 1D inputs, got shapes {x_raw.shape} and {y_raw.shape}")
    if len(x_raw) != len(y_raw):
        raise ValueError(f"cohen_kappa requires equal-length inputs, got {len(x_raw)} and {len(y_raw)}")
    if len(x_raw) == 0:
        return float("nan")
    if x_raw.dtype.kind in ("U", "S") or y_raw.dtype.kind in ("U", "S"):
        raise ValueError("cohen_kappa requires boolean or numeric binary inputs, not strings")
    if x_raw.dtype == bool and y_raw.dtype == bool:
        xb, yb = x_raw, y_raw
    elif x_raw.dtype == object or y_raw.dtype == object:
        xs: list[bool] = []
        ys: list[bool] = []
        for a, b in zip(x_raw.tolist(), y_raw.tolist()):
            if a is None or b is None:
                continue
            if isinstance(a, (str, bytes)) or isinstance(b, (str, bytes)):
                raise ValueError("cohen_kappa requires boolean or numeric binary inputs, not strings")
            if isinstance(a, (bool, np.bool_)):
                va = bool(a)
            else:
                try:
                    fa = float(a)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"cohen_kappa requires boolean or numeric binary inputs, got {a!r}") from exc
                if not math.isfinite(fa):
                    continue
                va = fa != 0.0
            if isinstance(b, (bool, np.bool_)):
                vb = bool(b)
            else:
                try:
                    fb = float(b)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"cohen_kappa requires boolean or numeric binary inputs, got {b!r}") from exc
                if not math.isfinite(fb):
                    continue
                vb = fb != 0.0
            xs.append(va)
            ys.append(vb)
        xb, yb = np.asarray(xs, dtype=bool), np.asarray(ys, dtype=bool)
    else:
        xf = x_raw.astype(float, copy=False)
        yf = y_raw.astype(float, copy=False)
        valid = np.isfinite(xf) & np.isfinite(yf)
        xb = xf[valid] != 0.0
        yb = yf[valid] != 0.0
    if len(xb) == 0:
        return float("nan")
    po = float(np.mean(xb == yb))
    px, py = float(xb.mean()), float(yb.mean())
    pe = px * py + (1.0 - px) * (1.0 - py)
    return float((po - pe) / (1.0 - pe)) if pe < 1.0 else float("nan")


def _finite_float(val) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def judge_prob(judge: dict, dim: str, a: str, b: str) -> float | None:
    """P(a beats b) from a judge's per-dimension log-strengths (or its 'overall')."""
    if not isinstance(judge, dict):
        return None
    ls_map = judge.get("log_strength")
    if not isinstance(ls_map, dict):
        return None
    ls = ls_map.get(dim) or ls_map.get("overall")
    if not isinstance(ls, dict) or a not in ls or b not in ls:
        return None
    fa, fb = _finite_float(ls[a]), _finite_float(ls[b])
    if fa is None or fb is None:
        return None
    return float(sigmoid(fa - fb))


def human_bt(votes: list[Vote], ids: list[str]) -> tuple[Coupled, PairwiseMatrix]:
    """Bradley–Terry fit to human votes over ``ids`` (light prior)."""
    idx = {s: n for n, s in enumerate(ids)}
    if len(idx) != len(ids):
        raise ValueError("human_bt requires unique ids")
    m = PairwiseMatrix(len(ids))
    for v in votes:
        if v.a in idx and v.b in idx and v.a != v.b:
            m.add(idx[v.a], idx[v.b], 1.0 if v.a_wins else 0.0)
    return bradley_terry(m, prior=0.5), m


def agreement_report(judges: dict[str, dict], votes: list[Vote], min_votes_for_rank: int = 2) -> dict:
    """Everything the site's agreement section shows.

    ``judges``: {name: {"log_strength": {dim: {item_id: float}}, ...}}.
    """
    if not isinstance(judges, dict):
        raise TypeError(f"judges must be a dict, got {type(judges).__name__}")
    if min_votes_for_rank is None or isinstance(min_votes_for_rank, (bool, float)):
        raise ValueError(f"min_votes_for_rank must be an integer >= 1, got {min_votes_for_rank!r}")
    try:
        min_votes_for_rank = int(min_votes_for_rank)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"min_votes_for_rank must be an integer >= 1, got {min_votes_for_rank!r}") from exc
    if min_votes_for_rank < 1:
        raise ValueError(f"min_votes_for_rank must be an integer >= 1, got {min_votes_for_rank!r}")
    out = {"n_votes": len(votes), "n_ballots": len({v.ballot for v in votes}), "judges": {}, "by_dim": {},
           "judge_vs_judge": {}}
    dims = sorted({v.dim for v in votes})
    human = np.array([v.a_wins for v in votes], dtype=bool)
    probs_by_judge: dict[str, list[float | None]] = {}
    for name, j in judges.items():
        probs = [judge_prob(j, v.dim, v.a, v.b) for v in votes]
        probs_by_judge[name] = probs
        mask = np.array([p is not None for p in probs], dtype=bool)
        jp = np.array([p if p is not None else 0.5 for p in probs], dtype=float)
        decisive = mask & (np.abs(jp - 0.5) > 1e-12)
        jpick = jp > 0.5
        n_scored = int(mask.sum())
        n = int(decisive.sum())
        k = int((jpick[decisive] == human[decisive]).sum())
        lo, hi = wilson(k, n)
        ll = float(-np.mean(np.log(np.clip(np.where(human[mask], jp[mask], 1 - jp[mask]), 1e-6, 1)))) if n_scored else float("nan")
        row = {"votes": n, "ties": n_scored - n, "agree": k, "agreement": k / n if n else float("nan"), "ci95": [lo, hi],
               "kappa": cohen_kappa(human[decisive], jpick[decisive]), "log_loss": ll, "per_dim": {}}
        for d in dims:
            sel = decisive & np.array([v.dim == d for v in votes], dtype=bool)
            nd = int(sel.sum())
            kd = int((jpick[sel] == human[sel]).sum())
            row["per_dim"][d] = {"votes": nd, "agreement": kd / nd if nd else float("nan"),
                                 "kappa": cohen_kappa(human[sel], jpick[sel])}
        # ranking correlation: human BT over items with enough votes vs the judge's ranking
        taus = {}
        for d in dims + ["pooled"]:
            dv = [v for v in votes if d == "pooled" or v.dim == d]
            counts: dict[str, int] = {}
            for v in dv:
                counts[v.a] = counts.get(v.a, 0) + 1
                counts[v.b] = counts.get(v.b, 0) + 1
            ids = sorted(s for s, c in counts.items() if c >= min_votes_for_rank)
            ls_map = j.get("log_strength") if isinstance(j, dict) else None
            ls = (ls_map.get("overall" if d == "pooled" else d) or ls_map.get("overall")) if isinstance(ls_map, dict) else None
            if not isinstance(ls, dict):
                continue
            vals_by_id = {s: fv for s in ids if s in ls and (fv := _finite_float(ls[s])) is not None}
            ids = [s for s in ids if s in vals_by_id]
            id_set = set(ids)
            dv = [v for v in dv if v.a in id_set and v.b in id_set]
            if len(ids) < 3 or not dv:
                continue
            c, _ = human_bt(dv, ids)
            jl = np.array([vals_by_id[s] for s in ids], dtype=float)
            taus[d] = {"items": len(ids), "kendall_tau": kendall_tau(c.log_strength, jl),
                       "spearman": spearman(c.log_strength, jl)}
        row["rank_correlation"] = taus
        out["judges"][name] = row
    for d in dims:
        out["by_dim"][d] = sum(1 for v in votes if v.dim == d)
    names = list(judges)
    for x in names:
        for y in names:
            if x >= y:
                continue
            px = probs_by_judge[x]
            py = probs_by_judge[y]
            pairs = [
                (p > 0.5, q > 0.5)
                for p, q in zip(px, py)
                if p is not None and q is not None and abs(p - 0.5) > 1e-12 and abs(q - 0.5) > 1e-12
            ]
            if pairs:
                a_, b_ = zip(*pairs)
                out["judge_vs_judge"][f"{x} | {y}"] = {"agreement": float(np.mean(np.array(a_) == np.array(b_))),
                                                     "kappa": cohen_kappa(a_, b_), "votes": len(pairs)}
    ranked = sorted(out["judges"].items(), key=lambda kv: -(kv[1]["agreement"] if kv[1]["votes"] else -1))
    out["leaderboard"] = [{"judge": k, **{f: v[f] for f in ("votes", "agreement", "ci95", "kappa")}} for k, v in ranked]
    return out


def plot_agreement(report: dict, path) -> None:
    """Bar chart of per-judge agreement with humans (95% Wilson CI) + kappa labels."""
    try:
        import matplotlib
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to plot agreement figures — install with 'pip install pairsort[plots]'"
        ) from exc

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in report["leaderboard"] if r["votes"]]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(rows) + 1.6), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    y = np.arange(len(rows))[::-1]
    ag = [r["agreement"] for r in rows]
    lo = [max(0.0, r["agreement"] - r["ci95"][0]) for r in rows]
    hi = [max(0.0, r["ci95"][1] - r["agreement"]) for r in rows]
    ax.barh(y, ag, height=0.6, color="#2a78d6", zorder=3)
    ax.errorbar(ag, y, xerr=[lo, hi], fmt="none", ecolor="#0b0b0b", elinewidth=1.2, capsize=3, zorder=4)
    ax.axvline(0.5, color="#8a8984", ls=(0, (4, 4)), lw=1)
    ax.set_yticks(y, [r["judge"] for r in rows])
    for yy, r in zip(y, rows):
        kv = r.get("kappa")
        k_str = f"{float(kv):.2f}" if (kv is not None and math.isfinite(float(kv))) else "n/a"
        ax.text(min(r["ci95"][1] + 0.01, 0.98), yy, f"{r['agreement']:.0%}  κ={k_str}  n={r['votes']}",
                va="center", fontsize=9, color="#0b0b0b")
    ax.set_xlim(0, 1)
    ax.set_xlabel("agreement with human votes (95% CI)")
    ax.set_title(f"Which judge agrees with humans? ({report['n_votes']} votes, {report['n_ballots']} ballots)",
                 loc="left", fontweight="bold")
    fig.text(0.01, -0.02, "GROUND TRUTH · human picks from ballots submitted by self-selected site visitors "
             "(not experts); a judge's pick = the sign of its coupled ranking on that pair.",
             fontsize=8.5, va="top", bbox={"boxstyle": "round,pad=0.4", "fc": "#fff7e6", "ec": "#eda100"})
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e6e5e0")
    fig.savefig(path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def _finite(obj):
    """Replace NaN/inf and NumPy scalars for strict RFC-8259 JSON."""
    from .sorter import _sanitize_json

    return _sanitize_json(obj)


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="pairsort agreement", description="Human-vs-judge agreement from pairwise ballots")
    ap.add_argument("--judges", default="docs/data/showdown.json", help="site data file with each judge's log-strengths")
    ap.add_argument("--ballots", nargs="*", default=[], help="ballot JSON files / globs")
    ap.add_argument("--github", help="owner/repo to read `human-ballot` issues from (needs gh)")
    ap.add_argument("--out", default="docs/data/agreement.json")
    ap.add_argument(
        "--figure",
        default="docs/figures/agreement.png",
        help="output plot path (requires pairsort[plots]; pass '' to skip plotting)",
    )
    args = ap.parse_args(argv)
    judges_path = Path(args.judges)
    if not judges_path.exists():
        raise SystemExit(f"error: judges file not found: {judges_path}")
    if judges_path.is_dir():
        raise SystemExit(f"error: judges path is a directory, not a file: {judges_path}")
    try:
        site = json.loads(judges_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: could not read judges file {judges_path}: {exc}") from None
    if not isinstance(site, dict) or not isinstance(site.get("judges"), dict):
        raise SystemExit(f"error: {judges_path} must be a JSON object with a 'judges' mapping")
    judges = site["judges"]
    ballots = ballots_from_files(args.ballots)
    if args.github:
        try:
            ballots += ballots_from_github(args.github)
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"error: failed to load ballots from GitHub {args.github!r}: {exc}") from None
    raw_summaries = site.get("summaries")
    if raw_summaries is None:
        ids = None
    elif isinstance(raw_summaries, list) and all(isinstance(s, dict) and "id" in s for s in raw_summaries):
        ids = {str(s["id"]) for s in raw_summaries}
    else:
        raise SystemExit(f"error: {judges_path} 'summaries' must be a list of objects with 'id'")
    raw_dims = site.get("dimensions")
    if raw_dims is None:
        dims_filter = None
    elif isinstance(raw_dims, list) and all(isinstance(d, dict) and "name" in d for d in raw_dims):
        dims_filter = {str(d["name"]) for d in raw_dims}
    else:
        raise SystemExit(f"error: {judges_path} 'dimensions' must be a list of objects with 'name'")
    votes = votes_from_ballots(ballots, valid_ids=ids, dims=dims_filter)
    from .result import _atomic_write_text

    rep = agreement_report(judges, votes)
    _atomic_write_text(Path(args.out), json.dumps(_finite(rep), indent=1, allow_nan=False) + "\n")
    fig_arg = args.figure.strip() if isinstance(args.figure, str) else ""
    if rep["n_votes"] and fig_arg:
        try:
            Path(fig_arg).parent.mkdir(parents=True, exist_ok=True)
            plot_agreement(rep, fig_arg)
        except ImportError:
            print(
                "note: skipping agreement figure (install matplotlib via 'pip install pairsort[plots]' to render plots)",
                file=sys.stderr,
            )
    print(f"{rep['n_ballots']} ballots, {rep['n_votes']} decisive votes")
    for r in rep["leaderboard"]:
        if r["votes"]:
            kv = r.get("kappa")
            k_str = f"{float(kv):.2f}" if (kv is not None and math.isfinite(float(kv))) else "n/a"
            print(f"  {r['judge']:<34} agreement {r['agreement']:.1%} (95% CI {r['ci95'][0]:.0%}-{r['ci95'][1]:.0%})  "
                  f"kappa {k_str}  n={r['votes']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
