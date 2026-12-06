"""pairsort command line.

    pairsort sort ITEMS [--objective ...] [--preset papers | --dim NAME="QUESTION" ...]
    pairsort insert RESULT.json NEW_ITEMS QUESTION...
    pairsort explain RESULT.json [ITEM_ID]
    pairsort diff RESULT_A.json RESULT_B.json
    pairsort merge RESULT_A.json RESULT_B.json [MORE...]
    pairsort compare A B [QUESTION]
    pairsort audit [--judge SPEC]
    pairsort calibrate LABELED.json --out profile.json
    pairsort eval --synthetic | --data LABELED.json
    pairsort backends [--leaderboard]
    pairsort estimate N_ITEMS
    pairsort mcp
    pairsort serve --backend openrouter
    pairsort demo
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

from . import __version__
from .backends import DEFAULT_MODEL, FALLBACK_LLM, REGISTRY, BackendUnavailable, BudgetExceededError, Choice, make_backend
from .backends.base import default_cache_dir
from .calibrate import Profile
from .schedule import default_budget
from .sorter import PRESETS, Dimension, PairSorter, calls_estimate

_def_cache = default_cache_dir()
DEFAULT_CACHE = str(_def_cache) if _def_cache is not None else ".pairsort_cache"

BANNER = "pairsort — PKPD pairwise sorting on Jev-style judges"


class _Fmt(argparse.RawDescriptionHelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
    def _get_help_string(self, action):  # show a default only when it says something
        h = action.help or ""
        if action.default in (None, False, argparse.SUPPRESS) or "default" in h or isinstance(action.default, bool):
            return h
        return super()._get_help_string(action)


def _use_color(stream) -> bool:
    if os.environ.get("NO_COLOR") is not None:
        return False
    return bool(hasattr(stream, "isatty") and stream.isatty())


def _c(code: str, text: str, stream=None) -> str:
    target = sys.stdout if stream is None else stream
    return f"\033[{code}m{text}\033[0m" if _use_color(target) else text


def _err(msg: str) -> None:
    print(f"{_c('31', 'error:', sys.stderr)} {msg}", file=sys.stderr)


def _progress(quiet: bool):
    if quiet:
        return None
    return lambda msg: print(_c("2", f"· {msg}", sys.stderr), file=sys.stderr)


def _backend(args):
    from .api import resolve_default_judge

    if getattr(args, "no_cache", False):
        cache = None
    elif getattr(args, "cache_dir", None) is not None:
        cache = args.cache_dir
    else:
        cache = default_cache_dir()
    spec = args.backend
    if spec is None or str(spec).strip().lower() == "auto":
        auto_spec, env_src = resolve_default_judge()
        if auto_spec is not None:
            spec = auto_spec
            if env_src not in ("PAIRSORT_JUDGE", "PAIRSORT_BACKEND", "OPENROUTER_API_KEY") and not getattr(args, "quiet", False):
                print(
                    _c("2", f"· OPENROUTER_API_KEY not set; auto-selected --judge {spec} via {env_src}", sys.stderr),
                    file=sys.stderr,
                )
        else:
            spec = "openrouter"

    def warn(err):
        print(f"{_c('33', 'warning:', sys.stderr)} Jev via OpenRouter is unavailable ({err[:220]})\n"
              f"         falling back to the GENERIC LLM judge {FALLBACK_LLM} (no typed calibrated decisions).\n"
              f"         Fix: allow the 'TypeSafe' provider at https://openrouter.ai/settings/privacy, "
              f"or pass --no-fallback.", file=sys.stderr)

    b = make_backend(
        spec,
        model=args.model,
        cache_dir=cache,
        fallback=not getattr(args, "no_fallback", False),
        warn=warn,
        max_cost_usd=getattr(args, "max_cost", None),
        max_requests=getattr(args, "max_requests", None),
    )
    if not b.available():
        b.close()
        kind = spec.split(":")[0].strip().lower()
        from .backends import PROVIDER_PRESETS

        env_hint = {
            "openrouter": "export OPENROUTER_API_KEY=... (or set OPENAI_API_KEY/ANTHROPIC_API_KEY/GEMINI_API_KEY/FASTINO_API_KEY, or try `pairsort demo` offline)",
            "llm": "export OPENROUTER_API_KEY=...",
            "typesafe": "export TYPESAFE_API_KEY=... (TypeSafe Jev is early access)",
            "fastino": "export FASTINO_API_KEY=... (https://agent.fastino.ai)",
            "glide": "export FASTINO_API_KEY=... (https://agent.fastino.ai)",
            "cloudflare": "export CLOUDFLARE_ACCOUNT_ID=... CLOUDFLARE_API_TOKEN=...",
            "cloudflare-clef": "export CLOUDFLARE_ACCOUNT_ID=... CLOUDFLARE_API_TOKEN=...",
            "clef": "export CLOUDFLARE_ACCOUNT_ID=... CLOUDFLARE_API_TOKEN=...",
            "clef-omni": "export CLOUDFLARE_ACCOUNT_ID=... CLOUDFLARE_API_TOKEN=...",
            "clef-flash": "export CLOUDFLARE_ACCOUNT_ID=... CLOUDFLARE_API_TOKEN=...",
            "openai-decisions": "export OPENAI_API_KEY=...",
            "openai_decisions": "export OPENAI_API_KEY=...",
            "anthropic": "export ANTHROPIC_API_KEY=...",
            "claude": "export ANTHROPIC_API_KEY=...",
            "gemini": "export GEMINI_API_KEY=... (or GOOGLE_API_KEY)",
            "google": "export GEMINI_API_KEY=... (or GOOGLE_API_KEY)",
        }.get(kind, "")
        if not env_hint and kind in PROVIDER_PRESETS and PROVIDER_PRESETS[kind].env_key:
            env_hint = f"export {PROVIDER_PRESETS[kind].env_key}=..."
        raise BackendUnavailable(f"backend {spec!r} is not available here. {env_hint}")
    return b


def _dims(args, extra=None) -> list[Dimension]:
    """Questions from: positional QUESTIONs, --dim (NAME="question" or just "question"), --preset, or the items file."""
    from .api import as_dimensions

    specs = list(getattr(args, "questions", None) or []) + list(args.dim or [])
    if specs:
        out = []
        for spec in specs:
            name, sep, q = spec.partition("=")
            m = re.fullmatch(r"([A-Za-z_][\w-]*)(?::([+-]?(?:\d+(?:\.\d+)?|\.\d+)))?", name.strip()) if sep else None
            if m:  # name="Which ...?"  or  name:WEIGHT="Which ...?"
                qs = q.strip()
                if len(qs) >= 2 and qs[0] == qs[-1] and qs[0] in ('"', "'"):
                    qs = qs[1:-1].strip()
                if not qs:
                    raise SystemExit(f"error: empty question for dimension {m[1]!r}")
                out.append(Dimension(m[1], qs, weight=float(m[2] or 1)))
            elif not sep and not re.search(r"\s|\?", spec.strip()):
                raise SystemExit(f"error: {spec!r} doesn't look like a question (did the shell split your quotes?). "
                                 f'Quote each one:  pairsort sort ideas.txt useful="Which is more useful?" easy="Which is easier?"')
            else:
                out += as_dimensions(spec)
        return as_dimensions(out)
    if getattr(args, "preset", None):
        return as_dimensions(args.preset)
    extra = extra or {}
    by = extra.get("questions") or extra.get("dimensions") or extra.get("preset")
    if by:
        return as_dimensions(by)
    raise SystemExit('error: say what to sort by, e.g.  pairsort sort ideas.txt "Which idea has more impact?"')


def _check_input_file(path, label: str = "file") -> Path:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"error: no such {label}: {p}")
    if p.is_dir():
        raise SystemExit(f"error: {p} is a directory, not a {label}")
    return p


def _read_items(path):
    """A file path, or '-' for one item per line on stdin."""
    from .io import load_items
    from .sorter import Item

    if path == "-":
        lines = [ln.strip() for ln in sys.stdin.read().lstrip("\ufeff").splitlines() if ln.strip()]
        return [Item(f"item{n + 1}", t) for n, t in enumerate(lines)], {}
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"error: no such file: {path}  (use '-' to read items from stdin, one per line)")
    if p.is_dir():
        raise SystemExit(f"error: {path} is a directory, not an items file")
    return load_items(p)


def _common(p, backend=True):
    if backend:
        g = p.add_argument_group("judge backend")
        g.add_argument("--judge", "--backend", dest="backend", default=None,
                       help="default: PAIRSORT_JUDGE, else openrouter (Jev), else any configured provider key | "
                            "fastino | cloudflare[:MODEL] | vllm[:URL#MODEL] | openai-decisions | decisions:URL | llm[:MODEL] | "
                            "openai[:MODEL] | anthropic[:MODEL] | gemini[:MODEL] | deepseek | groq | cerebras | "
                            "together | fireworks | xai | mistral | hf-router | ollama[:MODEL] | sglang | "
                            "openai-compat:URL#MODEL | jury:A+B | karpo | strands | d3 | meteor | typesafe | jev-wire:URL | hf:REPO")
        g.add_argument("--model", default=None,
                       help=f"model id (default: Jev = {DEFAULT_MODEL}; a non-Jev id selects the generic LLM fallback judge)")
        g.add_argument("--no-fallback", action="store_true",
                       help=f"fail instead of falling back to the generic LLM judge ({FALLBACK_LLM}) when Jev is unreachable")
        g.add_argument("--cache-dir", default=None, help="content-addressed judgment cache (default: PAIRSORT_CACHE or .pairsort_cache; re-runs are free)")
        g.add_argument("--no-cache", action="store_true", help="disable the judgment cache")
        g.add_argument("--max-cost", type=float, default=None, metavar="USD",
                       help="hard spend circuit breaker in USD (aborts before exceeding)")
        g.add_argument("--max-requests", type=int, default=None, metavar="N",
                       help="hard judge request circuit breaker (0 = cache-only replay)")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress output")


# ----------------------------------------------------------------------------
def _write_audit_jsonl(path: str | Path, audit: list[dict]) -> None:
    from .result import _atomic_write_text, _sanitize_json

    lines = [json.dumps(_sanitize_json(row), ensure_ascii=False, allow_nan=False) for row in audit]
    _atomic_write_text(Path(path), ("\n".join(lines) + "\n") if lines else "")


def _cli_strategy(val: str) -> str:
    return val.strip().replace("_", "-")


def _validate_run_args(args) -> None:
    """Fail fast on invalid CLI numeric/fusion flags BEFORE constructing a backend or paying for API calls."""
    from .result import VALID_FUSIONS

    top = getattr(args, "top", None)
    if top is not None and top < 1:
        raise SystemExit(f"error: --top must be >= 1, got {top}")
    budget = getattr(args, "max_pairs", None)
    if budget is not None and budget < 1:
        raise SystemExit(f"error: --budget/--max-pairs must be >= 1, got {budget}")
    ppi = getattr(args, "pairs_per_item", None)
    if ppi is not None and ppi < 1:
        raise SystemExit(f"error: --pairs-per-item must be >= 1, got {ppi}")
    max_cost = getattr(args, "max_cost", None)
    if max_cost is not None and (not math.isfinite(max_cost) or max_cost < 0):
        raise SystemExit(f"error: --max-cost must be finite and >= 0, got {max_cost}")
    max_req = getattr(args, "max_requests", None)
    if max_req is not None and max_req < 0:
        raise SystemExit(f"error: --max-requests must be >= 0, got {max_req}")
    cv_folds = getattr(args, "cv_folds", None)
    if cv_folds is not None and cv_folds < 1:
        raise SystemExit(f"error: --cv-folds must be >= 1, got {cv_folds}")
    focus_top_k = getattr(args, "focus_top_k", None)
    if focus_top_k is not None and focus_top_k < 1:
        raise SystemExit(f"error: --focus-top-k must be >= 1, got {focus_top_k}")
    stop_conf = getattr(args, "stop_confidence", None)
    if stop_conf is not None and (not math.isfinite(stop_conf) or not (0.5 < stop_conf < 1.0)):
        raise SystemExit(f"error: --stop-confidence must be in (0.5, 1.0), got {stop_conf}")
    tau_thresh = getattr(args, "tau_threshold", None)
    if tau_thresh is not None and (not math.isfinite(tau_thresh) or not (-1.0 <= tau_thresh <= 1.0)):
        raise SystemExit(f"error: --tau-threshold must be in [-1, 1], got {tau_thresh}")
    patience = getattr(args, "patience", None)
    if patience is not None and patience < 1:
        raise SystemExit(f"error: --patience must be >= 1, got {patience}")
    batch_size = getattr(args, "batch_size", None)
    if batch_size is not None and batch_size < 1:
        raise SystemExit(f"error: --batch-size must be >= 1, got {batch_size}")
    top_m = getattr(args, "top_m", None)
    if top_m is not None and top_m < 1:
        raise SystemExit(f"error: --top-m must be >= 1, got {top_m}")
    tau = getattr(args, "tau", None)
    if tau is not None and (not math.isfinite(tau) or not (0.0 <= tau <= 1.0)):
        raise SystemExit(f"error: --tau must be in [0, 1], got {tau}")
    delta = getattr(args, "delta", None)
    if delta is not None and (not math.isfinite(delta) or not (0.0 <= delta <= 1.0)):
        raise SystemExit(f"error: --delta must be in [0, 1], got {delta}")
    seed = getattr(args, "seed", None)
    if seed is not None and seed < 0:
        raise SystemExit(f"error: --seed must be >= 0, got {seed}")
    fusion = getattr(args, "fusion", None)
    if fusion is not None:
        tokens = {t.strip().lower() for t in str(fusion).replace(",", "+").split("+") if t.strip()}
        unknown = tokens - VALID_FUSIONS
        if unknown:
            raise SystemExit(f"error: unknown --fusion stage(s) {sorted(unknown)!r}; valid: {sorted(VALID_FUSIONS)}")


def _render_result(res, args, objective: str = "") -> int:
    from .result import _sanitize_json

    if getattr(args, "json", None):
        res.save(args.json)
    if getattr(args, "audit", None):
        _write_audit_jsonl(args.audit, res.audit)
    fmt = getattr(args, "format", "table")
    top = getattr(args, "top", None)
    if top is not None and top < 1:
        raise SystemExit(f"error: --top must be >= 1, got {top}")
    if fmt == "json":
        print(res.to_json(indent=2))
        return 0
    rows = res.rows()[:top] if top else res.rows()
    ranked = res.ranked[:top] if top else res.ranked
    if fmt == "jsonl":
        by_id = {it.id: it.text for it in res.items}
        for r in rows:
            rec = dict(r)
            if "text" in rec:
                alt = "dim_text"
                n = 2
                while alt in rec:
                    alt = f"dim_text_{n}"
                    n += 1
                rec[alt] = rec.pop("text")
            rec["text"] = by_id[r["id"]]
            print(json.dumps(_sanitize_json(rec), ensure_ascii=False, allow_nan=False))
        return 0
    if fmt == "csv":
        import csv as _csv
        import io as _io

        order_slice = res.order[:top] if top else res.order
        reserved_csv = {"rank", "id", "fused", "text"}
        dim_cols: list[tuple[str, str]] = []
        used_cols = set(reserved_csv)
        for d in res.dims:
            col = d
            if col in used_cols:
                col = f"dim_{d}"
                n = 2
                while col in used_cols:
                    col = f"dim_{d}_{n}"
                    n += 1
            used_cols.add(col)
            dim_cols.append((d, col))
        buf = _io.StringIO()
        fields = ["rank", "id", "fused"] + [col for _, col in dim_cols] + ["text"]
        writer = _csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader()
        for rank_num, idx in enumerate(order_slice, 1):
            it = res.items[idx]
            out_row: dict = {
                "rank": rank_num,
                "id": it.id,
                "fused": float(res.fused.posterior[idx]),
                "text": it.text,
            }
            for d, col in dim_cols:
                out_row[col] = float(res.per_dim[d].posterior[idx])
            writer.writerow(out_row)
        print(buf.getvalue(), end="")
        return 0
    if fmt == "markdown":
        print(res.markdown(top=top))
        return 0
    if fmt == "ids":
        print("\n".join(it.id for it in ranked))
        return 0
    if fmt == "text":
        print("\n".join(it.text for it in ranked))
        return 0
    if getattr(args, "quiet", False):
        print(res.table(top=top) if not top else "\n".join(f"{n + 1}. {it.text}" for n, it in enumerate(ranked)))
        return 0
    print()
    if objective:
        print(f"{_c('1', 'Objective:')} {objective}\n")
    print(res.table(top=top))
    print()
    _summary(res)
    return 0


def cmd_sort(args) -> int:
    _validate_run_args(args)
    items, extra = _read_items(args.items)
    if not items:
        raise SystemExit(f"error: no items found in {args.items}")
    objective = args.objective or extra.get("objective") or ""
    dims = _dims(args, extra)
    profile = Profile.load(_check_input_file(args.profile, "profile file")) if args.profile else None
    budget = args.max_pairs
    K = len(items)
    total = K * (K - 1) // 2
    strat = args.pair_strategy.replace("-", "_")
    if strat == "auto":
        strat = "round_robin" if ((budget is None and K <= 12) or (budget is not None and budget >= total)) else "active"
    eff_budget = min(budget if budget is not None else default_budget(K, strat), total)
    est = calls_estimate(K, len(dims), eff_budget, not args.one_order)
    if args.dry_run:
        print(f"{K} items x {len(dims)} dimensions ({strat}): up to {eff_budget} "
              f"of {total} pairs, <= {est} judge questions")
        return 0
    backend = _backend(args)
    try:
        sorter = PairSorter(
            backend, dims, objective,
            coupling=args.coupling, pair_strategy=args.pair_strategy, max_pairs=budget,
            focus_top_k=args.focus_top_k, stop_confidence=args.stop_confidence,
            adaptive=args.adaptive, tau_threshold=args.tau_threshold,
            patience=args.patience, batch_size=args.batch_size, both_orders=not args.one_order,
            state_mode=args.state_mode, profile=profile, norm=args.norm, fusion=args.fusion,
            meta_top_m=args.top_m, tau=args.tau, delta=args.delta, seed=args.seed, progress=_progress(args.quiet),
        )
        res = sorter.sort(items)
    except BudgetExceededError as exc:
        if exc.partial_result is not None:
            if getattr(args, "json", None):
                exc.partial_result.save(args.json)
                print(
                    f"{_c('33', 'warning:', sys.stderr)} saved partial ranking ({exc.partial_result.usage.get('pairs', 0)} pairs) to {args.json}",
                    file=sys.stderr,
                )
            if getattr(args, "audit", None):
                _write_audit_jsonl(args.audit, exc.partial_result.audit)
                print(
                    f"{_c('33', 'warning:', sys.stderr)} saved partial audit log ({len(exc.partial_result.audit)} rows) to {args.audit}",
                    file=sys.stderr,
                )
        raise
    finally:
        backend.close()
    return _render_result(res, args, objective=objective)


def cmd_insert(args) -> int:
    from .api import _reconstruct_dims_for_insert, _reconstruct_profile_for_insert
    from .sorter import SortResult

    _validate_run_args(args)
    base_path = _check_input_file(args.result, "result file")
    existing = SortResult.load(base_path)
    new_items, extra = _read_items(args.new_items)
    if not new_items:
        raise SystemExit(f"error: no new items found in {args.new_items}")
    cfg = existing.config if isinstance(existing.config, dict) else {}
    objective = args.objective if args.objective is not None else (extra.get("objective") or cfg.get("objective") or "")
    has_explicit_q = bool(
        getattr(args, "questions", None)
        or getattr(args, "dim", None)
        or getattr(args, "preset", None)
        or extra.get("questions")
        or extra.get("dimensions")
        or extra.get("preset")
    )
    if has_explicit_q:
        dims = _dims(args, extra)
    else:
        try:
            dims = _reconstruct_dims_for_insert(existing, None, {})
        except ValueError:
            dims = _dims(args, extra)
    profile = (
        Profile.load(_check_input_file(args.profile, "profile file"))
        if args.profile
        else _reconstruct_profile_for_insert(existing, None)
    )
    backend = _backend(args)
    try:
        focus_k = args.focus_top_k if getattr(args, "focus_top_k", None) is not None else cfg.get("focus_top_k")
        stop_conf = (
            args.stop_confidence
            if getattr(args, "stop_confidence", None) is not None
            else cfg.get("stop_confidence")
        )
        coupling_val = args.coupling if args.coupling is not None else cfg.get("coupling")
        if coupling_val is None:
            coupling_val = "auto"
        norm_val = args.norm if args.norm is not None else cfg.get("norm")
        raw_both = cfg.get("both_orders")
        both_orders_val = False if args.one_order else (True if raw_both is None else bool(raw_both))
        tau_val = cfg.get("tau")
        if tau_val is None:
            tau_val = 0.0
        delta_val = cfg.get("delta_explicit")
        sorter = PairSorter(
            backend, dims, objective,
            coupling=coupling_val,
            norm=norm_val,
            fusion=getattr(args, "fusion", "linear") or "linear",
            focus_top_k=focus_k,
            stop_confidence=stop_conf,
            both_orders=both_orders_val,
            tau=tau_val,
            delta=delta_val,
            profile=profile,
            seed=args.seed,
            progress=_progress(args.quiet),
        )
        res = sorter.insert(existing, new_items, pairs_per_item=args.pairs_per_item)
    except BudgetExceededError as exc:
        if exc.partial_result is not None:
            if getattr(args, "out", None):
                exc.partial_result.save(args.out)
                print(
                    f"{_c('33', 'warning:', sys.stderr)} saved partial insertion ({exc.partial_result.usage.get('new_pairs', 0)} new pairs) to {args.out}",
                    file=sys.stderr,
                )
            if getattr(args, "audit", None):
                _write_audit_jsonl(args.audit, exc.partial_result.audit)
                print(
                    f"{_c('33', 'warning:', sys.stderr)} saved partial audit log ({len(exc.partial_result.audit)} rows) to {args.audit}",
                    file=sys.stderr,
                )
        raise
    finally:
        backend.close()
    if args.out:
        res.save(args.out)
    return _render_result(res, args, objective=objective)


def _summary(res) -> None:
    """The plain-English footer under a ranking: blend, spend, and whether #1 is a clear winner."""
    u = res.usage if isinstance(res.usage, dict) else {}
    cfg = res.config if isinstance(res.config, dict) else {}
    if len(res.dims) > 1:
        shares = res.shares()
        parts = [f"{('-' if res.weights.get(d, 1.0) < 0 else '')}{d} {round(100 * shares[d])}%" for d in res.dims]
        print("blend: " + " + ".join(parts) + _c("2", '   (weight a question with name:2="...")'))
    c = u.get("cost_usd") or 0
    cost = (f", ${c:.4f}" if c >= 0.01 else f", ${c:.6f}") if c >= 5e-7 else ""
    cached = f" (+{u['cache_hits']} cached)" if u.get("cache_hits") else ""
    orders_str = "2 orders" if cfg.get("both_orders", True) else "1 order"
    n_pairs = u.get("pairs", 0)
    n_possible = u.get("pairs_possible", len(res.items) * (len(res.items) - 1) // 2)
    n_q = u.get("questions", u.get("judgments", 0))
    stop_reason = cfg.get("stop_reason") or "done"
    print(
        _c(
            "2",
            f"{n_pairs}/{n_possible} pairs x {len(res.dims)} question{'s' if len(res.dims) > 1 else ''} "
            f"x {orders_str}: {n_q} judgments{cached}{cost}; {stop_reason}",
        )
    )
    for m in res.meta:
        kind = getattr(m, "kind", None)
        cands = getattr(m, "candidates", None)
        if kind == "meta" and isinstance(cands, list) and cands:
            m_probs = getattr(m, "probs", None)
            if isinstance(m_probs, list):
                pairs_txt = []
                for idx, pv in zip(cands, m_probs):
                    if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < len(res.items):
                        try:
                            pairs_txt.append(f"{res.items[idx].id}={float(pv):.2f}")
                        except (TypeError, ValueError):
                            pass
                if pairs_txt:
                    probs = ", ".join(pairs_txt)
                    print(_c("2", f"meta-judge over the top {len(pairs_txt)}: {probs}{'  -> changed #1' if getattr(m, 'changed', False) else ''}"))
        if kind == "pairwise-meta" and isinstance(cands, list) and cands:
            print(
                _c(
                    "2",
                    f"close call: re-judged {len(cands)} pair(s) head to head overall"
                    f"{', which changed the order' if getattr(m, 'changed', False) else ''}",
                )
            )
    p = sorted(res.fused.posterior, reverse=True)
    if res.abstained:
        gap_txt = f"#1 and #2 are {abs(p[0] - p[1]):.1%} apart in P(best) " if len(p) > 1 else ""
        print(f"{_c('33', '≈ too close to call:')} {gap_txt}({res.reason}); add a question or --budget more pairs")
    else:
        lead = f", {p[0] - p[1]:.0%} ahead of #2" if len(p) > 1 else ""
        print(f"{_c('32', f'✓ #1 is {p[0]:.0%} likely to be the best')}{lead}")


def cmd_compare(args) -> int:
    from .pairwise import symmetrize

    _validate_run_args(args)
    q_pos = args.question_pos.strip() if isinstance(args.question_pos, str) else ""
    q_opt = args.question.strip() if isinstance(args.question, str) else ""
    q = q_pos or q_opt or "Which is better?"
    backend = _backend(args)
    try:
        obj_text = args.objective.strip() if isinstance(args.objective, str) else ""
        state = obj_text or "Compare the two options."
        ans = backend.system_one(
            state,
            {
                "ab": Choice(q, {"A": args.first, "B": args.second}),
                "ba": Choice(q, {"A": args.second, "B": args.first}),
            },
        )
        q_ab, q_ba = float(ans["ab"]["A"]), float(ans["ba"]["A"])
    finally:
        backend.close()
    p = float(symmetrize(q_ab, q_ba))
    if args.json:
        print(json.dumps({"question": q, "p_first_better": p, "p_first_shown_first": q_ab,
                          "p_first_shown_second": 1.0 - q_ba, "judge": backend.describe()}, allow_nan=False))
    elif abs(p - 0.5) <= 1e-9:
        print(f"tie  (P(first better) = {p:.3f}; asked both ways)")
    else:
        who = "first" if p > 0.5 else "second"
        print(f"{max(p, 1 - p):.0%} sure the {who} is better  (P(first better) = {p:.3f}; asked both ways)")
    return 0


def cmd_judge(args) -> int:
    from .pairwise import position_bias, symmetrize

    _validate_run_args(args)
    q = args.question.strip() if isinstance(args.question, str) else ""
    if not q:
        raise SystemExit("error: --question must be a non-empty string")
    backend = _backend(args)
    try:
        state = (args.objective.strip() if isinstance(args.objective, str) else "") or "Compare the two options."
        ans = backend.system_one(
            state,
            {
                "ab": Choice(q, {"A": args.a, "B": args.b}),
                "ba": Choice(q, {"A": args.b, "B": args.a}),
            },
        )
        q_ab, q_ba = float(ans["ab"]["A"]), float(ans["ba"]["A"])
    finally:
        backend.close()
    p = float(symmetrize(q_ab, q_ba))
    print(json.dumps({"P(A beats B)": round(p, 4), "A shown first": round(q_ab, 4),
                      "B shown first": round(1.0 - q_ba, 4), "position_bias": round(float(position_bias(q_ab, q_ba)), 4)},
                     indent=2, allow_nan=False))
    return 0


def cmd_calibrate(args) -> int:
    from .calibrate import calibrate_profile
    from .io import labels_of, load_items

    _validate_run_args(args)
    items, extra = load_items(_check_input_file(args.data, "data file"))
    if not items:
        raise SystemExit(f"error: no items found in {args.data}")
    if not getattr(args, "questions", None) and not args.dim and not args.preset and not (
        extra.get("questions") or extra.get("dimensions") or extra.get("preset")
    ):
        args.preset = "papers"
    dims = _dims(args, extra)
    backend = _backend(args)
    try:
        res = PairSorter(
            backend,
            dims,
            args.objective or extra.get("objective") or "",
            pair_strategy="round_robin",
            norm=getattr(args, "norm", "z"),
            progress=_progress(args.quiet),
        ).sort(items)
    finally:
        backend.close()
    labels_by_dim = {x.name: labels_of(items, x.name) for x in dims}
    overall = labels_of(items, "overall")
    prof, report = calibrate_profile(
        res,
        labels_by_dim,
        overall=overall,
        cv_folds=args.cv_folds,
        meta={"backend": backend.describe(), "data": str(args.data), "k": len(items)},
    )
    for d, st in report["per_dim"].items():
        r_ece = st["raw"]["ece"]
        cv_ece = st["calibrated_cv"]["ece"]
        cv_aece = st["calibrated_cv"]["adaptive_ece"]
        print(
            f"{d:<14} T={st['T']:5.2f}   ECE {r_ece:.3f} -> {cv_ece:.3f} "
            f"(CV adaptive={cv_aece:.3f}, {st['n_pairs']} labeled pairs)"
        )
    if prof.blend_weights:
        print(
            "blend weights (Option A, logistic regression on overall labels): "
            + ", ".join(f"{d}={w:.2f}" for d, w in prof.blend_weights.items())
        )
    prof.save(args.out)
    print(f"wrote {args.out}")
    return 0


def cmd_eval(args) -> int:
    from .eval import real_suite, summarize, synthetic_suite
    from .io import load_items
    from .result import _atomic_write_text, _sanitize_json

    _validate_run_args(args)
    if args.synthetic or not args.data:
        if args.k < 2:
            raise SystemExit(f"error: --k must be >= 2, got {args.k}")
        res = synthetic_suite(k=args.k, quick=args.quick)
    else:
        items, extra = load_items(_check_input_file(args.data, "data file"))
        if not items:
            raise SystemExit(f"error: no items found in {args.data}")
        backend = _backend(args)
        try:
            res = real_suite(
                items,
                args.objective or extra.get("objective") or "",
                backend,
                progress=_progress(args.quiet),
                meta=not args.no_meta,
            )
        finally:
            backend.close()
    print(summarize(res))
    if args.out:
        _atomic_write_text(Path(args.out), json.dumps(_sanitize_json(res), indent=1, allow_nan=False) + "\n")
        print(f"wrote {args.out}")
    return 0


def cmd_backends(args) -> int:
    from .backends import (
        PROVIDER_PRESETS,
        AnthropicJudge,
        CloudflareClefJudge,
        FastinoJudge,
        GeminiJudge,
        OpenAIDecisionsJudge,
        OpenRouterJevJudge,
        TypeSafeJevJudge,
        fetch_decision_index,
    )

    if getattr(args, "leaderboard", False):
        from .result import _sanitize_json

        if args.limit < 1:
            raise SystemExit(f"error: --limit must be >= 1, got {args.limit}")
        if args.max_params is not None and (not math.isfinite(args.max_params) or args.max_params <= 0):
            raise SystemExit(f"error: --max-params must be finite and > 0, got {args.max_params}")
        rows = fetch_decision_index(limit=args.limit, max_params_b=args.max_params)
        if getattr(args, "json", False):
            print(json.dumps(_sanitize_json(rows), indent=2, allow_nan=False))
            return 0
        print(f"{'#':>4}  {'model':<36}{'score':>7}{'params':>9}{'lat_ms':>9}  repo")

        def _fmt_metric(val, fmt: str, suffix: str = "") -> str:
            if val is None or isinstance(val, bool):
                return "-"
            try:
                fv = float(val)
            except (TypeError, ValueError):
                return "-"
            return f"{fv:{fmt}}{suffix}" if math.isfinite(fv) else "-"

        for r in rows:
            p_str = _fmt_metric(r.get("params_b"), ".1f", "B")
            l_str = _fmt_metric(r.get("latency_median_ms"), ".0f")
            sc = _fmt_metric(r.get("full_score"), ".2f")
            url = str(r.get("model_url") or "").replace("https://huggingface.co/", "")
            tag = " [Jev]" if r.get("is_jev") else ""
            rank_s = str(r["rank"]) if r.get("rank") is not None else "-"
            model_s = str(r.get("model") or "?")
            print(f"{rank_s:>4}  {(model_s + tag)[:35]:<36}{sc:>7}{p_str:>9}{l_str:>9}  {url}")
        print("\nsource: https://huggingface.co/spaces/multimodalart/jev-decision-index")
        return 0

    def _status(factory) -> tuple[str, str | None]:
        try:
            inst = factory()
            try:
                return ("ready" if inst.available() else "no key"), None
            finally:
                inst.close()
        except ValueError as exc:
            return "invalid", str(exc)

    status = "no key"
    err = None
    or_avail = False
    try:
        orj = OpenRouterJevJudge()
        try:
            or_avail = orj.available()
            if or_avail:
                status = "ready" if (err := orj.probe()) is None else "blocked"
        finally:
            orj.close()
    except ValueError as exc:
        status = "invalid"
        err = str(exc)
    llm_ready = or_avail or bool((os.environ.get("OPENROUTER_API_KEY") or "").strip())
    fst_st, fst_err = _status(FastinoJudge)
    cf_st, cf_err = _status(CloudflareClefJudge)
    ts_st, ts_err = _status(TypeSafeJevJudge)
    oad_st, oad_err = _status(OpenAIDecisionsJudge)
    ant_st, ant_err = _status(AnthropicJudge)
    gem_st, gem_err = _status(GeminiJudge)

    if getattr(args, "json", False):
        from .api import resolve_default_judge
        from .result import _sanitize_json

        def _entry(st: str, *, error: str | None = None, local: bool = False, default_model: str | None = None, kind: str | None = None) -> dict:
            d: dict = {"status": st, "ready": st in ("ready", "local"), "local": local}
            if kind is not None:
                d["kind"] = kind
            if default_model is not None:
                d["default_model"] = default_model
            if error:
                d["error"] = error
            return d

        providers_map: dict[str, dict] = {
            "openrouter": _entry(status, error=err, default_model=DEFAULT_MODEL, kind="jev"),
            "llm": _entry("ready" if llm_ready else "no key", default_model=FALLBACK_LLM, kind="llm"),
            "fastino": _entry(fst_st, error=fst_err, kind="jev-glide"),
            "cloudflare": _entry(cf_st, error=cf_err, default_model=CloudflareClefJudge.DEFAULT_MODEL, kind="jev-clef"),
            "typesafe": _entry(ts_st, error=ts_err, kind="jev"),
            "openai-decisions": _entry(oad_st, error=oad_err, default_model=OpenAIDecisionsJudge.DEFAULT_MODEL, kind="decisions"),
            "anthropic": _entry(ant_st, error=ant_err, default_model=AnthropicJudge.DEFAULT_MODEL),
            "gemini": _entry(gem_st, error=gem_err, default_model=GeminiJudge.DEFAULT_MODEL),
        }
        for key, p in PROVIDER_PRESETS.items():
            st = "local" if p.is_local else ("ready" if (p.env_key and (os.environ.get(p.env_key) or "").strip()) else "no key")
            providers_map[key] = _entry(st, local=p.is_local, default_model=p.default_model)
        default_spec, default_src = resolve_default_judge()
        payload = {
            "default_judge": default_spec,
            "default_judge_source": default_src,
            "ready": [k for k, v in providers_map.items() if v["ready"]],
            "providers": providers_map,
            "open_models": [
                {"key": s.key, "repo": s.repo, "size": s.size, "kind": s.kind, "how": s.how, "notes": s.notes}
                for s in REGISTRY
            ],
        }
        print(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False))
        return 0

    print(f"{'backend':<34}{'status':<14}notes")
    print(f"{'openrouter (default)':<34}{status:<14}Jev {DEFAULT_MODEL} via OpenRouter /api/alpha/decisions (or /api/v1/systemone)")
    if err:
        print(f"{'':<48}-> {err[:160]}")
    print(f"{'llm[:MODEL]':<34}{('ready' if llm_ready else 'no key'):<14}FALLBACK generic LLM judge, default {FALLBACK_LLM} (logprobs)")
    print(f"{'fastino[:MODEL]':<34}{fst_st:<14}Fastino GLiDE System One API (FASTINO_API_KEY; Decision Index #5)")
    if fst_err:
        print(f"{'':<48}-> {fst_err[:160]}")
    print(f"{'cloudflare[:MODEL]':<34}{cf_st:<14}Cloudflare Workers AI Clef ({CloudflareClefJudge.DEFAULT_MODEL}, clef, clef-flash; CLOUDFLARE_ACCOUNT_ID+API_TOKEN)")
    if cf_err:
        print(f"{'':<48}-> {cf_err[:160]}")
    print(f"{'typesafe[:MODEL]':<34}{ts_st:<14}TypeSafe hosted Jev, early access (TYPESAFE_API_KEY)")
    if ts_err:
        print(f"{'':<48}-> {ts_err[:160]}")
    print(f"{'openai-decisions[:MODEL]':<34}{oad_st:<14}OpenAI Decisions API {OpenAIDecisionsJudge.DEFAULT_MODEL} via /v1/decisions (OPENAI_API_KEY)")
    if oad_err:
        print(f"{'':<48}-> {oad_err[:160]}")
    print(f"{'decisions:URL[#MODEL]':<34}{'-':<14}any Structured Decisions /v1/decisions server (vLLM, LiteLLM, pairsort serve)")
    print(f"{'jev-wire:URL[#MODEL]':<34}{'-':<14}any /v1/systemone server: vLLM, REAX, karpo, decider, Meteor, pairsort serve")
    print()
    print(f"{'direct provider':<34}{'status':<14}default model & notes")
    print(f"{'anthropic[:MODEL]':<34}{ant_st:<14}{AnthropicJudge.DEFAULT_MODEL} (ephemeral prompt cache + tool output)")
    if ant_err:
        print(f"{'':<48}-> {ant_err[:160]}")
    print(f"{'gemini[:MODEL]':<34}{gem_st:<14}{GeminiJudge.DEFAULT_MODEL} (native responseLogprobs + JSON fallback)")
    if gem_err:
        print(f"{'':<48}-> {gem_err[:160]}")
    for key, p in PROVIDER_PRESETS.items():
        st = "local" if p.is_local else ("ready" if (p.env_key and (os.environ.get(p.env_key) or "").strip()) else "no key")
        print(f"{f'{key}[:MODEL]':<34}{st:<14}{p.default_model} — {p.notes}")
    print(f"{'openai-compat:URL[#MODEL]':<34}{'-':<14}any custom OpenAI-compatible Chat Completions endpoint")
    print(f"{'jury:SPEC1+SPEC2[+...]':<34}{'-':<14}parallel multi-judge ensemble (calibrated log-odds pooling)")
    print()
    print(f"{'open model':<14}{'repo':<48}{'size':<10}{'--backend':<34}")
    for s in REGISTRY:
        print(f"{s.key:<14}{s.repo:<48}{s.size:<10}{s.how:<34}")
    print("\nlive leaderboard: `pairsort backends --leaderboard`  (https://huggingface.co/spaces/multimodalart/jev-decision-index)")
    return 0


def cmd_estimate(args) -> int:
    from .api import estimate

    avg_chars = args.avg_chars
    n_items = args.n_items
    if args.items:
        its, _ = _read_items(args.items)
        n_items = len(its)
        if its:
            avg_chars = max(1, int(sum(len(it.text) for it in its) / len(its)))
    if n_items is None:
        raise SystemExit("error: pass N_ITEMS or --items FILE")
    try:
        info = estimate(
            n_items,
            args.dims,
            pair_strategy=args.pair_strategy,
            max_pairs=args.max_pairs,
            both_orders=not args.one_order,
            model=args.model,
            avg_item_chars=avg_chars,
            context_chars=args.context_chars,
            input_usd_per_1m=args.input_price,
            output_usd_per_1m=args.output_price,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    if args.json:
        from .result import _sanitize_json

        print(json.dumps(_sanitize_json(info), indent=2, allow_nan=False))
    else:
        print(
            f"{info['n_items']} items x {info['n_dims']} question{'s' if info['n_dims'] > 1 else ''} "
            f"({info['pair_strategy']}): up to {info['pairs_max']}/{info['pairs_possible']} pairs, "
            f"<= {info['judgments_max']} judgments"
        )
        cost_part = f"  est. <= ${info['estimated_cost_usd']:.5f}" if info["estimated_cost_usd"] is not None else ""
        print(
            f"model={info['model']}  ~{info['estimated_input_tokens']:,} in / "
            f"~{info['estimated_output_tokens']:,} out tokens{cost_part}"
        )
    return 0


def cmd_mcp(args) -> int:
    from .mcp import serve_stdio

    _validate_run_args(args)
    return serve_stdio(
        default_judge=args.judge,
        default_max_cost_usd=args.max_cost,
        default_max_requests=args.max_requests,
    )


_CACHE_BUCKET_RE = re.compile(r"^[0-9a-f]{2}$")
_CACHE_ENTRY_RE = re.compile(r"^[0-9a-f]{4,64}\.json(?:\.\d+\.\d+\.tmp)?$")


def _iter_cache_entries(root: Path, *, include_tmp: bool = False):
    """Yield genuine non-symlink pairsort cache files (<2-hex>/<4..64-hex>.json[.pid.tid.tmp])."""
    try:
        subs = list(root.iterdir())
    except OSError:
        return
    for sub in subs:
        try:
            if sub.is_symlink() or not sub.is_dir() or not _CACHE_BUCKET_RE.match(sub.name):
                continue
            entries = list(sub.iterdir())
        except OSError:
            continue
        for entry in entries:
            try:
                if (
                    entry.is_symlink()
                    or not entry.is_file()
                    or not entry.name.startswith(sub.name)
                    or not _CACHE_ENTRY_RE.match(entry.name)
                ):
                    continue
            except OSError:
                continue
            if not include_tmp and not entry.name.endswith(".json"):
                continue
            yield sub, entry


def cmd_cache(args) -> int:
    raw_dir = args.cache_dir if args.cache_dir is not None else default_cache_dir()
    if raw_dir is None:
        if args.action == "clear":
            if args.json:
                print(
                    json.dumps(
                        {"cache_dir": None, "disabled": True, "existed": False, "cleared": 0, "preserved_non_cache": False},
                        indent=2,
                        allow_nan=False,
                    )
                )
            else:
                print("disk cache is disabled (PAIRSORT_CACHE is empty)")
            return 0
        info = {"cache_dir": None, "exists": False, "entries": 0, "bytes": 0}
        if args.json:
            print(json.dumps(info, indent=2, allow_nan=False))
        else:
            print("disk cache is disabled (PAIRSORT_CACHE is empty)")
        return 0
    root = Path(raw_dir)
    if args.action == "clear":
        if not root.exists():
            if args.json:
                print(
                    json.dumps(
                        {"cache_dir": str(root), "disabled": False, "existed": False, "cleared": 0, "preserved_non_cache": False},
                        indent=2,
                        allow_nan=False,
                    )
                )
            else:
                print(f"cache directory {root} does not exist")
            return 0
        if not root.is_dir():
            raise SystemExit(f"error: cache path {root} is not a directory")
        # Safely remove only genuine pairsort cache entries (<2-hex>/<4..64-hex>.json) without
        # risking recursive deletion of arbitrary directories if --cache-dir was mis-specified.
        count = 0
        touched_buckets: set[Path] = set()
        for sub, entry in _iter_cache_entries(root, include_tmp=True):
            touched_buckets.add(sub)
            try:
                entry.unlink(missing_ok=True)
            except OSError:
                continue
            if entry.name.endswith(".json"):
                count += 1
        for sub in touched_buckets:
            try:
                if not any(sub.iterdir()):
                    sub.rmdir()
            except OSError:
                pass
        preserved = False
        try:
            remaining = any(root.iterdir())
        except OSError:
            remaining = True
        if not remaining:
            try:
                resolved = root.resolve()
                protected = {Path("/").resolve()}
                try:
                    protected.add(Path.home().resolve())
                except RuntimeError:
                    pass
                if not root.is_symlink() and resolved not in protected:
                    root.rmdir()
            except OSError:
                pass
        else:
            preserved = True
        if args.json:
            from .result import _sanitize_json

            print(
                json.dumps(
                    _sanitize_json(
                        {
                            "cache_dir": str(root),
                            "disabled": False,
                            "existed": True,
                            "cleared": count,
                            "preserved_non_cache": preserved,
                        }
                    ),
                    indent=2,
                    allow_nan=False,
                )
            )
        else:
            suffix = " (preserved non-cache files)" if preserved else ""
            print(f"cleared {count} cached judgment(s) from {root}{suffix}")
        return 0
    if not root.exists():
        info = {"cache_dir": str(root), "exists": False, "entries": 0, "bytes": 0}
    else:
        if not root.is_dir():
            raise SystemExit(f"error: cache path {root} is not a directory")
        files = [entry for _, entry in _iter_cache_entries(root, include_tmp=False)]
        total_bytes = 0
        n_entries = 0
        for p in files:
            try:
                total_bytes += p.stat().st_size
                n_entries += 1
            except OSError:
                continue
        info = {"cache_dir": str(root), "exists": True, "entries": n_entries, "bytes": total_bytes}
    if args.json:
        from .result import _sanitize_json

        print(json.dumps(_sanitize_json(info), indent=2, allow_nan=False))
    else:
        mb = info["bytes"] / (1024 * 1024)
        print(f"{info['cache_dir']}: {info['entries']} entries ({mb:.2f} MiB)")
    return 0


def cmd_explain(args) -> int:
    from .result import _sanitize_json
    from .sorter import SortResult

    if args.top_k < 1:
        raise SystemExit(f"error: --top-k must be >= 1 (got {args.top_k})")
    p = _check_input_file(args.result, "result file")
    res = SortResult.load(p)
    try:
        if args.json:
            print(json.dumps(_sanitize_json(res.explain(args.item, top_k=args.top_k)), indent=2, allow_nan=False))
        else:
            print(res.explain_text(args.item, top_k=args.top_k))
    except KeyError as exc:
        sample = ", ".join(res.ids[:8]) + ("..." if len(res.ids) > 8 else "")
        raise SystemExit(f"error: {exc.args[0]} (available ids: {sample})") from None
    return 0


def cmd_diff(args) -> int:
    from .sorter import SortResult

    if args.top_k < 1:
        raise SystemExit(f"error: --top-k must be >= 1 (got {args.top_k})")
    pa = _check_input_file(args.result_a, "result file")
    pb = _check_input_file(args.result_b, "result file")
    ra, rb = SortResult.load(pa), SortResult.load(pb)
    if args.json:
        from .result import _sanitize_json

        print(json.dumps(_sanitize_json(ra.compare_with(rb, top_k=args.top_k)), indent=2, allow_nan=False))
    else:
        print(ra.compare_text(rb, top_k=args.top_k))
    return 0


def cmd_merge(args) -> int:
    from .sorter import SortResult

    if args.top is not None and args.top < 1:
        raise SystemExit(f"error: --top must be >= 1 (got {args.top})")
    if not math.isfinite(args.weight) or args.weight <= 0.0:
        raise SystemExit(f"error: --weight must be finite and > 0 (got {args.weight})")
    paths = [_check_input_file(p, "result file") for p in args.results]
    if len(paths) < 2:
        raise SystemExit("error: merge requires at least two SortResult JSON files")
    merged = SortResult.load(paths[0])
    for p in paths[1:]:
        merged = merged.merge(SortResult.load(p), weight=args.weight)
    if args.out:
        merged.save(args.out)
    return _render_result(merged, args, objective=merged.config.get("objective") or "")


def cmd_audit(args) -> int:
    import numpy as np

    from .eval import audit_judge, format_audit
    from .io import labels_of, load_items
    from .result import _sanitize_json

    _validate_run_args(args)
    items = None
    truth = None
    objective = args.objective or ""
    if args.items:
        loaded, extra = load_items(_check_input_file(args.items, "items file"))
        if not loaded:
            raise SystemExit(f"error: no items found in {args.items}")
        items = loaded
        if not objective and extra.get("objective"):
            objective = str(extra["objective"])
        ov = labels_of(loaded, "overall")
        if len(ov) == len(loaded) and int(np.isfinite(ov).sum()) >= 2:
            truth = {it.id: float(val) for it, val in zip(loaded, ov.tolist()) if np.isfinite(val)}
    # Default to uncached live evaluation (matching pairsort.audit_judge(cache=False))
    # unless the caller explicitly specifies --cache-dir.
    if args.cache_dir is None and not getattr(args, "no_cache", False):
        args.no_cache = True
    backend = _backend(args)
    try:
        report = audit_judge(
            backend,
            items=items,
            question=args.question,
            truth=truth,
            objective=objective,
            cache=not bool(args.no_cache),
        )
    finally:
        backend.close()
    if args.json:
        print(json.dumps(_sanitize_json(report), indent=2, allow_nan=False))
    else:
        print(format_audit(report))
    if args.strict and report["verdict"] == "fail":
        return 1
    return 0


def cmd_serve(args) -> int:
    from .serve import serve

    _validate_run_args(args)
    if not (0 <= args.port <= 65535):
        raise SystemExit(f"error: --port must be in 0..65535, got {args.port}")
    backend = _backend(args)
    try:
        serve(backend, host=args.host, port=args.port, cors=bool(args.cors))
    finally:
        backend.close()
    return 0


def cmd_demo(args) -> int:
    """Sort the bundled papers; uses OpenRouter if a key is set, else the synthetic judge."""
    from .eval import synthetic_judge
    from .io import labels_of, load_items
    from .metrics import kendall_tau

    _validate_run_args(args)

    data = Path(__file__).resolve().parent / "data" / "papers.json"  # installed wheel
    if not data.exists():
        data = Path(__file__).resolve().parent.parent / "examples" / "data" / "papers.json"  # source checkout
    if not data.exists():
        _err("bundled papers.json not found")
        return 1
    items, extra = load_items(data)
    if (os.environ.get("OPENROUTER_API_KEY") or "").strip() and not args.offline:
        args.backend, args.no_cache = "openrouter", False
        backend = _backend(args)
        print(f"judge: {backend.describe()}", file=sys.stderr)
    else:
        lat = {it.id: {d: float(v) for d, v in it.meta["labels"].items()} for it in items}
        ov = {it.id: sum(lat[it.id].values()) / 3 for it in items}
        backend = synthetic_judge(lat, ov, seed=1, beta=0.8)
        print("no OPENROUTER_API_KEY (or --offline): using the synthetic judge on the ground-truth labels", file=sys.stderr)
    try:
        strat = args.pair_strategy.replace("-", "_")
        res = PairSorter(backend, "papers", extra["objective"], pair_strategy=strat, max_pairs=args.max_pairs,
                        fusion=args.fusion, progress=_progress(args.quiet)).sort(items)
    finally:
        backend.close()
    print(f"\n{_c('1', 'Objective:')} {extra['objective']}\n")
    print(res.table())
    tau = kendall_tau(res.fused.log_strength, labels_of(items, "overall"))
    u = res.usage
    c = u.get("cost_usd") or 0
    cost = (f", ${c:.4f}" if c >= 0.01 else f", ${c:.6f}") if c >= 5e-7 else ""
    print(f"\npairs {u['pairs']}/{u['pairs_possible']}, judge questions {u['questions']} (+{u['cache_hits']} cached){cost}; "
          f"Kendall tau vs ground truth = {tau:.3f}")
    return 0


# ----------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pairsort", formatter_class=_Fmt,
        description=BANNER + "\n\nSort anything by asking a calibrated judge many small pairwise questions,\n"
        "coupling the answers with PKPD (Price et al. 1994) / Bradley-Terry, and blending dimensions.",
        epilog="examples:\n"
        "  pairsort sort ideas.txt \"Which idea has more impact?\"          # rank a list\n"
        "  cat ideas.txt | pairsort sort - \"Which is funnier?\" --top 3     # from stdin, best 3\n"
        "  pairsort compare \"draft A\" \"draft B\" \"Which is clearer?\"       # one pairwise probability\n"
        "  pairsort demo                                                   # 16 papers x 3 questions, offline if no key\n",
    )
    p.add_argument("--version", action="version", version=f"pairsort {__version__}")
    sub = p.add_subparsers(dest="cmd", metavar="COMMAND")

    s = sub.add_parser("sort", help="rank items by one or more pairwise questions", formatter_class=_Fmt,
                       description="Rank ITEMS by one or more QUESTIONs, judged pairwise by Jev.\n\n"
                                   "  pairsort sort ideas.txt \"Which idea has more impact?\"\n"
                                   "  cat ideas.txt | pairsort sort - \"Which is funnier?\" --top 3\n\n"
                                   "several questions, blended into one ranking (name each one; :2 = counts double):\n"
                                   "  pairsort sort ideas.txt useful=\"Which is more useful?\" easy=\"Which is easier to build?\"\n"
                                   "  pairsort sort ideas.txt useful:2=\"Which is more useful?\" easy=\"Which is easier to build?\"")
    s.add_argument("items", help="items: .txt (one per line), .csv, .jsonl, .json, or '-' for stdin")
    s.add_argument("questions", nargs="*", metavar="QUESTION",
                   help='what to sort by: "Which is clearer?", or name="Which is clearer?" (repeatable; '
                        'name:2="..." counts double)')
    s.add_argument("--objective", help="context every judgment sees (default: from the items file)")
    s.add_argument("--preset", default=None, choices=sorted(PRESETS), help="a built-in question set instead of QUESTIONs")
    s.add_argument("--dim", action="append", metavar='[NAME=]QUESTION', help=argparse.SUPPRESS)
    s.add_argument("--top", type=int, default=None, help="only show the best N")
    g = s.add_argument_group("pair budget + adaptive stopping")
    g.add_argument("--pair-strategy", default="auto", type=_cli_strategy, choices=["auto", "round-robin", "random", "swiss", "active", "referee"],
                   help="auto = round-robin for K<=12 without a budget, else active")
    g.add_argument("--budget", "--max-pairs", dest="max_pairs", type=int, default=None,
                   help="max pairs to compare (default: all if K<=12, else ~K log2 K, stopping early when stable)")
    g.add_argument("--adaptive", dest="adaptive", action="store_true", default=None, help="force adaptive stopping on")
    g.add_argument("--no-adaptive", dest="adaptive", action="store_false", help="force adaptive stopping off")
    g.add_argument("--tau-threshold", type=float, default=0.98, help="stop when Kendall tau between successive rankings >= this ...")
    g.add_argument("--patience", type=int, default=2, help="... for this many consecutive rounds")
    g.add_argument("--batch-size", type=int, default=None, help="pairs per round (default ~K/2)")
    g.add_argument("--focus-top-k", type=int, default=None, metavar="K",
                   help="focus active scheduling on identifying and ordering the top K items")
    g.add_argument("--stop-confidence", type=float, default=None, metavar="CONF",
                   help="stop early once Laplace top-k separation confidence reaches CONF (e.g. 0.95)")
    g = s.add_argument_group("coupling + fusion")
    g.add_argument("--coupling", default="auto", choices=["auto", "pkpd", "bt", "wlw"],
                   help="auto = PKPD Eq.7 if complete and K<=12, else Bradley-Terry (wlw = Wu-Lin-Weng)")
    g.add_argument("--norm", default=None, choices=["z", "rankgauss", "none"],
                   help="per-dimension normalizer before blending (default: calibrated profile norm or z)")
    g.add_argument("--fusion", default="linear", help="linear | linear+meta (Jev meta-judge) | linear+pairwise | linear+meta+pairwise")
    g.add_argument("--top-m", type=int, default=5, help="items the meta-judge considers")
    g.add_argument("--profile", help="calibration profile from `pairsort calibrate` (temperatures + blend weights)")
    g.add_argument("--tau", type=float, default=0.0, help="abstain if fused top posterior < tau")
    g.add_argument("--delta", type=float, default=None, help="abstain if fused top-2 posterior gap < delta (default: min(0.02, 0.2/K))")
    g.add_argument("--one-order", action="store_true", help="ask each pair in one random order only (cheaper, position-biased)")
    g.add_argument("--state-mode", default="auto", choices=["auto", "pair", "shared"], help="per-pair state or one shared state (Jev servers)")
    g.add_argument("--seed", type=int, default=0)
    g = s.add_argument_group("output")
    g.add_argument("--format", default="table", choices=["table", "text", "ids", "json", "jsonl", "csv", "markdown"],
                   help="text = items best first; json/jsonl/csv/markdown for pipelines and agents")
    g.add_argument("--json", metavar="FILE", help="also write the full result (ranking, matrices, audit) as JSON")
    g.add_argument("--audit", metavar="FILE", help="write the audit log as JSONL")
    g.add_argument("--dry-run", action="store_true", help="print the call estimate and exit")
    _common(s)
    s.set_defaults(fn=cmd_sort)

    ins = sub.add_parser(
        "insert",
        help="incrementally insert new items into a saved SortResult JSON in O(M log K) pairs",
        formatter_class=_Fmt,
        description='  pairsort insert board.json new_items.txt --out board.json',
    )
    ins.add_argument("result", help="existing SortResult JSON saved with `pairsort sort --json` or `res.save()`")
    ins.add_argument("new_items", help="new items: .txt, .csv, .jsonl, .json, or '-' for stdin")
    ins.add_argument("questions", nargs="*", metavar="QUESTION", help="same pairwise question(s) used for RESULT")
    ins.add_argument("--objective", default=None, help="override task objective (default: from RESULT)")
    ins.add_argument("--preset", default=None, choices=sorted(PRESETS), help="built-in question preset")
    ins.add_argument("--dim", action="append", metavar='[NAME=]QUESTION', help=argparse.SUPPRESS)
    ins.add_argument("--pairs-per-item", type=int, default=None, help="comparisons per new item (default ~ceil(2*log2 K), min 4)")
    ins.add_argument("--focus-top-k", type=int, default=None, metavar="K", help="focus active insertion on the top K boundary (default: from RESULT)")
    ins.add_argument("--stop-confidence", type=float, default=None, metavar="P", help="stop early once top-K separation reaches confidence P in (0.5, 1) (default: from RESULT)")
    ins.add_argument("--coupling", default=None, choices=["auto", "pkpd", "bt", "wlw"])
    ins.add_argument("--norm", default=None, choices=["z", "rankgauss", "none"])
    ins.add_argument("--fusion", default="linear", help="linear | linear+meta | linear+pairwise | linear+meta+pairwise")
    ins.add_argument("--profile", help="optional calibration profile JSON")
    ins.add_argument("--one-order", action="store_true", help="ask each new pair in one order only")
    ins.add_argument("--seed", type=int, default=0)
    ins.add_argument("--top", type=int, default=None, help="only show the best N")
    ins.add_argument("--format", default="table", choices=["table", "text", "ids", "json", "jsonl", "csv", "markdown"])
    ins.add_argument("--out", "--json", dest="out", metavar="FILE", help="write the updated SortResult JSON here")
    ins.add_argument("--audit", metavar="FILE", help="write the audit log as JSONL")
    _common(ins)
    ins.set_defaults(fn=cmd_insert)

    cp = sub.add_parser("compare", help="P(A is better than B), asked both ways", formatter_class=_Fmt,
                        description='  pairsort compare "first draft" "second draft" "Which is clearer?"')
    cp.add_argument("first")
    cp.add_argument("second")
    cp.add_argument("question_pos", nargs="?", metavar="QUESTION", help='default: "Which is better?"')
    cp.add_argument("--question", default=None, help=argparse.SUPPRESS)
    cp.add_argument("--objective", default="")
    cp.add_argument("--json", action="store_true", help="machine-readable output")
    _common(cp)
    cp.set_defaults(fn=cmd_compare)

    j = sub.add_parser("judge", help=argparse.SUPPRESS, formatter_class=_Fmt)
    j.add_argument("--a", required=True, help="option A text")
    j.add_argument("--b", required=True, help="option B text")
    j.add_argument("--question", required=True)
    j.add_argument("--objective", default="")
    _common(j)
    j.set_defaults(fn=cmd_judge)

    c = sub.add_parser("calibrate", help="fit per-dimension temperatures + blend weights on labeled items", formatter_class=_Fmt)
    c.add_argument("data", help="items with labels: {\"labels\": {dim: value, ...}}")
    c.add_argument("questions", nargs="*", metavar="QUESTION", help='optional pairwise questions (default: from data file, else --preset papers)')
    c.add_argument("--out", default="profile.json")
    c.add_argument("--objective")
    c.add_argument("--preset", default=None, choices=sorted(PRESETS), help="question preset (default: from data file, else papers)")
    c.add_argument("--dim", action="append", metavar='NAME="QUESTION"')
    c.add_argument("--norm", default="z", choices=["z", "rankgauss", "none"], help="per-dimension normalizer for Option-A blend fitting")
    c.add_argument("--cv-folds", type=int, default=2, help="item-level CV folds for honest out-of-fold ECE reporting")
    _common(c)
    c.set_defaults(fn=cmd_calibrate)

    e = sub.add_parser("eval", help="AUC-ROC, calibration, Kendall tau vs #pairs (synthetic or real judge)", formatter_class=_Fmt)
    e.add_argument("--synthetic", action="store_true", help="offline synthetic benchmark (no API key)")
    e.add_argument("--data", help="labeled dataset for a real-judge eval, e.g. examples/data/papers.json")
    e.add_argument("--objective")
    e.add_argument("--k", type=int, default=40, help="items per split (synthetic)")
    e.add_argument("--quick", action="store_true", help="fewer seeds (synthetic)")
    e.add_argument("--no-meta", action="store_true", help="skip the meta-judge stages (real)")
    e.add_argument("--out", help="write results JSON (feed to examples/make_plots.py)")
    _common(e)
    e.set_defaults(fn=cmd_eval)

    sub.add_parser("agreement", help="human-vs-judge agreement from Summary Showdown ballots (see `pairsort agreement -h`)")

    b = sub.add_parser("backends", help="list judge backends, direct providers, and open Jev models", formatter_class=_Fmt)
    b.add_argument("--leaderboard", action="store_true", help="fetch live top models from the Jev Decision Index on Hugging Face")
    b.add_argument("--limit", type=int, default=20, help="number of leaderboard models to show")
    b.add_argument("--max-params", type=float, default=None, metavar="B", help="filter leaderboard to models <= B billion params")
    b.add_argument("--json", action="store_true", help="machine-readable JSON output")
    b.set_defaults(fn=cmd_backends)

    est_p = sub.add_parser("estimate", help="estimate pairs, judgments, and token usage before making API calls", formatter_class=_Fmt)
    est_p.add_argument("n_items", nargs="?", type=int, default=None, help="number of items to rank")
    est_p.add_argument("--items", default=None, help="alternatively, inspect an items file to measure count and length")
    est_p.add_argument("--dims", type=int, default=1, help="number of questions / dimensions")
    est_p.add_argument("--pair-strategy", default="auto", type=_cli_strategy, choices=["auto", "round-robin", "random", "swiss", "active", "referee"])
    est_p.add_argument("--budget", "--max-pairs", dest="max_pairs", type=int, default=None)
    est_p.add_argument("--one-order", action="store_true")
    est_p.add_argument("--model", default=None, help="model id (controls shared-state batching assumption; default: Jev)")
    est_p.add_argument("--avg-chars", type=int, default=300, help="average item length in characters")
    est_p.add_argument("--context-chars", type=int, default=0, help="shared objective/context length in characters")
    est_p.add_argument("--input-price", type=float, default=None, metavar="USD", help="optional input price per 1M tokens in USD")
    est_p.add_argument("--output-price", type=float, default=None, metavar="USD", help="optional output price per 1M tokens in USD")
    est_p.add_argument("--json", action="store_true", help="machine-readable JSON output")
    est_p.set_defaults(fn=cmd_estimate)

    mcp_p = sub.add_parser("mcp", help="run a zero-dependency stdio MCP server for coding & research agents", formatter_class=_Fmt)
    mcp_p.add_argument("--judge", default=None, help="default judge spec for MCP tool calls")
    mcp_p.add_argument("--max-cost", type=float, default=None, metavar="USD", help="default hard spend cap per MCP call")
    mcp_p.add_argument(
        "--max-requests",
        type=int,
        default=None,
        metavar="N",
        help="default hard judge request cap per MCP call (0 = cache-only replay)",
    )
    mcp_p.set_defaults(fn=cmd_mcp)

    cache_p = sub.add_parser("cache", help="inspect or clear the disk judgment cache", formatter_class=_Fmt)
    cache_p.add_argument("action", nargs="?", default="stats", choices=["stats", "clear"])
    cache_p.add_argument("--cache-dir", default=None, help="cache directory (default: PAIRSORT_CACHE or .pairsort_cache)")
    cache_p.add_argument("--json", action="store_true")
    cache_p.set_defaults(fn=cmd_cache)

    exp_p = sub.add_parser(
        "explain",
        help="explain why an item (or overall ranking) landed where it did from a saved SortResult JSON",
        formatter_class=_Fmt,
        description="  pairsort explain board.json              # overall #1 vs #2, diagnostics, upsets\n"
                    "  pairsort explain board.json P01          # full dossier for item P01",
    )
    exp_p.add_argument("result", help="SortResult JSON saved with `pairsort sort --json` or `res.save()`")
    exp_p.add_argument("item", nargs="?", default=None, help="optional item id to explain (default: overall summary)")
    exp_p.add_argument("--top-k", type=int, default=5, help="max strongest wins / toughest losses / upsets to show")
    exp_p.add_argument("--json", action="store_true", help="machine-readable JSON output")
    exp_p.set_defaults(fn=cmd_explain)

    diff_p = sub.add_parser(
        "diff",
        help="compare two saved SortResult JSON rankings (Kendall tau, Spearman, RBO, rank shifts)",
        formatter_class=_Fmt,
        description="  pairsort diff jev.json claude.json              # rank correlation & biggest shifts",
    )
    diff_p.add_argument("result_a", help="first SortResult JSON")
    diff_p.add_argument("result_b", help="second SortResult JSON")
    diff_p.add_argument("--top-k", type=int, default=5, help="top-k overlap & number of biggest rank shifts to show")
    diff_p.add_argument("--json", action="store_true", help="machine-readable JSON output")
    diff_p.set_defaults(fn=cmd_diff)

    mrg_p = sub.add_parser(
        "merge",
        help="pool observations from two or more saved SortResult JSON files into one ranking",
        formatter_class=_Fmt,
        description="  pairsort merge shard1.json shard2.json --out combined.json",
    )
    mrg_p.add_argument("results", nargs="+", metavar="RESULT", help="two or more SortResult JSON files to merge")
    mrg_p.add_argument("--weight", type=float, default=1.0, help="relative observation weight applied to each additional result")
    mrg_p.add_argument("--out", "--json", dest="out", metavar="FILE", help="write the merged SortResult JSON here")
    mrg_p.add_argument("--top", type=int, default=None, help="only show the best N")
    mrg_p.add_argument("--format", default="table", choices=["table", "text", "ids", "json", "jsonl", "csv", "markdown"])
    mrg_p.add_argument("-q", "--quiet", action="store_true")
    mrg_p.set_defaults(fn=cmd_merge)

    aud_p = sub.add_parser(
        "audit",
        help="run a fast 12-judgment diagnostic on any judge (accuracy, position bias, order-flip rate, latency)",
        formatter_class=_Fmt,
        description="  pairsort audit --judge openai\n  pairsort audit --judge ollama:qwen3 --json",
    )
    aud_p.add_argument("--items", default=None, help="optional custom items file to audit on your own domain")
    aud_p.add_argument("--question", default=None, help="optional custom pairwise question")
    aud_p.add_argument("--objective", default="", help="optional shared context")
    aud_p.add_argument("--json", action="store_true", help="machine-readable JSON output")
    aud_p.add_argument("--strict", action="store_true", help="exit with code 1 if verdict is 'fail'")
    _common(aud_p)
    aud_p.set_defaults(fn=cmd_audit)

    v = sub.add_parser("serve", help="expose any backend over HTTP (/v1/systemone, /v1/decisions, /v1/sort, /v1/insert, /v1/compare)", formatter_class=_Fmt)
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8765)
    v.add_argument("--cors", action="store_true", help="enable Access-Control-Allow-Origin: * for browser clients")
    _common(v)
    v.set_defaults(fn=cmd_serve)

    d = sub.add_parser("demo", help="sort the bundled 16-paper example (offline fallback)", formatter_class=_Fmt)
    d.add_argument("--offline", action="store_true", help="use the synthetic judge even if a key is set")
    d.add_argument("--model", default=None)
    d.add_argument("--no-fallback", action="store_true")
    d.add_argument("--pair-strategy", default="round-robin", type=_cli_strategy,
                   choices=["auto", "round-robin", "random", "swiss", "active", "referee"])
    d.add_argument("--budget", "--max-pairs", dest="max_pairs", type=int, default=None)
    d.add_argument("--fusion", default="linear+meta")
    d.add_argument("--cache-dir", default=None, help="judgment cache directory (default: PAIRSORT_CACHE or .pairsort_cache)")
    d.add_argument("-q", "--quiet", action="store_true")
    d.set_defaults(fn=cmd_demo)
    return p


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["agreement"]:  # has its own argparse; forward everything after the subcommand
        from .agreement import main as agreement_main

        try:
            return agreement_main(argv[1:])
        except BrokenPipeError:
            return 0
        except (ValueError, OSError) as e:
            _err(str(e))
            return 1
        except KeyboardInterrupt:
            return 130
    p = build_parser()
    args = p.parse_args(argv)
    if not getattr(args, "fn", None):
        p.print_help()
        return 0
    if hasattr(args, "pair_strategy") and args.pair_strategy:
        args.pair_strategy = args.pair_strategy.replace("-", "_")
    try:
        return args.fn(args) or 0
    except BrokenPipeError:
        return 0
    except BackendUnavailable as e:
        _err(str(e))
        return 2
    except BudgetExceededError as e:
        _err(str(e))
        return 3
    except (ValueError, OSError) as e:
        _err(str(e))
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
