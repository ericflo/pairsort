"""The easy front door: ``pairsort.sort``, ``pairsort.compare`` and ``pairsort.sorter()``.

    import pairsort

    best = pairsort.sort(["idea one", "idea two", "idea three"], "Which idea has more impact?")
    best.sorted          # the same strings, best first
    best.top(2)          # the two best
    best.scores          # {id: posterior}

Everything is optional except the items and at least one question. Questions can be a string, a list of strings,
``{"name": "question"}``, dicts, :class:`Dimension` objects or a preset name. Judges can be ``None`` (Jev via
OpenRouter, falling back to an LLM judge), a spec string (``"llm:openai/gpt-5.6-luna"``), a
:class:`~pairsort.backends.JudgeBackend`, or any plain function ``f(question, a, b) -> P(a is better)``.

Nothing here hides power: every keyword of :class:`~pairsort.sorter.PairSorter` is accepted too, and
``pairsort.sorter()`` is an immutable fluent builder over the same options.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import math
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .backends import BudgetExceededError, Choice, JudgeBackend, JuryJudge, make_backend
from .sorter import PRESETS, Dimension, Item, PairSorter, SortResult

__all__ = [
    "sort",
    "asort",
    "insert",
    "ainsert",
    "sort_dataframe",
    "compare",
    "acompare",
    "estimate",
    "sorter",
    "reserved_names",
    "as_dimensions",
    "as_items",
    "as_judge",
    "FunctionJudge",
    "Sorter",
]

_STOP = set("""which what who whose whom is are was were be been would will could should can do does did the a an of
for to in on at by with from than that this these those it its more most less least better best worse worst one two
item items option options thing things summary summaries answer answers text texts has have having make makes
likely probably really very your you i we they them their our""".split())

_OPENROUTER_KINDS = frozenset({"openrouter", "llm", "jev-openrouter", "openrouter-jev", "openrouter-llm", "generic-llm"})


# --------------------------------------------------------------------------------------------- normalizers
def _slug(question: str) -> str:
    words = [w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in _STOP]
    return "_".join(words[:2]) or "quality"


_DIM_SPEC_KEYS = frozenset({"name", "question", "q", "guidance", "context", "weight"})


def _is_dim_spec_dict(d: dict) -> bool:
    """Return True if ``d`` is a single Dimension-spec dict rather than a ``{dim_name: question}`` mapping."""
    if not isinstance(d, dict) or "question" not in d:
        return False
    if not isinstance(d["question"], str):
        return False
    if not set(d).issubset(_DIM_SPEC_KEYS):
        return False
    if "weight" in d and d["weight"] is not None and (isinstance(d["weight"], bool) or not isinstance(d["weight"], (int, float))):
        return False
    if "name" in d and d["name"] is not None and not isinstance(d["name"], str):
        return False
    if "guidance" in d and d["guidance"] is not None and not isinstance(d["guidance"], str):
        return False
    return True


def as_dimensions(by) -> list[Dimension]:
    """Anything question-like -> a list of Dimension (names auto-generated and de-duplicated without mutating inputs)."""
    if by is None:
        raise ValueError('say what to sort by, e.g. pairsort.sort(items, "Which is clearer?")')
    if isinstance(by, Dimension):
        by = [by]
    elif isinstance(by, str):
        if not by.strip():
            raise ValueError('question must be a non-empty string, e.g. pairsort.sort(items, "Which is clearer?")')
        if by in PRESETS:
            return [dataclasses.replace(d) for d in PRESETS[by]]
        by = [by]
    elif isinstance(by, dict) and not _is_dim_spec_dict(by):
        by = [_dim_from_value(name, q) for name, q in by.items()]
    elif isinstance(by, dict):
        by = [by]
    out: list[Dimension] = []
    for d in by:
        if isinstance(d, Dimension):
            if not isinstance(d.question, str) or not d.question.strip():
                raise ValueError(f"dimension {d.name!r} question must be a non-empty string")
            out.append(dataclasses.replace(d))
        elif isinstance(d, str):
            if not d.strip():
                raise ValueError("question must be a non-empty string")
            out.append(Dimension(_slug(d), d))
        elif isinstance(d, dict):
            out.append(_dim_from_dict(d))
        elif isinstance(d, (tuple, list)) and len(d) in (2, 3):
            dim = Dimension(*d)
            if not isinstance(dim.question, str) or not dim.question.strip():
                raise ValueError(f"dimension {dim.name!r} question must be a non-empty string")
            out.append(dim)
        else:
            raise TypeError(f"can't turn {d!r} into a question")
    if not out:
        raise ValueError('at least one question is required, e.g. pairsort.sort(items, "Which is clearer?")')
    used: set[str] = set()
    deduped: list[Dimension] = []
    for d in out:  # unique names without mutating caller's Dimension objects
        if not isinstance(d.name, str) or not d.name.strip():
            raise ValueError(f"dimension name must be a non-empty string, got {d.name!r}")
        if d.name in used:
            n = 2
            cand = f"{d.name}_{n}"
            while cand in used:
                n += 1
                cand = f"{d.name}_{n}"
            used.add(cand)
            deduped.append(dataclasses.replace(d, name=cand))
        else:
            used.add(d.name)
            deduped.append(d)
    return deduped


def _dim_from_dict(d: dict) -> Dimension:
    q = d.get("question") or d.get("q")
    if not isinstance(q, str) or not q.strip():
        raise ValueError(f"dimension dict needs a non-empty string 'question': {d!r}")
    raw_w = d.get("weight", 1.0)
    if raw_w is None:
        raw_w = 1.0
    if isinstance(raw_w, bool):
        raise ValueError(f"dimension weight must be a finite number, got {raw_w!r}")
    raw_g = d.get("guidance")
    if raw_g is not None and not isinstance(raw_g, str):
        raise ValueError(f"dimension guidance must be a string, got {type(raw_g).__name__}")
    return Dimension(d.get("name") or _slug(q), q, raw_g or "", d.get("context"), float(raw_w))


def _dim_from_value(name: str, q) -> Dimension:
    """A named question: "Which ...?", ("Which ...?", weight), {"question": ..., "weight": ...} or a Dimension."""
    if isinstance(q, Dimension):
        return dataclasses.replace(q, name=name) if q.name != name else dataclasses.replace(q)
    if isinstance(q, str):
        if not q.strip():
            raise ValueError(f"question for {name!r} must be a non-empty string")
        return Dimension(name, q)
    if (
        isinstance(q, tuple)
        and len(q) == 2
        and isinstance(q[0], str)
        and isinstance(q[1], (int, float))
        and not isinstance(q[1], bool)
    ):
        if not q[0].strip():
            raise ValueError(f"question for {name!r} must be a non-empty string")
        return Dimension(name, q[0], weight=float(q[1]))
    if isinstance(q, dict):
        return _dim_from_dict({"name": name, **q})
    raise TypeError(f"can't turn {name}={q!r} into a question; use \"Which ...?\" or (\"Which ...?\", weight)")


def _path_exists_safe(val: str | os.PathLike) -> bool:
    try:
        return Path(val).is_file()
    except OSError:
        return False


def as_items(items, *, key: Callable[[Any], Any] | None = None) -> tuple[list[Item], list[Any], dict]:
    """Anything item-like -> (Items, the original objects, extra) — extra carries e.g. a file's ``objective``.

    Accepts a list of strings, a list of dicts (``id``/``text`` or ``title``/``abstract``/``body``), a dict
    ``{id: text}``, a list of Items, arbitrary Python objects (with optional ``key=fn`` like built-in
    ``sorted()``), or a path to a .txt/.json/.jsonl/.csv file.
    """
    from .io import _item_from, load_items

    extra: dict = {}
    if isinstance(items, (bytes, bytearray)):
        raise TypeError("items must be a sequence, dict, or file path, not bytes")
    if isinstance(items, os.PathLike):
        p = Path(items)
        if not p.exists():
            raise FileNotFoundError(f"no such file: {p}")
        if not p.is_file():
            raise IsADirectoryError(f"expected a file path, got directory: {p}")
        its, extra = load_items(p)
        if key is not None:
            its = [Item(it.id, str(key(it)), meta=dict(it.meta)) for it in its]
        return its, [it.text for it in its], extra
    if isinstance(items, str):
        if _path_exists_safe(items):
            its, extra = load_items(items)
            if key is not None:
                its = [Item(it.id, str(key(it)), meta=dict(it.meta)) for it in its]
            return its, [it.text for it in its], extra
        raise ValueError(f"{items!r} is not a file; pass a list of items")
    if isinstance(items, dict):
        pairs = list(items.items())
        out_dict: list[Item] = []
        for k, v in pairs:
            if isinstance(k, bool) or not str(k).strip():
                raise ValueError(f"item dict keys must be non-empty ids, got {k!r}")
            out_dict.append(Item(str(k), str(key(v) if key is not None else v)))
        return out_dict, [v for _, v in pairs], extra
    originals = list(items)
    out = []
    if key is not None:
        # Extract unique `.id` or `["id"]` when cleanly present on every object, else `item1..itemN`.
        raw_ids = []
        for it in originals:
            rid = it.get("id") if isinstance(it, dict) else getattr(it, "id", None)
            if rid is not None and not callable(rid) and not isinstance(rid, bool) and str(rid).strip() != "":
                raw_ids.append(str(rid))
            else:
                raw_ids.append(None)
        use_raw = all(r is not None for r in raw_ids) and len(set(raw_ids)) == len(raw_ids)
        for n, it in enumerate(originals):
            iid = raw_ids[n] if use_raw else f"item{n + 1}"
            assert iid is not None
            out.append(Item(iid, str(key(it))))
    else:
        for n, it in enumerate(originals):
            if isinstance(it, Item):
                if not isinstance(it.id, str) or not it.id.strip():
                    raise ValueError(f"Item.id must be a non-empty string, got {it.id!r}")
                out.append(it)
            elif isinstance(it, dict):
                out.append(_item_from(it, n))
            else:
                out.append(Item(f"item{n + 1}", str(it)))
    ids = [it.id for it in out]
    if len(set(ids)) != len(ids):
        seen_ids: set[str] = set()
        dups: list[str] = []
        for iid in ids:
            if iid in seen_ids and iid not in dups:
                dups.append(iid)
            seen_ids.add(iid)
        raise ValueError(f"item ids must be unique; duplicate id(s): {dups[:5]}")
    return out, originals, extra


def _text_of(x, key: Callable[[Any], Any] | None = None) -> str:
    if key is not None:
        return str(key(x))
    if isinstance(x, Item):
        return x.text
    if isinstance(x, dict):
        from .io import _item_from

        return _item_from(x, 0).text
    return str(x)


class FunctionJudge(JudgeBackend):
    """Turn a plain function into a judge.

    ``fn(question, a, b)`` returns P(a is better) as a float in ``[0, 1]``, or
    ``"A"`` / ``"B"`` / ``"tie"``, or a bool (True = a). If the function also
    takes a ``context`` argument it receives the objective / per-question context.
    """

    name = "function"
    max_concurrency = 8

    def __init__(self, fn: Callable, name: str | None = None, cache_dir=None, **kw):
        super().__init__(cache_dir=cache_dir, **kw)
        if not callable(fn):
            raise TypeError(f"FunctionJudge requires a callable judge function, got {type(fn).__name__}")
        self.fn = fn
        self.name = name or f"function:{getattr(fn, '__name__', 'judge')}"
        self._is_async = inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(getattr(fn, "__call__", None))
        try:
            self._ctx = "context" in inspect.signature(fn).parameters
        except (TypeError, ValueError):
            self._ctx = False

    _SHARED_REF_RE = re.compile(r"^the item at `items\.(.+)`$", re.DOTALL)

    def _prep_pair(self, state, key: str, q: Choice) -> tuple[list[str], str, str, str]:
        opts = list(q.options)
        if len(opts) != 2:
            raise NotImplementedError("function judges answer two-option questions; leave fusion='linear'")
        raw_a, raw_b = (str(q.options[o]) for o in opts)
        shared_items = state.get("items") if isinstance(state, dict) and isinstance(state.get("items"), dict) else None
        if shared_items is not None:
            resolved = []
            for raw in (raw_a, raw_b):
                m = self._SHARED_REF_RE.match(raw)
                if m and m.group(1) in shared_items:
                    resolved.append(str(shared_items[m.group(1)]))
                else:
                    resolved.append(raw)
            a, b = resolved[0], resolved[1]
        elif "|" in str(key) or (isinstance(state, dict) and "assessments" in state):
            # Drop the synthetic "[id] " prefix added by PairSorter / pairwise_meta, without mangling compare() inputs.
            a, b = (re.sub(r"^\[[^\]]+\]\s*", "", x) for x in (raw_a, raw_b))
        else:
            a, b = raw_a, raw_b
        instr = q.instructions if isinstance(q.instructions, str) else str(q.instructions)
        question = instr.split("\n")[0]
        return opts, question, a, b

    @staticmethod
    def _coerce_return(r: Any) -> float:
        if isinstance(r, str):
            tok = r.strip().upper()
            if tok in ("A", "1", "FIRST") or tok.startswith("A ") or tok.startswith("A:") or tok.startswith("A."):
                p = 1.0
            elif tok in ("B", "2", "SECOND") or tok.startswith("B ") or tok.startswith("B:") or tok.startswith("B."):
                p = 0.0
            elif tok in ("TIE", "DRAW", "EQUAL", "BOTH", "NEITHER"):
                p = 0.5
            else:
                raise ValueError(
                    f"function judge returned unrecognized string {r!r}; return a float in [0, 1], bool, 'A', 'B', or 'tie'"
                )
        elif isinstance(r, (bool, np.bool_)):
            p = 1.0 if r else 0.0
        elif r is None:
            raise ValueError("function judge returned None; return a float in [0, 1], bool, 'A', 'B', or 'tie'")
        else:
            p = float(r)
            if not math.isfinite(p):
                raise ValueError(f"function judge returned non-finite probability {r!r}")
        return min(max(p, 0.0), 1.0)

    def _answer(self, state, questions):
        out = {}
        for key, q in questions.items():
            opts, question, a, b = self._prep_pair(state, key, q)
            r = self.fn(question, a, b, context=state) if self._ctx else self.fn(question, a, b)
            if inspect.isawaitable(r):
                if inspect.iscoroutine(r):
                    r.close()
                raise TypeError(
                    "async judge function cannot be used synchronously; use `await pairsort.asort(...)` / `acompare(...)`"
                )
            p = self._coerce_return(r)
            out[key] = {opts[0]: p, opts[1]: 1.0 - p}
            self.usage.add(requests=1)
        return out

    async def _aanswer(self, state, questions):
        out = {}
        for key, q in questions.items():
            opts, question, a, b = self._prep_pair(state, key, q)
            if self._is_async:
                r = self.fn(question, a, b, context=state) if self._ctx else self.fn(question, a, b)
            else:
                r = await asyncio.to_thread(
                    (lambda: self.fn(question, a, b, context=state)) if self._ctx else (lambda: self.fn(question, a, b))
                )
            if inspect.isawaitable(r):
                r = await r
            p = self._coerce_return(r)
            out[key] = {opts[0]: p, opts[1]: 1.0 - p}
            self.usage.add(requests=1)
        return out


def _warn(err: str) -> None:
    warnings.warn(
        f"Jev via OpenRouter is unavailable ({err[:160]}); using the generic LLM judge. "
        f"Pass judge='llm' to silence this, or allow the TypeSafe provider on OpenRouter.",
        stacklevel=4,
    )


_AUTO_JUDGE_ENV: tuple[tuple[str, str], ...] = (
    ("OPENROUTER_API_KEY", "openrouter"),
    ("TYPESAFE_API_KEY", "typesafe"),
    ("FASTINO_API_KEY", "fastino"),
    ("GEMINI_API_KEY", "gemini"),
    ("GOOGLE_API_KEY", "gemini"),
    ("OPENAI_API_KEY", "openai"),
    ("ANTHROPIC_API_KEY", "anthropic"),
    ("DEEPSEEK_API_KEY", "deepseek"),
    ("GROQ_API_KEY", "groq"),
    ("CEREBRAS_API_KEY", "cerebras"),
    ("TOGETHER_API_KEY", "together"),
    ("FIREWORKS_API_KEY", "fireworks"),
    ("XAI_API_KEY", "xai"),
    ("MISTRAL_API_KEY", "mistral"),
    ("HF_TOKEN", "hf-router"),
    ("DEEPINFRA_API_KEY", "deepinfra"),
    ("NEBIUS_API_KEY", "nebius"),
    ("PERPLEXITY_API_KEY", "perplexity"),
)


def _env_present(name: str) -> bool:
    return bool((os.environ.get(name) or "").strip())


def resolve_default_judge() -> tuple[str | None, str | None]:
    """Return ``(judge_spec, env_var)`` for zero-config auto-selection.

    Precedence: ``PAIRSORT_JUDGE`` / ``PAIRSORT_BACKEND`` -> ``OPENROUTER_API_KEY`` (Jev)
    -> native decision-model keys (TypeSafe, Fastino, Cloudflare Clef) -> direct frontier provider keys.
    """
    for env_name in ("PAIRSORT_JUDGE", "PAIRSORT_BACKEND"):
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val, env_name
    for env_name, spec in _AUTO_JUDGE_ENV[:3]:
        if _env_present(env_name):
            return spec, env_name
    cf_acct = _env_present("CLOUDFLARE_ACCOUNT_ID")
    cf_tok_env = "CLOUDFLARE_API_TOKEN" if _env_present("CLOUDFLARE_API_TOKEN") else (
        "CLOUDFLARE_AUTH_TOKEN" if _env_present("CLOUDFLARE_AUTH_TOKEN") else None
    )
    if cf_acct and cf_tok_env:
        return "cloudflare", f"CLOUDFLARE_ACCOUNT_ID+{cf_tok_env}"
    for env_name, spec in _AUTO_JUDGE_ENV[3:]:
        if _env_present(env_name):
            return spec, env_name
    return None, None


def _missing_openrouter_hint() -> str:
    found = [f"judge={spec!r} ({env})" for env, spec in _AUTO_JUDGE_ENV if env != "OPENROUTER_API_KEY" and _env_present(env)]
    if _env_present("CLOUDFLARE_ACCOUNT_ID") and (_env_present("CLOUDFLARE_API_TOKEN") or _env_present("CLOUDFLARE_AUTH_TOKEN")):
        found.insert(0, "judge='cloudflare' (CLOUDFLARE_ACCOUNT_ID+CLOUDFLARE_API_TOKEN)")
    if found:
        return (
            f"set OPENROUTER_API_KEY for Jev — or use a provider key already in your environment: "
            f"{', '.join(found[:3])}"
        )
    return (
        "set OPENROUTER_API_KEY (or FASTINO_API_KEY / CLOUDFLARE_ACCOUNT_ID+CLOUDFLARE_API_TOKEN / "
        "OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY, or pass judge='vllm'/'ollama' or a Python function)"
    )


def as_judge(
    judge=None,
    *,
    model: str | None = None,
    cache: str | os.PathLike | None | bool = True,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
) -> JudgeBackend:
    """None/'auto' -> PAIRSORT_JUDGE, else Jev via OpenRouter, else any configured provider key; str -> backend spec; list/tuple -> JuryJudge; callable -> FunctionJudge."""
    from .backends.base import BudgetedJudge, default_cache_dir

    if cache is not None and not isinstance(cache, (bool, str, os.PathLike)):
        raise TypeError(f"cache must be bool, path, or None, got {type(cache).__name__}")
    cache_dir = default_cache_dir() if cache is True else (cache or None)
    if isinstance(judge, JudgeBackend):
        if max_cost_usd is not None or max_requests is not None:
            return BudgetedJudge(judge, max_cost_usd=max_cost_usd, max_requests=max_requests)
        return judge
    if isinstance(judge, (list, tuple)):
        members: list[JudgeBackend] = []
        owned: list[JudgeBackend] = []
        try:
            for j in judge:
                m = as_judge(j, cache=cache)
                members.append(m)
                if not isinstance(j, JudgeBackend):
                    owned.append(m)
            return JuryJudge(members, cache_dir=cache_dir, max_cost_usd=max_cost_usd, max_requests=max_requests)
        except BaseException:
            for m in owned:
                try:
                    m.close()
                except Exception:  # noqa: BLE001
                    pass
            raise
    if judge is None or (isinstance(judge, str) and judge.strip().lower() == "auto"):
        spec, env_src = resolve_default_judge()
        if spec is None:
            raise RuntimeError(_missing_openrouter_hint())
        if env_src not in ("PAIRSORT_JUDGE", "PAIRSORT_BACKEND", "OPENROUTER_API_KEY"):
            warnings.warn(
                f"OPENROUTER_API_KEY is not set; auto-selected judge={spec!r} via {env_src}. "
                f"Pass judge={spec!r} or set PAIRSORT_JUDGE to choose explicitly.",
                stacklevel=3,
            )
        judge = spec
    if isinstance(judge, str):
        kind = judge.partition(":")[0].strip().lower()
        if not _env_present("OPENROUTER_API_KEY") and kind in _OPENROUTER_KINDS:
            raise RuntimeError(_missing_openrouter_hint())
        return make_backend(
            judge,
            model=model,
            cache_dir=cache_dir,
            warn=_warn,
            max_cost_usd=max_cost_usd,
            max_requests=max_requests,
        )
    if callable(judge):
        fn_cache = cache if isinstance(cache, (str, os.PathLike)) else None
        return FunctionJudge(judge, cache_dir=fn_cache, max_cost_usd=max_cost_usd, max_requests=max_requests)
    raise TypeError(f"can't use {judge!r} as a judge")


# --------------------------------------------------------------------------------------------- one-liners
def reserved_names() -> frozenset[str]:
    """Keyword names that are options, never questions: sort()'s own parameters plus every PairSorter option."""
    own = {p for p in inspect.signature(sort).parameters if p not in ("items", "questions_and_options")}
    sorter_opts = {p for p in inspect.signature(PairSorter.__init__).parameters if p not in ("self", "backend", "dimensions")}
    return frozenset(own | sorter_opts)


def _split_kwargs(kwargs: dict) -> tuple[dict, dict]:
    """Separate question keywords (name="Which ...?") from option keywords."""
    import difflib

    reserved = reserved_names()
    questions, options = {}, {}
    for k, v in kwargs.items():
        close = difflib.get_close_matches(k, sorted(reserved), n=1, cutoff=0.8)
        if k in reserved:
            options[k] = v
        elif close and isinstance(v, str):
            raise TypeError(
                f"{k}={v!r} looks like a misspelled option {close[0]!r}. If you meant a question named {k!r}, "
                f"pass it as by={{{k!r}: {v!r}}}."
            )
        elif (
            isinstance(v, (str, Dimension))
            or (isinstance(v, dict) and "question" in v)
            or (
                isinstance(v, tuple)
                and len(v) == 2
                and isinstance(v[0], str)
                and isinstance(v[1], (int, float))
                and not isinstance(v[1], bool)
            )
        ):
            questions[k] = v
        else:
            close = difflib.get_close_matches(k, sorted(reserved), n=1)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            raise TypeError(f"unknown option {k}={v!r}.{hint} Questions are passed as name=\"Which ...?\" strings.")
    return questions, options


def _resolve_budget_option(budget: int | None, options: dict) -> int | None:
    """Resolve ``budget`` and ``max_pairs`` without letting ``max_pairs=None`` erase ``budget``."""
    mp = options.pop("max_pairs", None)
    if budget is not None and mp is not None:
        if isinstance(budget, (bool, float)) or isinstance(mp, (bool, float)) or int(budget) != int(mp):
            raise ValueError(f"conflicting budget={budget!r} and max_pairs={mp!r}; pass only one")
    return budget if mp is None else mp


def sort(
    items,
    by=None,
    *,
    judge=None,
    objective: str | None = None,
    budget: int | None = None,
    model: str | None = None,
    key: Callable[[Any], Any] | None = None,
    verbose: bool = False,
    cache=True,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
    **questions_and_options,
) -> SortResult:
    """Rank ``items`` by one or more pairwise questions. Returns a :class:`SortResult`.

        pairsort.sort(ideas, "Which is more useful?")                                   # one question
        pairsort.sort(ideas, useful="Which is more useful?", easy="Which is easier?")   # several, named
        pairsort.sort(ideas, {"useful": "...", "easy": "..."})                          # same, as a dict
        pairsort.sort(ideas, useful=("Which is more useful?", 2), easy="Which is easier?")  # useful counts double
        pairsort.sort(prs, "Which PR is most urgent?", key=lambda pr: pr.title)         # custom Python objects

    items         list of strings / dicts / Items / objects, a ``{id: text}`` dict, or a path to a file
    by            a question string, a list of them, ``{name: question}``, dicts, Dimensions, or a preset (``"papers"``)
    **name        name="question" keywords add named questions (any name that isn't an option; for a question named
                  like an option, e.g. ``judge``, use the dict form: ``by={"judge": "..."}``)
    judge         None (Jev via OpenRouter), a spec like ``"llm:deepseek/deepseek-v4.1-flash"``, a backend, or a function
    objective     context every judgment sees ("Pick talks for a beginner audience")
    budget        max pairs to compare (default: all pairs up to 12 items, else ~K·log2 K with adaptive stopping)
    key           optional ``fn(item) -> str`` extracting the text shown to the judge (like built-in ``sorted(key=...)``)
    max_cost_usd  optional hard spend circuit breaker in USD
    options       any other :class:`PairSorter` keyword (pair_strategy, focus_top_k, fusion, coupling, norm, profile, seed, ...);
                  ``pairsort.reserved_names()`` lists them all
    """
    if not isinstance(verbose, bool):
        raise ValueError(f"verbose must be a bool, got {verbose!r}")
    named, options = _split_kwargs(questions_and_options)
    its, originals, extra = as_items(items, key=key)
    if by is None and not named:
        by = extra.get("questions") or extra.get("dimensions") or extra.get("preset")
    dims = (as_dimensions(by) if by is not None else []) + (as_dimensions(named) if named else [])
    dims = as_dimensions(dims) if dims else as_dimensions(None)  # de-duplicate names / clear error if empty
    owns_backend = not isinstance(judge, JudgeBackend)
    backend = as_judge(judge, model=model, cache=cache, max_cost_usd=max_cost_usd, max_requests=max_requests)
    try:
        sorter_ = PairSorter(
            backend,
            dims,
            objective if objective is not None else extra.get("objective", ""),
            max_pairs=_resolve_budget_option(budget, options),
            progress=options.pop("progress", (lambda m: print(f"· {m}", file=sys.stderr)) if verbose else None),
            **options,
        )
        try:
            res = sorter_.sort(its)
        except BudgetExceededError as exc:
            if exc.partial_result is not None:
                exc.partial_result.originals = originals
            raise
        res.originals = originals
        return res
    finally:
        if owns_backend:
            backend.close()


async def asort(
    items,
    by=None,
    *,
    judge=None,
    objective: str | None = None,
    budget: int | None = None,
    model: str | None = None,
    key: Callable[[Any], Any] | None = None,
    verbose: bool = False,
    cache=True,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
    **questions_and_options,
) -> SortResult:
    """Async counterpart to :func:`sort` (non-blocking I/O for FastAPI, agents, and async pipelines)."""
    if not isinstance(verbose, bool):
        raise ValueError(f"verbose must be a bool, got {verbose!r}")
    named, options = _split_kwargs(questions_and_options)
    its, originals, extra = as_items(items, key=key)
    if by is None and not named:
        by = extra.get("questions") or extra.get("dimensions") or extra.get("preset")
    dims = (as_dimensions(by) if by is not None else []) + (as_dimensions(named) if named else [])
    dims = as_dimensions(dims) if dims else as_dimensions(None)
    owns_backend = not isinstance(judge, JudgeBackend)
    backend = as_judge(judge, model=model, cache=cache, max_cost_usd=max_cost_usd, max_requests=max_requests)
    try:
        sorter_ = PairSorter(
            backend,
            dims,
            objective if objective is not None else extra.get("objective", ""),
            max_pairs=_resolve_budget_option(budget, options),
            progress=options.pop("progress", (lambda m: print(f"· {m}", file=sys.stderr)) if verbose else None),
            **options,
        )
        try:
            res = await sorter_.asort(its)
        except BudgetExceededError as exc:
            if exc.partial_result is not None:
                exc.partial_result.originals = originals
            raise
        res.originals = originals
        return res
    finally:
        if owns_backend:
            await backend.aclose()


def compare(
    a,
    b,
    question: str = "Which is better?",
    *,
    judge=None,
    objective: str = "",
    model: str | None = None,
    key: Callable[[Any], Any] | None = None,
    cache=True,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
) -> float:
    """P(``a`` is better than ``b``), asked in both orders in one batched call and averaged (position bias cancels)."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if objective is not None and not isinstance(objective, str):
        raise ValueError(f"objective must be a string or None, got {type(objective).__name__}")
    question = question.strip()
    obj_text = objective.strip() if objective else ""
    owns_backend = not isinstance(judge, JudgeBackend)
    j = as_judge(judge, model=model, cache=cache, max_cost_usd=max_cost_usd, max_requests=max_requests)
    from .pairwise import symmetrize

    ta, tb = _text_of(a, key=key), _text_of(b, key=key)
    try:
        state = obj_text or "Compare the two options."
        ans = j.system_one(
            state,
            {
                "ab": Choice(question, {"A": ta, "B": tb}),
                "ba": Choice(question, {"A": tb, "B": ta}),
            },
        )
        return float(symmetrize(ans["ab"]["A"], ans["ba"]["A"]))
    finally:
        if owns_backend:
            j.close()


async def acompare(
    a,
    b,
    question: str = "Which is better?",
    *,
    judge=None,
    objective: str = "",
    model: str | None = None,
    key: Callable[[Any], Any] | None = None,
    cache=True,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
) -> float:
    """Async counterpart to :func:`compare`."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if objective is not None and not isinstance(objective, str):
        raise ValueError(f"objective must be a string or None, got {type(objective).__name__}")
    question = question.strip()
    obj_text = objective.strip() if objective else ""
    owns_backend = not isinstance(judge, JudgeBackend)
    j = as_judge(judge, model=model, cache=cache, max_cost_usd=max_cost_usd, max_requests=max_requests)
    from .pairwise import symmetrize

    ta, tb = _text_of(a, key=key), _text_of(b, key=key)
    try:
        state = obj_text or "Compare the two options."
        ans = await j.asystem_one(
            state,
            {
                "ab": Choice(question, {"A": ta, "B": tb}),
                "ba": Choice(question, {"A": tb, "B": ta}),
            },
        )
        return float(symmetrize(ans["ab"]["A"], ans["ba"]["A"]))
    finally:
        if owns_backend:
            await j.aclose()


def estimate(
    n_items: int,
    n_dims: int = 1,
    *,
    pair_strategy: str = "auto",
    max_pairs: int | None = None,
    both_orders: bool = True,
    model: str | None = None,
    avg_item_chars: int = 300,
    context_chars: int = 0,
    max_round_robin: int = 12,
    max_shared_chars: int = 80_000,
    input_usd_per_1m: float | None = None,
    output_usd_per_1m: float | None = None,
) -> dict[str, Any]:
    """Pre-flight estimate of pairs, judgments, and approximate tokens before making any API calls.

    Supply ``input_usd_per_1m`` / ``output_usd_per_1m`` to also compute an explicit USD cost
    estimate (we intentionally avoid hardcoded price tables that would go stale).
    """
    from .backends import DEFAULT_MODEL
    from .backends.providers import estimate_token_cost
    from .schedule import default_budget

    def _est_int(pval, pname: str, *, min_val: int = 0) -> int:
        if pval is None or isinstance(pval, (bool, float)):
            raise ValueError(f"{pname} must be an integer >= {min_val}, got {pval!r}")
        try:
            iv = int(pval)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{pname} must be an integer >= {min_val}, got {pval!r}") from exc
        if iv < min_val:
            raise ValueError(f"{pname} must be >= {min_val}, got {pval!r}")
        return iv

    k = _est_int(n_items, "n_items", min_val=0)
    d = _est_int(n_dims, "n_dims", min_val=1)
    max_pairs_i = _est_int(max_pairs, "max_pairs", min_val=0) if max_pairs is not None else None
    avg_item_chars = _est_int(avg_item_chars, "avg_item_chars", min_val=0)
    context_chars = _est_int(context_chars, "context_chars", min_val=0)
    max_round_robin = _est_int(max_round_robin, "max_round_robin", min_val=0)
    max_shared_chars = _est_int(max_shared_chars, "max_shared_chars", min_val=1)
    for pname, pval in (
        ("input_usd_per_1m", input_usd_per_1m),
        ("output_usd_per_1m", output_usd_per_1m),
    ):
        if pval is not None:
            if isinstance(pval, bool):
                raise ValueError(f"{pname} must be numeric, got {pval!r}")
            try:
                fv = float(pval)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{pname} must be numeric, got {pval!r}") from exc
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError(f"{pname} must be finite and >= 0, got {pval!r}")
    max_pairs = max_pairs_i
    if not isinstance(both_orders, bool):
        raise ValueError(f"both_orders must be a bool, got {both_orders!r}")
    if not isinstance(pair_strategy, str):
        raise ValueError(f"pair_strategy must be a string, got {pair_strategy!r}")
    if model is not None and not isinstance(model, str):
        raise ValueError(f"model must be a string or None, got {model!r}")
    total = k * (k - 1) // 2
    strat = pair_strategy.strip().lower().replace("-", "_")
    valid_strats = {"auto", "round_robin", "random", "swiss", "active", "referee"}
    if strat not in valid_strats:
        raise ValueError(f"unknown pair_strategy {pair_strategy!r}; valid: {sorted(valid_strats)}")
    if strat == "auto":
        strat = "round_robin" if ((max_pairs is None and k <= max_round_robin) or (max_pairs is not None and max_pairs >= total)) else "active"
    pairs_max = min(int(max_pairs) if max_pairs is not None else default_budget(k, strat), total)
    orders = 2 if both_orders else 1
    judgments_max = pairs_max * d * orders

    eff_model = model or DEFAULT_MODEL
    m_low = eff_model.lower()
    is_decision_model = (
        m_low.startswith(("typesafe/", "jev", "fastino/", "vllm-sr/", "gpt-6-luna", "@cf/cloudflare/clef", "cloudflare/clef"))
        or any(tag in m_low for tag in ("karpo", "strands-decider", "meteor", "reax", "clef", "decider", "nanojev", "laya", "verdict", "nimble"))
    )
    fits_shared = (k * avg_item_chars + context_chars) <= max_shared_chars
    tok_per_item = max(10, avg_item_chars // 4)
    tok_context = max(0, context_chars // 4)

    if is_decision_model and fits_shared:
        n_chunks = max(1, math.ceil(judgments_max / 64)) if judgments_max else 0
        est_in = n_chunks * (k * tok_per_item + tok_context + 120) + judgments_max * 35
        est_out = 0
    else:
        est_in = judgments_max * (2 * tok_per_item + tok_context + 140)
        est_out = 0 if is_decision_model else (judgments_max * 2)

    est_cost: float | None = None
    if input_usd_per_1m is not None or output_usd_per_1m is not None:
        est_cost = round(
            float(
                estimate_token_cost(
                    est_in,
                    est_out,
                    input_usd_per_1m=input_usd_per_1m or 0.0,
                    output_usd_per_1m=output_usd_per_1m or 0.0,
                )
            ),
            6,
        )
    return {
        "n_items": k,
        "n_dims": d,
        "pair_strategy": strat,
        "pairs_possible": total,
        "pairs_max": pairs_max,
        "orders": orders,
        "judgments_max": judgments_max,
        "model": eff_model,
        "estimated_input_tokens": int(est_in),
        "estimated_output_tokens": int(est_out),
        "estimated_cost_usd": est_cost,
    }


def _reconstruct_dims_for_insert(result: SortResult, by, named: dict) -> list[Dimension]:
    if by is not None or named:
        dims = (as_dimensions(by) if by is not None else []) + (as_dimensions(named) if named else [])
        return as_dimensions(dims)
    specs = result.config.get("dimension_specs")
    if isinstance(specs, list) and specs:
        rebuilt: list[Dimension] = []
        for s in specs:
            if not (isinstance(s, dict) and "name" in s and "question" in s):
                continue
            raw_g = s.get("guidance")
            guidance = "" if raw_g is None else str(raw_g)
            raw_w = s.get("weight", 1.0)
            if raw_w is None:
                raw_w = 1.0
            if isinstance(raw_w, bool):
                raise ValueError(f"saved dimension_specs weight for {s['name']!r} must be finite, got {raw_w!r}")
            rebuilt.append(
                Dimension(
                    str(s["name"]),
                    str(s["question"]),
                    guidance,
                    s.get("context"),
                    weight=raw_w,
                )
            )
        if len(rebuilt) == len(result.dims) and {d.name for d in rebuilt} == set(result.dims):
            by_name = {d.name: d for d in rebuilt}
            return [by_name[name] for name in result.dims]
    raise ValueError("pass the same question(s) used to create `result` when calling pairsort.insert()")


def _reconstruct_profile_for_insert(result: SortResult, explicit_profile):
    if explicit_profile is not None:
        return explicit_profile
    from .calibrate import Profile, _check_temperature

    raw_temps = result.config.get("temperatures")
    clean_temps: dict[str, float] = {}
    if isinstance(raw_temps, dict):
        for k, v in raw_temps.items():
            if v is not None:
                clean_temps[str(k)] = _check_temperature(v)
    has_temps = any(abs(v - 1.0) > 1e-9 for v in clean_temps.values())

    raw_bw = result.config.get("profile_blend_weights")
    clean_bw: dict[str, float] = {}
    if isinstance(raw_bw, dict):
        for k, v in raw_bw.items():
            if v is not None:
                if isinstance(v, bool):
                    raise ValueError(f"saved profile_blend_weights[{k!r}] must be finite, got {v!r}")
                w = float(v)
                if not math.isfinite(w):
                    raise ValueError(f"saved profile_blend_weights[{k!r}] must be finite, got {v!r}")
                clean_bw[str(k)] = w
    has_bw = bool(clean_bw)

    raw_bias = result.config.get("profile_blend_bias", 0.0)
    if isinstance(raw_bias, bool):
        raise ValueError(f"saved profile_blend_bias must be finite, got {raw_bias!r}")
    bias = float(raw_bias) if raw_bias is not None else 0.0
    if not math.isfinite(bias):
        raise ValueError(f"saved profile_blend_bias must be finite, got {raw_bias!r}")
    has_bias = bias != 0.0
    if has_temps or has_bw or has_bias:
        return Profile(temperatures=clean_temps, blend_weights=clean_bw, blend_bias=bias)
    return None


def insert(
    result: SortResult,
    new_items,
    by=None,
    *,
    judge=None,
    objective: str | None = None,
    pairs_per_item: int | None = None,
    model: str | None = None,
    key: Callable[[Any], Any] | None = None,
    verbose: bool = False,
    cache=True,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
    **questions_and_options,
) -> SortResult:
    """Incrementally insert ``new_items`` into an existing :class:`SortResult` in O(M log K) pairs."""
    if not isinstance(result, SortResult):
        raise TypeError(f"expected SortResult, got {type(result).__name__}")
    if not isinstance(verbose, bool):
        raise ValueError(f"verbose must be a bool, got {verbose!r}")
    named, options = _split_kwargs(questions_and_options)
    dims = _reconstruct_dims_for_insert(result, by, named)
    new_its, new_origs, _ = as_items(new_items, key=key)
    owns_backend = not isinstance(judge, JudgeBackend)
    backend = as_judge(judge, model=model, cache=cache, max_cost_usd=max_cost_usd, max_requests=max_requests)
    try:
        cfg = result.config if isinstance(result.config, dict) else {}
        obj = objective if objective is not None else (cfg.get("objective") or "")
        prof = _reconstruct_profile_for_insert(result, options.pop("profile", None))
        focus_k = options.pop("focus_top_k", cfg.get("focus_top_k"))
        stop_conf = options.pop("stop_confidence", cfg.get("stop_confidence"))
        coupling_val = options.pop("coupling", cfg.get("coupling"))
        if coupling_val is None:
            coupling_val = "auto"
        norm_val = options.pop("norm", cfg.get("norm"))
        both_orders_val = options.pop("both_orders", cfg.get("both_orders"))
        if both_orders_val is None:
            both_orders_val = True
        tau_val = options.pop("tau", cfg.get("tau"))
        if tau_val is None:
            tau_val = 0.0
        delta_val = options.pop("delta", cfg.get("delta_explicit"))
        sorter_ = PairSorter(
            backend,
            dims,
            obj,
            coupling=coupling_val,
            norm=norm_val,
            focus_top_k=focus_k,
            stop_confidence=stop_conf,
            both_orders=both_orders_val,
            tau=tau_val,
            delta=delta_val,
            profile=prof,
            progress=options.pop("progress", (lambda m: print(f"· {m}", file=sys.stderr)) if verbose else None),
            **options,
        )
        base_origs = result.originals if result.originals is not None else [it.text for it in result.items]
        combined_origs = list(base_origs) + list(new_origs)
        try:
            res = sorter_.insert(result, new_its, pairs_per_item=pairs_per_item)
        except BudgetExceededError as exc:
            if exc.partial_result is not None:
                exc.partial_result.originals = combined_origs
            raise
        res.originals = combined_origs
        return res
    finally:
        if owns_backend:
            backend.close()


async def ainsert(
    result: SortResult,
    new_items,
    by=None,
    *,
    judge=None,
    objective: str | None = None,
    pairs_per_item: int | None = None,
    model: str | None = None,
    key: Callable[[Any], Any] | None = None,
    verbose: bool = False,
    cache=True,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
    **questions_and_options,
) -> SortResult:
    """Async counterpart to :func:`insert`."""
    if not isinstance(result, SortResult):
        raise TypeError(f"expected SortResult, got {type(result).__name__}")
    if not isinstance(verbose, bool):
        raise ValueError(f"verbose must be a bool, got {verbose!r}")
    named, options = _split_kwargs(questions_and_options)
    dims = _reconstruct_dims_for_insert(result, by, named)
    new_its, new_origs, _ = as_items(new_items, key=key)
    owns_backend = not isinstance(judge, JudgeBackend)
    backend = as_judge(judge, model=model, cache=cache, max_cost_usd=max_cost_usd, max_requests=max_requests)
    try:
        cfg = result.config if isinstance(result.config, dict) else {}
        obj = objective if objective is not None else (cfg.get("objective") or "")
        prof = _reconstruct_profile_for_insert(result, options.pop("profile", None))
        focus_k = options.pop("focus_top_k", cfg.get("focus_top_k"))
        stop_conf = options.pop("stop_confidence", cfg.get("stop_confidence"))
        coupling_val = options.pop("coupling", cfg.get("coupling"))
        if coupling_val is None:
            coupling_val = "auto"
        norm_val = options.pop("norm", cfg.get("norm"))
        both_orders_val = options.pop("both_orders", cfg.get("both_orders"))
        if both_orders_val is None:
            both_orders_val = True
        tau_val = options.pop("tau", cfg.get("tau"))
        if tau_val is None:
            tau_val = 0.0
        delta_val = options.pop("delta", cfg.get("delta_explicit"))
        sorter_ = PairSorter(
            backend,
            dims,
            obj,
            coupling=coupling_val,
            norm=norm_val,
            focus_top_k=focus_k,
            stop_confidence=stop_conf,
            both_orders=both_orders_val,
            tau=tau_val,
            delta=delta_val,
            profile=prof,
            progress=options.pop("progress", (lambda m: print(f"· {m}", file=sys.stderr)) if verbose else None),
            **options,
        )
        base_origs = result.originals if result.originals is not None else [it.text for it in result.items]
        combined_origs = list(base_origs) + list(new_origs)
        try:
            res = await sorter_.ainsert(result, new_its, pairs_per_item=pairs_per_item)
        except BudgetExceededError as exc:
            if exc.partial_result is not None:
                exc.partial_result.originals = combined_origs
            raise
        res.originals = combined_origs
        return res
    finally:
        if owns_backend:
            await backend.aclose()


def sort_dataframe(
    df,
    by=None,
    *,
    text_col: str | list[str] | tuple[str, ...] | None = None,
    id_col: str | None = None,
    score_col: str = "pairsort_score",
    rank_col: str = "pairsort_rank",
    return_result: bool = False,
    **sort_kwargs,
) -> Any:
    """Sort a Pandas DataFrame, Polars DataFrame, or list of dicts with zero extra dependencies.

    Attaches calibrated ``score_col`` (``P(best)``) and 1-based ``rank_col`` columns
    and returns the sorted frame (or ``(sorted_df, SortResult)`` when ``return_result=True``).
    """
    if not isinstance(return_result, bool):
        raise ValueError(f"return_result must be a bool, got {return_result!r}")
    if not isinstance(score_col, str) or not score_col:
        raise ValueError(f"score_col must be a non-empty string, got {score_col!r}")
    if not isinstance(rank_col, str) or not rank_col:
        raise ValueError(f"rank_col must be a non-empty string, got {rank_col!r}")
    if score_col == rank_col:
        raise ValueError(f"score_col and rank_col must be distinct, both got {score_col!r}")
    if id_col is not None and (not isinstance(id_col, str) or not id_col):
        raise ValueError(f"id_col must be a non-empty string or None, got {id_col!r}")
    is_polars = hasattr(df, "to_dicts") and hasattr(df, "with_columns")
    is_pandas = (not is_polars) and hasattr(df, "to_dict") and hasattr(df, "iloc")
    if is_polars:
        records = df.to_dicts()
    elif is_pandas:
        records = df.to_dict(orient="records")
    elif isinstance(df, list):
        records = list(df)
    else:
        raise TypeError(f"sort_dataframe expects a Pandas/Polars DataFrame or list[dict], got {type(df).__name__}")

    if text_col is not None:
        if isinstance(text_col, (list, tuple)):
            if not text_col or not all(isinstance(c, str) and c for c in text_col):
                raise ValueError("text_col sequence must contain one or more non-empty column names")
            text_cols: list[str] | str | None = list(text_col)
        elif isinstance(text_col, str):
            if not text_col:
                raise ValueError("text_col must be a non-empty column name")
            text_cols = text_col
        else:
            raise TypeError(f"text_col must be str, list[str], tuple[str, ...], or None, got {type(text_col).__name__}")
    else:
        text_cols = None

    def _is_missing(v: Any) -> bool:
        if v is None:
            return True
        if isinstance(v, (float, np.floating)) and math.isnan(float(v)):
            return True
        return type(v).__name__ in ("NAType", "NaTType")

    def _cell_str(v: Any) -> str:
        return "" if _is_missing(v) else str(v)

    if records:
        if not all(isinstance(r, dict) for r in records):
            raise TypeError("sort_dataframe list input must contain dicts")
        avail_cols: set[Any] = set()
        for r in records:
            avail_cols.update(r.keys())
        if id_col is not None and id_col not in avail_cols:
            raise KeyError(f"id_col {id_col!r} not found in columns {sorted(avail_cols, key=str)}")
        req_text_cols = text_cols if isinstance(text_cols, list) else ([text_cols] if isinstance(text_cols, str) else [])
        missing_cols = [c for c in req_text_cols if c not in avail_cols]
        if missing_cols:
            raise KeyError(f"text_col {missing_cols!r} not found in columns {sorted(avail_cols, key=str)}")

    items: list[Item] = []
    for idx, row in enumerate(records):
        raw_id = row[id_col] if (id_col is not None and id_col in row) else None
        iid = str(raw_id) if (not _is_missing(raw_id) and not isinstance(raw_id, bool) and str(raw_id).strip() != "") else f"row{idx}"
        if isinstance(text_cols, list):
            parts = []
            for c in text_cols:
                s = _cell_str(row.get(c))
                if s != "":
                    parts.append(f"{c}: {s}")
            text = "\n".join(parts)
        elif isinstance(text_cols, str):
            text = _cell_str(row.get(text_cols))
        else:
            from .io import _item_from

            it = _item_from(row, idx)
            iid = it.id if id_col is None else iid
            text = it.text
        items.append(Item(iid, text))

    try:
        res = sort(items, by, **sort_kwargs)
    except BudgetExceededError as exc:
        if exc.partial_result is not None:
            exc.partial_result.originals = records
        raise
    res.originals = records
    order = res.order
    scores_ordered = [float(res.fused.posterior[i]) for i in order]
    ranks_ordered = list(range(1, len(order) + 1))

    if is_polars:
        # Duck-typed Polars reordering + column addition without importing polars directly.
        pl_mod = sys.modules.get(type(df).__module__.split(".")[0])
        reordered = df[order]
        if pl_mod is not None and hasattr(pl_mod, "Series"):
            out_df = reordered.with_columns([
                pl_mod.Series(rank_col, ranks_ordered),
                pl_mod.Series(score_col, scores_ordered),
            ])
        else:
            out_df = reordered.with_columns(**{rank_col: ranks_ordered, score_col: scores_ordered})
    elif is_pandas:
        out_df = df.iloc[order].copy()
        out_df[rank_col] = ranks_ordered
        out_df[score_col] = scores_ordered
    else:
        out_df = [
            {**records[i], rank_col: r, score_col: s}
            for r, (i, s) in enumerate(zip(order, scores_ordered), 1)
        ]
    return (out_df, res) if return_result else out_df


# --------------------------------------------------------------------------------------------- builder
class Sorter:
    """Immutable fluent builder: ``pairsort.sorter().by("Which is clearer?").judge("llm").budget(60).sort(items)``.

    Every method returns a new builder copy (safe to reuse templates); ``.sort(items)`` runs it.
    Any :class:`PairSorter` option is reachable through a named method or ``.option(name=value)``.
    """

    def __init__(self, *, _dims=None, _judge=None, _model=None, _opts=None, _cache=True):
        self._dims: list = list(_dims) if _dims is not None else []
        self._judge = _judge
        self._model = _model
        self._opts: dict = dict(_opts) if _opts is not None else {}
        self._cache = _cache

    def _clone(self, *, dims=None, judge=..., model=..., opts=None, cache=...) -> "Sorter":
        return Sorter(
            _dims=self._dims if dims is None else dims,
            _judge=self._judge if judge is ... else judge,
            _model=self._model if model is ... else model,
            _opts=self._opts if opts is None else opts,
            _cache=self._cache if cache is ... else cache,
        )

    def by(self, *questions, **named) -> "Sorter":
        """Add questions: strings, Dimensions, dicts, or ``name="question"`` / ``name=("question", weight)`` keywords."""
        dims = list(self._dims)
        for q in questions:
            dims += as_dimensions(q)
        for name, q in named.items():
            dims.append(_dim_from_value(name, q))
        return self._clone(dims=dims)

    def ask(self, question: str, name: str | None = None, guidance: str = "", context=None, weight: float = 1.0) -> "Sorter":
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError(f"dimension name must be a non-empty string or None, got {name!r}")
        if isinstance(weight, bool):
            raise ValueError(f"weight must be a finite number, got {weight!r}")
        try:
            wf = float(weight)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"weight must be a finite number, got {weight!r}") from exc
        if not math.isfinite(wf):
            raise ValueError(f"weight must be a finite number, got {weight!r}")
        dims = list(self._dims)
        dims.append(Dimension(name.strip() if name is not None else _slug(question), question, guidance, context, weight=wf))
        return self._clone(dims=dims)

    def judge(self, judge=None, model: str | None = None) -> "Sorter":
        return self._clone(judge=judge, model=model)

    def key(self, fn: Callable[[Any], Any]) -> "Sorter":
        """Extract the text shown to the judge from custom Python objects (like built-in ``sorted(key=...)``)."""
        if not callable(fn):
            raise TypeError(f"key must be callable, got {type(fn).__name__}")
        return self.option(key=fn)

    def objective(self, text: str) -> "Sorter":
        if not isinstance(text, str):
            raise TypeError(f"objective must be a string, got {type(text).__name__}")
        return self.option(objective=text)

    def budget(self, max_pairs: int) -> "Sorter":
        if isinstance(max_pairs, bool) or not isinstance(max_pairs, (int, np.integer)) or int(max_pairs) < 1:
            raise ValueError(f"max_pairs must be an integer >= 1, got {max_pairs!r}")
        return self.option(max_pairs=int(max_pairs))

    def max_cost(self, usd: float) -> "Sorter":
        """Hard spend circuit breaker in USD."""
        if isinstance(usd, bool):
            raise ValueError(f"max_cost_usd must be finite and >= 0, got {usd!r}")
        try:
            uf = float(usd)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"max_cost_usd must be finite and >= 0, got {usd!r}") from exc
        if not math.isfinite(uf) or uf < 0.0:
            raise ValueError(f"max_cost_usd must be finite and >= 0, got {usd!r}")
        return self.option(max_cost_usd=uf)

    def max_requests(self, count: int) -> "Sorter":
        """Hard request-count circuit breaker."""
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or int(count) < 0:
            raise ValueError(f"max_requests must be an integer >= 0, got {count!r}")
        return self.option(max_requests=int(count))

    def coupling(self, name: str) -> "Sorter":
        """Pairwise coupling method: 'auto', 'pkpd', 'bt', 'wlw', or 'winrate'."""
        from .result import VALID_COUPLINGS

        if not isinstance(name, str):
            raise ValueError(f"unknown coupling method {name!r}; valid: {sorted(VALID_COUPLINGS)}")
        norm_name = name.strip().lower()
        if norm_name not in VALID_COUPLINGS:
            raise ValueError(f"unknown coupling method {name!r}; valid: {sorted(VALID_COUPLINGS)}")
        return self.option(coupling=norm_name)

    def focus_top_k(self, k: int) -> "Sorter":
        """Focus active pair selection on the top-k boundary."""
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
            raise ValueError(f"focus_top_k must be an integer >= 1, got {k!r}")
        return self.option(focus_top_k=int(k))

    def stop_confidence(self, conf: float) -> "Sorter":
        """Stop early once Laplace posterior separation of the top-k items reaches ``conf`` (e.g. 0.95)."""
        if isinstance(conf, bool):
            raise ValueError(f"stop_confidence must be in (0.5, 1.0), got {conf!r}")
        try:
            cf = float(conf)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"stop_confidence must be in (0.5, 1.0), got {conf!r}") from exc
        if not math.isfinite(cf) or not (0.5 < cf < 1.0):
            raise ValueError(f"stop_confidence must be in (0.5, 1.0), got {conf!r}")
        return self.option(stop_confidence=cf)

    def norm(self, name: str) -> "Sorter":
        """Per-dimension normalization before blending: 'z', 'rankgauss', or 'none'."""
        from .blend import NORMALIZERS

        if not isinstance(name, str):
            raise ValueError(f"unknown norm {name!r}; valid: {sorted(NORMALIZERS)}")
        norm_name = name.strip().lower()
        if norm_name not in NORMALIZERS:
            raise ValueError(f"unknown norm {name!r}; valid: {sorted(NORMALIZERS)}")
        return self.option(norm=norm_name)

    def strategy(self, name: str) -> "Sorter":
        from .schedule import STRATEGIES

        if not isinstance(name, str):
            raise ValueError(f"unknown pair strategy {name!r}")
        norm_name = name.strip().lower().replace("-", "_")
        if norm_name not in ("auto",) + STRATEGIES:
            raise ValueError(f"unknown pair strategy {name!r}")
        return self.option(pair_strategy=norm_name)

    def adaptive(self, on: bool = True, tau_threshold: float | None = None, patience: int | None = None) -> "Sorter":
        if not isinstance(on, bool):
            raise ValueError(f"adaptive must be a bool, got {on!r}")
        kw: dict[str, Any] = {"adaptive": on}
        if tau_threshold is not None:
            if isinstance(tau_threshold, bool):
                raise ValueError(f"tau_threshold must be in [-1, 1], got {tau_threshold!r}")
            try:
                tt = float(tau_threshold)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"tau_threshold must be in [-1, 1], got {tau_threshold!r}") from exc
            if not math.isfinite(tt) or not (-1.0 <= tt <= 1.0):
                raise ValueError(f"tau_threshold must be in [-1, 1], got {tau_threshold!r}")
            kw["tau_threshold"] = tt
        if patience is not None:
            if isinstance(patience, (bool, float)) or int(patience) < 1:
                raise ValueError(f"patience must be an integer >= 1, got {patience!r}")
            kw["patience"] = int(patience)
        return self.option(**kw)

    def meta(self, pairwise: bool = False) -> "Sorter":
        """Use the judge again as a meta-judge over the top items (and on close pairs if ``pairwise``)."""
        if not isinstance(pairwise, bool):
            raise ValueError(f"pairwise must be a bool, got {pairwise!r}")
        return self.option(fusion="linear+meta" + ("+pairwise" if pairwise else ""))

    def calibrated(self, profile) -> "Sorter":
        from .calibrate import Profile

        if isinstance(profile, (str, os.PathLike)):
            prof = Profile.load(profile)
        elif isinstance(profile, Profile):
            prof = profile
        else:
            raise TypeError(f"profile must be a Profile or path, got {type(profile).__name__}")
        return self.option(profile=prof)

    def verbose(self, on: bool = True) -> "Sorter":
        if not isinstance(on, bool):
            raise ValueError(f"verbose must be a bool, got {on!r}")
        return self.option(verbose=on)

    def no_cache(self) -> "Sorter":
        return self._clone(cache=False)

    def on_event(self, callback: Callable[[dict], None]) -> "Sorter":
        """Attach a structured lifecycle event callback (for tracing, OpenTelemetry, Langfuse, UI streaming)."""
        if not callable(callback):
            raise TypeError(f"on_event must be callable, got {type(callback).__name__}")
        return self.option(on_event=callback)

    def option(self, **kw) -> "Sorter":
        opts = dict(self._opts)
        opts.update(kw)
        return self._clone(opts=opts)

    def sort(self, items) -> SortResult:
        return sort(items, self._dims or None, judge=self._judge, model=self._model, cache=self._cache, **self._opts)

    async def asort(self, items) -> SortResult:
        return await asort(items, self._dims or None, judge=self._judge, model=self._model, cache=self._cache, **self._opts)

    def insert(self, result: SortResult, new_items, *, pairs_per_item: int | None = None) -> SortResult:
        return insert(
            result, new_items, self._dims or None, judge=self._judge, model=self._model,
            cache=self._cache, pairs_per_item=pairs_per_item, **self._opts,
        )

    async def ainsert(self, result: SortResult, new_items, *, pairs_per_item: int | None = None) -> SortResult:
        return await ainsert(
            result, new_items, self._dims or None, judge=self._judge, model=self._model,
            cache=self._cache, pairs_per_item=pairs_per_item, **self._opts,
        )

    def compare(self, a, b, question: str | None = None) -> float:
        """Compare two items head-to-head using this builder's configured judge, objective, key, and spend cap."""
        q = (self._dims[0].question if self._dims else "Which is better?") if question is None else question
        return compare(
            a, b, q,
            judge=self._judge,
            objective=str(self._opts.get("objective") or ""),
            model=self._model,
            key=self._opts.get("key"),
            cache=self._cache,
            max_cost_usd=self._opts.get("max_cost_usd"),
            max_requests=self._opts.get("max_requests"),
        )

    async def acompare(self, a, b, question: str | None = None) -> float:
        """Async counterpart to :meth:`compare`."""
        q = (self._dims[0].question if self._dims else "Which is better?") if question is None else question
        return await acompare(
            a, b, q,
            judge=self._judge,
            objective=str(self._opts.get("objective") or ""),
            model=self._model,
            key=self._opts.get("key"),
            cache=self._cache,
            max_cost_usd=self._opts.get("max_cost_usd"),
            max_requests=self._opts.get("max_requests"),
        )


def sorter() -> Sorter:
    return Sorter()
