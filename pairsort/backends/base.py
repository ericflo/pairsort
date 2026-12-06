"""The judge interface.

Every judge in pairsort speaks the Jev / System One shape natively::

    system_one(state, {key: Choice(instructions, options)}) -> {key: {option: prob}}

where ``state`` is a string or any JSON value, and each question is a typed
Choice whose answer is a full probability distribution over its options.
Nothing is generated and nothing is parsed by the caller.

The simpler functional form from the PKPD brief,
``judge(state, question, candidates) -> probs``, is a thin wrapper.

Backends only implement :meth:`JudgeBackend._answer`. The base class adds a
content-addressed disk + memory cache, in-batch deduplication, spend/request
circuit breakers, call accounting and bounded thread-pool fan-out.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import math
import os
import tempfile
import threading
import time
import warnings
from abc import ABC, abstractmethod
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import numpy as np

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_MEM_CACHE_MAX = 8192
_SKIP_CACHE_CUR: contextvars.ContextVar[bool] = contextvars.ContextVar("_pairsort_skip_cache", default=False)
_BUDGET_SLOT_CUR: contextvars.ContextVar[tuple["Usage", list[int]] | None] = contextvars.ContextVar(
    "_pairsort_budget_slot", default=None
)


class _SkipCacheBox:
    """Thread-safe per-call skip-cache tracker surviving ``asyncio.to_thread`` and child pools."""

    __slots__ = ("_lock", "skip_all", "keys")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.skip_all: bool = False
        self.keys: set[str] = set()

    def mark(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self.skip_all = True
            else:
                self.keys.add(key)

    def should_skip(self, key: str) -> bool:
        with self._lock:
            return self.skip_all or key in self.keys

    def merge_into(self, parent: "_SkipCacheBox | None") -> None:
        if parent is None:
            return
        with self._lock:
            sa = self.skip_all
            ks = set(self.keys)
        if sa:
            parent.mark(None)
        elif ks:
            for k in ks:
                parent.mark(k)


_SKIP_CACHE_BOX_CUR: contextvars.ContextVar[_SkipCacheBox | None] = contextvars.ContextVar(
    "_pairsort_skip_cache_box", default=None
)


def _mark_skip_cache(key: str | None = None) -> None:
    """Prevent caching question ``key`` (or the entire chunk when ``key is None``)."""
    box = _SKIP_CACHE_BOX_CUR.get()
    if box is not None:
        box.mark(key)
    elif key is None:
        _SKIP_CACHE_CUR.set(True)


def _map_fail_fast(workers: int, fn: Any, items: list[Any]) -> list[Any]:
    """Run ``fn`` across ``items`` on a thread pool, cancelling queued work immediately on the first exception."""
    abort = threading.Event()

    def _wrapped(idx: int, item: Any) -> tuple[int, Any]:
        if abort.is_set():
            raise RuntimeError("cancelled after sibling failure")
        return idx, fn(item)

    ex = ThreadPoolExecutor(max_workers=workers)
    futs: list[Future[tuple[int, Any]]] = []
    try:
        futs = [ex.submit(contextvars.copy_context().run, _wrapped, idx, item) for idx, item in enumerate(items)]
        out: list[Any] = [None] * len(items)
        for fut in as_completed(futs):
            idx, val = fut.result()
            out[idx] = val
        return out
    except BaseException:
        abort.set()
        for f in futs:
            f.cancel()
        ex.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        ex.shutdown(wait=True)


async def _gather_fail_fast(coros: list[Any]) -> list[Any]:
    """Run coroutines concurrently, cancelling and draining siblings on the first failure (Python 3.10+)."""
    tasks = [asyncio.create_task(c) for c in coros]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


class BackendUnavailable(RuntimeError):
    """Raised when a backend cannot run here (missing key, package, server)."""


class BudgetExceededError(RuntimeError):
    """Raised when a backend reaches its configured ``max_cost_usd`` or ``max_requests`` limit.

    When raised mid-sort after at least one pair has been judged, ``exc.partial_result``
    holds the coupled :class:`~pairsort.sorter.SortResult` from all completed pairs.
    """

    def __init__(self, message: str, *, partial_result: Any = None):
        super().__init__(message)
        self.partial_result = partial_result


def parse_retry_after(value: str | None, cap: float = 60.0) -> float | None:
    """Parse an HTTP ``Retry-After`` header (seconds or HTTP-date) into delay seconds."""
    if not isinstance(value, str) or not value:
        return None
    raw = value.strip()
    try:
        secs = float(raw)
        if math.isfinite(secs) and secs >= 0.0:
            return min(secs, cap)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        secs = dt.timestamp() - time.time()
        return min(max(secs, 0.0), cap)
    except (TypeError, ValueError, OverflowError):
        return None


@dataclass(frozen=True)
class Choice:
    """A typed Choice question: pick one of ``options``.

    ``options`` maps option key -> rubric description (or None), exactly like
    Jev's ``criteria`` map. Insertion order is the display order.
    """

    instructions: Any
    options: dict[str, Any]

    def to_wire(self) -> dict[str, Any]:
        return {"type": "choice", "instructions": self.instructions, "criteria": dict(self.options)}


@dataclass
class Usage:
    requests: int = 0  # network / model invocations
    questions: int = 0  # judgments actually computed
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _unrecorded_inflight: int = field(default=0, repr=False, compare=False)

    _INT_FIELDS = frozenset({"requests", "questions", "cache_hits", "input_tokens", "output_tokens"})

    def add(self, **kw) -> None:
        with self.lock:
            req_inc = 0
            for k, v in kw.items():
                if v is None or isinstance(v, bool):
                    continue
                if k == "cost_usd":
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(fv) or fv < 0.0:
                        continue
                    self.cost_usd += fv
                elif k in self._INT_FIELDS:
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(fv) or fv < 0.0:
                        continue
                    iv = int(fv)
                    if k == "requests":
                        req_inc = iv
                    setattr(self, k, getattr(self, k) + iv)
                else:
                    setattr(self, k, getattr(self, k) + v)
            if req_inc > 0:
                # Atomically hand off this invocation's in-flight request reservation(s) to usage.requests
                # under the same lock so concurrent workers see zero overshoot and zero double-counting.
                cur = _BUDGET_SLOT_CUR.get()
                if cur is not None and cur[0] is self and cur[1][0] > 0:
                    handoff = min(cur[1][0], req_inc)
                    cur[1][0] -= handoff
                    self._unrecorded_inflight = max(0, self._unrecorded_inflight - handoff)

    def as_dict(self) -> dict[str, Any]:
        with self.lock:
            return {
                k: getattr(self, k)
                for k in ("requests", "questions", "cache_hits", "input_tokens", "output_tokens", "cost_usd")
            }


def _stable(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def default_cache_dir() -> Path | None:
    """Resolve the default disk cache directory safely (works even on read-only CWD like MCP hosts / Lambda)."""
    env = os.environ.get("PAIRSORT_CACHE")
    if env is not None:
        cleaned = env.strip()
        return Path(cleaned) if cleaned else None
    local = Path(".pairsort_cache")
    try:
        if local.exists():
            if local.is_dir() and os.access(local, os.W_OK):
                return local
        elif not local.is_symlink() and os.access(Path.cwd(), os.W_OK):
            return local
    except OSError:
        pass
    xdg = (os.environ.get("XDG_CACHE_HOME") or "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    try:
        target = base / "pairsort"
        if target.exists():
            if target.is_dir() and os.access(target, os.W_OK):
                return target
        elif not target.is_symlink():
            if base.exists():
                if base.is_dir() and os.access(base, os.W_OK):
                    return target
            elif not base.is_symlink() and base.parent.exists() and base.parent.is_dir() and os.access(base.parent, os.W_OK):
                return target
    except OSError:
        pass
    try:
        tmp_root = Path(tempfile.gettempdir())
        uid_suffix = f"_{os.getuid()}" if hasattr(os, "getuid") else ""
        tmp_target = tmp_root / f"pairsort_cache{uid_suffix}"
        if tmp_target.exists():
            if tmp_target.is_dir() and os.access(tmp_target, os.W_OK):
                return tmp_target
        elif not tmp_target.is_symlink() and tmp_root.is_dir() and os.access(tmp_root, os.W_OK):
            return tmp_target
    except OSError:
        pass
    return None


class JudgeBackend(ABC):
    """Base class for Jev-style judges."""

    name: str = "judge"
    #: Whether this backend benefits from one big shared state carrying every
    #: item (Jev servers: one call, prefix cached) rather than one small state
    #: per pair (LLM chat judges).
    prefers_shared_state: bool = False
    #: Max questions sent in one underlying request (Jev wire batching).
    max_questions_per_request: int = 1
    max_concurrency: int = 8

    def __init__(
        self,
        cache_dir: str | os.PathLike | None = None,
        *,
        max_cost_usd: float | None = None,
        max_requests: int | None = None,
    ):
        self.usage = Usage()
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._unwritable_cache_dir: Path | None = None
        self._cache_lock = threading.Lock()
        self._mem_cache: OrderedDict[str, dict[str, float]] = OrderedDict()
        if max_cost_usd is not None:
            if isinstance(max_cost_usd, bool):
                raise ValueError(f"max_cost_usd must be finite and >= 0, got {max_cost_usd!r}")
            try:
                mc = float(max_cost_usd)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"max_cost_usd must be finite and >= 0, got {max_cost_usd!r}") from exc
            if not math.isfinite(mc) or mc < 0.0:
                raise ValueError(f"max_cost_usd must be finite and >= 0, got {max_cost_usd!r}")
            self.max_cost_usd: float | None = mc
        else:
            self.max_cost_usd = None
        if max_requests is not None:
            if isinstance(max_requests, (bool, float)):
                raise ValueError(f"max_requests must be an integer >= 0, got {max_requests!r}")
            try:
                mr = int(max_requests)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"max_requests must be an integer >= 0, got {max_requests!r}") from exc
            if mr < 0:
                raise ValueError(f"max_requests must be an integer >= 0, got {max_requests!r}")
            self.max_requests: int | None = mr
        else:
            self.max_requests = None

    # ---- lifecycle ------------------------------------------------------
    def close(self) -> None:
        """Release underlying resources (e.g. HTTP connection pools)."""

    async def aclose(self) -> None:
        """Async release of underlying resources."""
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    # ---- identity -------------------------------------------------------
    @property
    def cache_id(self) -> str:
        """Everything that changes the answers (model id, prompt version...)."""
        return self.name

    def describe(self) -> str:
        return self.cache_id

    def available(self) -> bool:
        return True

    @property
    def _requests_per_call(self) -> int:
        """Upper bound on live requests issued by a single uncached ``_answer`` call."""
        return 1

    def _check_budget(self) -> None:
        if self.max_cost_usd is None and self.max_requests is None:
            return
        slots = max(1, int(self._requests_per_call))
        with self.usage.lock:
            cost = self.usage.cost_usd
            effective_req = self.usage.requests + self.usage._unrecorded_inflight
        if self.max_cost_usd is not None and cost >= self.max_cost_usd:
            raise BudgetExceededError(
                f"{self.name}: cost ${cost:.6f} reached max_cost_usd=${self.max_cost_usd:.6f}"
            )
        if self.max_requests is not None:
            if effective_req >= self.max_requests:
                raise BudgetExceededError(
                    f"{self.name}: requests {effective_req} reached max_requests={self.max_requests}"
                )
            if effective_req + slots > self.max_requests:
                raise BudgetExceededError(
                    f"{self.name}: requests {effective_req} (+{slots} needed) would exceed max_requests={self.max_requests}"
                )

    def _reserve_budget_slot(self) -> tuple[contextvars.Token, Usage, list[int]] | None:
        """Atomically check spend/request caps and reserve in-flight request slot(s) when ``max_requests`` is set."""
        if self.max_cost_usd is None and self.max_requests is None:
            return None
        slots = max(1, int(self._requests_per_call))
        usage = self.usage
        with usage.lock:
            if self.max_cost_usd is not None and usage.cost_usd >= self.max_cost_usd:
                raise BudgetExceededError(
                    f"{self.name}: cost ${usage.cost_usd:.6f} reached max_cost_usd=${self.max_cost_usd:.6f}"
                )
            if self.max_requests is not None:
                effective_req = usage.requests + usage._unrecorded_inflight
                if effective_req >= self.max_requests:
                    raise BudgetExceededError(
                        f"{self.name}: requests {effective_req} reached max_requests={self.max_requests}"
                    )
                if effective_req + slots > self.max_requests:
                    raise BudgetExceededError(
                        f"{self.name}: requests {effective_req} (+{slots} needed) would exceed max_requests={self.max_requests}"
                    )
                usage._unrecorded_inflight += slots
                slot = [slots]
                tok = _BUDGET_SLOT_CUR.set((usage, slot))
                return tok, usage, slot
        return None

    @staticmethod
    def _release_budget_slot(reservation: tuple[contextvars.Token, Usage, list[int]] | None) -> None:
        if reservation is None:
            return
        tok, usage, slot = reservation
        _BUDGET_SLOT_CUR.reset(tok)
        with usage.lock:
            rem = slot[0]
            if rem > 0:
                slot[0] = 0
                usage._unrecorded_inflight = max(0, usage._unrecorded_inflight - rem)

    # ---- the one method adapters implement ------------------------------
    @abstractmethod
    def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        """Answer questions that all share ``state``; one entry per key."""

    async def _aanswer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        """Async version of :meth:`_answer`. Defaults to running ``_answer`` in a worker thread."""
        def _run_in_thread() -> dict[str, dict[str, float]]:
            res = self._answer(state, questions)
            if _SKIP_CACHE_CUR.get():
                _mark_skip_cache()
            return res

        return await asyncio.to_thread(_run_in_thread)

    # ---- public API ------------------------------------------------------
    def system_one(
        self,
        state,
        questions: dict[str, Choice],
        *,
        _allow_pool: bool = True,
    ) -> dict[str, dict[str, float]]:
        """Answer a map of Choice questions over one state (cached, deduplicated, batched)."""
        out: dict[str, dict[str, float]] = {}
        todo: dict[str, Choice] = {}
        keys: dict[str, str] = {}
        ck_to_primary: dict[str, str] = {}
        ck_aliases: dict[str, list[str]] = {}

        b_json = _stable(self.cache_id)
        s_json = _stable(state)
        for k, q in questions.items():
            ck = self._cache_key_pre(b_json, s_json, q)
            keys[k] = ck
            hit = self._cache_get_for_question(state, q, ck)
            if hit is not None:
                out[k] = dict(hit)
                self.usage.add(cache_hits=1)
            elif ck in ck_to_primary:
                ck_aliases.setdefault(ck, []).append(k)
            else:
                ck_to_primary[ck] = k
                todo[k] = q

        if todo:
            items = list(todo.items())
            n = max(1, self.max_questions_per_request)
            chunks = [dict(items[i : i + n]) for i in range(0, len(items), n)]

            def _cache_chunk(
                chunk: dict[str, Choice], res: dict[str, dict[str, float]], *, skip_box: _SkipCacheBox
            ) -> dict[str, dict[str, float]]:
                normalized: dict[str, dict[str, float]] = {}
                for k, q in chunk.items():
                    if k not in res:
                        raise RuntimeError(f"{self.name}: missing answer for question {k!r}")
                    norm = _normalize(res[k], q.options)
                    if not skip_box.should_skip(k):
                        self._cache_put(keys[k], norm)
                    normalized[k] = norm
                return normalized

            def _run_chunk(chunk: dict[str, Choice]) -> dict[str, dict[str, float]]:
                reservation = self._reserve_budget_slot()
                parent_box = _SKIP_CACHE_BOX_CUR.get()
                box = _SkipCacheBox()
                box_tok = _SKIP_CACHE_BOX_CUR.set(box)
                tok = _SKIP_CACHE_CUR.set(False)
                try:
                    raw = self._answer(state, chunk)
                    if _SKIP_CACHE_CUR.get():
                        box.mark(None)
                finally:
                    _SKIP_CACHE_CUR.reset(tok)
                    _SKIP_CACHE_BOX_CUR.reset(box_tok)
                    self._release_budget_slot(reservation)
                box.merge_into(parent_box)
                # Persist each chunk immediately so paid answers survive mid-batch errors/budget limits.
                normalized = _cache_chunk(chunk, raw, skip_box=box)
                self.usage.add(questions=len(normalized))
                return normalized

            if len(chunks) == 1 or not _allow_pool or self.max_concurrency <= 1:
                results = [_run_chunk(c) for c in chunks]
            else:
                workers = min(self.max_concurrency, len(chunks))
                results = _map_fail_fast(workers, _run_chunk, chunks)

            for res in results:
                for k, norm in res.items():
                    ck = keys[k]
                    out[k] = norm
                    for alias_k in ck_aliases.get(ck, ()):
                        out[alias_k] = dict(norm)
                        self.usage.add(cache_hits=1)
        return {k: out[k] for k in questions}

    def system_one_many(self, requests: list[tuple[Any, dict[str, Choice]]]) -> list[dict[str, dict[str, float]]]:
        """Run many (state, questions) requests concurrently without nested pool explosion."""
        if len(requests) <= 1 or self.max_concurrency <= 1:
            return [self.system_one(s, q, _allow_pool=True) for s, q in requests]
        workers = min(self.max_concurrency, len(requests))
        return _map_fail_fast(workers, lambda r: self.system_one(r[0], r[1], _allow_pool=False), requests)

    def judge(self, state, question, candidates) -> np.ndarray:
        """``f(state, question, candidates) -> P(candidate)`` — the PKPD brief's
        functional interface. Candidates are shown as options A, B, C..."""
        cands = list(candidates)
        if not (1 <= len(cands) <= len(LETTERS)):
            raise ValueError(f"judge() expects between 1 and {len(LETTERS)} candidates, got {len(cands)}")
        opts = {LETTERS[i]: c for i, c in enumerate(cands)}
        dist = self.system_one(state, {"q": Choice(question, opts)})["q"]
        return np.array([dist[k] for k in opts], dtype=float)

    async def asystem_one(
        self,
        state,
        questions: dict[str, Choice],
        *,
        _sem: asyncio.Semaphore | None = None,
    ) -> dict[str, dict[str, float]]:
        """Async counterpart to :meth:`system_one` (cached, deduplicated, semaphore-bounded)."""
        out: dict[str, dict[str, float]] = {}
        todo: dict[str, Choice] = {}
        keys: dict[str, str] = {}
        ck_to_primary: dict[str, str] = {}
        ck_aliases: dict[str, list[str]] = {}

        b_json = _stable(self.cache_id)
        s_json = _stable(state)
        for k, q in questions.items():
            ck = self._cache_key_pre(b_json, s_json, q)
            keys[k] = ck
            hit = self._cache_get_for_question(state, q, ck)
            if hit is not None:
                out[k] = dict(hit)
                self.usage.add(cache_hits=1)
            elif ck in ck_to_primary:
                ck_aliases.setdefault(ck, []).append(k)
            else:
                ck_to_primary[ck] = k
                todo[k] = q

        if todo:
            items = list(todo.items())
            n = max(1, self.max_questions_per_request)
            chunks = [dict(items[i : i + n]) for i in range(0, len(items), n)]
            sem = _sem or asyncio.Semaphore(max(1, self.max_concurrency))

            async def _run_chunk(chunk: dict[str, Choice]) -> dict[str, dict[str, float]]:
                async with sem:
                    reservation = self._reserve_budget_slot()
                    parent_box = _SKIP_CACHE_BOX_CUR.get()
                    box = _SkipCacheBox()
                    box_tok = _SKIP_CACHE_BOX_CUR.set(box)
                    tok = _SKIP_CACHE_CUR.set(False)
                    try:
                        res = await self._aanswer(state, chunk)
                        if _SKIP_CACHE_CUR.get():
                            box.mark(None)
                    finally:
                        _SKIP_CACHE_CUR.reset(tok)
                        _SKIP_CACHE_BOX_CUR.reset(box_tok)
                        self._release_budget_slot(reservation)
                    box.merge_into(parent_box)
                    normalized: dict[str, dict[str, float]] = {}
                    for k, q in chunk.items():
                        if k not in res:
                            raise RuntimeError(f"{self.name}: missing answer for question {k!r}")
                        norm = _normalize(res[k], q.options)
                        if not box.should_skip(k):
                            self._cache_put(keys[k], norm)
                        normalized[k] = norm
                    self.usage.add(questions=len(normalized))
                    return normalized

            if len(chunks) == 1:
                results = [await _run_chunk(chunks[0])]
            else:
                results = await _gather_fail_fast([_run_chunk(c) for c in chunks])

            for res in results:
                for k, norm in res.items():
                    ck = keys[k]
                    out[k] = norm
                    for alias_k in ck_aliases.get(ck, ()):
                        out[alias_k] = dict(norm)
                        self.usage.add(cache_hits=1)
        return {k: out[k] for k in questions}

    async def asystem_one_many(
        self, requests: list[tuple[Any, dict[str, Choice]]]
    ) -> list[dict[str, dict[str, float]]]:
        """Run many (state, questions) requests concurrently on the event loop."""
        if len(requests) <= 1:
            return [await self.asystem_one(s, q) for s, q in requests]
        sem = asyncio.Semaphore(max(1, self.max_concurrency))
        return await _gather_fail_fast([self.asystem_one(s, q, _sem=sem) for s, q in requests])

    async def ajudge(self, state, question, candidates) -> np.ndarray:
        """Async counterpart to :meth:`judge`."""
        cands = list(candidates)
        if not (1 <= len(cands) <= len(LETTERS)):
            raise ValueError(f"ajudge() expects between 1 and {len(LETTERS)} candidates, got {len(cands)}")
        opts = {LETTERS[i]: c for i, c in enumerate(cands)}
        dist = (await self.asystem_one(state, {"q": Choice(question, opts)}))["q"]
        return np.array([dist[k] for k in opts], dtype=float)

    # ---- cache -----------------------------------------------------------
    def _cache_key_pre(self, b_json: str, s_json: str, q: Choice) -> str:
        """Compute byte-identical SHA-256 cache key reusing pre-serialized ``cache_id`` and ``state``."""
        opt_order = list(q.options.keys())
        q_json = _stable(q.to_wire())
        # Keys sorted lexicographically ("b" < "order" < "q" < "s"), identical to _stable(payload).
        if opt_order != sorted(opt_order):
            blob = f'{{"b":{b_json},"order":{_stable(opt_order)},"q":{q_json},"s":{s_json}}}'
        else:
            blob = f'{{"b":{b_json},"q":{q_json},"s":{s_json}}}'
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_key(self, state, q: Choice) -> str:
        return self._cache_key_pre(_stable(self.cache_id), _stable(state), q)

    def _cache_path(self, key: str) -> Path | None:
        if not self._cache_dir:
            return None
        return Path(self._cache_dir) / key[:2] / f"{key}.json"

    def _mem_get(self, key: str) -> dict[str, float] | None:
        with self._cache_lock:
            val = self._mem_cache.get(key)
            if val is not None:
                self._mem_cache.move_to_end(key)
            return val

    def _mem_put(self, key: str, dist: dict[str, float]) -> None:
        with self._cache_lock:
            self._mem_cache[key] = dist
            self._mem_cache.move_to_end(key)
            if len(self._mem_cache) > _MEM_CACHE_MAX:
                self._mem_cache.popitem(last=False)

    def _cache_get_for_question(self, state, q: Choice, ck: str) -> dict[str, float] | None:
        return self._cache_get(ck, expected_options=q.options)

    def _lookup_cache_item(self, state, q: Choice) -> dict[str, float] | None:
        return self._cache_get(self._cache_key(state, q), expected_options=q.options)

    def _cache_get(self, key: str, expected_options: dict | None = None) -> dict[str, float] | None:
        if self._cache_dir is None:
            return None
        hit = self._mem_get(key)
        if hit is not None:
            return _valid_cached_dist(hit, expected_options)
        p = self._cache_path(key)
        if p is None or not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            return None
        valid = _valid_cached_dist(data, expected_options)
        if valid is not None:
            self._mem_put(key, valid)
            return valid
        return None

    def _cache_put(self, key: str, dist: dict[str, float]) -> None:
        if self._cache_dir is None:
            return
        self._mem_put(key, dist)
        cache_dir = Path(self._cache_dir)
        if self._unwritable_cache_dir == cache_dir:
            return
        p = self._cache_path(key)
        if p is None:
            return
        tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with self._cache_lock:
            if self._unwritable_cache_dir == cache_dir:
                return
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_text(json.dumps(dist, allow_nan=False), encoding="utf-8")
                tmp.replace(p)
            except OSError as exc:
                self._unwritable_cache_dir = cache_dir
                warnings.warn(
                    f"pairsort disk cache at {cache_dir} is not writable ({exc}); continuing with in-memory cache only.",
                    stacklevel=3,
                )
            finally:
                try:
                    if tmp.exists():
                        tmp.unlink()
                except OSError:
                    pass


def _valid_cached_dist(data: Any, expected_options: dict | None) -> dict[str, float] | None:
    """Validate a cached probability mapping (optionally requiring all ``expected_options`` keys)."""
    if not isinstance(data, dict) or not data:
        return None
    keys = list(expected_options) if expected_options is not None else list(data.keys())
    if not keys:
        return None
    out: dict[str, float] = {}
    total = 0.0
    for k in keys:
        if k not in data:
            return None
        raw = data[k]
        if isinstance(raw, bool):
            return None
        try:
            fv = float(raw)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fv) or fv < 0.0:
            return None
        out[k] = fv
        total += fv
    if total <= 0.0:
        return None
    if abs(total - 1.0) > 1e-6:
        out = {k: v / total for k, v in out.items()}
    return out


def _normalize(dist: dict, options: dict, floor: float = 1e-6) -> dict[str, float]:
    """Coerce an answer into a proper finite distribution over exactly ``options``."""
    if not options:
        return {}
    src = dist if isinstance(dist, dict) else {}
    raw = []
    for k in options:
        val = src.get(k, 0.0)
        if isinstance(val, bool) or val is None:
            v = 0.0
        else:
            try:
                v = float(val)
            except (TypeError, ValueError):
                v = 0.0
        raw.append(v if (math.isfinite(v) and v > floor) else floor)
    vals = np.array(raw, dtype=float)
    vals = vals / vals.sum()
    return {k: float(v) for k, v in zip(options, vals)}


class BudgetedJudge(JudgeBackend):
    """Non-mutating per-call spend/request circuit-breaker proxy around an existing :class:`JudgeBackend`."""

    def __init__(
        self,
        inner: JudgeBackend,
        *,
        max_cost_usd: float | None = None,
        max_requests: int | None = None,
    ):
        super().__init__(cache_dir=None, max_cost_usd=max_cost_usd, max_requests=max_requests)
        if not isinstance(inner, JudgeBackend):
            raise TypeError(f"BudgetedJudge requires a JudgeBackend, got {type(inner).__name__}")
        self._inner = inner
        self.name = inner.name
        self._sync_lock = threading.Lock()
        self._synced = inner.usage.as_dict()

    @property
    def prefers_shared_state(self) -> bool:
        return bool(self._inner.prefers_shared_state)

    @property
    def max_questions_per_request(self) -> int:
        return int(self._inner.max_questions_per_request)

    @property
    def max_concurrency(self) -> int:
        return int(self._inner.max_concurrency)

    @property
    def _requests_per_call(self) -> int:
        return self._inner._requests_per_call

    @property
    def cache_id(self) -> str:
        return self._inner.cache_id

    @property
    def mean_label_mass(self) -> float | None:
        return getattr(self._inner, "mean_label_mass", None)

    def describe(self) -> str:
        return self._inner.describe()

    def available(self) -> bool:
        return self._inner.available()

    def _cache_holder(self) -> JudgeBackend:
        cur: JudgeBackend = self._inner
        seen: set[int] = set()
        while id(cur) not in seen:
            seen.add(id(cur))
            if getattr(cur, "_cache_dir", None) is not None:
                return cur
            for attr in ("_inner", "active", "_active_delegate"):
                nxt = getattr(cur, attr, None)
                if isinstance(nxt, JudgeBackend):
                    cur = nxt
                    break
            else:
                break
        return cur

    def _lookup_cache_item(self, state, q: Choice) -> dict[str, float] | None:
        return self._inner._lookup_cache_item(state, q)

    def _cache_get_for_question(self, state, q: Choice, ck: str) -> dict[str, float] | None:
        return self._inner._lookup_cache_item(state, q)

    def _cache_get(self, key: str, expected_options: dict | None = None) -> dict[str, float] | None:
        return self._cache_holder()._cache_get(key, expected_options=expected_options)

    def _cache_put(self, key: str, dist: dict[str, float]) -> None:
        pass  # inner backend manages cache persistence and respects _SKIP_CACHE_CUR

    def _sync_usage(self) -> None:
        with self._sync_lock:
            cur = self._inner.usage.as_dict()
            deltas = {k: max(0, cur[k] - self._synced[k]) for k in cur}
            self._synced = cur
        self.usage.add(
            requests=int(deltas["requests"]),
            cache_hits=int(deltas["cache_hits"]),
            input_tokens=int(deltas["input_tokens"]),
            output_tokens=int(deltas["output_tokens"]),
            cost_usd=float(deltas["cost_usd"]),
        )

    def _answer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        try:
            return self._inner.system_one(state, questions, _allow_pool=False)
        finally:
            self._sync_usage()

    async def _aanswer(self, state, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        try:
            return await self._inner.asystem_one(state, questions)
        finally:
            self._sync_usage()
