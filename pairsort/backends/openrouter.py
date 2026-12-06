"""OpenRouter judges.

**Primary: Jev itself, via OpenRouter.** OpenRouter serves TypeSafe's Jev
(``typesafe/jev-1.13``) on ``POST https://openrouter.ai/api/alpha/decisions``
(or ``/api/v1/systemone``) — the same System One wire format as TypeSafe's own
API — so :class:`OpenRouterJevJudge` is the Jev-wire client pointed at
OpenRouter and authenticated with ``OPENROUTER_API_KEY``. Typed, calibrated
Choice probabilities; nothing is generated or parsed.

**Fallback: generic LLM-as-judge** (:class:`OpenRouterJudge`). Any chat model
on OpenRouter becomes a System-One-style judge — lacking Jev's typed,
RLCD-calibrated decisions, so use it only when Jev is unavailable.

Reads ``OPENROUTER_API_KEY`` from the environment. The key is never logged.
"""

from __future__ import annotations

import asyncio
import os
import re
import threading

from .base import BackendUnavailable, Choice, JudgeBackend
from .jev import JevWireJudge, _strip_v1_suffix
from .providers import (
    PROMPT_VERSION,
    SYSTEM,
    SYSTEM_VERBAL,
    OpenAICompatJudge,
    _extract_logprob_mass,
    _parse_verbal_response,
    render_prompt,
)

JEV_MODEL = "typesafe/jev-1.13"  # verified on OpenRouter 2026-09-22 ($0.042/M input tokens, output free)
DEFAULT_MODEL = JEV_MODEL
FALLBACK_LLM = "deepseek/deepseek-v4.1-flash"  # has token logprobs; cheap
API_URL = "https://openrouter.ai/api/v1/chat/completions"

_SHARED_OPT_RE = re.compile(r"^the item at `items\.(.+)`$", re.DOTALL)


def _normalize_openrouter_api_root(raw: str) -> str:
    """Strip optional /chat/completions and /v1 suffixes from OPENROUTER_BASE_URL, rejecting suffix-only values."""
    s = raw.strip().rstrip("/")
    for suffix in ("/v1/chat/completions", "/chat/completions"):
        if s.endswith(suffix):
            s = s[: -len(suffix)].rstrip("/")
            break
    root = _strip_v1_suffix(s)
    if not root or "://" not in root:
        raise ValueError(f"OPENROUTER_BASE_URL must be an http(s) URL, got {raw!r}")
    return root


class OpenRouterJudge(OpenAICompatJudge):
    """FALLBACK generic LLM judge on OpenRouter (logprob readout, verbalized fallback)."""

    name = "openrouter-llm"

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        mode: str = "auto",  # auto | logprobs | verbal
        max_concurrency: int = 16,
        timeout: float = 90.0,
        max_retries: int = 6,
        cache_dir=None,
        provider: dict | None = None,
        *,
        pricing: tuple[float, float] | None = None,
        max_cost_usd: float | None = None,
        max_requests: int | None = None,
    ):
        if provider is not None and not isinstance(provider, dict):
            raise TypeError(f"provider must be a dict or None, got {type(provider).__name__}")
        self.provider = provider
        raw_or_base = (os.environ.get("OPENROUTER_BASE_URL") or "").strip().rstrip("/")
        if raw_or_base:
            root_or = _normalize_openrouter_api_root(raw_or_base)
            chat_url = raw_or_base if raw_or_base.endswith("/chat/completions") else f"{root_or}/v1/chat/completions"
        else:
            chat_url = API_URL
        super().__init__(
            model=(model or "").strip() or (os.environ.get("PAIRSORT_LLM_MODEL") or "").strip() or FALLBACK_LLM,
            base_url=chat_url,
            api_key=(api_key or "").strip() or (os.environ.get("OPENROUTER_API_KEY") or "").strip() or None,
            provider_name="openrouter-llm",
            require_api_key=True,
            mode=mode,
            max_concurrency=max_concurrency,
            timeout=timeout,
            max_retries=max_retries,
            cache_dir=cache_dir,
            pricing=pricing,
            extra_headers={
                "HTTP-Referer": "https://github.com/ericflo/pairsort",
                "X-Title": "pairsort",
            },
            extra_body={"reasoning": {"enabled": False}},
            max_cost_usd=max_cost_usd,
            max_requests=max_requests,
        )
        # Mandatory-reasoning models (e.g. deepseek-r1, qwq, openai/o3-mini) reject reasoning.enabled=False on OpenRouter.
        if self._is_mandatory_thinking_model():
            self._extra_body.pop("reasoning", None)

    def describe(self) -> str:
        return f"generic LLM judge (fallback) {self.model} via OpenRouter"

    def _base_body(self, system: str, prompt: str) -> dict:
        body = super()._base_body(system, prompt)
        if self.provider:
            body["provider"] = self.provider
        return body

    def _logprobs_body(self, prompt: str, letters: str, max_tokens: int) -> dict:
        body = super()._logprobs_body(prompt, letters, max_tokens)
        # Only route to OpenRouter providers that actually honour `logprobs`.
        body["provider"] = {**(self.provider or {}), "require_parameters": True}
        return body


class OpenRouterJevJudge(JevWireJudge):
    """Jev via OpenRouter's System One endpoint — the primary judge."""

    name = "openrouter-jev"

    #: OpenRouter exposes Jev on two surfaces with identical request/response
    #: shapes (https://openrouter.ai/docs/guides/community/jev):
    SURFACES = {"decisions": "/alpha/decisions", "systemone": "/v1/systemone"}

    def __init__(self, model: str | None = None, api_key: str | None = None, surface: str | None = None, **kw):
        surface = ((surface or "").strip() or (os.environ.get("PAIRSORT_JEV_SURFACE") or "").strip()).lower() or "decisions"
        if surface not in self.SURFACES:
            raise ValueError(f"unknown Jev surface {surface!r}; use {sorted(self.SURFACES)}")
        raw_or_env = (os.environ.get("OPENROUTER_BASE_URL") or "").strip()
        raw_base = _normalize_openrouter_api_root(raw_or_env) if raw_or_env else "https://openrouter.ai/api"
        super().__init__(
            base_url=raw_base,
            model=(model or "").strip() or (os.environ.get("PAIRSORT_MODEL") or "").strip() or JEV_MODEL,
            api_key=(api_key or "").strip() or (os.environ.get("OPENROUTER_API_KEY") or "").strip() or None,
            path=self.SURFACES[surface],
            **kw,
        )
        self.surface = surface

    @property
    def cache_id(self) -> str:
        return f"jev-wire:{self.model}"  # share cache for identical Jev model across surfaces

    def available(self) -> bool:
        return bool(self._key)

    def describe(self) -> str:
        return f"Jev {self.model} via OpenRouter {self.path}"

    def probe(self) -> str | None:
        """One tiny call; returns None if Jev answers, else the error message."""
        try:
            self._answer("probe", {"p": Choice("Which is larger?", {"A": "2", "B": "3"})})
            return None
        except Exception as e:  # noqa: BLE001
            return str(e)

    def _answer(self, state, questions):
        if not self._key:
            raise BackendUnavailable("OPENROUTER_API_KEY is not set")
        return super()._answer(state, questions)

    async def _aanswer(self, state, questions):
        if not self._key:
            raise BackendUnavailable("OPENROUTER_API_KEY is not set")
        return await super()._aanswer(state, questions)


def _unpack_shared_for_pair_backend(state, questions: dict[str, Choice]) -> tuple[object, dict[str, Choice]] | None:
    """If ``state`` is PairSorter's shared-items dict, expand option references for non-shared LLM fallback."""
    if not (isinstance(state, dict) and isinstance(state.get("items"), dict) and "objective" in state):
        return None
    items_map = state["items"]
    obj = state.get("objective") or ""
    ctx = state.get("context")
    if ctx is None:
        pair_state: object = obj or "Compare the two options."
    elif not obj:
        pair_state = ctx
    elif isinstance(ctx, str):
        pair_state = f"{obj}\n\n{ctx}"
    else:
        pair_state = {"objective": obj, "context": ctx}
    expanded: dict[str, Choice] = {}
    for k, q in questions.items():
        new_opts = {}
        for opt_k, opt_v in q.options.items():
            m = _SHARED_OPT_RE.match(opt_v) if isinstance(opt_v, str) else None
            if m and m.group(1) in items_map:
                iid = m.group(1)
                new_opts[opt_k] = f"[{iid}] {items_map[iid]}"
            else:
                new_opts[opt_k] = opt_v
        expanded[k] = Choice(q.instructions, new_opts)
    return pair_state, expanded


class FallbackJudge(JudgeBackend):
    """Use ``primary`` lazily, falling back to ``fallback`` (with a warning) on ``BackendUnavailable``.

    Unlike an eager probe, fully cached reruns make zero network calls.
    """

    def __init__(self, primary: OpenRouterJevJudge, fallback: JudgeBackend, warn=None):
        super().__init__()
        self.primary = primary
        self.fallback = fallback
        self._warn = warn
        self._lock = threading.Lock()
        self.fallback_reason: str | None = None
        if primary.available():
            self.active: JudgeBackend = primary
        else:
            self.active = fallback
            self.fallback_reason = (
                "OPENROUTER_API_KEY is not set"
                if isinstance(primary, OpenRouterJevJudge)
                else f"{primary.name} is unavailable"
            )
            if warn:
                warn(self.fallback_reason)
        self._sync_attrs()

    def _sync_attrs(self) -> None:
        self.name = self.active.name
        self.prefers_shared_state = self.active.prefers_shared_state
        self.max_questions_per_request = self.active.max_questions_per_request
        self.max_concurrency = self.active.max_concurrency
        self.usage = self.active.usage
        self.max_cost_usd = self.active.max_cost_usd
        self.max_requests = self.active.max_requests

    def _propagate_caps(self, target: JudgeBackend) -> None:
        if self.max_cost_usd is not None:
            target.max_cost_usd = (
                self.max_cost_usd
                if target.max_cost_usd is None
                else min(target.max_cost_usd, self.max_cost_usd)
            )
        if self.max_requests is not None:
            target.max_requests = (
                self.max_requests
                if target.max_requests is None
                else min(target.max_requests, self.max_requests)
            )

    def _trigger_fallback(self, reason: str) -> None:
        should_warn = False
        with self._lock:
            if self.active is self.fallback:
                return
            # Preserve prior primary usage counts monotonically so caller delta usage never goes negative.
            pu = self.primary.usage.as_dict()
            if any(pu.values()):
                self.fallback.usage.add(**pu)
            # Preserve configured spend/request caps across failover (never silently loosen).
            for cap_attr in ("max_cost_usd", "max_requests"):
                vals = [v for v in (getattr(self, cap_attr), getattr(self.primary, cap_attr), getattr(self.fallback, cap_attr)) if v is not None]
                if vals:
                    setattr(self.fallback, cap_attr, min(vals))
            self.active = self.fallback
            self.fallback_reason = reason
            self._sync_attrs()
            should_warn = self._warn is not None
        if should_warn and self._warn is not None:
            self._warn(reason)

    @property
    def cache_id(self) -> str:
        return self.active.cache_id

    @property
    def mean_label_mass(self) -> float | None:
        return getattr(self.active, "mean_label_mass", None)

    def describe(self) -> str:
        return self.active.describe()

    def available(self) -> bool:
        return self.active.available()

    @property
    def _requests_per_call(self) -> int:
        return self.active._requests_per_call

    def close(self) -> None:
        first_err: Exception | None = None
        for child in (self.primary, self.fallback):
            try:
                child.close()
            except Exception as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    async def aclose(self) -> None:
        first_err: Exception | None = None
        for child in (self.primary, self.fallback):
            try:
                await child.aclose()
            except Exception as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    def _maybe_unpack(self, target: JudgeBackend, state, questions: dict[str, Choice]):
        if target is self.fallback and not self.fallback.prefers_shared_state:
            unpacked = _unpack_shared_for_pair_backend(state, questions)
            if unpacked is not None:
                return unpacked
        return state, questions

    def _lookup_cache_item(self, state, q: Choice) -> dict[str, float] | None:
        cur = self.active
        s, qs = self._maybe_unpack(cur, state, {"_": q})
        return cur._lookup_cache_item(s, qs["_"])

    def system_one(self, state, questions: dict[str, Choice], *, _allow_pool: bool = True) -> dict[str, dict[str, float]]:
        cur = self.active
        self._propagate_caps(cur)
        s, qs = self._maybe_unpack(cur, state, questions)
        try:
            return cur.system_one(s, qs, _allow_pool=_allow_pool)
        except BackendUnavailable as e:
            if cur is not self.primary:
                raise
            self._trigger_fallback(str(e))
            self._propagate_caps(self.fallback)
            p_state, p_qs = self._maybe_unpack(self.fallback, state, questions)
            return self.fallback.system_one(p_state, p_qs, _allow_pool=_allow_pool)

    def system_one_many(self, requests) -> list[dict[str, dict[str, float]]]:
        if len(requests) <= 1:
            return [self.system_one(s, q) for s, q in requests]
        if self.active is self.primary:
            if self.primary.usage.as_dict()["requests"] > 0:
                try:
                    self._propagate_caps(self.primary)
                    return self.primary.system_one_many(requests)
                except BackendUnavailable as e:
                    self._trigger_fallback(str(e))
                    self._propagate_caps(self.fallback)
                    unpacked_all = [self._maybe_unpack(self.fallback, s, q) for s, q in requests]
                    return self.fallback.system_one_many(unpacked_all)
            first = self.system_one(*requests[0])
            rest_reqs = requests[1:]
            if self.active is self.fallback:
                self._propagate_caps(self.fallback)
                rest_reqs = [self._maybe_unpack(self.fallback, s, q) for s, q in rest_reqs]
                return [first] + self.fallback.system_one_many(rest_reqs)
            try:
                self._propagate_caps(self.primary)
                return [first] + self.primary.system_one_many(rest_reqs)
            except BackendUnavailable as e:
                self._trigger_fallback(str(e))
                self._propagate_caps(self.fallback)
                rest_reqs = [self._maybe_unpack(self.fallback, s, q) for s, q in rest_reqs]
                return [first] + self.fallback.system_one_many(rest_reqs)
        self._propagate_caps(self.active)
        unpacked_reqs = [self._maybe_unpack(self.active, s, q) for s, q in requests]
        return self.active.system_one_many(unpacked_reqs)

    async def asystem_one(self, state, questions: dict[str, Choice], *, _sem: asyncio.Semaphore | None = None) -> dict[str, dict[str, float]]:
        cur = self.active
        self._propagate_caps(cur)
        s, qs = self._maybe_unpack(cur, state, questions)
        try:
            return await cur.asystem_one(s, qs, _sem=_sem)
        except BackendUnavailable as e:
            if cur is not self.primary:
                raise
            self._trigger_fallback(str(e))
            self._propagate_caps(self.fallback)
            p_state, p_qs = self._maybe_unpack(self.fallback, state, questions)
            return await self.fallback.asystem_one(p_state, p_qs, _sem=_sem)

    async def asystem_one_many(self, requests) -> list[dict[str, dict[str, float]]]:
        if len(requests) <= 1:
            return [await self.asystem_one(s, q) for s, q in requests]
        if self.active is self.primary:
            if self.primary.usage.as_dict()["requests"] > 0:
                try:
                    self._propagate_caps(self.primary)
                    return await self.primary.asystem_one_many(requests)
                except BackendUnavailable as e:
                    self._trigger_fallback(str(e))
                    self._propagate_caps(self.fallback)
                    unpacked_all = [self._maybe_unpack(self.fallback, s, q) for s, q in requests]
                    return await self.fallback.asystem_one_many(unpacked_all)
            first = await self.asystem_one(*requests[0])
            rest_reqs = requests[1:]
            if self.active is self.fallback:
                self._propagate_caps(self.fallback)
                rest_reqs = [self._maybe_unpack(self.fallback, s, q) for s, q in rest_reqs]
                return [first] + await self.fallback.asystem_one_many(rest_reqs)
            try:
                self._propagate_caps(self.primary)
                return [first] + await self.primary.asystem_one_many(rest_reqs)
            except BackendUnavailable as e:
                self._trigger_fallback(str(e))
                self._propagate_caps(self.fallback)
                rest_reqs = [self._maybe_unpack(self.fallback, s, q) for s, q in rest_reqs]
                return [first] + await self.fallback.asystem_one_many(rest_reqs)
        self._propagate_caps(self.active)
        unpacked_reqs = [self._maybe_unpack(self.active, s, q) for s, q in requests]
        return await self.active.asystem_one_many(unpacked_reqs)

    def _answer(self, state, questions):  # pragma: no cover - delegated
        return self.active._answer(state, questions)


__all__ = [
    "JEV_MODEL",
    "DEFAULT_MODEL",
    "FALLBACK_LLM",
    "API_URL",
    "PROMPT_VERSION",
    "SYSTEM",
    "SYSTEM_VERBAL",
    "render_prompt",
    "_extract_logprob_mass",
    "_parse_verbal_response",
    "OpenRouterJudge",
    "OpenRouterJevJudge",
    "FallbackJudge",
]
