"""Jev wire-protocol backends: ``POST /v1/systemone``.

One client speaks to every server that implements TypeSafe's System One HTTP
API — TypeSafe's hosted Jev, and the open serve layers
(``ekzhang/openjev-sglang``, ``decider.serve`` from ``Mapika/decider-2b``,
Decision-1.0 endpoints, ``pairsort serve`` itself...).

Request::

    {"model": "jev-latest", "state": <str|object|array>,
     "questions": {"<key>": {"type": "choice", "instructions": ..., "criteria": {opt: desc}}}}

Response::

    {"model": "...", "answers": {"<key>": {"type": "choice", "choice": opt,
     "confidence": c, "probabilities": {opt: p}}}, "usage": {...}}

All questions sharing a state go out in ONE request (chunked to
``max_questions_per_request``) — the batching the PKPD brief asks for.
"""

from __future__ import annotations

import math
import os

import httpx

from ._http import _HTTPJudgeBase
from .base import BackendUnavailable, parse_retry_after

TYPESAFE_URL = "https://api.typesafe.ai"


class JevWireJudge(_HTTPJudgeBase):
    """Client for any ``/v1/systemone`` server."""

    name = "jev-wire"
    prefers_shared_state = True

    def __init__(
        self,
        base_url: str,
        model: str = "jev-latest",
        api_key: str | None = None,
        max_questions_per_request: int = 64,
        max_concurrency: int = 8,
        timeout: float = 120.0,
        max_retries: int = 6,
        cache_dir=None,
        path: str = "/v1/systemone",
        *,
        max_cost_usd: float | None = None,
        max_requests: int | None = None,
    ):
        super().__init__(
            max_concurrency=max_concurrency,
            timeout=timeout,
            max_retries=max_retries,
            cache_dir=cache_dir,
            max_cost_usd=max_cost_usd,
            max_requests=max_requests,
        )
        self.base_url = base_url.rstrip("/")
        self.path = path
        self.model = model
        self._key = api_key
        self.max_questions_per_request = max_questions_per_request

    @property
    def cache_id(self) -> str:
        return f"jev-wire:{self.base_url}:{self.model}"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        return headers

    def _handle_jev_response(self, r: httpx.Response, body: dict, attempt: int):
        if r.status_code in (408, 425, 429, 500, 502, 503, 504):  # 503 = cold start on scale-to-zero servers
            return None, f"HTTP {r.status_code}: {r.text[:200]}", parse_retry_after(r.headers.get("Retry-After"))
        if r.status_code >= 400:
            msg = r.text[:600]
            try:
                err = r.json().get("error")
                msg = err["message"] if isinstance(err, dict) and "message" in err else str(err or msg)
            except Exception:  # noqa: BLE001
                pass
            raise BackendUnavailable(f"{self.name} HTTP {r.status_code}: {msg}")
        return r.json(), None, None

    def _record_and_parse(self, data: dict, questions) -> dict[str, dict[str, float]]:
        self.usage.add(requests=1)
        u = data.get("usage") or {}
        self.usage.add(
            input_tokens=int(u.get("input_tokens") or 0),
            output_tokens=int(u.get("output_tokens") or 0),
            cost_usd=float(u.get("cost") or 0.0),
        )
        answers = data.get("answers") or data.get("decisions") or data.get("results") or {}
        if not isinstance(answers, dict):
            raise RuntimeError(f"{self.name}: unexpected response answers type {type(answers).__name__}")
        errors = data.get("errors") if isinstance(data.get("errors"), dict) else {}
        out: dict[str, dict[str, float]] = {}
        for k, q in questions.items():
            if k not in answers:
                detail = f" (server error: {errors[k]})" if k in errors else ""
                raise RuntimeError(f"{self.name}: missing answer for question {k!r}{detail}")
            out[k] = parse_answer(answers[k], q.options)
        return out

    def _answer(self, state, questions):
        body = {"model": self.model, "state": state, "questions": {k: q.to_wire() for k, q in questions.items()}}
        data = self._post_with_retry(f"{self.base_url}{self.path}", body, self.name, self._handle_jev_response)
        return self._record_and_parse(data, questions)

    async def _aanswer(self, state, questions):
        body = {"model": self.model, "state": state, "questions": {k: q.to_wire() for k, q in questions.items()}}
        data = await self._apost_with_retry(f"{self.base_url}{self.path}", body, self.name, self._handle_jev_response)
        return self._record_and_parse(data, questions)


def _safe_float(v, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def parse_answer(ans: dict, options) -> dict[str, float]:
    """Extract ``{option: prob}`` from a Choice answer (tolerates variants)."""
    if not isinstance(ans, dict):
        return {k: 1.0 / max(1, len(options)) for k in options}
    probs = ans.get("probabilities") or ans.get("probs") or ans.get("distribution") or ans.get("scores")
    if isinstance(probs, dict):
        return {k: _safe_float(probs.get(k, 0.0)) for k in options}
    if isinstance(probs, list):  # list aligned with option order
        return {k: _safe_float(p) for k, p in zip(options, probs)}
    if "choice" in ans:
        choice = ans.get("choice")
        conf = min(max(_safe_float(ans.get("confidence"), 1.0), 0.0), 1.0)
        rest = (1.0 - conf) / max(1, len(options) - 1)
        return {k: (conf if k == choice else rest) for k in options}
    # Direct {option: probability} mapping returned by several open SystemOne engines.
    if any(k in ans for k in options):
        return {k: _safe_float(ans.get(k, 0.0)) for k in options}
    return {k: 1.0 / max(1, len(options)) for k in options}


class TypeSafeJevJudge(JevWireJudge):
    """TypeSafe's hosted Jev — the gold judge when you have access.

    Env: ``TYPESAFE_API_KEY`` (required), ``TYPESAFE_BASE_URL`` (optional,
    default https://api.typesafe.ai), ``JEV_MODEL`` (default ``jev-latest``).
    """

    name = "typesafe-jev"

    def __init__(self, model: str | None = None, api_key: str | None = None, base_url: str | None = None, **kw):
        key = api_key or os.environ.get("TYPESAFE_API_KEY")
        super().__init__(
            base_url=base_url or os.environ.get("TYPESAFE_BASE_URL") or TYPESAFE_URL,
            model=model or os.environ.get("JEV_MODEL") or "jev-latest",
            api_key=key,
            **kw,
        )

    @property
    def cache_id(self) -> str:
        return f"jev-wire:{self.model}"  # same Jev model -> share cache across TypeSafe & OpenRouter

    def available(self) -> bool:
        return bool(self._key)

    def _answer(self, state, questions):
        if not self._key:
            raise BackendUnavailable("TYPESAFE_API_KEY is not set — TypeSafe Jev is early access; use --backend openrouter")
        return super()._answer(state, questions)

    async def _aanswer(self, state, questions):
        if not self._key:
            raise BackendUnavailable("TYPESAFE_API_KEY is not set — TypeSafe Jev is early access; use --backend openrouter")
        return await super()._aanswer(state, questions)


FASTINO_URL = "https://api.fastino.ai"


class FastinoJudge(JevWireJudge):
    """Fastino's hosted GLiDE System One API (``POST https://api.fastino.ai/v1/systemone``).

    GLiDE-27B ranks top-5 on the Jev Decision Index (73.4 Full score, single-pass
    calibrated probabilities). Env: ``FASTINO_API_KEY`` (required),
    ``FASTINO_BASE_URL`` (optional), ``FASTINO_MODEL`` (default ``fastino/GLiDE``).
    """

    name = "fastino"

    def __init__(self, model: str | None = None, api_key: str | None = None, base_url: str | None = None, **kw):
        key = api_key or os.environ.get("FASTINO_API_KEY")
        super().__init__(
            base_url=base_url or os.environ.get("FASTINO_BASE_URL") or FASTINO_URL,
            model=model or os.environ.get("FASTINO_MODEL") or "fastino/GLiDE",
            api_key=key,
            **kw,
        )

    @property
    def cache_id(self) -> str:
        return f"fastino:{self.model}"

    def describe(self) -> str:
        return f"Fastino GLiDE ({self.model})"

    @property
    def cache_id(self) -> str:
        return f"jev-wire:{self.model}"  # same Jev model -> share cache across TypeSafe & OpenRouter

    def available(self) -> bool:
        return bool(self._key)

    def _answer(self, state, questions):
        if not self._key:
            raise BackendUnavailable("FASTINO_API_KEY is not set — get a key at https://agent.fastino.ai")
        return super()._answer(state, questions)

    async def _aanswer(self, state, questions):
        if not self._key:
            raise BackendUnavailable("FASTINO_API_KEY is not set — get a key at https://agent.fastino.ai")
        return await super()._aanswer(state, questions)
