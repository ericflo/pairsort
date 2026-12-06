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

import asyncio
import math
import os
import threading

import httpx

from ._http import _HTTPJudgeBase, _is_local_http_url, _is_quota_exhausted, _validate_http_url
from .base import _SKIP_CACHE_CUR, BackendUnavailable, BudgetExceededError, Choice, JudgeBackend, parse_retry_after

TYPESAFE_URL = "https://api.typesafe.ai"


class _EndpointUnsupported(BackendUnavailable):
    """Raised on HTTP 404/405/501 when a server does not implement a Structured Decisions route."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


def _strip_v1_suffix(url: str) -> str:
    u = url.rstrip("/")
    for suffix in ("/alpha/decisions", "/v1/systemone", "/v1/decisions", "/v1/chat/completions", "/chat/completions", "/v1"):
        if u.endswith(suffix):
            return u[: -len(suffix)]
    return u


def _index_list_answers(raw_answers: list, q_keys: list[str]) -> dict:
    """Index list-shaped ``/v1/decisions`` answers cleanly.

    Explicit question identifiers (``name``, ``question_id``, ``key``) are honored
    strictly (never overridden positionally if they name a different question), while
    an opaque server-generated ``id`` (e.g. ``"dec_123"``) falls back to positional
    alignment when it does not match any requested question key.
    """
    answers: dict = {}
    q_key_set = set(q_keys)
    for idx, entry in enumerate(raw_answers):
        if not isinstance(entry, dict):
            continue
        ename: str | None = None
        explicit_cand: str | None = None
        for field in ("name", "question_id", "key"):
            if field in entry and entry[field] is not None and not isinstance(entry[field], bool):
                cand = str(entry[field])
                if explicit_cand is None:
                    explicit_cand = cand
                if cand in q_key_set:
                    ename = cand
                    break
        if ename is None and explicit_cand is not None:
            ename = explicit_cand
        if ename is None:
            raw_id = entry.get("id")
            id_cand = str(raw_id) if (raw_id is not None and not isinstance(raw_id, bool)) else None
            if id_cand is not None and id_cand in q_key_set:
                ename = id_cand
            elif len(raw_answers) == len(q_keys) and idx < len(q_keys) and q_keys[idx] not in answers:
                ename = q_keys[idx]
            elif id_cand is not None:
                ename = id_cand
            elif idx < len(q_keys):
                ename = q_keys[idx]
        if ename is not None:
            answers[ename] = entry
    return answers


def _safe_int(v, default: int = 0) -> int:
    if v is None or isinstance(v, bool):
        return default
    try:
        f = float(v)
        return int(f) if math.isfinite(f) and f >= 0.0 else default
    except (TypeError, ValueError):
        return default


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
        pricing: tuple[float, float] | None = None,
        max_cost_usd: float | None = None,
        max_requests: int | None = None,
    ):
        super().__init__(
            max_concurrency=max_concurrency,
            timeout=timeout,
            max_retries=max_retries,
            cache_dir=cache_dir,
            pricing=pricing,
            max_cost_usd=max_cost_usd,
            max_requests=max_requests,
        )
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError(f"base_url must be a valid http(s) host/root URL, got {base_url!r}")
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"model must be a non-empty string, got {model!r}")
        raw_base = base_url.strip().rstrip("/")
        if path and raw_base.endswith(path):
            raw_base = raw_base[: -len(path)]
        elif path.startswith("/v1/") and raw_base.endswith("/v1"):
            raw_base = raw_base[:-3]
        raw_base = _validate_http_url(raw_base, "base_url")
        if isinstance(max_questions_per_request, (bool, float)):
            raise ValueError(f"max_questions_per_request must be an integer >= 1, got {max_questions_per_request!r}")
        try:
            mq_int = int(max_questions_per_request)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"max_questions_per_request must be an integer >= 1, got {max_questions_per_request!r}"
            ) from exc
        if mq_int < 1:
            raise ValueError(f"max_questions_per_request must be an integer >= 1, got {max_questions_per_request!r}")
        self.base_url = raw_base
        self.path = path
        self.model = model.strip()
        self._key = (api_key.strip() or None) if isinstance(api_key, str) else api_key
        self.max_questions_per_request = mq_int

    @property
    def cache_id(self) -> str:
        return f"jev-wire:{self.base_url}:{self.model}"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        return headers

    def _handle_jev_response(self, r: httpx.Response, body: dict, attempt: int):
        if r.status_code == 429 and _is_quota_exhausted(r.text):
            raise BackendUnavailable(f"{self.name} HTTP 429 (quota exhausted): {r.text[:300]}")
        if r.status_code in (408, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529):  # 503 = cold start on scale-to-zero servers
            return None, f"HTTP {r.status_code}: {r.text[:200]}", parse_retry_after(r.headers.get("Retry-After"))
        if r.status_code >= 400:
            msg = r.text[:600]
            try:
                parsed = r.json()
                if isinstance(parsed, dict):
                    err = parsed.get("error") or parsed.get("errors")
                    if isinstance(err, dict) and "message" in err:
                        msg = str(err["message"])[:600]
                    elif err:
                        msg = str(err)[:600]
            except Exception:  # noqa: BLE001
                pass
            if r.status_code in (404, 405, 501):
                low = msg.lower()
                is_missing_model = r.status_code == 404 and "model" in low and any(
                    phrase in low for phrase in ("does not exist", "not found", "unknown model", "invalid model")
                )
                if not is_missing_model:
                    raise _EndpointUnsupported(f"{self.name} HTTP {r.status_code}: {msg}", r.status_code)
            raise BackendUnavailable(f"{self.name} HTTP {r.status_code}: {msg}")
        data = r.json()
        if not isinstance(data, dict):
            raise ValueError(f"{self.name}: expected JSON object, got {type(data).__name__}")
        if data.get("error") is not None and not any(k in data for k in ("answers", "results", "decisions", "result")):
            err = data["error"]
            msg = str(err.get("message") if isinstance(err, dict) and err.get("message") is not None else err)[:600]
            raw_code = err.get("code") if isinstance(err, dict) else None
            try:
                code = int(raw_code) if raw_code is not None and not isinstance(raw_code, bool) else None
            except (TypeError, ValueError):
                code = None
            if code == 429 and _is_quota_exhausted(msg):
                raise BackendUnavailable(f"{self.name} HTTP 429 (quota exhausted): {msg}")
            if code in (408, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529):
                return None, f"HTTP {code}: {msg[:200]}", parse_retry_after(r.headers.get("Retry-After"))
            if code in (401, 402, 403, 404, 405, 501) or _is_quota_exhausted(msg):
                if code in (404, 405, 501):
                    low = msg.lower()
                    is_missing_model = code == 404 and "model" in low and any(
                        phrase in low for phrase in ("does not exist", "not found", "unknown model", "invalid model")
                    )
                    if not is_missing_model:
                        raise _EndpointUnsupported(f"{self.name} HTTP {code}: {msg}", code)
                code_s = f" {code}" if code is not None else ""
                raise BackendUnavailable(f"{self.name} error{code_s}: {msg}")
            raise RuntimeError(f"{self.name}: {msg}")
        return data, None, None

    def _build_body(self, state, questions: dict[str, Choice]) -> dict:
        return {"model": self.model, "state": state, "questions": {k: q.to_wire() for k, q in questions.items()}}

    def _record_and_parse(self, data: dict, questions: dict[str, Choice]) -> dict[str, dict[str, float]]:
        if data.get("success") is False:
            errs = data.get("errors") or data.get("messages") or "request failed"
            err_items = errs if isinstance(errs, list) else [errs]
            err_txt = str(errs)
            low = err_txt.lower()
            is_unavail = _is_quota_exhausted(err_txt) or any(
                tok in low for tok in ("authentication", "unauthorized", "permission", "invalid token", "invalid api")
            )
            if not is_unavail:
                for item in err_items:
                    if isinstance(item, dict):
                        rc = item.get("code")
                        if not isinstance(rc, bool) and rc is not None:
                            try:
                                if int(rc) in (401, 402, 403, 10000, 10001):
                                    is_unavail = True
                                    break
                            except (TypeError, ValueError):
                                pass
            if is_unavail:
                raise BackendUnavailable(f"{self.name}: {errs}")
            raise RuntimeError(f"{self.name}: {errs}")
        payload = data
        if isinstance(data.get("result"), dict) and not any(k in data for k in ("answers", "results", "decisions")):
            payload = data["result"]

        self.usage.add(requests=1)
        raw_u = payload.get("usage") if isinstance(payload.get("usage"), dict) else data.get("usage")
        u = raw_u if isinstance(raw_u, dict) else {}
        raw_in = u.get("input_tokens") if u.get("input_tokens") is not None else u.get("prompt_tokens")
        raw_out = u.get("output_tokens") if u.get("output_tokens") is not None else u.get("completion_tokens")
        in_tok = _safe_int(raw_in, 0)
        out_tok = _safe_int(raw_out, 0)
        raw_details = u.get("prompt_tokens_details")
        details = raw_details if isinstance(raw_details, dict) else {}
        cached_tok = _safe_int(
            details.get("cached_tokens")
            if details.get("cached_tokens") is not None
            else (u.get("cached_tokens") if u.get("cached_tokens") is not None else u.get("cached_input_tokens")),
            0,
        )
        raw_cost = u.get("cost")
        if raw_cost is None:
            raw_cost = u.get("cost_usd") if u.get("cost_usd") is not None else u.get("total_cost")
        cost_val = _safe_float(raw_cost, default=-1.0)
        if cost_val < 0.0:
            if self.pricing is not None and (in_tok or out_tok):
                from .providers import estimate_token_cost

                cost_val = estimate_token_cost(
                    in_tok,
                    out_tok,
                    input_usd_per_1m=self.pricing[0],
                    output_usd_per_1m=self.pricing[1],
                    cached_input_tokens=cached_tok,
                )
            else:
                cost_val = 0.0
        self.usage.add(
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=max(0.0, cost_val),
        )
        diag = payload.get("diagnostics") if isinstance(payload.get("diagnostics"), dict) else data.get("diagnostics")
        top_lm_recorded = False
        if isinstance(diag, dict) and diag.get("label_mass") is not None:
            lm = _safe_float(diag.get("label_mass"), default=float("nan"))
            if math.isfinite(lm):
                self._record_label_mass(lm)
                top_lm_recorded = True

        raw_answers = None
        for envelope_key in ("answers", "results", "decisions"):
            if envelope_key in payload and payload[envelope_key] is not None:
                raw_answers = payload[envelope_key]
                break
        if raw_answers is None:
            raw_answers = {}

        if isinstance(raw_answers, list):
            # OpenAI / LiteLLM / vLLM /v1/decisions list-shaped response: [{"name": k, ...}, ...]
            answers = _index_list_answers(raw_answers, list(questions.keys()))
        elif isinstance(raw_answers, dict):
            answers = raw_answers
        else:
            raise RuntimeError(f"{self.name}: unexpected response answers type {type(raw_answers).__name__}")

        raw_errors = payload.get("errors") if isinstance(payload.get("errors"), dict) else data.get("errors")
        errors = raw_errors if isinstance(raw_errors, dict) else {}
        out: dict[str, dict[str, float]] = {}
        for k, q in questions.items():
            if k not in answers:
                detail = f" (server error: {errors[k]})" if k in errors else ""
                raise RuntimeError(f"{self.name}: missing answer for question {k!r}{detail}")
            ans_entry = answers[k]
            if not top_lm_recorded and isinstance(ans_entry, dict):
                q_diag = ans_entry.get("diagnostics")
                raw_q_lm = q_diag.get("label_mass") if isinstance(q_diag, dict) else ans_entry.get("label_mass")
                if raw_q_lm is not None:
                    q_lm = _safe_float(raw_q_lm, default=float("nan"))
                    if math.isfinite(q_lm):
                        self._record_label_mass(q_lm)
            dist_k, parsed_ok = parse_answer_checked(ans_entry, q.options)
            if not parsed_ok:
                _SKIP_CACHE_CUR.set(True)
            out[k] = dist_k
        return out

    def _answer(self, state, questions):
        body = self._build_body(state, questions)
        data = self._post_with_retry(f"{self.base_url}{self.path}", body, self.name, self._handle_jev_response)
        return self._record_and_parse(data, questions)

    async def _aanswer(self, state, questions):
        body = self._build_body(state, questions)
        data = await self._apost_with_retry(f"{self.base_url}{self.path}", body, self.name, self._handle_jev_response)
        return self._record_and_parse(data, questions)


def _safe_float(v, default: float = 0.0) -> float:
    if isinstance(v, bool):
        return default
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _parse_nonneg_prob(v) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if (math.isfinite(f) and f >= 0.0) else None


def _extract_dict_probs(mapping: dict, options) -> dict[str, float]:
    opt_list = list(options)
    specified: dict[str, float] = {}
    valid_count = 0
    for k in opt_list:
        if k in mapping:
            pv = _parse_nonneg_prob(mapping[k])
            if pv is not None:
                specified[k] = pv
                valid_count += 1
            else:
                specified[k] = 0.0
    if valid_count == 0 or (not any(v > 0.0 for v in specified.values()) and len(specified) == len(opt_list)):
        ci_map = {str(mk).strip().lower(): mv for mk, mv in mapping.items()}
        ci_spec: dict[str, float] = {}
        ci_valid = 0
        for k in opt_list:
            kl = str(k).strip().lower()
            if kl in ci_map:
                pv = _parse_nonneg_prob(ci_map[kl])
                if pv is not None:
                    ci_spec[k] = pv
                    ci_valid += 1
                else:
                    ci_spec[k] = 0.0
        if ci_valid > valid_count or any(v > 0.0 for v in ci_spec.values()):
            specified = ci_spec
            valid_count = ci_valid
    if valid_count > 0:
        if 0 < len(specified) < len(opt_list):
            spec_sum = sum(specified.values())
            if 0.0 <= spec_sum < 1.0:
                missing = [k for k in opt_list if k not in specified]
                rem = (1.0 - spec_sum) / len(missing)
                for k in missing:
                    specified[k] = rem
        if any(v > 0.0 for v in specified.values()):
            return {k: specified.get(k, 0.0) for k in opt_list}
    return {k: 0.0 for k in opt_list}


def parse_answer_checked(ans: dict, options) -> tuple[dict[str, float], bool]:
    """Extract ``(dist, parsed_ok)`` from a Choice answer (tolerates variants).

    ``parsed_ok`` is ``False`` when the answer object was malformed/empty or named an
    unknown option and fell back to uniform ``1/K`` (signaling callers to skip disk caching).
    """
    uniform = {k: 1.0 / max(1, len(options)) for k in options}
    if not isinstance(ans, dict):
        return uniform, False
    probs = ans.get("probabilities") or ans.get("probs") or ans.get("distribution") or ans.get("scores")
    if isinstance(probs, dict):
        extracted = _extract_dict_probs(probs, options)
        if any(v > 0.0 for v in extracted.values()):
            return extracted, True
    if isinstance(probs, list) and probs:  # list aligned with option order (preserve all option keys)
        extracted_l = {k: (max(0.0, _safe_float(probs[i])) if i < len(probs) else 0.0) for i, k in enumerate(options)}
        if any(v > 0.0 for v in extracted_l.values()):
            return extracted_l, True
    if ans.get("choice") is not None or ans.get("selected") is not None:
        choice = ans.get("choice") if ans.get("choice") is not None else ans.get("selected")
        if choice not in options and isinstance(choice, str):
            low = choice.strip().lower()
            for opt_k in options:
                if isinstance(opt_k, str) and opt_k.strip().lower() == low:
                    choice = opt_k
                    break
        if choice not in options:
            return uniform, False
        raw_conf = ans.get("confidence") if ans.get("confidence") is not None else ans.get("probability", 1.0)
        conf = min(max(_safe_float(raw_conf, 1.0), 0.0), 1.0)
        rest = (1.0 - conf) / max(1, len(options) - 1)
        return {k: (conf if k == choice else rest) for k in options}, True
    # Direct {option: probability} mapping returned by several open SystemOne engines.
    direct = _extract_dict_probs(ans, options)
    if any(v > 0.0 for v in direct.values()):
        return direct, True
    return uniform, False


def parse_answer(ans: dict, options) -> dict[str, float]:
    """Extract ``{option: prob}`` from a Choice answer (tolerates variants)."""
    dist, _ = parse_answer_checked(ans, options)
    return dist


class TypeSafeJevJudge(JevWireJudge):
    """TypeSafe's hosted Jev — the gold judge when you have access.

    Env: ``TYPESAFE_API_KEY`` (required), ``TYPESAFE_BASE_URL`` (optional,
    default https://api.typesafe.ai), ``JEV_MODEL`` (default ``jev-latest``).
    """

    name = "typesafe-jev"

    def __init__(self, model: str | None = None, api_key: str | None = None, base_url: str | None = None, **kw):
        key = (api_key or "").strip() or (os.environ.get("TYPESAFE_API_KEY") or "").strip() or None
        super().__init__(
            base_url=(base_url or "").strip() or (os.environ.get("TYPESAFE_BASE_URL") or "").strip() or TYPESAFE_URL,
            model=(model or "").strip() or (os.environ.get("JEV_MODEL") or "").strip() or "jev-latest",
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
        key = (api_key or "").strip() or (os.environ.get("FASTINO_API_KEY") or "").strip() or None
        super().__init__(
            base_url=(base_url or "").strip() or (os.environ.get("FASTINO_BASE_URL") or "").strip() or FASTINO_URL,
            model=(model or "").strip() or (os.environ.get("FASTINO_MODEL") or "").strip() or "fastino/GLiDE",
            api_key=key,
            **kw,
        )

    @property
    def cache_id(self) -> str:
        return f"fastino:{self.model}"

    def describe(self) -> str:
        return f"Fastino GLiDE ({self.model})"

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


CLOUDFLARE_API_URL = "https://api.cloudflare.com/client/v4"
CLOUDFLARE_CLEF_MODELS: dict[str, str] = {
    "clef-omni": "@cf/cloudflare/clef-omni",
    "omni": "@cf/cloudflare/clef-omni",
    "clef": "@cf/cloudflare/clef",
    "clef-flash": "@cf/cloudflare/clef-flash",
    "flash": "@cf/cloudflare/clef-flash",
}


class CloudflareClefJudge(JevWireJudge):
    """Cloudflare Workers AI native Clef decision models (``@cf/cloudflare/clef-omni``, ``clef``, ``clef-flash``).

    Apache-2.0 non-autoregressive System One decision models hosted on Cloudflare Workers AI.
    Env: ``CLOUDFLARE_ACCOUNT_ID`` (required), ``CLOUDFLARE_API_TOKEN`` (or ``CLOUDFLARE_AUTH_TOKEN``),
    ``CLOUDFLARE_CLEF_MODEL`` (default ``@cf/cloudflare/clef-omni``), ``CLOUDFLARE_BASE_URL`` (optional).
    """

    name = "cloudflare"
    DEFAULT_MODEL = "@cf/cloudflare/clef-omni"

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        account_id: str | None = None,
        base_url: str | None = None,
        **kw,
    ):
        raw_model = (
            (model or "").strip()
            or (os.environ.get("CLOUDFLARE_CLEF_MODEL") or "").strip()
            or self.DEFAULT_MODEL
        )
        resolved_model = CLOUDFLARE_CLEF_MODELS.get(raw_model.lower(), raw_model)
        if (
            any(ord(c) <= 32 or ord(c) == 127 for c in resolved_model)
            or any(ch in resolved_model for ch in ("\\", "?", "#", "%"))
            or resolved_model.startswith("/")
            or resolved_model.endswith("/")
            or "//" in resolved_model
            or any(seg in ("", ".", "..") for seg in resolved_model.split("/"))
        ):
            raise ValueError(f"invalid Cloudflare model identifier {resolved_model!r}")
        self.account_id = (account_id or "").strip() or (os.environ.get("CLOUDFLARE_ACCOUNT_ID") or "").strip()
        if self.account_id and (
            any(ord(c) <= 32 or ord(c) == 127 for c in self.account_id)
            or any(ch in self.account_id for ch in ("/", "\\", "?", "#", "%"))
            or self.account_id in (".", "..")
            or ".." in self.account_id
        ):
            raise ValueError(f"invalid Cloudflare account_id {self.account_id!r}")
        key = (
            (api_key or "").strip()
            or (os.environ.get("CLOUDFLARE_API_TOKEN") or "").strip()
            or (os.environ.get("CLOUDFLARE_AUTH_TOKEN") or "").strip()
            or None
        )
        root = (
            (base_url or "").strip()
            or (os.environ.get("CLOUDFLARE_BASE_URL") or "").strip()
            or CLOUDFLARE_API_URL
        ).rstrip("/")
        acct = self.account_id or "{account_id}"
        super().__init__(
            base_url=root,
            model=resolved_model,
            api_key=key,
            path=f"/accounts/{acct}/ai/run/{resolved_model}",
            **kw,
        )

    @property
    def cache_id(self) -> str:
        return f"cloudflare:{self.model}"

    def describe(self) -> str:
        return f"Cloudflare Workers AI ({self.model})"

    def available(self) -> bool:
        return bool(self._key and self.account_id)

    def _build_body(self, state, questions: dict[str, Choice]) -> dict:
        short_model = self.model.rsplit("/", 1)[-1]
        return {"model": short_model, "state": state, "questions": {k: q.to_wire() for k, q in questions.items()}}

    def _require_creds(self) -> None:
        if not self.account_id:
            raise BackendUnavailable("CLOUDFLARE_ACCOUNT_ID is not set")
        if not self._key:
            raise BackendUnavailable("CLOUDFLARE_API_TOKEN (or CLOUDFLARE_AUTH_TOKEN) is not set")

    def _answer(self, state, questions):
        self._require_creds()
        return super()._answer(state, questions)

    async def _aanswer(self, state, questions):
        self._require_creds()
        return await super()._aanswer(state, questions)


OPENAI_DECISIONS_URL = "https://api.openai.com"


class DecisionsJudge(JevWireJudge):
    """Client for the emerging industry-standard Structured Decisions API (``POST /v1/decisions``).

    Spoken natively by vLLM (v0.32+), OpenAI Decisions API (``gpt-6-luna``),
    LiteLLM proxy, and ``pairsort serve``.

    Parameters
    ----------
    base_url: Server root URL (trailing ``/v1`` is normalized automatically).
    model: Model identifier.
    question_format: ``"dict"`` (vLLM/OpenAI map of named questions, default) or
        ``"list"`` (OpenAI/LiteLLM list of question objects with ``"name"``).
    """

    name = "decisions"

    def __init__(
        self,
        base_url: str,
        model: str = "default",
        api_key: str | None = None,
        *,
        question_format: str = "dict",
        path: str = "/v1/decisions",
        **kw,
    ):
        if not isinstance(question_format, str):
            raise ValueError(f"question_format must be 'dict' or 'list', got {question_format!r}")
        question_format = question_format.strip().lower()
        if question_format not in ("dict", "list"):
            raise ValueError(f"question_format must be 'dict' or 'list', got {question_format!r}")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError(f"base_url must be a non-empty string, got {base_url!r}")
        stripped_base = _strip_v1_suffix(base_url.strip())
        if not stripped_base:
            raise ValueError(f"base_url must include a host/root URL, got {base_url!r}")
        super().__init__(
            base_url=stripped_base,
            model=model,
            api_key=api_key,
            path=path,
            **kw,
        )
        self.question_format = question_format

    @property
    def cache_id(self) -> str:
        return f"decisions:{self.base_url}:{self.model}"

    def describe(self) -> str:
        return f"Decisions {self.model} ({self.base_url}{self.path})"

    def _build_body(self, state, questions: dict[str, Choice]) -> dict:
        if self.question_format == "list":
            q_list = []
            for k, q in questions.items():
                entry: dict = {"name": k, "type": "choice", "instructions": q.instructions}
                if any(v is not None for v in q.options.values()):
                    entry["criteria"] = dict(q.options)
                else:
                    entry["choices"] = list(q.options.keys())
                q_list.append(entry)
            return {"model": self.model, "input": state, "questions": q_list}
        return {"model": self.model, "input": state, "questions": {k: q.to_wire() for k, q in questions.items()}}


class OpenAIDecisionsJudge(DecisionsJudge):
    """OpenAI's native Structured Decisions API (``POST https://api.openai.com/v1/decisions``).

    Env: ``OPENAI_API_KEY`` (required), ``OPENAI_DECISIONS_MODEL`` (default ``gpt-6-luna``),
    ``OPENAI_BASE_URL`` (optional).
    """

    name = "openai-decisions"
    DEFAULT_MODEL = "gpt-6-luna"

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        question_format: str = "dict",
        **kw,
    ):
        key = (api_key or "").strip() or (os.environ.get("OPENAI_API_KEY") or "").strip() or None
        super().__init__(
            base_url=(base_url or "").strip() or (os.environ.get("OPENAI_BASE_URL") or "").strip() or OPENAI_DECISIONS_URL,
            model=(model or "").strip() or (os.environ.get("OPENAI_DECISIONS_MODEL") or "").strip() or self.DEFAULT_MODEL,
            api_key=key,
            question_format=question_format,
            **kw,
        )

    @property
    def cache_id(self) -> str:
        return f"openai-decisions:{self.model}"

    def describe(self) -> str:
        return f"OpenAI Decisions ({self.model})"

    def available(self) -> bool:
        return bool(self._key)

    def _answer(self, state, questions):
        if not self._key:
            raise BackendUnavailable("OPENAI_API_KEY is not set")
        return super()._answer(state, questions)

    async def _aanswer(self, state, questions):
        if not self._key:
            raise BackendUnavailable("OPENAI_API_KEY is not set")
        return await super()._aanswer(state, questions)


class VLLMJudge(JudgeBackend):
    """First-class vLLM judge with native Structured Decisions auto-negotiation.

    In ``protocol="auto"`` (the default for ``--judge vllm``):

    1. Tries vLLM's native Structured Decisions API (``POST /v1/systemone``, shared-state
       batched, supporting both pure decision models like ``vllm-sr/d3`` / ``Clef-Omni``
       and generative models with ``--logprobs-mode raw_logprobs``).
    2. If the server responds 404/405/501, tries ``POST /v1/decisions``.
    3. If neither structured-decisions endpoint is exposed (e.g. older vLLM), seamlessly
       falls back to ``/v1/chat/completions`` with token logprobs and automatic
       shared-state unpacking.

    Pass ``protocol="systemone"``, ``"decisions"``, or ``"chat"`` to lock a specific wire protocol.
    """

    name = "vllm"

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        *,
        protocol: str = "auto",  # auto | systemone | decisions | chat
        max_questions_per_request: int = 64,
        max_concurrency: int = 16,
        timeout: float = 120.0,
        max_retries: int = 6,
        cache_dir=None,
        pricing: tuple[float, float] | None = None,
        max_cost_usd: float | None = None,
        max_requests: int | None = None,
    ):
        if not isinstance(protocol, str):
            raise ValueError(f"vllm protocol must be 'auto', 'systemone', 'decisions', or 'chat', got {protocol!r}")
        protocol = protocol.strip().lower()
        if protocol not in ("auto", "systemone", "decisions", "chat"):
            raise ValueError(f"vllm protocol must be 'auto', 'systemone', 'decisions', or 'chat', got {protocol!r}")
        super().__init__(cache_dir=None, max_cost_usd=max_cost_usd, max_requests=max_requests)
        raw_url = ((base_url or "").strip() or (os.environ.get("VLLM_BASE_URL") or "").strip() or "http://127.0.0.1:8000/v1").rstrip("/")
        if raw_url.startswith("/"):
            raise ValueError(f"base_url must be a valid http(s) host/root URL, got {base_url!r}")
        if "://" not in raw_url:
            raw_url = f"http://{raw_url}"
        self._root_url = _validate_http_url(_strip_v1_suffix(raw_url), "base_url")
        self.base_url = raw_url
        self._chat_url = f"{self._root_url}/v1"
        resolved_model = (model or "").strip() or (os.environ.get("VLLM_MODEL") or "").strip()
        self._model_resolved = bool(resolved_model)
        self.model = resolved_model or "default"
        raw_key = api_key if api_key is not None else os.environ.get("VLLM_API_KEY")
        self._key = (raw_key.strip() or None) if isinstance(raw_key, str) else raw_key
        self.protocol = protocol
        self.active_protocol: str | None = None if protocol == "auto" else protocol
        self._proto_lock = threading.Lock()
        self._aproto_lock: asyncio.Lock | None = None
        self._aproto_loop = None
        self._sync_lock = threading.Lock()

        from .providers import OpenAICompatJudge

        common_kw = {
            "max_concurrency": max_concurrency,
            "timeout": timeout,
            "max_retries": max_retries,
            "cache_dir": cache_dir,
            "pricing": pricing,
            "max_cost_usd": max_cost_usd,
            "max_requests": max_requests,
        }
        created: list[JudgeBackend] = []
        try:
            self._sys1 = JevWireJudge(
                base_url=self._root_url,
                model=self.model,
                api_key=self._key,
                path="/v1/systemone",
                max_questions_per_request=max_questions_per_request,
                **common_kw,
            )
            created.append(self._sys1)
            self._dec = DecisionsJudge(
                base_url=self._root_url,
                model=self.model,
                api_key=self._key,
                question_format="dict",
                max_questions_per_request=max_questions_per_request,
                **common_kw,
            )
            created.append(self._dec)
            self._chat = OpenAICompatJudge(
                model=self.model,
                base_url=self._chat_url,
                api_key=self._key,
                provider_name="vllm",
                require_api_key=False,
                is_local=_is_local_http_url(self._root_url),
                **common_kw,
            )
            created.append(self._chat)
        except BaseException:
            for d_b in created:
                try:
                    d_b.close()
                except Exception:  # noqa: BLE001
                    pass
            raise
        self._delegates: dict[str, JudgeBackend] = {
            "systemone": self._sys1,
            "decisions": self._dec,
            "chat": self._chat,
        }
        self._synced: dict[str, dict] = {k: d.usage.as_dict() for k, d in self._delegates.items()}
        self._refresh_caps()

    def _refresh_caps(self, proto: str | None = None) -> None:
        eff = self.active_protocol if proto is None else proto
        if eff == "chat":
            self.prefers_shared_state = False
            self.max_questions_per_request = 1
            self.max_concurrency = self._chat.max_concurrency
        else:
            self.prefers_shared_state = True
            self.max_questions_per_request = self._sys1.max_questions_per_request
            self.max_concurrency = self._sys1.max_concurrency

    @property
    def _active_delegate(self) -> JudgeBackend:
        return self._delegates[self.active_protocol or "systemone"]

    @property
    def _requests_per_call(self) -> int:
        return self._active_delegate._requests_per_call

    @property
    def cache_id(self) -> str:
        return self._active_delegate.cache_id

    @property
    def mean_label_mass(self) -> float | None:
        if self.active_protocol is None:
            return None
        return getattr(self._delegates[self.active_protocol], "mean_label_mass", None)

    def describe(self) -> str:
        proto = self.active_protocol or "auto"
        return f"vLLM {self.model} [{proto}] ({self.base_url})"

    def available(self) -> bool:
        return True

    def close(self) -> None:
        first_err: Exception | None = None
        for d in self._delegates.values():
            try:
                d.close()
            except Exception as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    async def aclose(self) -> None:
        first_err: Exception | None = None
        for d in self._delegates.values():
            try:
                await d.aclose()
            except Exception as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    def _sync_usage(self, proto: str) -> None:
        with self._sync_lock:
            cur = self._delegates[proto].usage.as_dict()
            prev = self._synced[proto]
            d_req = int(cur["requests"] - prev["requests"])
            d_q = int(cur["questions"] - prev["questions"])
            d_hits = int(cur["cache_hits"] - prev["cache_hits"])
            d_in = int(cur["input_tokens"] - prev["input_tokens"])
            d_out = int(cur["output_tokens"] - prev["output_tokens"])
            d_cost = float(cur["cost_usd"] - prev["cost_usd"])
            self._synced[proto] = cur
        if d_req or d_q or d_hits or d_in or d_out or d_cost:
            self.usage.add(
                requests=d_req,
                questions=d_q,
                cache_hits=d_hits,
                input_tokens=d_in,
                output_tokens=d_out,
                cost_usd=d_cost,
            )

    def _prepare_for_chat(self, state, questions: dict[str, Choice]) -> tuple[object, dict[str, Choice]]:
        from .openrouter import _unpack_shared_for_pair_backend

        unpacked = _unpack_shared_for_pair_backend(state, questions)
        return unpacked if unpacked is not None else (state, questions)

    def _lookup_cache_item(self, state, q: Choice) -> dict[str, float] | None:
        protos = (self.active_protocol,) if self.active_protocol is not None else ("systemone", "decisions", "chat")
        for proto in protos:
            delegate = self._delegates[proto]
            if proto == "chat":
                s, qs = self._prepare_for_chat(state, {"_": q})
                hit = delegate._lookup_cache_item(s, qs["_"])
            else:
                hit = delegate._lookup_cache_item(state, q)
            if hit is not None:
                return hit
        return None

    def _call_proto_sync(self, proto: str, state, questions: dict[str, Choice], _allow_pool: bool) -> dict[str, dict[str, float]]:
        delegate = self._delegates[proto]
        delegate.max_cost_usd = self.max_cost_usd
        delegate.max_requests = self.max_requests
        s, qs = self._prepare_for_chat(state, questions) if proto == "chat" else (state, questions)
        try:
            return delegate.system_one(s, qs, _allow_pool=_allow_pool)
        finally:
            self._sync_usage(proto)

    async def _call_proto_async(self, proto: str, state, questions: dict[str, Choice], _sem) -> dict[str, dict[str, float]]:
        delegate = self._delegates[proto]
        delegate.max_cost_usd = self.max_cost_usd
        delegate.max_requests = self.max_requests
        s, qs = self._prepare_for_chat(state, questions) if proto == "chat" else (state, questions)
        try:
            return await delegate.asystem_one(s, qs, _sem=_sem)
        finally:
            self._sync_usage(proto)

    def _apply_discovered_model(self, model_id: str) -> None:
        self.model = model_id
        self._sys1.model = model_id
        self._dec.model = model_id
        self._chat.model = model_id
        if self._chat.mode == "auto" and (self._chat._is_openai_reasoning() or self._chat._is_thinking_model()):
            self._chat._logprobs_ok = False

    def _discover_model_sync(self) -> None:
        """Auto-discover the served model ID from ``GET /v1/models`` once when ``model`` was omitted."""
        if self._model_resolved or self.max_requests == 0:
            return
        try:
            r = self._sys1._http().get(f"{self._root_url}/v1/models", timeout=min(5.0, self._sys1.timeout))
            if r.status_code == 200:
                data = r.json()
                entries = data.get("data") if isinstance(data, dict) else None
                if isinstance(entries, list):
                    for entry in entries:
                        if isinstance(entry, dict) and entry.get("id"):
                            mid = str(entry["id"]).strip()
                            if mid:
                                self._apply_discovered_model(mid)
                                return
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            pass
        finally:
            self._model_resolved = True

    async def _discover_model_async(self) -> None:
        """Async counterpart to :meth:`_discover_model_sync`."""
        if self._model_resolved or self.max_requests == 0:
            return
        try:
            r = await self._sys1._ahttp().get(f"{self._root_url}/v1/models", timeout=min(5.0, self._sys1.timeout))
            if r.status_code == 200:
                data = r.json()
                entries = data.get("data") if isinstance(data, dict) else None
                if isinstance(entries, list):
                    for entry in entries:
                        if isinstance(entry, dict) and entry.get("id"):
                            mid = str(entry["id"]).strip()
                            if mid:
                                self._apply_discovered_model(mid)
                                return
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            pass
        finally:
            self._model_resolved = True

    def system_one(self, state, questions: dict[str, Choice], *, _allow_pool: bool = True) -> dict[str, dict[str, float]]:
        proto = self.active_protocol
        if proto is not None and self._model_resolved:
            return self._call_proto_sync(proto, state, questions, _allow_pool)
        # Discover served model (when omitted) and auto-negotiate once: /v1/systemone -> /v1/decisions -> /v1/chat/completions
        with self._proto_lock:
            self._discover_model_sync()
            proto = self.active_protocol
            if proto is None:
                last_budget_err: BudgetExceededError | None = None
                for cand in ("systemone", "decisions", "chat"):
                    try:
                        res = self._call_proto_sync(cand, state, questions, _allow_pool)
                        self._refresh_caps(cand)
                        self.active_protocol = cand
                        return res
                    except _EndpointUnsupported:
                        if cand == "chat":
                            raise
                    except BudgetExceededError as exc:
                        if self.max_requests == 0:
                            last_budget_err = exc
                            continue
                        raise
                if last_budget_err is not None:
                    raise last_budget_err
                raise BackendUnavailable(f"vLLM at {self.base_url} rejected all supported endpoints")
        return self._call_proto_sync(proto, state, questions, _allow_pool)

    def system_one_many(self, requests) -> list[dict[str, dict[str, float]]]:
        if len(requests) <= 1:
            return [self.system_one(s, q) for s, q in requests]
        if self.active_protocol is not None and self._model_resolved:
            proto = self.active_protocol
            delegate = self._delegates[proto]
            delegate.max_cost_usd = self.max_cost_usd
            delegate.max_requests = self.max_requests
            prep = [self._prepare_for_chat(s, q) for s, q in requests] if proto == "chat" else requests
            try:
                return delegate.system_one_many(prep)
            finally:
                self._sync_usage(proto)
        # Cold start: negotiate protocol / discover model on the first request before fanning out concurrently.
        first = self.system_one(*requests[0])
        rest = requests[1:]
        proto = self.active_protocol or "systemone"
        delegate = self._delegates[proto]
        delegate.max_cost_usd = self.max_cost_usd
        delegate.max_requests = self.max_requests
        prep = [self._prepare_for_chat(s, q) for s, q in rest] if proto == "chat" else rest
        try:
            tail = delegate.system_one_many(prep)
        finally:
            self._sync_usage(proto)
        return [first] + tail

    def _get_aproto_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._aproto_lock is None or self._aproto_loop is not loop:
            self._aproto_lock = asyncio.Lock()
            self._aproto_loop = loop
        return self._aproto_lock

    async def asystem_one(self, state, questions: dict[str, Choice], *, _sem: asyncio.Semaphore | None = None) -> dict[str, dict[str, float]]:
        proto = self.active_protocol
        if proto is not None and self._model_resolved:
            return await self._call_proto_async(proto, state, questions, _sem)
        async with self._get_aproto_lock():
            await self._discover_model_async()
            proto = self.active_protocol
            if proto is None:
                last_budget_err: BudgetExceededError | None = None
                for cand in ("systemone", "decisions", "chat"):
                    try:
                        res = await self._call_proto_async(cand, state, questions, _sem)
                        self._refresh_caps(cand)
                        self.active_protocol = cand
                        return res
                    except _EndpointUnsupported:
                        if cand == "chat":
                            raise
                    except BudgetExceededError as exc:
                        if self.max_requests == 0:
                            last_budget_err = exc
                            continue
                        raise
                if last_budget_err is not None:
                    raise last_budget_err
                raise BackendUnavailable(f"vLLM at {self.base_url} rejected all supported endpoints")
        return await self._call_proto_async(proto, state, questions, _sem)

    async def asystem_one_many(self, requests) -> list[dict[str, dict[str, float]]]:
        if len(requests) <= 1:
            return [await self.asystem_one(s, q) for s, q in requests]
        if self.active_protocol is not None and self._model_resolved:
            proto = self.active_protocol
            delegate = self._delegates[proto]
            delegate.max_cost_usd = self.max_cost_usd
            delegate.max_requests = self.max_requests
            prep = [self._prepare_for_chat(s, q) for s, q in requests] if proto == "chat" else requests
            try:
                return await delegate.asystem_one_many(prep)
            finally:
                self._sync_usage(proto)
        first = await self.asystem_one(*requests[0])
        rest = requests[1:]
        proto = self.active_protocol or "systemone"
        delegate = self._delegates[proto]
        delegate.max_cost_usd = self.max_cost_usd
        delegate.max_requests = self.max_requests
        prep = [self._prepare_for_chat(s, q) for s, q in rest] if proto == "chat" else rest
        try:
            tail = await delegate.asystem_one_many(prep)
        finally:
            self._sync_usage(proto)
        return [first] + tail

    def _answer(self, state, questions):  # pragma: no cover - delegated
        return self._active_delegate._answer(state, questions)
