"""Shared HTTP client pool & retry base for REST judge backends."""

from __future__ import annotations

import asyncio
import math
import random
import threading
import time

from urllib.parse import urlsplit

import httpx

from .base import JudgeBackend, parse_retry_after

_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "0.0.0.0", "::1", "::"})
_MAX_RETRY_AFTER_S = 60.0


def _validate_http_url(url: str, label: str = "base_url") -> str:
    """Validate that ``url`` is an http(s) URL with a non-empty hostname; returns stripped URL without trailing '/'."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError(f"{label} must be a valid http(s) host/root URL, got {url!r}")
    cleaned = url.strip().rstrip("/")
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"{label} must be a valid http(s) host/root URL, got {url!r}")
    return cleaned


def _is_local_http_url(url: str) -> bool:
    """Return True only when ``url`` points to an http(s) loopback host (IPv4, localhost, or IPv6)."""
    if not isinstance(url, str) or not url.strip():
        return False
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower()
    return parts.scheme in ("http", "https") and host in _LOCAL_HOSTS


_QUOTA_EXHAUSTED_PATTERNS = (
    "insufficient_quota",
    "no credits remaining",
    "credit balance is too low",
    "insufficient credits",
    "out of credits",
    "exceeded your current quota",
    "billing hard limit",
    "account is not active",
)


def _is_quota_exhausted(text: str) -> bool:
    """Return True for permanent billing/credit exhaustion errors that should fail fast instead of retrying."""
    if not text:
        return False
    low = text.lower()
    return any(p in low for p in _QUOTA_EXHAUSTED_PATTERNS)


class _HTTPJudgeBase(JudgeBackend):
    """Shared sync/async ``httpx`` lifecycle, loop-safe async locks, and retry loop."""

    def __init__(
        self,
        *,
        max_concurrency: int = 16,
        timeout: float = 90.0,
        max_retries: int = 6,
        cache_dir=None,
        pricing: tuple[float, float] | None = None,
        max_cost_usd: float | None = None,
        max_requests: int | None = None,
    ):
        super().__init__(cache_dir=cache_dir, max_cost_usd=max_cost_usd, max_requests=max_requests)
        if isinstance(max_concurrency, (bool, float)):
            raise ValueError(f"max_concurrency must be an integer >= 1, got {max_concurrency!r}")
        try:
            mc_int = int(max_concurrency)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"max_concurrency must be an integer >= 1, got {max_concurrency!r}") from exc
        if mc_int < 1:
            raise ValueError(f"max_concurrency must be an integer >= 1, got {max_concurrency!r}")
        if isinstance(max_retries, (bool, float)):
            raise ValueError(f"max_retries must be an integer >= 1, got {max_retries!r}")
        try:
            mr_int = int(max_retries)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"max_retries must be an integer >= 1, got {max_retries!r}") from exc
        if mr_int < 1:
            raise ValueError(f"max_retries must be an integer >= 1, got {max_retries!r}")
        if isinstance(timeout, bool):
            raise ValueError(f"timeout must be finite and positive, got {timeout!r}")
        try:
            tf = float(timeout)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"timeout must be finite and positive, got {timeout!r}") from exc
        if not math.isfinite(tf) or tf <= 0.0:
            raise ValueError(f"timeout must be finite and positive, got {timeout!r}")
        self.max_concurrency = mc_int
        self.timeout = tf
        self.max_retries = mr_int
        if pricing is not None:
            if not isinstance(pricing, (tuple, list)) or len(pricing) != 2 or any(isinstance(x, bool) for x in pricing):
                raise ValueError(f"pricing must be a (input_usd_per_1m, output_usd_per_1m) pair, got {pricing!r}")
            try:
                p_in, p_out = float(pricing[0]), float(pricing[1])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"pricing rates must be finite and >= 0, got {pricing!r}") from exc
            if not (math.isfinite(p_in) and p_in >= 0.0 and math.isfinite(p_out) and p_out >= 0.0):
                raise ValueError(f"pricing rates must be finite and >= 0, got {pricing!r}")
            self.pricing: tuple[float, float] | None = (p_in, p_out)
        else:
            self.pricing = None
        self._client: httpx.Client | None = None
        self._aclient: httpx.AsyncClient | None = None
        self._aclient_loop = None
        self._http_lock = threading.Lock()
        self._probe_lock = threading.Lock()
        self._aprobe_lock: asyncio.Lock | None = None
        self._aprobe_loop = None
        self._diag_lock = threading.Lock()
        self._label_mass_sum: float = 0.0
        self._label_mass_count: int = 0

    def _record_label_mass(self, value: float) -> None:
        if isinstance(value, bool):
            return
        fv = float(value)
        if math.isfinite(fv):
            with self._diag_lock:
                self._label_mass_sum += min(max(fv, 0.0), 1.0)
                self._label_mass_count += 1

    @property
    def mean_label_mass(self) -> float | None:
        """Mean cumulative probability mass on valid option labels (logprobs or Structured Decisions diagnostics)."""
        with self._diag_lock:
            if not self._label_mass_count:
                return None
            return float(self._label_mass_sum / self._label_mass_count)

    def _headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json"}

    def _get_aprobe_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._aprobe_lock is None or self._aprobe_loop is not loop:
            self._aprobe_lock = asyncio.Lock()
            self._aprobe_loop = loop
        return self._aprobe_lock

    def _http(self) -> httpx.Client:
        if self._client is None or self._client.is_closed:
            with self._http_lock:
                if self._client is None or self._client.is_closed:
                    self._client = httpx.Client(
                        timeout=self.timeout,
                        headers=self._headers(),
                        limits=httpx.Limits(max_connections=max(16, self.max_concurrency * 2)),
                    )
        return self._client

    def _ahttp(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._aclient is None or self._aclient.is_closed or self._aclient_loop is not loop:
            self._aclient = httpx.AsyncClient(
                timeout=self.timeout,
                headers=self._headers(),
                limits=httpx.Limits(max_connections=max(16, self.max_concurrency * 2)),
            )
            self._aclient_loop = loop
        return self._aclient

    def close(self) -> None:
        with self._http_lock:
            if self._client is not None:
                self._client.close()
                self._client = None

    async def aclose(self) -> None:
        self.close()
        if self._aclient is not None:
            client, prev_loop = self._aclient, self._aclient_loop
            self._aclient, self._aclient_loop = None, None
            try:
                cur_loop = asyncio.get_running_loop()
            except RuntimeError:
                cur_loop = None
            if not client.is_closed and (prev_loop is None or (prev_loop is cur_loop and not prev_loop.is_closed())):
                await client.aclose()

    def _post_with_retry(self, endpoint: str, body: dict, label: str, handler) -> dict:
        delay = 1.0
        last = None
        for attempt in range(self.max_retries):
            retry_after: float | None = None
            try:
                r = self._http().post(endpoint, json=body)
                data, last, retry_after = handler(r, body, attempt)
                if data is not None:
                    return data
            except (httpx.UnsupportedProtocol, httpx.InvalidURL):
                raise
            except (httpx.HTTPError, OSError, ValueError) as e:
                last = repr(e)
            if attempt < self.max_retries - 1:
                if retry_after is not None and not isinstance(retry_after, bool):
                    try:
                        ra = float(retry_after)
                    except (TypeError, ValueError):
                        ra = float("nan")
                else:
                    ra = float("nan")
                if math.isfinite(ra):
                    sleep_s = min(max(0.0, ra), _MAX_RETRY_AFTER_S)
                else:
                    sleep_s = delay + random.random() * delay
                time.sleep(sleep_s)
                delay = min(delay * 2, 30.0)
        raise RuntimeError(f"{label} request failed after {self.max_retries} tries: {last}")

    async def _apost_with_retry(self, endpoint: str, body: dict, label: str, handler) -> dict:
        delay = 1.0
        last = None
        for attempt in range(self.max_retries):
            retry_after: float | None = None
            try:
                r = await self._ahttp().post(endpoint, json=body)
                data, last, retry_after = handler(r, body, attempt)
                if data is not None:
                    return data
            except (httpx.UnsupportedProtocol, httpx.InvalidURL):
                raise
            except (httpx.HTTPError, OSError, ValueError) as e:
                last = repr(e)
            if attempt < self.max_retries - 1:
                if retry_after is not None and not isinstance(retry_after, bool):
                    try:
                        ra = float(retry_after)
                    except (TypeError, ValueError):
                        ra = float("nan")
                else:
                    ra = float("nan")
                if math.isfinite(ra):
                    sleep_s = min(max(0.0, ra), _MAX_RETRY_AFTER_S)
                else:
                    sleep_s = delay + random.random() * delay
                await asyncio.sleep(sleep_s)
                delay = min(delay * 2, 30.0)
        raise RuntimeError(f"{label} request failed after {self.max_retries} tries: {last}")


__all__ = ["_HTTPJudgeBase", "_is_local_http_url", "_is_quota_exhausted", "_validate_http_url", "parse_retry_after"]
