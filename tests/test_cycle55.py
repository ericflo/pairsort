"""Cycle 55 regression tests: HTTP fail-fast on bad URL/protocol, closed-pool reuse, fetch_decision_index & calibrate validation."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import httpx
import numpy as np
import pytest

from pairsort.backends.jev import JevWireJudge
from pairsort.backends.open_models import fetch_decision_index
from pairsort.calibrate import apply_temperature, apply_temperature_multi, fit_temperature, reliability


def test_http_retry_fails_fast_on_unsupported_protocol_and_recreates_closed_clients():
    j = JevWireJudge("http://127.0.0.1:8000", max_retries=6, cache_dir=None)

    # UnsupportedProtocol must NOT sleep/retry 6 times!
    with patch("pairsort.backends._http.time.sleep") as mock_sleep:
        with pytest.raises(httpx.UnsupportedProtocol):
            j._post_with_retry("ftp://bad-host/v1/systemone", {}, "test", lambda r, b, a: ({}, None, None))
        mock_sleep.assert_not_called()

    # Same for async retry loop
    with patch("pairsort.backends._http.asyncio.sleep") as mock_asleep:
        with pytest.raises(httpx.UnsupportedProtocol):
            asyncio.run(
                j._apost_with_retry("ftp://bad-host/v1/systemone", {}, "test", lambda r, b, a: ({}, None, None))
            )
        mock_asleep.assert_not_called()

    # Re-creating client after manual close
    c1 = j._http()
    c1.close()
    c2 = j._http()
    assert c2 is not c1 and not c2.is_closed
    j.close()

    # Cross-loop aclose after previous loop ended must not crash
    async def _touch_async():
        _ = j._ahttp()

    asyncio.run(_touch_async())
    asyncio.run(j.aclose())
    assert j._aclient is None

    # Boolean init params rejected
    with pytest.raises(ValueError, match="max_retries"):
        JevWireJudge("http://127.0.0.1:8000", max_retries=True, cache_dir=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="timeout"):
        JevWireJudge("http://127.0.0.1:8000", timeout=True, cache_dir=None)  # type: ignore[arg-type]


def test_fetch_decision_index_validates_args_without_network():
    with pytest.raises(ValueError, match="limit"):
        fetch_decision_index(limit=0)
    with pytest.raises(ValueError, match="limit"):
        fetch_decision_index(limit=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_params_b"):
        fetch_decision_index(max_params_b=-1.0)
    with pytest.raises(ValueError, match="max_params_b"):
        fetch_decision_index(max_params_b=float("nan"))
    with pytest.raises(ValueError, match="timeout"):
        fetch_decision_index(timeout=0.0)


def test_calibrate_nan_brackets_bool_args_and_empty_multi():
    with pytest.raises(ValueError, match="finite 0 < lo < hi"):
        fit_temperature([0.7, 0.3], [1, 0], lo=float("nan"))
    with pytest.raises(ValueError, match="finite 0 < lo < hi"):
        fit_temperature([0.7, 0.3], [1, 0], hi=float("inf"))
    with pytest.raises(ValueError, match="iters"):
        fit_temperature([0.7, 0.3], [1, 0], iters=0)
    with pytest.raises(ValueError, match="temperature"):
        apply_temperature(0.7, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_bins"):
        reliability([0.7, 0.3], [1, 0], n_bins=True)  # type: ignore[arg-type]

    empty = apply_temperature_multi([], 1.5)
    assert isinstance(empty, np.ndarray) and empty.size == 0
