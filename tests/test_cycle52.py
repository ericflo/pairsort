"""Cycle 52 regression tests: zero-weight inf stderr fusion, self pair_stderr, bool caps, URL spec checks, io errors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pairsort.backends import make_backend
from pairsort.blend import LinearBlend, dimension_features
from pairsort.couple import Coupled
from pairsort.io import _item_from, load_items


def test_linear_blend_zero_weight_dimension_with_inf_stderr_does_not_produce_nan():
    c1 = Coupled(np.array([0.7, 0.2, 0.1]), "bt", stderr=np.array([0.2, 0.3, 0.4]))
    # Dimension d2 has an isolated item with inf stderr, but weight is 0.0
    c2 = Coupled(np.array([0.5, 0.3, 0.2]), "bt", stderr=np.array([0.2, 0.2, float("inf")]))
    blend = LinearBlend(weights={"d1": 1.0, "d2": 0.0}, norm="none")
    fused, _, _ = blend.fuse({"d1": c1, "d2": c2}, ["d1", "d2"])
    assert fused.stderr is not None
    assert np.all(np.isfinite(fused.stderr))
    assert np.allclose(fused.stderr, c1.stderr)

    # Empty dims must raise a clear ValueError
    with pytest.raises(ValueError, match="dims must be non-empty"):
        dimension_features({"d1": c1}, [])


def test_coupled_pair_stderr_self_is_zero_even_for_isolated_item():
    c = Coupled(np.array([0.5, 0.5]), "bt", stderr=np.array([0.2, float("inf")]))
    assert c.pair_stderr(1, 1) == 0.0
    assert c.pair_stderr(0, 0) == 0.0
    assert c.pair_stderr(0, 1) == float("inf")


def test_make_backend_rejects_bool_caps_non_string_and_non_url_specs():
    with pytest.raises(TypeError, match="string"):
        make_backend(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_requests"):
        make_backend("openai", max_requests=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_cost_usd"):
        make_backend("openai", max_cost_usd=False)  # type: ignore[arg-type]

    # URL-based specs must reject bare non-URL strings upfront
    with pytest.raises(ValueError, match="http\\(s\\) URL"):
        make_backend("decisions:gpt-6-luna")
    with pytest.raises(ValueError, match="http\\(s\\) URL"):
        make_backend("jev-wire:my-model")
    with pytest.raises(ValueError, match="http\\(s\\) URL"):
        make_backend("openai-compat:gpt-4o")

    # Whitespace around URL and #model is stripped cleanly
    b = make_backend("decisions: http://127.0.0.1:8000/v1/decisions # my-model ", cache_dir=None)
    assert b.base_url == "http://127.0.0.1:8000"  # type: ignore[attr-defined]
    assert b.model == "my-model"  # type: ignore[attr-defined]


def test_io_preserves_falsy_numeric_title_and_includes_filename_on_bad_json(tmp_path: Path):
    it = _item_from({"id": "z", "title": 0}, 0)
    assert it.text == "0"

    bad = tmp_path / "broken.json"
    bad.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="broken\\.json.*invalid JSON"):
        load_items(bad)
