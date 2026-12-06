"""Cycle 114 regression tests: io.py long CSV fields, UTF-8 decode error wrapping, non-dict Item.meta; calibrate.py logit eps & apply_temperature_multi 0-D guards."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pairsort import Item
from pairsort.calibrate import apply_temperature_multi, logit
from pairsort.io import labels_of, load_items


def test_load_items_handles_large_csv_cells_and_reports_utf8_and_csv_errors(tmp_path: Path):
    # 200 KiB cell exceeds Python csv's default 128 KiB limit and must load cleanly.
    big_doc = "word " * 42000  # ~210 KB
    csv_path = tmp_path / "long_docs.csv"
    csv_path.write_text(f"id,text\nd1,\"{big_doc}\"\nd2,short\n", encoding="utf-8")
    items, _ = load_items(csv_path)
    assert len(items) == 2 and items[0].id == "d1" and len(items[0].text) == len(big_doc)

    # Binary / non-UTF-8 file raises ValueError naming the offending file path.
    bin_path = tmp_path / "binary.txt"
    bin_path.write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe\xfd")
    with pytest.raises(ValueError, match="binary.txt.*UTF-8"):
        load_items(bin_path)

    # csv.Error (e.g. field exceeding _MAX_CSV_FIELD_BYTES) is translated to ValueError naming the file.
    import csv

    orig_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(16)
        over_csv = tmp_path / "broken.csv"
        over_csv.write_text("id,text\n1," + ("x" * 64) + "\n", encoding="utf-8")
        # Temporarily lower _MAX_CSV_FIELD_BYTES so load_items does not raise the cap above 16.
        import pairsort.io as pio

        orig_cap = pio._MAX_CSV_FIELD_BYTES
        pio._MAX_CSV_FIELD_BYTES = 16
        try:
            with pytest.raises(ValueError, match="broken.csv.*CSV/TSV"):
                load_items(over_csv)
        finally:
            pio._MAX_CSV_FIELD_BYTES = orig_cap
    finally:
        csv.field_size_limit(orig_limit)


def test_labels_of_tolerates_non_dict_item_meta():
    items = [Item("a", "text a", meta=None), Item("b", "text b", meta={"overall": 3.5})]  # type: ignore[arg-type]
    arr = labels_of(items, "overall")
    assert math.isnan(arr[0])
    assert arr[1] == pytest.approx(3.5)


def test_calibrate_logit_eps_and_apply_temperature_multi_scalar_guards():
    for bad_eps in (0.0, -0.1, 0.5, 1.0, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="eps"):
            logit([0.2, 0.8], eps=bad_eps)

    with pytest.raises(ValueError, match="1D"):
        apply_temperature_multi(0.7, 2.0)

    # Valid 1D categorical distribution still works cleanly.
    out = apply_temperature_multi([0.8, 0.2], 2.0)
    assert out.shape == (2,) and np.sum(out) == pytest.approx(1.0)
    assert out[0] < 0.8 and out[0] > 0.5
