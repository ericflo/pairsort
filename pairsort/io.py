"""Loading items and datasets from JSON / JSONL / CSV / text."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

from .sorter import Item

_MAX_CSV_FIELD_BYTES = min(sys.maxsize, 10 * 1024 * 1024)  # 10 MiB per cell (handles long docs safely)


def _first_present(d: dict, keys: tuple[str, ...]):
    for k in keys:
        if k in d and d[k] is not None and str(d[k]).strip() != "":
            return d.pop(k)
    return None


def _valid_raw_id(val: Any) -> str | None:
    if val is None or isinstance(val, (bool, dict, list)):
        return None
    s = str(val).strip()
    return s if s else None


def _item_from(d: dict, n: int) -> Item:
    d = dict(d)
    raw_id = d.pop("id", None)
    iid = _valid_raw_id(raw_id) or _valid_raw_id(d.get("key")) or f"item{n + 1}"

    raw_text = d.pop("text", None)
    if raw_text is not None and str(raw_text).strip() != "":
        text = str(raw_text)
    else:
        raw_title = d.pop("title", None)
        title = "" if (raw_title is None or not str(raw_title).strip()) else str(raw_title)
        body = _first_present(d, ("abstract", "body", "description", "content", "summary"))
        if title and body is not None:
            text = f"{title}\n{body}".strip()
        elif title:
            text = title
        elif body is not None:
            text = str(body)
        elif "name" in d and d["name"] is not None and str(d["name"]).strip() != "":
            text = str(d["name"])
        else:
            # Last resort: serialize remaining non-label metadata so items are never silently empty.
            rest = {k: v for k, v in d.items() if k != "labels"}
            text = json.dumps(rest, ensure_ascii=False, default=str) if rest else ""
    return Item(iid, text, meta=d)


def load_items(path) -> tuple[list[Item], dict]:
    """Load items from .json, .jsonl, .csv, .tsv, or plain text (UTF-8 / UTF-8 BOM safe)."""
    p = Path(path)
    extra: dict = {}
    suffix = p.suffix.lower()
    try:
        if suffix == ".jsonl":
            rows = []
            for lineno, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{p}:{lineno}: invalid JSONL ({exc.msg})") from exc
        elif suffix in (".csv", ".tsv"):
            delim = "\t" if suffix == ".tsv" else ","
            if csv.field_size_limit() < _MAX_CSV_FIELD_BYTES:
                csv.field_size_limit(_MAX_CSV_FIELD_BYTES)
            with p.open(newline="", encoding="utf-8-sig") as f:
                try:
                    reader = csv.DictReader(f, delimiter=delim)
                    raw_fields = list(reader.fieldnames or [])
                    # Normalize padded CSV/TSV headers (e.g. "id, text, overall") safely without collisions.
                    if raw_fields:
                        counts: dict[str, int] = {}
                        for fn in raw_fields:
                            if isinstance(fn, str) and fn.strip():
                                s = fn.strip()
                                counts[s] = counts.get(s, 0) + 1
                        reader.fieldnames = [
                            (fn.strip() if (isinstance(fn, str) and fn.strip() and counts.get(fn.strip(), 0) == 1) else fn)
                            for fn in raw_fields
                        ]
                    rows = [
                        {k: v for k, v in r.items() if k is not None}
                        for r in reader
                        if any(v is not None and str(v).strip() != "" for k, v in r.items() if k is not None)
                    ]
                except csv.Error as exc:
                    raise ValueError(f"{p}: invalid CSV/TSV ({exc})") from exc
        elif suffix == ".json":
            try:
                data = json.loads(p.read_text(encoding="utf-8-sig"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}: invalid JSON ({exc.msg})") from exc
            if isinstance(data, dict):
                if "items" in data:
                    rows = data["items"]
                    if not isinstance(rows, list):
                        raise ValueError(f"{p}: 'items' must be a JSON list, got {type(rows).__name__}")
                    extra = {k: v for k, v in data.items() if k != "items"}
                elif data and all(isinstance(v, str) for v in data.values()):
                    rows = []
                    for k, v in data.items():
                        ks = str(k).strip()
                        if not ks:
                            raise ValueError(f"{p}: JSON item mapping contains a blank item id key")
                        rows.append({"id": ks, "text": v})
                else:
                    raise ValueError(f"{p}: JSON object must contain an 'items' list or map item ids to strings")
            elif isinstance(data, list):
                rows = data
            else:
                raise ValueError(f"{p}: expected JSON array or object, got {type(data).__name__}")
        else:  # plain text: one item per non-empty line
            rows = [{"text": line.strip()} for line in p.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    except UnicodeDecodeError as exc:
        raise ValueError(f"{p}: file is not valid UTF-8 ({exc.reason})") from exc
    items = [_item_from(r, n) if isinstance(r, dict) else Item(f"item{n + 1}", str(r)) for n, r in enumerate(rows)]
    ids = [it.id for it in items]
    if len(set(ids)) != len(ids):
        seen_ids: set[str] = set()
        dups: list[str] = []
        for iid in ids:
            if iid in seen_ids and iid not in dups:
                dups.append(iid)
            seen_ids.add(iid)
        raise ValueError(f"item ids must be unique; duplicate id(s): {dups[:5]}")
    return items, extra


def _try_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str) and not val.strip():
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    import math

    return fv if math.isfinite(fv) else None


def labels_of(items: list[Item], key: str) -> Any:
    """Ground-truth label vector for ``key`` (e.g. a dimension or "overall").

    Reads from ``item.meta["labels"][key]`` first, then top-level numeric
    columns in ``item.meta[key]`` (so CSV/TSV files with ``id,text,overall`` work
    out of the box), and for ``key == "overall"`` falls back to the mean of numeric
    ``item.meta["labels"]`` values. Non-numeric or blank values become ``NaN``.
    """
    import numpy as np

    out = []
    for it in items:
        meta = it.meta if isinstance(it.meta, dict) else {}
        raw_lab = meta.get("labels")
        lab = raw_lab if isinstance(raw_lab, dict) else {}
        if key in lab:
            fv = _try_float(lab[key])
            out.append(float("nan") if fv is None else fv)
        elif key == "overall":
            fv = _try_float(meta.get("overall"))
            if fv is not None:
                out.append(fv)
            else:
                vals = [v for v in (_try_float(x) for x in lab.values()) if v is not None]
                out.append(float(np.mean(vals)) if vals else float("nan"))
        else:
            fv = _try_float(meta.get(key))
            out.append(float("nan") if fv is None else fv)
    return np.array(out, dtype=float)
