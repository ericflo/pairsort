"""``pairsort serve`` — zero-dependency HTTP server for Structured Decisions AND polyglot ranking.

Exposes:
* ``POST /v1/systemone`` and ``POST /alpha/decisions`` — TypeSafe's System One
  wire API (Choice / Noul / Score) over any pairsort backend.
* ``POST /v1/decisions`` — vLLM / OpenAI / LiteLLM Structured Decisions API
  (accepts both dict-shaped and list-shaped ``questions`` over ``input``/``state``).
* ``POST /v1/sort`` — full pairwise sorting for non-Python clients (JS/TS/Go/Rust).
* ``POST /v1/insert`` — O(M log K) incremental insertion into an existing SortResult JSON.
* ``POST /v1/compare`` — debiased head-to-head comparison.
* ``POST /v1/estimate`` — pre-flight pair/judgment/token estimate.
* ``GET /health`` — readiness probe.

Standard library only (``http.server``); optional ``--cors`` for browser clients.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .backends.base import BackendUnavailable, BudgetExceededError, Choice, JudgeBackend
from .sorter import _sanitize_json

DEFAULT_MAX_BODY_BYTES = 10 * 1024 * 1024  # 10 MiB
_SYSTEMONE_PATHS = frozenset({"/v1/systemone", "/api/v1/systemone", "/alpha/decisions", "/api/alpha/decisions"})
_DECISIONS_PATHS = frozenset({"/v1/decisions", "/api/v1/decisions"})


class _BodyTooLarge(Exception):
    pass


def _read_exact(rfile, length: int) -> bytes:
    """Read up to ``length`` bytes from ``rfile``, looping across short reads until EOF."""
    chunks: list[bytes] = []
    remaining = length
    while remaining > 0:
        chunk = rfile.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_request_body(rfile, headers, max_body_bytes: int) -> bytes:
    """Read HTTP body from Content-Length or Transfer-Encoding: chunked, enforcing max_body_bytes."""
    get_all = getattr(headers, "get_all", None)
    all_tes = list(get_all("Transfer-Encoding") or []) if callable(get_all) else (
        [headers["Transfer-Encoding"]] if "Transfer-Encoding" in headers and headers["Transfer-Encoding"] is not None else []
    )
    all_lens = list(get_all("Content-Length") or []) if callable(get_all) else (
        [headers["Content-Length"]] if "Content-Length" in headers and headers["Content-Length"] is not None else []
    )
    if len(all_lens) > 1:
        raise ValueError("ambiguous request: duplicate Content-Length headers")
    raw_len = all_lens[0] if all_lens else headers.get("Content-Length")
    if all_tes:
        if raw_len is not None:
            raise ValueError("ambiguous request: both Transfer-Encoding and Content-Length headers are present")
        if len(all_tes) > 1:
            raise ValueError("ambiguous request: duplicate Transfer-Encoding headers")
        raw_te = all_tes[0]
        te_tokens = [tok.strip().lower() for tok in str(raw_te).split(",") if tok.strip()]
        if te_tokens != ["chunked"]:
            raise ValueError(f"unsupported Transfer-Encoding: {raw_te!r}")
        chunks: list[bytes] = []
        total = 0
        while True:
            size_line = rfile.readline(65536)
            if not size_line:
                raise ValueError("unexpected EOF in chunked request body")
            if not size_line.endswith(b"\n"):
                raise ValueError("oversized or unterminated chunk header line")
            size_token = size_line.split(b";", 1)[0].strip()
            if not size_token or not all(b in b"0123456789abcdefABCDEF" for b in size_token):
                raise ValueError(f"invalid chunk size {size_token!r}")
            chunk_size = int(size_token, 16)
            if chunk_size == 0:
                for _ in range(64):
                    trailer = rfile.readline(65536)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                else:
                    raise ValueError("too many chunked trailer lines")
                break
            total += chunk_size
            if total > max_body_bytes:
                raise _BodyTooLarge(f"request body exceeds {max_body_bytes} bytes")
            data = _read_exact(rfile, chunk_size)
            if len(data) < chunk_size:
                raise ValueError("truncated chunk in request body")
            chunks.append(data)
            term = rfile.readline(4)
            if term not in (b"\r\n", b"\n"):
                raise ValueError("malformed chunk terminator")
        return b"".join(chunks)

    if raw_len is None:
        length = 0
    else:
        len_s = str(raw_len).strip()
        if not len_s or not len_s.isascii() or not len_s.isdigit():
            raise ValueError("invalid Content-Length header")
        length = int(len_s)
    if length > max_body_bytes:
        raise _BodyTooLarge(f"request body exceeds {max_body_bytes} bytes")
    if length == 0:
        return b""
    data = _read_exact(rfile, length)
    if len(data) < length:
        raise ValueError("truncated request body")
    return data


def _confidence(probs: dict) -> float:
    """1 - normalized entropy: 1 for a single peak, 0 for a flat distribution."""
    n = len(probs)
    if n <= 1:
        return 1.0
    h = -sum(p * math.log(p) for p in probs.values() if p > 0)
    return max(0.0, 1.0 - h / math.log(n))


def _safe_label_mass(backend: JudgeBackend) -> float | None:
    lm = getattr(backend, "mean_label_mass", None)
    if lm is None or isinstance(lm, bool):
        return None
    try:
        fv = float(lm)
    except (TypeError, ValueError):
        return None
    return round(fv, 6) if math.isfinite(fv) else None


def _parse_choice_criteria(raw_crit, *, empty_msg: str) -> tuple[dict | None, str | None]:
    if isinstance(raw_crit, list):
        if not raw_crit:
            return None, empty_msg
        out: dict[str, None] = {}
        for item in raw_crit:
            if item is None or isinstance(item, (bool, dict, list)):
                return None, "choice question criteria list items must be non-empty strings or numbers"
            label = str(item)
            if not label.strip():
                return None, "choice question criteria list items must be non-empty strings or numbers"
            if label in out:
                return None, f"choice question criteria contains duplicate option {label!r}"
            out[label] = None
        return out, None
    if isinstance(raw_crit, dict) and raw_crit:
        return raw_crit, None
    return None, empty_msg


def _parse_instructions(q: dict) -> tuple[str | None, str | None]:
    raw_instr = q.get("instructions")
    if raw_instr is None:
        return "", None
    if not isinstance(raw_instr, str):
        return None, f"question 'instructions' must be a string, got {type(raw_instr).__name__}"
    return raw_instr, None


def handle_systemone(backend: JudgeBackend, body: dict) -> dict:
    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    questions = body.get("questions") or {}
    if not isinstance(questions, dict):
        raise ValueError("'questions' must be a JSON object")
    choices, errors = {}, {}
    for key, q in questions.items():
        if not isinstance(q, dict):
            errors[key] = "question must be a JSON object"
            continue
        instr, instr_err = _parse_instructions(q)
        if instr_err is not None:
            errors[key] = instr_err
            continue
        assert instr is not None
        qtype = str(q.get("type") or "choice").strip().lower()
        if qtype == "choice":
            crit, crit_err = _parse_choice_criteria(
                q.get("criteria"), empty_msg="choice question requires non-empty criteria"
            )
            if crit_err is not None or crit is None:
                errors[key] = crit_err or "choice question requires non-empty criteria"
                continue
            choices[key] = Choice(instr, crit)
        elif qtype == "noul":
            crit = q.get("criteria") if isinstance(q.get("criteria"), dict) else {}
            choices[key] = Choice(instr, {"true": crit.get("true", "yes"), "false": crit.get("false", "no")})
        elif qtype == "score":
            levels = q.get("criteria")
            if not isinstance(levels, list) or not levels:
                errors[key] = "score question requires a non-empty list of criteria levels"
                continue
            choices[key] = Choice(instr, {str(n): lv for n, lv in enumerate(levels)})
        else:
            errors[key] = f"unsupported question type {qtype!r}"

    active_backend = _capped_backend(backend, body)
    state = "" if body.get("state") is None else body.get("state")
    u0 = active_backend.usage.as_dict()
    ans = active_backend.system_one(state, choices) if choices else {}
    u1 = active_backend.usage.as_dict()

    answers = {}
    for key, probs in ans.items():
        qtype = str(questions[key].get("type") or "choice").strip().lower()
        if qtype == "noul":
            answers[key] = {"type": "noul", "noul": probs["true"]}
        elif qtype == "score":
            n = len(probs)
            val = sum(int(k) * p for k, p in probs.items()) / max(n - 1, 1)
            answers[key] = {
                "type": "score",
                "score": val,
                "confidence": _confidence(probs),
                "probabilities": [probs[str(i)] for i in range(n)],
            }
        else:
            answers[key] = {
                "type": "choice",
                "choice": max(probs, key=probs.__getitem__),
                "confidence": _confidence(probs),
                "probabilities": probs,
            }
    out = {
        "model": backend.describe(),
        "answers": answers,
        "usage": {
            "input_tokens": max(0, int(u1["input_tokens"] - u0["input_tokens"])),
            "output_tokens": max(0, int(u1["output_tokens"] - u0["output_tokens"])),
            "cost": max(0.0, float(u1["cost_usd"] - u0["cost_usd"])),
        },
    }
    lm_val = _safe_label_mass(backend)
    if lm_val is not None:
        out["diagnostics"] = {"label_mass": lm_val}
    if errors:
        out["errors"] = errors
    return out


def handle_decisions(backend: JudgeBackend, body: dict) -> dict:
    """Handle ``POST /v1/decisions`` (vLLM / OpenAI / LiteLLM Structured Decisions API)."""
    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    raw_state = body["input"] if body.get("input") is not None else body.get("state", "")
    state = "" if raw_state is None else raw_state
    raw_questions = body.get("questions")
    if raw_questions is None:
        raw_questions = {}

    is_list = isinstance(raw_questions, list)
    if is_list:
        q_items: list[tuple[str, dict]] = []
        seen_names: set[str] = set()
        for idx, entry in enumerate(raw_questions):
            if not isinstance(entry, dict):
                raise ValueError(f"questions[{idx}] must be a JSON object")
            raw_qname = None
            for id_key in ("name", "question_id", "key", "id"):
                val = entry.get(id_key)
                if val is not None and not isinstance(val, bool) and str(val).strip():
                    raw_qname = str(val)
                    break
            qname = raw_qname if raw_qname is not None else f"q{idx}"
            if qname in seen_names:
                raise ValueError(f"duplicate question name {qname!r} in 'questions'")
            seen_names.add(qname)
            q_items.append((qname, entry))
    elif isinstance(raw_questions, dict):
        q_items = [(str(k), v) for k, v in raw_questions.items()]
    else:
        raise ValueError("'questions' must be a JSON object or array")

    choices: dict[str, Choice] = {}
    q_meta: dict[str, tuple[str, list[str] | None]] = {}
    errors: dict[str, str] = {}
    for key, q in q_items:
        if not isinstance(q, dict):
            errors[key] = "question must be a JSON object"
            continue
        instr, instr_err = _parse_instructions(q)
        if instr_err is not None:
            errors[key] = instr_err
            continue
        assert instr is not None
        qtype = str(q.get("type") or "choice").strip().lower()
        if qtype == "choice":
            raw_crit = q.get("criteria") if q.get("criteria") is not None else (
                q.get("choices") if q.get("choices") is not None else q.get("options")
            )
            crit, crit_err = _parse_choice_criteria(
                raw_crit, empty_msg="choice question requires non-empty criteria or choices"
            )
            if crit_err is not None or crit is None:
                errors[key] = crit_err or "choice question requires non-empty criteria or choices"
                continue
            choices[key] = Choice(instr, crit)
            q_meta[key] = ("choice", None)
        elif qtype in ("noul", "predicate"):
            crit = q.get("criteria") if isinstance(q.get("criteria"), dict) else {}
            choices[key] = Choice(instr, {"true": crit.get("true", "yes"), "false": crit.get("false", "no")})
            q_meta[key] = (qtype, None)
        elif qtype == "score":
            raw_criteria = q.get("criteria")
            if "criteria" in q and raw_criteria is not None:
                if not isinstance(raw_criteria, list) or not raw_criteria:
                    errors[key] = "score question 'criteria' must be a non-empty list of rubric levels"
                    continue
                choices[key] = Choice(instr, {str(n): lv for n, lv in enumerate(raw_criteria)})
                q_meta[key] = ("score", [str(lv) for lv in raw_criteria])
            else:
                # Continuous min/max score rubric (OpenAI/LiteLLM format) -> 5-level ordinal grid
                raw_lo = 0.0 if q.get("min") is None else q.get("min")
                raw_hi = 1.0 if q.get("max") is None else q.get("max")
                if isinstance(raw_lo, bool) or isinstance(raw_hi, bool):
                    errors[key] = "score question 'min' and 'max' must be numeric"
                    continue
                try:
                    lo = float(raw_lo)
                    hi = float(raw_hi)
                except (TypeError, ValueError):
                    errors[key] = "score question 'min' and 'max' must be numeric"
                    continue
                if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                    errors[key] = f"score question requires finite min < max, got min={lo!r}, max={hi!r}"
                    continue
                grid = [f"{lo + (hi - lo) * i / 4.0:.12g}" for i in range(5)]
                choices[key] = Choice(instr, {str(n): lv for n, lv in enumerate(grid)})
                q_meta[key] = ("score_range", grid)
        else:
            errors[key] = f"unsupported question type {qtype!r}"

    active_backend = _capped_backend(backend, body)
    u0 = active_backend.usage.as_dict()
    ans = active_backend.system_one(state, choices) if choices else {}
    u1 = active_backend.usage.as_dict()

    results_map: dict[str, dict] = {}
    answers_list: list[dict] = []
    for key, probs in ans.items():
        qtype, legend = q_meta[key]
        if qtype in ("noul", "predicate"):
            p_true = float(probs["true"])
            entry = {
                "type": qtype,
                "noul": p_true,
                "probability": p_true,
                "probabilities": {"true": p_true, "false": float(probs["false"])},
                "confidence": _confidence(probs),
            }
        elif qtype == "score":
            n = len(probs)
            exp_idx = sum(int(k) * p for k, p in probs.items())
            entry = {
                "type": "score",
                "score": round(exp_idx, 6),
                "legend": legend,
                "probabilities": {str(i): float(probs[str(i)]) for i in range(n)},
                "confidence": _confidence(probs),
            }
        elif qtype == "score_range":
            n = len(probs)
            vals = [float(x) for x in (legend or ["0", "1"])]
            val = sum(vals[int(k)] * p for k, p in probs.items())
            entry = {
                "type": "score",
                "value": float(val),
                "score": float(val),
                "probabilities": {str(i): float(probs[str(i)]) for i in range(n)},
                "confidence": _confidence(probs),
            }
        else:
            best_opt = max(probs, key=probs.__getitem__)
            entry = {
                "type": "choice",
                "choice": best_opt,
                "selected": best_opt,
                "confidence": _confidence(probs),
                "probabilities": probs,
            }
        results_map[key] = entry
        if is_list:
            answers_list.append({"name": key, **entry})

    in_tok = max(0, int(u1["input_tokens"] - u0["input_tokens"]))
    out_tok = max(0, int(u1["output_tokens"] - u0["output_tokens"]))
    out: dict = {
        "id": f"dec-{uuid.uuid4().hex[:12]}",
        "object": "decision.completion",
        "created": int(time.time()),
        "model": backend.describe(),
        "results": results_map,
        "answers": answers_list if is_list else results_map,
        "usage": {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "cost": max(0.0, float(u1["cost_usd"] - u0["cost_usd"])),
        },
    }
    lm_val = _safe_label_mass(backend)
    if lm_val is not None:
        out["diagnostics"] = {"label_mass": lm_val}
    if errors:
        out["errors"] = errors
    return out


def _per_request_caps(backend: JudgeBackend, body: dict) -> tuple[float | None, int | None]:
    from .tools import _effective_max_cost, _effective_max_requests

    max_cost = _effective_max_cost(body.get("max_cost_usd"), backend.max_cost_usd)
    max_req = _effective_max_requests(body.get("max_requests"), backend.max_requests)
    return max_cost, max_req


def _capped_backend(backend: JudgeBackend, body: dict) -> JudgeBackend:
    """Wrap ``backend`` in a non-mutating :class:`BudgetedJudge` when per-request caps are supplied."""
    max_cost, max_req = _per_request_caps(backend, body)
    if (body.get("max_cost_usd") is not None or body.get("max_requests") is not None) and (
        max_cost is not None or max_req is not None
    ):
        from .backends.base import BudgetedJudge

        return BudgetedJudge(backend, max_cost_usd=max_cost, max_requests=max_req)
    return backend


def handle_sort(backend: JudgeBackend, body: dict) -> dict:
    """Handle ``POST /v1/sort`` using the server's configured backend."""
    from .api import sort
    from .tools import _normalize_questions_arg

    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    items = body.get("items")
    questions = body.get("questions") if body.get("questions") is not None else body.get("by")
    if not isinstance(items, (list, dict)) or not items or questions is None:
        raise ValueError("'items' (non-empty JSON array or object) and 'questions' (or 'by') are required")
    max_cost, max_req = _per_request_caps(backend, body)
    compact = body.get("compact")
    if compact is not None and not isinstance(compact, bool):
        raise ValueError(f"'compact' must be a boolean, got {compact!r}")
    if body.get("objective") is not None and not isinstance(body["objective"], str):
        raise ValueError(f"'objective' must be a string, got {type(body['objective']).__name__}")
    extra_kw = {}
    for opt in (
        "objective",
        "budget",
        "max_pairs",
        "pair_strategy",
        "coupling",
        "fusion",
        "norm",
        "focus_top_k",
        "stop_confidence",
        "both_orders",
        "tau",
        "delta",
        "seed",
    ):
        if opt in body and body[opt] is not None:
            extra_kw[opt] = body[opt]
    res = sort(
        items,
        _normalize_questions_arg(questions),
        judge=backend,
        max_cost_usd=max_cost,
        max_requests=max_req,
        **extra_kw,
    )
    return res.to_dict(compact=compact)


def handle_insert(backend: JudgeBackend, body: dict) -> dict:
    """Handle ``POST /v1/insert`` (incremental insertion into a serialized SortResult)."""
    from .api import insert
    from .sorter import SortResult
    from .tools import _normalize_questions_arg

    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    raw_res = body.get("result")
    new_items = body.get("new_items")
    questions = body.get("questions") if body.get("questions") is not None else body.get("by")
    if not isinstance(raw_res, dict) or not isinstance(new_items, (list, dict)) or not new_items:
        raise ValueError("'result' (SortResult dict) and 'new_items' (non-empty JSON array or object) are required")
    max_cost, max_req = _per_request_caps(backend, body)
    compact = body.get("compact")
    if compact is not None and not isinstance(compact, bool):
        raise ValueError(f"'compact' must be a boolean, got {compact!r}")
    if body.get("objective") is not None and not isinstance(body["objective"], str):
        raise ValueError(f"'objective' must be a string, got {type(body['objective']).__name__}")
    existing = SortResult.from_dict(raw_res)
    extra_kw = {}
    for opt in (
        "objective",
        "pairs_per_item",
        "focus_top_k",
        "stop_confidence",
        "coupling",
        "fusion",
        "norm",
        "both_orders",
        "tau",
        "delta",
        "seed",
    ):
        if opt in body and body[opt] is not None:
            extra_kw[opt] = body[opt]
    norm_q = _normalize_questions_arg(questions) if questions is not None else None
    updated = insert(
        existing,
        new_items,
        norm_q,
        judge=backend,
        max_cost_usd=max_cost,
        max_requests=max_req,
        **extra_kw,
    )
    return updated.to_dict(compact=compact)


def handle_compare(backend: JudgeBackend, body: dict) -> dict:
    """Handle ``POST /v1/compare`` using the server's configured backend."""
    from .api import compare

    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    if body.get("a") is None or body.get("b") is None:
        raise ValueError("'a' and 'b' are required")
    if isinstance(body["a"], bool) or isinstance(body["b"], bool):
        raise ValueError("'a' and 'b' must be candidate items, not booleans")
    raw_q = body.get("question")
    if raw_q is not None and not isinstance(raw_q, str):
        raise ValueError(f"'question' must be a string, got {type(raw_q).__name__}")
    raw_obj = body.get("objective")
    if raw_obj is not None and not isinstance(raw_obj, str):
        raise ValueError(f"'objective' must be a string, got {type(raw_obj).__name__}")
    max_cost, max_req = _per_request_caps(backend, body)
    q = raw_q.strip() if (raw_q is not None and raw_q.strip()) else "Which is better?"
    p = compare(
        body["a"],
        body["b"],
        q,
        judge=backend,
        objective=raw_obj or "",
        max_cost_usd=max_cost,
        max_requests=max_req,
    )
    verdict = "a" if p > 0.5 else ("b" if p < 0.5 else "tie")
    return {"question": q, "p_a_better": p, "p_b_better": 1.0 - p, "verdict": verdict}


def handle_estimate(body: dict) -> dict:
    """Handle ``POST /v1/estimate`` (offline pre-flight pair/token estimator)."""
    from .api import estimate

    if not isinstance(body, dict) or body.get("n_items") is None:
        raise ValueError("'n_items' is required")

    def _req_int(val, key: str) -> int:
        if val is None or isinstance(val, (bool, float)):
            raise ValueError(f"{key!r} must be an integer, got {val!r}")
        try:
            return int(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key!r} must be an integer, got {val!r}") from exc

    n_items_i = _req_int(body["n_items"], "n_items")
    n_dims_i = _req_int(1 if body.get("n_dims") is None else body["n_dims"], "n_dims")
    max_pairs_i = _req_int(body["max_pairs"], "max_pairs") if body.get("max_pairs") is not None else None
    avg_chars_i = _req_int(300 if body.get("avg_item_chars") is None else body["avg_item_chars"], "avg_item_chars")
    ctx_chars_i = _req_int(0 if body.get("context_chars") is None else body["context_chars"], "context_chars")
    for key in ("input_usd_per_1m", "output_usd_per_1m"):
        if isinstance(body.get(key), bool):
            raise ValueError(f"{key!r} must be numeric, got {body[key]!r}")
    raw_bo = True if body.get("both_orders") is None else body["both_orders"]
    if not isinstance(raw_bo, bool):
        raise ValueError(f"'both_orders' must be a boolean, got {raw_bo!r}")
    raw_strat = "auto" if body.get("pair_strategy") is None else body["pair_strategy"]
    if not isinstance(raw_strat, str):
        raise ValueError(f"'pair_strategy' must be a string, got {raw_strat!r}")
    return estimate(
        n_items_i,
        n_dims_i,
        pair_strategy=raw_strat,
        max_pairs=max_pairs_i,
        both_orders=raw_bo,
        model=body.get("model"),
        avg_item_chars=avg_chars_i,
        context_chars=ctx_chars_i,
        input_usd_per_1m=body.get("input_usd_per_1m"),
        output_usd_per_1m=body.get("output_usd_per_1m"),
    )


def serve(
    backend: JudgeBackend,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    cors: bool = False,
) -> None:
    if not isinstance(backend, JudgeBackend):
        raise TypeError(f"backend must be a JudgeBackend, got {type(backend).__name__}")
    if not isinstance(host, str) or not host.strip():
        raise ValueError(f"host must be a non-empty string, got {host!r}")
    host = host.strip()
    if not isinstance(cors, bool):
        raise ValueError(f"cors must be a boolean, got {cors!r}")
    if port is None or isinstance(port, (bool, float)):
        raise ValueError(f"port must be an integer in [0, 65535], got {port!r}")
    try:
        port = int(port)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"port must be an integer in [0, 65535], got {port!r}") from exc
    if not (0 <= port <= 65535):
        raise ValueError(f"port must be an integer in [0, 65535], got {port!r}")
    if max_body_bytes is None or isinstance(max_body_bytes, (bool, float)):
        raise ValueError(f"max_body_bytes must be an integer >= 1, got {max_body_bytes!r}")
    try:
        max_body_bytes = int(max_body_bytes)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"max_body_bytes must be an integer >= 1, got {max_body_bytes!r}") from exc
    if max_body_bytes < 1:
        raise ValueError(f"max_body_bytes must be an integer >= 1, got {max_body_bytes!r}")
    class Handler(BaseHTTPRequestHandler):
        timeout = 60

        def _cors_headers(self) -> None:
            if cors:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _send(self, code: int, obj: dict) -> None:
            data = json.dumps(_sanitize_json(obj), allow_nan=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self._cors_headers()
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_OPTIONS(self):  # noqa: N802
            if not cors:
                return self._send(405, {"error": "method not allowed"})
            try:
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self._cors_headers()
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):  # noqa: N802
            path = urlsplit(self.path).path.rstrip("/")
            if path in ("", "/health"):
                self._send(
                    200,
                    {
                        "ok": True,
                        "backend": backend.describe(),
                        "endpoints": [
                            "/v1/models",
                            "/v1/systemone",
                            "/v1/decisions",
                            "/alpha/decisions",
                            "/v1/sort",
                            "/v1/insert",
                            "/v1/compare",
                            "/v1/estimate",
                        ],
                    },
                )
            elif path == "/v1/models":
                self._send(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": backend.describe(),
                                "object": "model",
                                "owned_by": "pairsort",
                            }
                        ],
                    },
                )
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            path = urlsplit(self.path).path.rstrip("/")
            valid_paths = ("/v1/sort", "/v1/insert", "/v1/compare", "/v1/estimate")
            if path not in _SYSTEMONE_PATHS and path not in _DECISIONS_PATHS and path not in valid_paths:
                return self._send(404, {"error": "POST /v1/systemone, /v1/decisions, /v1/sort, /v1/insert, /v1/compare, or /v1/estimate"})
            try:
                raw_body = _read_request_body(self.rfile, self.headers, max_body_bytes)
            except _BodyTooLarge as e:
                return self._send(413, {"error": str(e)})
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            try:
                body = json.loads(raw_body.decode("utf-8-sig"))
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                return self._send(400, {"error": f"invalid JSON: {e}"})
            try:
                if path in _SYSTEMONE_PATHS:
                    self._send(200, handle_systemone(backend, body))
                elif path in _DECISIONS_PATHS:
                    self._send(200, handle_decisions(backend, body))
                elif path == "/v1/sort":
                    self._send(200, handle_sort(backend, body))
                elif path == "/v1/insert":
                    self._send(200, handle_insert(backend, body))
                elif path == "/v1/compare":
                    self._send(200, handle_compare(backend, body))
                else:
                    self._send(200, handle_estimate(body))
            except (ValueError, TypeError, KeyError) as e:
                self._send(400, {"error": str(e)})
            except BackendUnavailable as e:
                self._send(503, {"error": str(e)})
            except BudgetExceededError as e:
                payload = {"error": str(e), "budget_exceeded": True}
                if e.partial_result is not None:
                    req_compact = body.get("compact") if isinstance(body, dict) and isinstance(body.get("compact"), bool) else None
                    payload["partial"] = True
                    payload["result"] = e.partial_result.to_dict(compact=req_compact)
                self._send(402, payload)
            except Exception as e:  # noqa: BLE001 — report, don't crash the server
                self._send(500, {"error": str(e)})

        def log_message(self, fmt, *args):
            pass

    httpd = ThreadingHTTPServer((host, port), Handler)
    bound_port = httpd.server_address[1]
    print(
        f"pairsort: serving {backend.describe()} on http://{host}:{bound_port} "
        f"(/v1/models, /v1/systemone, /v1/decisions, /v1/sort, /v1/insert, /v1/compare, /v1/estimate)"
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
