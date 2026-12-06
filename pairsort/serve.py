"""``pairsort serve`` — a tiny Jev-wire shim.

Exposes ``POST /v1/systemone`` (and ``/alpha/decisions`` — TypeSafe's System One
HTTP API, Choice / Noul / Score questions) over ANY pairsort backend — e.g. an
OpenRouter model, or a local HF checkpoint. Point the official ``typesafe-sdk``
(``TYPESAFE_BASE_URL``) or pairsort's own ``--backend jev-wire:http://127.0.0.1:8765`` at it.

Standard library only (``http.server``); meant for local use and demos.
"""

from __future__ import annotations

import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .backends.base import Choice, JudgeBackend

DEFAULT_MAX_BODY_BYTES = 10 * 1024 * 1024  # 10 MiB
_SYSTEMONE_PATHS = frozenset({"/v1/systemone", "/api/v1/systemone", "/alpha/decisions", "/api/alpha/decisions"})


def _confidence(probs: dict) -> float:
    """1 - normalized entropy: 1 for a single peak, 0 for a flat distribution."""
    n = len(probs)
    if n <= 1:
        return 1.0
    h = -sum(p * math.log(p) for p in probs.values() if p > 0)
    return max(0.0, 1.0 - h / math.log(n))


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
        qtype = q.get("type", "choice")
        if qtype == "choice":
            crit = q.get("criteria") or {}
            if isinstance(crit, list):
                crit = {str(c): None for c in crit}
            if not crit:
                errors[key] = "choice question requires non-empty criteria"
                continue
            choices[key] = Choice(q.get("instructions", ""), crit)
        elif qtype == "noul":
            crit = q.get("criteria") or {}
            choices[key] = Choice(q.get("instructions", ""), {"true": crit.get("true", "yes"), "false": crit.get("false", "no")})
        elif qtype == "score":
            levels = q.get("criteria") or []
            if not levels:
                errors[key] = "score question requires non-empty criteria levels"
                continue
            choices[key] = Choice(q.get("instructions", ""), {str(n): lv for n, lv in enumerate(levels)})
        else:
            errors[key] = f"unsupported question type {qtype!r}"

    u0 = backend.usage.as_dict()
    ans = backend.system_one(body.get("state", ""), choices) if choices else {}
    u1 = backend.usage.as_dict()

    answers = {}
    for key, probs in ans.items():
        qtype = questions[key].get("type", "choice")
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
                "choice": max(probs, key=probs.get),
                "confidence": _confidence(probs),
                "probabilities": probs,
            }
    out = {
        "model": backend.describe(),
        "answers": answers,
        "usage": {
            "input_tokens": int(u1["input_tokens"] - u0["input_tokens"]),
            "output_tokens": int(u1["output_tokens"] - u0["output_tokens"]),
            "cost": float(u1["cost_usd"] - u0["cost_usd"]),
        },
    }
    if errors:
        out["errors"] = errors
    return out


def serve(
    backend: JudgeBackend,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
) -> None:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") in ("", "/health"):
                self._send(200, {"ok": True, "backend": backend.describe()})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") not in _SYSTEMONE_PATHS:
                return self._send(404, {"error": "POST /v1/systemone"})
            raw_len = self.headers.get("Content-Length")
            try:
                length = int(raw_len) if raw_len is not None else 0
            except ValueError:
                return self._send(400, {"error": "invalid Content-Length header"})
            if length < 0:
                return self._send(400, {"error": "negative Content-Length header"})
            if length > max_body_bytes:
                return self._send(413, {"error": f"request body exceeds {max_body_bytes} bytes"})
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                return self._send(400, {"error": f"invalid JSON: {e}"})
            try:
                self._send(200, handle_systemone(backend, body))
            except ValueError as e:
                self._send(400, {"error": str(e)})
            except Exception as e:  # noqa: BLE001 — report, don't crash the server
                self._send(500, {"error": str(e)})

        def log_message(self, fmt, *args):
            pass

    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"pairsort: serving {backend.describe()} as a Jev endpoint on http://{host}:{port}/v1/systemone")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
