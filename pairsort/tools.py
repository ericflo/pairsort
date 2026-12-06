"""Agent tool schemas & dispatcher for OpenAI, Anthropic, Gemini, and MCP.

Zero extra dependencies. Drop pairsort straight into any agent loop:

    from pairsort.tools import openai_tools, anthropic_tools, gemini_tools, dispatch_tool

    # OpenAI / LangGraph / PydanticAI / OpenAI Agents SDK:
    tools = openai_tools()
    # Anthropic Messages API:
    tools = anthropic_tools()
    # Execute a tool call from the model:
    output = dispatch_tool(call.name, call.arguments)
"""

from __future__ import annotations

import copy
import json
import math
import os
from typing import Any

from .api import _is_dim_spec_dict, acompare, asort, compare, estimate, resolve_default_judge, sort
from .backends import (
    PROVIDER_PRESETS,
    AnthropicJudge,
    CloudflareClefJudge,
    FastinoJudge,
    GeminiJudge,
    OpenAIDecisionsJudge,
    OpenRouterJevJudge,
    TypeSafeJevJudge,
)

_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "pairsort_sort",
        "description": (
            "Rank a list of candidate items using calibrated pairwise comparisons (PKPD / Bradley-Terry). "
            "Each pair is judged in both orders to cancel position bias, and multiple questions can be "
            "blended with optional weights. Prefer this over asking an LLM to assign raw 1-10 scores."
        ),
        "annotations": {
            "title": "Pairwise Sort",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "description": "Candidate items to rank (strings, or objects with id/text or title/body).",
                    "items": {},
                    "minItems": 1,
                },
                "questions": {
                    "description": (
                        "One pairwise question string (e.g. 'Which is clearer?'), a list of question strings, "
                        "or a mapping of {name: question} or {name: [question, weight]} (negative weights penalize a criterion, e.g. cost/latency)."
                    ),
                },
                "objective": {
                    "type": "string",
                    "description": "Optional shared task context every judgment sees.",
                },
                "judge": {
                    "type": "string",
                    "description": (
                        "Optional judge backend spec: omit or 'auto' (PAIRSORT_JUDGE / OpenRouter Jev / any configured key), "
                        "'openrouter' (Jev), 'fastino' (GLiDE), 'cloudflare' (Clef), 'vllm' (native /v1/systemone & /v1/decisions), "
                        "'openai-decisions', 'openai', 'anthropic', 'gemini', 'groq', 'ollama:MODEL', 'llm:MODEL', or 'jury:A+B'."
                    ),
                },
                "budget": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Maximum unique pairs to compare (defaults to all pairs for K<=12, else ~K log2 K).",
                },
                "focus_top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Focus active comparison budget on identifying and ordering the top K items.",
                },
                "stop_confidence": {
                    "type": "number",
                    "exclusiveMinimum": 0.5,
                    "exclusiveMaximum": 1.0,
                    "description": "Optional Bayesian separation confidence in (0.5, 1) for statistical early stopping (e.g. 0.95).",
                },
                "top": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Limit returned ranking rows to the best N items.",
                },
                "max_cost_usd": {
                    "type": "number",
                    "minimum": 0.0,
                    "description": "Optional hard spend cap in USD (aborts before exceeding).",
                },
                "max_requests": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional hard judge request cap (0 = cache-only replay; aborts before exceeding).",
                },
                "coupling": {
                    "type": "string",
                    "enum": ["auto", "pkpd", "bt", "wlw"],
                    "description": "Coupling algorithm (default: 'auto').",
                },
                "both_orders": {
                    "type": "boolean",
                    "description": "Ask each pair in both orders to cancel position bias (default: true).",
                },
            },
            "required": ["items", "questions"],
        },
    },
    {
        "name": "pairsort_compare",
        "description": (
            "Compare two candidates head-to-head on a pairwise question in both orders to cancel position bias. "
            "Returns the calibrated probability P(a is better than b)."
        ),
        "annotations": {
            "title": "Pairwise Compare",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "a": {"type": "string", "description": "First candidate item."},
                "b": {"type": "string", "description": "Second candidate item."},
                "question": {"type": "string", "description": "Pairwise comparison question (default: 'Which is better?')."},
                "objective": {"type": "string", "description": "Optional shared context."},
                "judge": {"type": "string", "description": "Optional judge backend spec."},
                "max_cost_usd": {"type": "number", "minimum": 0.0, "description": "Optional hard spend cap in USD."},
                "max_requests": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional hard judge request cap (0 = cache-only replay).",
                },
            },
            "required": ["a", "b"],
        },
    },
    {
        "name": "pairsort_estimate",
        "description": (
            "Pre-flight estimate of maximum pairs, judgments, and approximate token usage for a sort run "
            "before making any network calls."
        ),
        "annotations": {
            "title": "Estimate Pairwise Budget",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "n_items": {"type": "integer", "minimum": 1, "description": "Number of items to rank."},
                "n_dims": {"type": "integer", "minimum": 1, "description": "Number of questions/dimensions (default: 1)."},
                "pair_strategy": {
                    "type": "string",
                    "enum": ["auto", "round_robin", "random", "swiss", "active", "referee"],
                },
                "max_pairs": {"type": "integer", "minimum": 1},
                "both_orders": {"type": "boolean"},
                "model": {"type": "string", "description": "Optional model id (controls shared-state batching assumption; default: Jev)."},
                "avg_item_chars": {"type": "integer", "minimum": 1},
                "context_chars": {"type": "integer", "minimum": 0},
                "input_usd_per_1m": {"type": "number", "minimum": 0.0},
                "output_usd_per_1m": {"type": "number", "minimum": 0.0},
            },
            "required": ["n_items"],
        },
    },
    {
        "name": "pairsort_backends",
        "description": "Inspect which AI judge backends (Jev, Fastino GLiDE, Cloudflare Clef, OpenAI, Anthropic, Gemini, local vLLM/Ollama, etc.) are configured and ready in this environment.",
        "annotations": {
            "title": "List Configured Backends",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def tool_schemas() -> list[dict[str, Any]]:
    """Canonical MCP-compatible tool descriptors (``name``, ``description``, ``inputSchema``)."""
    return copy.deepcopy(_TOOL_SPECS)


def openai_tools() -> list[dict[str, Any]]:
    """Tool list formatted for OpenAI Chat Completions / Responses / Agents SDK."""
    return [
        {
            "type": "function",
            "function": {
                "name": s["name"],
                "description": s["description"],
                "parameters": copy.deepcopy(s["inputSchema"]),
            },
        }
        for s in _TOOL_SPECS
    ]


def anthropic_tools() -> list[dict[str, Any]]:
    """Tool list formatted for Anthropic Messages API / Claude Agent SDK."""
    return [
        {
            "name": s["name"],
            "description": s["description"],
            "input_schema": copy.deepcopy(s["inputSchema"]),
        }
        for s in _TOOL_SPECS
    ]


def _to_gemini_schema(node: Any) -> Any:
    """Convert JSON Schema draft-07 constructs into Google Gemini's OpenAPI 3.0 subset."""
    if not isinstance(node, dict):
        return copy.deepcopy(node)
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k == "exclusiveMinimum":
            out["minimum"] = v
        elif k == "exclusiveMaximum":
            out["maximum"] = v
        elif k == "properties" and isinstance(v, dict):
            out["properties"] = {pk: _to_gemini_schema(pv) for pk, pv in v.items()}
        elif k == "items" and isinstance(v, dict):
            child = _to_gemini_schema(v)
            if "type" not in child:
                child["type"] = "string"
            out["items"] = child
        else:
            out[k] = _to_gemini_schema(v) if isinstance(v, dict) else copy.deepcopy(v)
    # Gemini FunctionDeclaration requires an explicit 'type' on parameter schemas.
    if "type" not in out and ("description" in out or "properties" in out):
        out["type"] = "object" if "properties" in out else "string"
    return out


def gemini_tools() -> list[dict[str, Any]]:
    """Function declarations formatted for Google Gemini API (OpenAPI 3.0 subset)."""
    return [
        {
            "name": s["name"],
            "description": s["description"],
            "parameters": _to_gemini_schema(s["inputSchema"]),
        }
        for s in _TOOL_SPECS
    ]


def _parse_args(arguments: dict[str, Any] | str | None) -> dict[str, Any]:
    if arguments is None:
        return {}
    if isinstance(arguments, str):
        cleaned = arguments.lstrip("\ufeff").strip()
        parsed = json.loads(cleaned) if cleaned else {}
        if not isinstance(parsed, dict):
            raise ValueError("tool arguments JSON must be an object")
        return parsed
    if isinstance(arguments, dict):
        return arguments
    raise TypeError(f"expected dict or JSON string arguments, got {type(arguments).__name__}")


def _normalize_questions_arg(q):
    # JSON arrays of [question, weight] inside a dict become (question, weight) tuples for as_dimensions.
    if isinstance(q, dict) and not _is_dim_spec_dict(q):
        out = {}
        for k, v in q.items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], (int, float)) and not isinstance(v[1], bool):
                out[k] = (v[0], float(v[1]))
            else:
                out[k] = v
        return out
    return q


def _backends_snapshot() -> dict[str, Any]:
    def _probe(factory, **meta: Any) -> dict[str, Any]:
        try:
            inst = factory()
            try:
                ready = bool(inst.available())
            finally:
                inst.close()
            return {"ready": ready, **meta}
        except ValueError as exc:
            return {"ready": False, "error": str(exc), **meta}

    providers: dict[str, dict[str, Any]] = {
        "openrouter": _probe(OpenRouterJevJudge, kind="jev"),
        "fastino": _probe(FastinoJudge, kind="jev-glide"),
        "cloudflare": _probe(CloudflareClefJudge, kind="jev-clef", default_model=CloudflareClefJudge.DEFAULT_MODEL),
        "openai-decisions": _probe(OpenAIDecisionsJudge, kind="decisions", default_model=OpenAIDecisionsJudge.DEFAULT_MODEL),
        "typesafe": _probe(TypeSafeJevJudge, kind="jev"),
        "anthropic": _probe(AnthropicJudge, default_model=AnthropicJudge.DEFAULT_MODEL),
        "gemini": _probe(GeminiJudge, default_model=GeminiJudge.DEFAULT_MODEL),
    }
    for key, p in PROVIDER_PRESETS.items():
        ready = p.is_local or bool(p.env_key and (os.environ.get(p.env_key) or "").strip())
        providers[key] = {"ready": ready, "local": p.is_local, "default_model": p.default_model}
    default_spec, default_src = resolve_default_judge()
    return {
        "default_judge": default_spec,
        "default_judge_source": default_src,
        "ready": [k for k, v in providers.items() if v["ready"]],
        "providers": providers,
    }


def _effective_max_cost(arg_val: Any, default_cap: float | None) -> float | None:
    """Enforce monotonic cost caps: caller args can tighten ``default_cap``, never bypass or raise it."""
    cap: float | None = None
    if default_cap is not None:
        if isinstance(default_cap, bool):
            raise ValueError(f"default_max_cost_usd must be >= 0 and finite, got {default_cap!r}")
        try:
            dc = float(default_cap)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"default_max_cost_usd must be >= 0 and finite, got {default_cap!r}") from exc
        if not math.isfinite(dc) or dc < 0.0:
            raise ValueError(f"default_max_cost_usd must be >= 0 and finite, got {default_cap!r}")
        cap = dc
    if arg_val is not None:
        if isinstance(arg_val, bool):
            raise ValueError(f"max_cost_usd must be >= 0 and finite, got {arg_val!r}")
        try:
            ac = float(arg_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"max_cost_usd must be >= 0 and finite, got {arg_val!r}") from exc
        if not math.isfinite(ac) or ac < 0.0:
            raise ValueError(f"max_cost_usd must be >= 0 and finite, got {arg_val!r}")
        cap = ac if cap is None else min(ac, cap)
    return cap


def _effective_max_requests(arg_val: Any, default_cap: int | None) -> int | None:
    """Enforce monotonic request caps: caller args can tighten ``default_cap``, never bypass or raise it."""
    cap: int | None = None
    if default_cap is not None:
        if isinstance(default_cap, (bool, float)):
            raise ValueError(f"default_max_requests must be an integer >= 0, got {default_cap!r}")
        try:
            dc = int(default_cap)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"default_max_requests must be an integer >= 0, got {default_cap!r}") from exc
        if dc < 0:
            raise ValueError(f"default_max_requests must be an integer >= 0, got {default_cap!r}")
        cap = dc
    if arg_val is not None:
        if isinstance(arg_val, (bool, float)):
            raise ValueError(f"max_requests must be an integer >= 0, got {arg_val!r}")
        try:
            ac = int(arg_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"max_requests must be an integer >= 0, got {arg_val!r}") from exc
        if ac < 0:
            raise ValueError(f"max_requests must be an integer >= 0, got {arg_val!r}")
        cap = ac if cap is None else min(ac, cap)
    return cap


def _reject_bool_int(val: Any, name: str) -> int:
    if val is None or isinstance(val, (bool, float)):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    try:
        return int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {val!r}") from exc


def _opt(args: dict[str, Any], key: str, default: Any) -> Any:
    """Read optional tool parameter treating explicit JSON ``null`` identically to omitted."""
    val = args.get(key)
    return default if val is None else val


_SAFE_TOOL_JUDGE_KINDS = frozenset({
    "auto",
    "openrouter",
    "jev-openrouter",
    "openrouter-jev",
    "llm",
    "generic-llm",
    "openrouter-llm",
    "typesafe",
    "jev",
    "fastino",
    "glide",
    "cloudflare",
    "cloudflare-clef",
    "clef",
    "clef-omni",
    "clef-flash",
    "openai-decisions",
    "openai_decisions",
    "vllm",
    "vllm-systemone",
    "vllm-decisions",
    "vllm-chat",
    "litellm-decisions",
    "litellm_decisions",
    "anthropic",
    "claude",
    "gemini",
    "google",
    "grok",
    "huggingface",
    "hf-inference",
    "jury",
}) | frozenset(PROVIDER_PRESETS.keys())


_MAX_TOOL_JURY_MEMBERS = 16


def _validate_tool_judge_spec(spec: str, *, _in_jury: bool = False) -> str:
    """Block SSRF URLs, path/query injection, control chars, nested/oversized juries, and local code-loading specs from untrusted tool arguments."""
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in spec):
        raise ValueError("tool argument 'judge' must not contain control characters")
    s = spec.strip()
    if "://" in s:
        raise ValueError(
            f"tool argument judge={spec!r} is not allowed: custom URLs must be configured via "
            "default_judge / PAIRSORT_JUDGE rather than untrusted tool arguments"
        )
    if any(bad in s for bad in ("..", "?", "#", "\\", "%")):
        raise ValueError(
            f"tool argument judge={spec!r} contains disallowed path/query characters"
        )
    kind, _, arg = s.partition(":")
    kind_low = kind.strip().lower()
    if kind_low not in _SAFE_TOOL_JUDGE_KINDS:
        raise ValueError(
            f"tool argument judge={spec!r} is not allowed: local/custom backend {kind_low!r} must be "
            "configured via default_judge / PAIRSORT_JUDGE rather than untrusted tool arguments"
        )
    if _in_jury and kind_low in ("jury", "auto"):
        raise ValueError(f"tool argument judge={spec!r} is not allowed inside a jury")
    if kind_low == "jury":
        parts = [p.strip() for p in arg.split("+") if p.strip()]
        if not parts:
            raise ValueError("jury judge spec requires '+'-separated member specs")
        if len(parts) > _MAX_TOOL_JURY_MEMBERS:
            raise ValueError(f"jury judge spec exceeds maximum {_MAX_TOOL_JURY_MEMBERS} members")
        for part in parts:
            _validate_tool_judge_spec(part, _in_jury=True)
    return s


def _resolve_judge_arg(arg_val: Any, default_judge: Any) -> Any:
    """Resolve tool ``judge`` arg safely without letting ``null``/``""``/``"auto"`` bypass ``default_judge``."""
    if arg_val is None:
        return default_judge
    if isinstance(arg_val, str):
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in arg_val):
            raise ValueError("tool argument 'judge' must not contain control characters")
        s = arg_val.strip()
        if not s or (s.lower() == "auto" and default_judge is not None):
            return default_judge
        return _validate_tool_judge_spec(s)
    if isinstance(arg_val, list):
        if not arg_val:
            raise ValueError("tool argument 'judge' list must not be empty")
        if len(arg_val) > _MAX_TOOL_JURY_MEMBERS:
            raise ValueError(f"tool argument 'judge' list exceeds maximum {_MAX_TOOL_JURY_MEMBERS} members")
        out = []
        for elem in arg_val:
            if not isinstance(elem, str):
                raise ValueError(f"tool argument 'judge' list entries must be strings, got {type(elem).__name__}")
            out.append(_validate_tool_judge_spec(elem, _in_jury=True))
        return out
    raise ValueError(f"tool argument 'judge' must be a backend spec string, got {type(arg_val).__name__}")


def _format_sort_output(res, top: int | None) -> dict[str, Any]:
    rows = res.rows()
    if top is not None:
        n_top = _reject_bool_int(top, "top")
        if n_top < 1:
            raise ValueError(f"top must be >= 1, got {top!r}")
        rows = rows[:n_top]
    items_by_id = {it.id: it.text for it in res.items}
    for r in rows:
        if "text" in r:
            alt = "dim_text"
            n = 2
            while alt in r:
                alt = f"dim_text_{n}"
                n += 1
            r[alt] = r.pop("text")
        r["text"] = items_by_id[r["id"]]
    ov = res.explain()
    scores = {r["id"]: r["fused"] for r in rows} if top is not None else res.scores
    best_val = res.best
    if hasattr(best_val, "id") and hasattr(best_val, "text"):
        best_val = best_val.text
    return {
        "best": best_val,
        "ranking": rows,
        "scores": scores,
        "top2": ov.get("top2"),
        "tiers_95": ov.get("tiers_95"),
        "abstained": res.abstained,
        "reason": res.reason,
        "diagnostics": ov["diagnostics"],
        "usage": res.usage,
    }


def _validate_opt_str(val: Any, name: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"{name} must be a string, got {type(val).__name__}")
    return val


def _prepare_compare_args(
    args: dict[str, Any],
    *,
    default_judge: Any,
    default_max_cost_usd: float | None,
    default_max_requests: int | None,
) -> tuple[Any, Any, str, Any, str, float | None, int | None]:
    if args.get("a") is None or args.get("b") is None:
        raise ValueError("pairsort_compare requires 'a' and 'b'")
    if isinstance(args["a"], bool) or isinstance(args["b"], bool):
        raise ValueError("pairsort_compare 'a' and 'b' must be candidate items, not booleans")
    q_raw = _validate_opt_str(args.get("question"), "question")
    q = q_raw.strip() if (q_raw is not None and q_raw.strip()) else "Which is better?"
    obj_raw = _validate_opt_str(args.get("objective"), "objective")
    objective = obj_raw or ""
    judge = _resolve_judge_arg(args.get("judge"), default_judge)
    max_cost = _effective_max_cost(args.get("max_cost_usd"), default_max_cost_usd)
    max_req = _effective_max_requests(args.get("max_requests"), default_max_requests)
    return args["a"], args["b"], q, judge, objective, max_cost, max_req


def _prepare_sort_args(
    args: dict[str, Any],
    *,
    default_judge: Any,
    default_max_cost_usd: float | None,
    default_max_requests: int | None,
) -> tuple[list[Any], Any, Any, str | None, Any, float | None, int | None, dict[str, Any], int | None]:
    if args.get("items") is None or args.get("questions") is None:
        raise ValueError("pairsort_sort requires 'items' and 'questions'")
    if not isinstance(args["items"], list) or not args["items"]:
        raise ValueError("pairsort_sort 'items' must be a non-empty JSON array (file paths are not allowed)")
    objective = _validate_opt_str(args.get("objective"), "objective")
    top_arg = args.get("top")
    if top_arg is not None and _reject_bool_int(top_arg, "top") < 1:
        raise ValueError(f"top must be >= 1, got {top_arg!r}")
    judge = _resolve_judge_arg(args.get("judge"), default_judge)
    max_cost = _effective_max_cost(args.get("max_cost_usd"), default_max_cost_usd)
    max_req = _effective_max_requests(args.get("max_requests"), default_max_requests)
    extra_kw: dict[str, Any] = {}
    for opt in ("focus_top_k", "stop_confidence", "coupling", "both_orders"):
        if opt in args and args[opt] is not None:
            extra_kw[opt] = args[opt]
    return (
        args["items"],
        _normalize_questions_arg(args["questions"]),
        judge,
        objective,
        args.get("budget"),
        max_cost,
        max_req,
        extra_kw,
        top_arg,
    )


def dispatch_tool(
    name: str,
    arguments: dict[str, Any] | str | None = None,
    *,
    default_judge=None,
    default_max_cost_usd: float | None = None,
    default_max_requests: int | None = None,
) -> dict[str, Any]:
    """Execute one pairsort agent tool call synchronously and return a JSON-serializable dict."""
    args = _parse_args(arguments)
    if name == "pairsort_backends":
        return _backends_snapshot()
    if name == "pairsort_estimate":
        if args.get("n_items") is None:
            raise ValueError("pairsort_estimate requires 'n_items'")
        both_ord = _opt(args, "both_orders", True)
        if not isinstance(both_ord, bool):
            raise ValueError(f"both_orders must be a boolean, got {both_ord!r}")
        return estimate(
            _reject_bool_int(args["n_items"], "n_items"),
            _reject_bool_int(_opt(args, "n_dims", 1), "n_dims"),
            pair_strategy=str(_opt(args, "pair_strategy", "auto")),
            max_pairs=args.get("max_pairs"),
            both_orders=both_ord,
            model=args.get("model"),
            avg_item_chars=_reject_bool_int(_opt(args, "avg_item_chars", 300), "avg_item_chars"),
            context_chars=_reject_bool_int(_opt(args, "context_chars", 0), "context_chars"),
            input_usd_per_1m=args.get("input_usd_per_1m"),
            output_usd_per_1m=args.get("output_usd_per_1m"),
        )
    if name == "pairsort_compare":
        a, b, q, judge, objective, max_cost, max_req = _prepare_compare_args(
            args,
            default_judge=default_judge,
            default_max_cost_usd=default_max_cost_usd,
            default_max_requests=default_max_requests,
        )
        p = compare(a, b, q, judge=judge, objective=objective, max_cost_usd=max_cost, max_requests=max_req)
        verdict = "a" if p > 0.5 else ("b" if p < 0.5 else "tie")
        return {"question": q, "p_a_better": p, "p_b_better": 1.0 - p, "verdict": verdict}
    if name == "pairsort_sort":
        items, questions, judge, objective, budget, max_cost, max_req, extra_kw, top_arg = _prepare_sort_args(
            args,
            default_judge=default_judge,
            default_max_cost_usd=default_max_cost_usd,
            default_max_requests=default_max_requests,
        )
        res = sort(
            items,
            questions,
            judge=judge,
            objective=objective,
            budget=budget,
            max_cost_usd=max_cost,
            max_requests=max_req,
            **extra_kw,
        )
        return _format_sort_output(res, top_arg)
    raise ValueError(f"unknown pairsort tool {name!r}")


async def adispatch_tool(
    name: str,
    arguments: dict[str, Any] | str | None = None,
    *,
    default_judge=None,
    default_max_cost_usd: float | None = None,
    default_max_requests: int | None = None,
) -> dict[str, Any]:
    """Async counterpart to :func:`dispatch_tool`."""
    args = _parse_args(arguments)
    if name in ("pairsort_backends", "pairsort_estimate"):
        return dispatch_tool(
            name,
            args,
            default_judge=default_judge,
            default_max_cost_usd=default_max_cost_usd,
            default_max_requests=default_max_requests,
        )
    if name == "pairsort_compare":
        a, b, q, judge, objective, max_cost, max_req = _prepare_compare_args(
            args,
            default_judge=default_judge,
            default_max_cost_usd=default_max_cost_usd,
            default_max_requests=default_max_requests,
        )
        p = await acompare(a, b, q, judge=judge, objective=objective, max_cost_usd=max_cost, max_requests=max_req)
        verdict = "a" if p > 0.5 else ("b" if p < 0.5 else "tie")
        return {"question": q, "p_a_better": p, "p_b_better": 1.0 - p, "verdict": verdict}
    if name == "pairsort_sort":
        items, questions, judge, objective, budget, max_cost, max_req, extra_kw, top_arg = _prepare_sort_args(
            args,
            default_judge=default_judge,
            default_max_cost_usd=default_max_cost_usd,
            default_max_requests=default_max_requests,
        )
        res = await asort(
            items,
            questions,
            judge=judge,
            objective=objective,
            budget=budget,
            max_cost_usd=max_cost,
            max_requests=max_req,
            **extra_kw,
        )
        return _format_sort_output(res, top_arg)
    raise ValueError(f"unknown pairsort tool {name!r}")
