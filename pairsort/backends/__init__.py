"""Judge backends. All speak the Jev / System One shape; pick one with
:func:`make_backend` using a spec string:

=================================  ===========================================
``openrouter[:MODEL]``             Jev (typesafe/jev-1.13) via OpenRouter — the
                                   default; falls back to an LLM judge if blocked
``jev-openrouter[:MODEL]``         Jev via OpenRouter, no fallback
``llm[:MODEL]``                    FALLBACK generic LLM-as-judge on OpenRouter
``typesafe[:MODEL]``               TypeSafe hosted Jev (needs TYPESAFE_API_KEY)
``fastino[:MODEL]``                Fastino hosted GLiDE System One API (FASTINO_API_KEY)
``cloudflare[:MODEL]`` / ``clef``  Cloudflare Workers AI Clef decision models (clef-omni, clef, clef-flash)
``jev-wire:URL[#MODEL]``           any ``/v1/systemone`` server (REAX Engine, openjev-sglang,
                                   decider.serve, karpo, strands, ``pairsort serve``)
``openai[:MODEL]``                 OpenAI direct (OPENAI_API_KEY, logprobs / reasoning-aware)
``anthropic[:MODEL]``              Anthropic Claude direct (ANTHROPIC_API_KEY, prompt cache)
``gemini[:MODEL]``                 Google Gemini direct (GEMINI_API_KEY, logprobs / schema)
``deepseek[:MODEL]``               DeepSeek direct (DEEPSEEK_API_KEY, logprobs)
``groq[:MODEL]``                   Groq LPU inference (GROQ_API_KEY)
``cerebras[:MODEL]``               Cerebras inference (CEREBRAS_API_KEY)
``together[:MODEL]``               Together AI (TOGETHER_API_KEY)
``fireworks[:MODEL]``              Fireworks AI (FIREWORKS_API_KEY)
``xai[:MODEL]`` / ``grok[:MODEL]`` xAI Grok API (XAI_API_KEY)
``mistral[:MODEL]``                Mistral AI (MISTRAL_API_KEY)
``hf-router[:MODEL]``              Hugging Face Inference Providers (HF_TOKEN)
``deepinfra[:MODEL]``              DeepInfra serverless (DEEPINFRA_API_KEY)
``nebius[:MODEL]``                 Nebius Token Factory (NEBIUS_API_KEY)
``perplexity[:MODEL]``             Perplexity API (PERPLEXITY_API_KEY)
``ollama[:MODEL]``                 Local Ollama server (free, no key)
``lmstudio[:MODEL]``               Local LM Studio server (free, no key)
``vllm[:URL[#MODEL]]``             vLLM server (native /v1/systemone & /v1/decisions, auto chat fallback)
``vllm-decisions[:URL[#MODEL]]``   vLLM native Structured Decisions (POST /v1/decisions)
``vllm-systemone[:URL[#MODEL]]``   vLLM native System One (POST /v1/systemone)
``vllm-chat[:URL[#MODEL]]``        vLLM chat completions with logprobs (legacy)
``decisions:URL[#MODEL]``          Any Structured Decisions server (POST /v1/decisions)
``openai-decisions[:MODEL]``       OpenAI Structured Decisions API (gpt-6-luna, OPENAI_API_KEY)
``sglang[:URL[#MODEL]]``           SGLang OpenAI server (RadixAttention)
``litellm[:URL[#MODEL]]``          LiteLLM proxy server
``litellm-decisions[:URL[#MODEL]]`` LiteLLM native Structured Decisions (/v1/decisions, list format)
``openai-compat:URL[#MODEL]``      Any custom OpenAI-compatible server
``jury:SPEC1+SPEC2[+...]``         Multi-judge ensemble (logit-pooled in parallel)
``karpo[:REPO]``                   MachinePulse karpo-decision-31B in process
``strands[:REPO]``                 Strands Agents Decider 31B in process
``d3[:VARIANT]``                   vLLM Semantic Router Decision 3.0 (ultra/turbo/base/nano)
``meteor[:PATH]``                  PKU-KCL-Meteor in process
``hf-systemone:REPO``              Any HF AutoModel exposing ``.system_one()``
``laya[:CHECKPOINT]``              convaiinnovations/laya in process
``decider[:REPO]``                 Mapika/decider-* in process
``nanojev``                        C-Tianyu/NanoJev in process
``verdict``                        heman10x/rlcd-modernbert-151m in process
``hf:REPO``                        any HF causal LM, letter-logit readout
=================================  ===========================================
"""

from __future__ import annotations

import os

from .base import LETTERS, BackendUnavailable, BudgetedJudge, BudgetExceededError, Choice, JudgeBackend, Usage
from .jev import (
    CLOUDFLARE_CLEF_MODELS,
    CloudflareClefJudge,
    DecisionsJudge,
    FastinoJudge,
    JevWireJudge,
    OpenAIDecisionsJudge,
    TypeSafeJevJudge,
    VLLMJudge,
)
from .jury import JuryJudge
from .mock import SyntheticJudge
from .open_models import (
    D3_VARIANTS,
    REGISTRY,
    HFCausalChoiceJudge,
    InProcessSystemOne,
    ModelSpec,
    VerdictJudge,
    d3_judge,
    fetch_decision_index,
    hf_systemone_judge,
    karpo_judge,
    meteor_judge,
    strands_judge,
)
from .openrouter import DEFAULT_MODEL, FALLBACK_LLM, JEV_MODEL, FallbackJudge, OpenRouterJevJudge, OpenRouterJudge
from .providers import (
    PROVIDER_PRESETS,
    AnthropicJudge,
    GeminiJudge,
    OpenAICompatJudge,
    ProviderPreset,
    estimate_token_cost,
    make_preset_judge,
)

__all__ = [
    "LETTERS",
    "BackendUnavailable",
    "BudgetedJudge",
    "BudgetExceededError",
    "Choice",
    "JudgeBackend",
    "Usage",
    "JevWireJudge",
    "DecisionsJudge",
    "OpenAIDecisionsJudge",
    "VLLMJudge",
    "TypeSafeJevJudge",
    "FastinoJudge",
    "CloudflareClefJudge",
    "CLOUDFLARE_CLEF_MODELS",
    "JuryJudge",
    "SyntheticJudge",
    "REGISTRY",
    "D3_VARIANTS",
    "ModelSpec",
    "HFCausalChoiceJudge",
    "InProcessSystemOne",
    "VerdictJudge",
    "d3_judge",
    "hf_systemone_judge",
    "karpo_judge",
    "meteor_judge",
    "strands_judge",
    "fetch_decision_index",
    "OpenRouterJudge",
    "OpenRouterJevJudge",
    "FallbackJudge",
    "OpenAICompatJudge",
    "AnthropicJudge",
    "GeminiJudge",
    "PROVIDER_PRESETS",
    "ProviderPreset",
    "estimate_token_cost",
    "DEFAULT_MODEL",
    "JEV_MODEL",
    "FALLBACK_LLM",
    "make_backend",
]


def _is_jev(model: str | None) -> bool:
    return model is None or model.startswith("typesafe/") or model.startswith("jev")


def _split_url_model(arg: str | None, default_url: str | None = None) -> tuple[str | None, str | None]:
    """Parse ``URL#MODEL``, ``URL``, or plain ``MODEL``."""
    if not arg:
        return default_url, None
    s = arg.strip()
    if s.startswith(("http://", "https://")):
        url, _, m = s.partition("#")
        return url.strip(), (m.strip() or None)
    return default_url, s or None


def _require_http_url(kind: str, raw: str | None, example: str) -> tuple[str, str | None]:
    if not raw:
        raise ValueError(f"{kind} needs a URL: {example}")
    url, _, mod = raw.partition("#")
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"{kind} expects an http(s) URL, got {raw!r} (example: {example})")
    return url, (mod.strip() or None)


def make_backend(
    spec: str = "openrouter",
    model: str | None = None,
    cache_dir=None,
    fallback: bool = True,
    warn=None,
    *,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
) -> JudgeBackend:
    """Build a backend from a spec string (see module docstring)."""
    if not isinstance(spec, str):
        raise TypeError(f"backend spec must be a string, got {type(spec).__name__}")
    if model is not None:
        if not isinstance(model, str):
            raise TypeError(f"model must be a string or None, got {type(model).__name__}")
        model = model.strip() or None
    if not isinstance(fallback, bool):
        raise ValueError(f"fallback must be a boolean, got {fallback!r}")
    kind, _, arg = spec.partition(":")
    kind = kind.strip().lower()
    arg = arg.strip() or None
    m = model or arg
    if max_cost_usd is not None:
        import math

        if isinstance(max_cost_usd, bool):
            raise ValueError(f"max_cost_usd must be finite and >= 0, got {max_cost_usd!r}")
        try:
            mc = float(max_cost_usd)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"max_cost_usd must be finite and >= 0, got {max_cost_usd!r}") from exc
        if not math.isfinite(mc) or mc < 0.0:
            raise ValueError(f"max_cost_usd must be finite and >= 0, got {max_cost_usd!r}")
        max_cost_usd = mc
    if max_requests is not None:
        if isinstance(max_requests, (bool, float)):
            raise ValueError(f"max_requests must be an integer >= 0, got {max_requests!r}")
        try:
            mr = int(max_requests)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"max_requests must be an integer >= 0, got {max_requests!r}") from exc
        if mr < 0:
            raise ValueError(f"max_requests must be an integer >= 0, got {max_requests!r}")
        max_requests = mr
    budget_kw = {"max_cost_usd": max_cost_usd, "max_requests": max_requests}

    if kind == "openrouter":
        if not _is_jev(m):  # explicit non-Jev model id -> generic LLM fallback judge
            return OpenRouterJudge(model=m, cache_dir=cache_dir, **budget_kw)
        jev = OpenRouterJevJudge(model=m, cache_dir=cache_dir, **budget_kw)
        if not fallback:
            return jev
        return FallbackJudge(jev, OpenRouterJudge(cache_dir=cache_dir, **budget_kw), warn=warn)
    if kind in ("jev-openrouter", "openrouter-jev"):
        return OpenRouterJevJudge(model=m, cache_dir=cache_dir, **budget_kw)
    if kind in ("llm", "generic-llm", "openrouter-llm"):
        return OpenRouterJudge(model=m, cache_dir=cache_dir, **budget_kw)
    if kind in ("typesafe", "jev"):
        return TypeSafeJevJudge(model=model or arg, cache_dir=cache_dir, **budget_kw)
    if kind in ("fastino", "glide"):
        return FastinoJudge(model=model or arg, cache_dir=cache_dir, **budget_kw)
    if kind in ("cloudflare", "cloudflare-clef", "clef", "clef-omni", "clef-flash"):
        default_m = kind if kind in ("clef", "clef-omni", "clef-flash") else None
        return CloudflareClefJudge(model=model or arg or default_m, cache_dir=cache_dir, **budget_kw)
    if kind in ("jev-wire", "wire", "openjev"):
        url, mod = _require_http_url(kind, arg, "--backend jev-wire:http://127.0.0.1:8000[#model]")
        return JevWireJudge(base_url=url, model=model or mod or "jev-latest", cache_dir=cache_dir, **budget_kw)
    if kind == "decisions":
        url, mod = _require_http_url(kind, arg, "--backend decisions:http://127.0.0.1:8000[#model] (or openai-decisions:MODEL)")
        key = (os.environ.get("DECISIONS_API_KEY") or "").strip() or (os.environ.get("OPENAI_API_KEY") or "").strip() or None
        return DecisionsJudge(base_url=url, model=model or mod or "default", api_key=key, cache_dir=cache_dir, **budget_kw)
    if kind in ("openai-decisions", "openai_decisions"):
        return OpenAIDecisionsJudge(model=model or arg, cache_dir=cache_dir, **budget_kw)
    if kind in ("vllm", "vllm-systemone", "vllm-decisions", "vllm-chat"):
        proto = "auto" if kind == "vllm" else kind.split("-", 1)[1]
        url, parsed_model = _split_url_model(arg)
        return VLLMJudge(model=model or parsed_model, base_url=url, protocol=proto, cache_dir=cache_dir, **budget_kw)
    if kind in ("litellm-decisions", "litellm_decisions"):
        raw_ll = (os.environ.get("LITELLM_BASE_URL") or "").strip().rstrip("/")
        if raw_ll and "://" not in raw_ll:
            raw_ll = f"http://{raw_ll}"
        url, parsed_model = _split_url_model(arg, default_url=raw_ll or "http://127.0.0.1:4000")
        assert url is not None
        return DecisionsJudge(
            base_url=url,
            model=model or parsed_model or "gpt-6-luna",
            api_key=(os.environ.get("LITELLM_API_KEY") or "").strip() or None,
            question_format="list",
            cache_dir=cache_dir,
            **budget_kw,
        )

    # Direct frontier & local providers (zero extra dependencies)
    if kind in ("anthropic", "claude"):
        return AnthropicJudge(model=m, cache_dir=cache_dir, **budget_kw)
    if kind in ("gemini", "google"):
        return GeminiJudge(model=m, cache_dir=cache_dir, **budget_kw)
    if kind == "grok":
        kind = "xai"
    if kind in ("huggingface", "hf-inference"):
        kind = "hf-router"
    if kind in PROVIDER_PRESETS:
        url, parsed_model = _split_url_model(arg)
        return make_preset_judge(kind, model=model or parsed_model, base_url=url, cache_dir=cache_dir, **budget_kw)
    if kind in ("openai-compat", "compat", "openai_compat"):
        url, mod = _require_http_url(kind, arg, "--backend openai-compat:http://127.0.0.1:8000/v1#model")
        key = (os.environ.get("OPENAI_COMPAT_API_KEY") or "").strip() or (os.environ.get("OPENAI_API_KEY") or "").strip() or None
        from ._http import _is_local_http_url

        return OpenAICompatJudge(
            model=model or mod or "default",
            base_url=url,
            api_key=key,
            provider_name="openai-compat",
            require_api_key=False,
            is_local=_is_local_http_url(url),
            cache_dir=cache_dir,
            **budget_kw,
        )
    if kind == "jury":
        if not arg:
            raise ValueError("jury needs '+'-separated specs, e.g. jury:openai:gpt-4o-mini+anthropic+gemini")
        parts = [p.strip() for p in arg.split("+") if p.strip()]
        if not parts:
            raise ValueError("jury needs at least one member spec")
        members: list[JudgeBackend] = []
        try:
            for p in parts:
                members.append(make_backend(p, cache_dir=cache_dir, fallback=fallback, warn=warn))
            return JuryJudge(members, cache_dir=cache_dir, **budget_kw)
        except BaseException:
            for m_b in members:
                try:
                    m_b.close()
                except Exception:  # noqa: BLE001
                    pass
            raise

    from . import open_models as om

    om_budget = {k: v for k, v in budget_kw.items() if v is not None}
    if kind == "laya":
        return om.laya_judge(cache_dir=cache_dir, model=m, **om_budget)
    if kind == "decider":
        return om.decider_judge(repo=m or "Mapika/decider-2b", cache_dir=cache_dir, **om_budget)
    if kind in ("d3", "decision3"):
        return om.d3_judge(variant=m or "ultra", cache_dir=cache_dir, **om_budget)
    if kind in ("hf-systemone", "hf_systemone", "systemone"):
        if not m:
            raise ValueError("hf-systemone needs a repo id: --backend hf-systemone:vllm-sr/d3-ultra")
        return om.hf_systemone_judge(m, cache_dir=cache_dir, **om_budget)
    if kind == "meteor":
        return om.meteor_judge(path=m, cache_dir=cache_dir, **om_budget)
    if kind in ("karpo", "karpo-decision"):
        return om.karpo_judge(repo=m or "MachinePulseAI/karpo-decision-31B", cache_dir=cache_dir, **om_budget)
    if kind in ("strands", "strands-decider"):
        return om.strands_judge(repo=m or "StrandsAgents/strands-decider-31B-gemma4-v2-2611", cache_dir=cache_dir, **om_budget)
    if kind == "nanojev":
        return om.nanojev_judge(path=m, cache_dir=cache_dir, **om_budget)
    if kind == "verdict":
        return om.VerdictJudge(cache_dir=cache_dir, **om_budget)
    if kind == "hf":
        if not m:
            raise ValueError("hf needs a repo id: --backend hf:Qwen/Qwen3-0.6B")
        return om.HFCausalChoiceJudge(m, cache_dir=cache_dir, **om_budget)
    raise ValueError(f"unknown backend {spec!r}")
