# Judges & backends

## One interface, many judges

One interface — every backend answers `system_one(state, {key: Choice})`, and the brief's functional form
`judge(state, question, candidates) → probs` is a thin wrapper. All answers are cached on disk by content hash, so
re-runs and re-analyses are free.

| `--judge` / `--backend` | judge | notes |
|---|---|---|
| `openrouter` *(default)* | **Jev via OpenRouter** — model `typesafe/jev-1.13` | Decisions API `POST /api/alpha/decisions` (or `PAIRSORT_JEV_SURFACE=systemone` for `POST /api/v1/systemone`); `OPENROUTER_API_KEY`. Lazily falls back to `llm` with a warning if Jev is unreachable (`--no-fallback` to fail instead). |
| `fastino[:MODEL]` | **Fastino GLiDE System One API** (`fastino/GLiDE`) | Hosted GLiDE-27B (top-5 on the Jev Decision Index); `FASTINO_API_KEY`; native `/v1/systemone` shared-state batching. |
| `cloudflare[:MODEL]` / `clef[:MODEL]` | **Cloudflare Workers AI Clef** (`@cf/cloudflare/clef-omni`, `clef`, `clef-flash`) | Apache-2.0 non-autoregressive multimodal decision models on Workers AI (`CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_API_TOKEN`); native System One batching. |
| `llm[:MODEL]` | **generic LLM-as-judge fallback** on OpenRouter, default `deepseek/deepseek-v4.1-flash` | one output token + `logprobs` → P(letter); routes only to logprob-capable providers; verbalized-probability fallback when logprobs are unavailable. |
| `openai[:MODEL]`, `deepseek`, `groq`, `cerebras`, `together`, `fireworks`, `xai`, `mistral`, `hf-router`, `deepinfra`, `nebius`, `perplexity` | **direct OpenAI-compatible REST providers** | Zero extra deps (`httpx` only); reads each provider's standard `*_API_KEY` / `HF_TOKEN` env var; logprob extraction + automatic verbal fallback (with `<think>` stripping and token headroom for reasoning models). |
| `anthropic[:MODEL]` | **Claude Messages API** (`claude-haiku-4-5-20251001`) | `ANTHROPIC_API_KEY`; ephemeral prompt caching + forced tool-use probability extraction. |
| `gemini[:MODEL]` | **Google Gemini API** (`gemini-2.5-flash-lite`) | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`); native `responseLogprobs` with schema-constrained JSON fallback. |
| `vllm[:URL[#MODEL]]` | **vLLM native Structured Decisions** (with chat fallback) | Auto-discovers the served model via `GET /v1/models` when `--model` is omitted, and auto-negotiates vLLM v0.32+ `POST /v1/systemone` (shared-state batched, works for both pure decision models like `vllm-sr/d3` / `Clef-Omni` and generative models with `--logprobs-mode raw_logprobs` or `processed_logprobs`), falling back to `POST /v1/decisions` and `/v1/chat/completions` + logprobs on older vLLM servers. Use `vllm-systemone`, `vllm-decisions`, or `vllm-chat` to force a specific wire protocol. |
| `openai-decisions[:MODEL]` | **OpenAI Structured Decisions API** (`gpt-6-luna`) | Native `POST /v1/decisions` (`OPENAI_API_KEY`); shared-state decision batching with zero decode loop. |
| `decisions:URL[#MODEL]` | **any `/v1/decisions` server** | vLLM, LiteLLM proxy (`litellm-decisions`), OpenAI-compatible decision gateways, or `pairsort serve`. |
| `ollama[:MODEL]`, `lmstudio`, `sglang`, `litellm`, `openai-compat:URL#MODEL` | **local & self-hosted OpenAI-compatible servers** | Zero API keys needed for local inference servers (`ollama:qwen3:8b`, `sglang:MODEL`, etc.). Honors standard env overrides (`OLLAMA_HOST`, `VLLM_BASE_URL`, `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, `PAIRSORT_JUDGE`). |
| `jury:SPEC1+SPEC2[+...]` | **parallel multi-judge ensemble** | Calibrated log-odds (`logit`) or linear (`mean`) pooling across heterogeneous judges with fault tolerance (`min_judges`) and JSD disagreement tracking. In Python: `judge=["openai", "anthropic", "gemini"]`. |
| `typesafe[:MODEL]` | TypeSafe's hosted Jev directly | `TYPESAFE_API_KEY`, `TYPESAFE_BASE_URL` |
| `jev-wire:URL[#MODEL]` | any `/v1/systemone` server | REAX Engine, karpo, decider, Meteor, Decision-1.0 endpoints, `pairsort serve` |
| `karpo`, `strands`, `d3`, `meteor`, `laya`, `decider`, `nanojev`, `verdict`, `hf:REPO` | open System One / Jev models in process | see below |

Open System One / Jev-style models (run `pairsort backends --leaderboard` to fetch live rankings from the
[Jev Decision Index](https://huggingface.co/spaces/multimodalart/jev-decision-index), edition 0.4.1, 300+ models):

| model | size | how pairsort runs it |
|---|---|---|
| [decisionmodels/REAX-1.4](https://huggingface.co/decisionmodels/REAX-1.4) | 88.6B (#1 Decision Index, 74.8) | `--judge jev-wire:URL#REAX-1.4` (REAX Engine `/v1/systemone`) |
| [MachinePulseAI/karpo-decision-31B](https://huggingface.co/MachinePulseAI/karpo-decision-31B) | 31.3B Apache-2.0 (#3, 73.9) | `--judge karpo` (`karpo_decision.decider.Decider`) or `jev-wire` |
| [fastino/GLiDE-27B](https://huggingface.co/fastino/GLiDE-27B) (and 9B) | 26.1B (#5, 73.4) | `--judge fastino` (hosted API) or `jev-wire` |
| [StrandsAgents/strands-decider-31B-gemma4-v2-2611](https://huggingface.co/StrandsAgents/strands-decider-31B-gemma4-v2-2611) | 31.3B (#9, 72.1) | `--judge strands` (`pip install strands-decider`) or `jev-wire` |
| [vllm-sr/d3-ultra](https://huggingface.co/vllm-sr/d3-ultra) (turbo, base, d3.1-nano) | 0.6B–26.1B Apache-2.0 (#21, 70.2) | `--judge d3:ultra` (`AutoModel.system_one()`) or `jev-wire` |
| [cloudflare/clef-omni](https://huggingface.co/cloudflare/clef-omni) (`clef`, `clef-flash`) | 9B–30B MoE (3B active) Apache-2.0 | `--judge cloudflare:clef-omni` (Workers AI) or `vllm` `/v1/systemone` |
| [Mapika/decider-31b](https://huggingface.co/Mapika/decider-31b) (and decider-2b) | 2B–31B Apache-2.0 | `--judge decider` (`decider.infer.Decider`) or `jev-wire` |
| [chiranko/PKU-KCL-Meteor-v1.5-9B](https://huggingface.co/chiranko/PKU-KCL-Meteor-v1.5-9B) (4B/2B/0.8B) | 0.8B–8.4B (top ≤10B, 63.6) | `--judge meteor` (`meteor.Meteor().decide`) or `jev-wire` |
| [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya) | 421M ModernBERT-large, 100+ langs | `--judge laya` (`pip install laya`, its `Router`) |
| [C-Tianyu/NanoJev](https://huggingface.co/C-Tianyu/NanoJev) | 0.6B Qwen3 + attention Choice head | `--judge nanojev` (its `DecisionPredictor`) |
| [heman10x/rlcd-modernbert-151m](https://huggingface.co/heman10x/rlcd-modernbert-151m) ("Verdict") | 151M, <35 ms, WebGPU/ONNX | `--judge verdict` (`rlcd.DecisionEngine`) |

The in-process adapters wrap each project's own published Python API (lazy imports, so pairsort itself only needs
`numpy` and `httpx`). Run `pairsort backends` to see what's configured locally, or `pairsort backends --leaderboard --max-params 10`
to browse the top compact open judges live.

**Serve shim + polyglot HTTP API.** `pairsort serve --judge openrouter --cors` exposes *any* backend as BOTH
`POST /v1/systemone` (TypeSafe / Jev / vLLM System One wire protocol, plus `/alpha/decisions`) AND `POST /v1/decisions`
(vLLM / OpenAI / LiteLLM Structured Decisions API, supporting both dict- and list-shaped `questions`), plus `GET /v1/models`
(standard OpenAI/vLLM model discovery) and high-level `POST /v1/sort`, `POST /v1/insert`, `POST /v1/compare`, and `POST /v1/estimate` JSON endpoints for JS/TS, Go, Rust, or
browser clients.

### Structured Decisions APIs (vLLM, OpenAI, LiteLLM)

vLLM (v0.32+), OpenAI (`gpt-6-luna`), and LiteLLM now expose Structured Decisions natively via `POST /v1/systemone` and
`POST /v1/decisions`. Instead of decoding free-form tokens, the server evaluates a shared state/input against typed
questions (`choice`, `noul`/`predicate`, `score`) in one prefix-cached pass and returns exact label probabilities
(plus vLLM's `diagnostics.label_mass` — tracked uniformly on `backend.mean_label_mass`, `SortResult.diagnostics()["label_mass"]`, and `audit_judge()` across both Structured Decisions servers and logprob-backed chat providers).

```bash
# Self-hosted vLLM (auto-detects /v1/systemone -> /v1/decisions -> /v1/chat/completions):
pairsort sort items.txt "Which is clearer?" --judge vllm:http://127.0.0.1:8000#vllm-sr/d3

# Force vLLM's /v1/decisions or OpenAI's native Decisions API directly:
pairsort sort items.txt "Which is clearer?" --judge vllm-decisions:http://127.0.0.1:8000#Qwen/Qwen3-8B
pairsort sort items.txt "Which is clearer?" --judge openai-decisions:gpt-6-luna
```

### Jev via OpenRouter

OpenRouter serves Jev as `typesafe/jev-1.13` (alias `~typesafe/jev-latest`) with the same request/response shape as
TypeSafe's own API ([OpenRouter's Jev guide](https://openrouter.ai/docs/guides/community/jev)). A pairwise judgment
maps onto it like this:

```json
POST https://openrouter.ai/api/alpha/decisions
{ "model": "typesafe/jev-1.13",
  "state": {"objective": "...", "items": {"P01": "...", "P02": "...", "...": "..."}},
  "questions": {
    "evidence|0|1": {"type": "choice",
      "instructions": "Given the stated research objective, which paper provides stronger supporting experimental evidence? ...",
      "criteria": {"A": "the item at `items.P01`", "B": "the item at `items.P02`"}},
    "evidence|1|0": {"type": "choice", "instructions": "...", "criteria": {"A": "the item at `items.P02`", "B": "the item at `items.P01`"}}
  } }
→ {"answers": {"evidence|0|1": {"type": "choice", "choice": "A", "confidence": 0.8, "probabilities": {"A": 0.93, "B": 0.07}}, ...},
   "usage": {"input_tokens": ..., "cost": ...}}
```

Jev ingests the state once and answers every question against it, so pairsort puts **all items in one shared state**
and batches every pair × question × order into as few calls as possible (up to 64 questions per call) — Jev's
"speculative fan-out" pattern. LLM backends instead get one small state per pair.

> **Account note:** Jev on OpenRouter is served by the TypeSafe provider. If your OpenRouter account restricts
> providers and you see `404 No allowed providers`, allow **TypeSafe** at <https://openrouter.ai/settings/privacy>;
> until then pairsort falls back to the generic LLM judge with a warning.


---

← [How it works](how-it-works.md) · [Evaluation](evaluation.md) → · [All docs](guide.md)
