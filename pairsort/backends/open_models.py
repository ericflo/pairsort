"""Open Jev / System One decision models, in process and via live leaderboard.

Each adapter lazily imports the model's own package, so pairsort itself stays
dependency-free. They all return Jev-shaped answers, so anything that works
with OpenRouter, Fastino, or TypeSafe works identically with these.

If a model ships an HTTP server that speaks ``/v1/systemone`` (REAX Engine,
karpo-decision, Strands Decider, decider.serve_vllm, Meteor serving,
openjev-sglang, ``pairsort serve``), point :class:`~pairsort.backends.jev.JevWireJudge`
at it — ``--backend jev-wire:URL``.

See :data:`REGISTRY` for the curated catalogue shown by ``pairsort backends``
and :func:`fetch_decision_index` (``pairsort backends --leaderboard``) for live
rankings from ``https://huggingface.co/spaces/multimodalart/jev-decision-index``.
"""

from __future__ import annotations

import sys
import threading
from dataclasses import dataclass

import httpx

from .base import LETTERS, BackendUnavailable, JudgeBackend, _mark_skip_cache
from .jev import _index_list_answers, _safe_float, parse_answer_checked

DECISION_INDEX_DATASET = "multimodalart/decision-index-leaderboard"
DECISION_INDEX_URL = "https://huggingface.co/spaces/multimodalart/jev-decision-index"

D3_VARIANTS: dict[str, str] = {
    "ultra": "vllm-sr/d3-ultra",
    "turbo": "vllm-sr/d3-turbo",
    "base": "vllm-sr/d3",
    "nano": "vllm-sr/d3.1-nano",
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    size: str
    kind: str
    how: str  # pairsort --backend string
    notes: str


# Curated highlights from the Jev Decision Index (edition 0.4.1, Dec 2026 — 300+ models).
# Use `fetch_decision_index()` / `pairsort backends --leaderboard` for live rankings.
REGISTRY: list[ModelSpec] = [
    ModelSpec("reax-1.4", "decisionmodels/REAX-1.4", "88.6B", "Multi-backbone ensemble (Gemma-4 + Qwen3.5), MIT engine", "jev-wire:URL", "Decision Index #1 (74.8 Full); serve via REAX Engine `/v1/systemone`"),
    ModelSpec("karpo-31b", "MachinePulseAI/karpo-decision-31B", "31.3B", "Gemma-4-31B full fine-tune (Apache-2.0)", "karpo", "Decision Index #3 (73.9 Full); `karpo_decision` in-process, `jev-wire:URL`, or platform.karpo.ai"),
    ModelSpec("glide-27b", "fastino/GLiDE-27B", "26.1B", "Qwen3.8-27B single-pass calibrated decision model", "fastino", "Decision Index #5 (73.4 Full); hosted `api.fastino.ai/v1/systemone` (FASTINO_API_KEY) or self-host"),
    ModelSpec("strands-31b", "StrandsAgents/strands-decider-31B-gemma4-v2-2611", "31.3B", "Gemma-4-31B decision model (`pip install strands-decider`)", "strands", "Decision Index #9 (72.1 Full); `strands-decider` in-process or `strands-decider serve` + `jev-wire`"),
    ModelSpec("d3-ultra", "vllm-sr/d3-ultra", "26.1B", "Decision 3.0 multimodal System One model (Apache-2.0)", "d3:ultra", "Decision Index #21 (70.2 Full); in-process `AutoModel(..., trust_remote_code=True).system_one()` or free API"),
    ModelSpec("nimble-27b", "bespokelabs/Nimble-v4-max", "27B", "Bespoke Labs calibrated decision model", "jev-wire:URL", "Decision Index #23 (70.0 Full)"),
    ModelSpec("clef-omni", "cloudflare/clef-omni", "30B MoE (3B act)", "Cloudflare multimodal System One decision model (Apache-2.0)", "cloudflare:clef-omni", "Hosted on Cloudflare Workers AI (CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN) or self-host via vLLM `/v1/systemone`"),
    ModelSpec("clef", "cloudflare/clef", "27B", "Cloudflare high-precision multimodal decision model (Apache-2.0)", "cloudflare:clef", "Hosted `@cf/cloudflare/clef` on Workers AI or self-host via vLLM `/v1/systemone`"),
    ModelSpec("clef-flash", "cloudflare/clef-flash", "9B", "Cloudflare low-latency hot-path decision model (Apache-2.0)", "cloudflare:clef-flash", "Hosted `@cf/cloudflare/clef-flash` on Workers AI or self-host via vLLM `/v1/systemone`"),
    ModelSpec("decider-31b", "Mapika/decider-31b", "31B NVFP4", "Gemma-4-31B multimodal System One (Apache-2.0)", "decider:Mapika/decider-31b", "in-process via `decider.infer.Decider`, or `decider.serve_vllm` + `jev-wire`"),
    ModelSpec("meteor-9b", "chiranko/PKU-KCL-Meteor-v1.5-9B", "8.4B", "Qwen3.5-9B one-pass decision model (beats Jev 1.14!)", "meteor", "Top <=10B model (63.6 Full); also 4B / 2B / 0.8B; `Meteor().decide` or `serving/server.py`"),
    ModelSpec("glide-9b", "fastino/GLiDE-9B", "7.9B", "Compact single-pass GLiDE (beats Jev 1.14!)", "fastino:fastino/GLiDE-9B", "62.5 Full; also GLiDE-2B (1.9B)"),
    ModelSpec("d3-nano", "vllm-sr/d3.1-nano", "2.2B", "Compact Decision 3.1 System One (Apache-2.0)", "d3:nano", "in-process `AutoModel(..., trust_remote_code=True).system_one()`"),
    ModelSpec("laya", "convaiinnovations/laya", "421M", "ModernBERT-large, RLCD, 100+ langs via Router", "laya", "`pip install laya`; ~33 ms/question"),
    ModelSpec("decider-2b", "Mapika/decider-2b", "2B", "Qwen3.5-2B decision model, TypeSafe wire format", "decider", "in-process via `decider.infer.Decider`, or `decider.serve` + jev-wire"),
    ModelSpec("nanojev", "C-Tianyu/NanoJev", "0.6B", "Qwen3 + attention Choice head, tiny/fast", "nanojev", "in-process via its `DecisionPredictor`"),
    ModelSpec("verdict", "heman10x/rlcd-modernbert-151m", "151M", "\"Verdict\" RLCD ModernBERT, <35 ms, WebGPU/ONNX", "verdict", "in-process via `rlcd.DecisionEngine` (Verdict-open-jev)"),
    ModelSpec("openjev", "AlexWortega/openjev", "0.8B-35B", "Qwen3.5 NLI cross-encoders + SGLang serving", "jev-wire:URL", "or `ekzhang/openjev-sglang` (Qwen3.6-35B-A3B, radix cache)"),
]


def fetch_decision_index(
    limit: int = 20,
    *,
    max_params_b: float | None = None,
    timeout: float = 15.0,
) -> list[dict]:
    """Fetch live rankings from the Hugging Face Jev Decision Index leaderboard dataset."""
    import math

    if limit is None or isinstance(limit, (bool, float)):
        raise ValueError(f"limit must be an integer >= 1, got {limit!r}")
    try:
        limit = int(limit)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"limit must be an integer >= 1, got {limit!r}") from exc
    if limit < 1:
        raise ValueError(f"limit must be an integer >= 1, got {limit!r}")
    if max_params_b is not None:
        if isinstance(max_params_b, bool):
            raise ValueError(f"max_params_b must be finite and > 0, got {max_params_b!r}")
        try:
            mp = float(max_params_b)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"max_params_b must be finite and > 0, got {max_params_b!r}") from exc
        if not math.isfinite(mp) or mp <= 0.0:
            raise ValueError(f"max_params_b must be finite and > 0, got {max_params_b!r}")
        max_params_b = mp
    if timeout is None or isinstance(timeout, bool):
        raise ValueError(f"timeout must be finite and > 0, got {timeout!r}")
    try:
        tf = float(timeout)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"timeout must be finite and > 0, got {timeout!r}") from exc
    if not math.isfinite(tf) or tf <= 0.0:
        raise ValueError(f"timeout must be finite and > 0, got {timeout!r}")
    timeout = tf
    out: list[dict] = []
    offset = 0
    page = 100
    while len(out) < limit and offset < 2000:
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={DECISION_INDEX_DATASET}&config=leaderboard&split=test&offset={offset}&length={page}"
        )
        try:
            r = httpx.get(url, timeout=timeout, follow_redirects=True)
            r.raise_for_status()
            payload = r.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("rows", []), list):
                raise ValueError(f"unexpected leaderboard response type {type(payload).__name__}")
            rows = [item["row"] for item in payload.get("rows", []) if isinstance(item, dict) and isinstance(item.get("row"), dict)]
        except (httpx.HTTPError, OSError, ValueError, TypeError) as exc:
            raise BackendUnavailable(f"failed to fetch Jev Decision Index from Hugging Face: {exc}") from exc
        if not rows:
            break
        for row in rows:
            params = row.get("params_b")
            if max_params_b is not None:
                if params is None or isinstance(params, bool):
                    continue
                try:
                    p_val = float(params)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(p_val) or p_val > max_params_b:
                    continue
            out.append({
                "rank": row.get("rank"),
                "model": row.get("model"),
                "organization": row.get("organization"),
                "full_score": row.get("full_score"),
                "params_b": params,
                "kind": row.get("kind"),
                "latency_median_ms": row.get("latency_median_ms"),
                "model_url": row.get("model_url"),
                "is_jev": bool(row.get("is_jev")),
            })
            if len(out) >= limit:
                break
        if len(rows) < page:
            break
        offset += page
    return out


class InProcessSystemOne(JudgeBackend):
    """Wrap any object exposing a Jev-shaped call.

    ``fn(state, questions_wire) -> {"answers": {key: answer}}`` (or just the
    answers map).
    """

    prefers_shared_state = True
    max_questions_per_request = 64
    max_concurrency = 1  # local GPU models: serialize

    def __init__(self, fn, name: str, cache_dir=None, **kw):
        super().__init__(cache_dir=cache_dir, **kw)
        if not callable(fn):
            raise TypeError(f"InProcessSystemOne requires a callable fn, got {type(fn).__name__}")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"InProcessSystemOne requires a non-empty name, got {name!r}")
        self._fn = fn
        self.name = name.strip()
        self._label_mass_sum: float = 0.0
        self._label_mass_count: int = 0
        self._infer_lock = threading.Lock()

    @property
    def mean_label_mass(self) -> float | None:
        with self._infer_lock:
            if not self._label_mass_count:
                return None
            return float(self._label_mass_sum / self._label_mass_count)

    def _answer(self, state, questions):
        wire = {k: q.to_wire() for k, q in questions.items()}
        with self._infer_lock:
            res = self._fn(state, wire)
        self.usage.add(requests=1)
        top_lm_recorded = False
        if isinstance(res, dict):
            diag = res.get("diagnostics")
            if isinstance(diag, dict) and diag.get("label_mass") is not None:
                lm = _safe_float(diag["label_mass"], default=float("nan"))
                if lm == lm and abs(lm) != float("inf"):
                    with self._infer_lock:
                        self._label_mass_sum += min(max(lm, 0.0), 1.0)
                        self._label_mass_count += 1
                    top_lm_recorded = True
            raw_answers = None
            for env_key in ("answers", "decisions", "results"):
                if env_key in res and res[env_key] is not None:
                    raw_answers = res[env_key]
                    break
            if raw_answers is None:
                raw_answers = res
        else:
            raw_answers = res

        if isinstance(raw_answers, list):
            answers = _index_list_answers(raw_answers, list(questions.keys()))
        elif isinstance(raw_answers, dict):
            answers = raw_answers
        else:
            raise RuntimeError(f"{self.name}: unexpected answers type {type(raw_answers).__name__}")

        out = {}
        for k, q in questions.items():
            if k not in answers:
                raise RuntimeError(f"{self.name}: missing answer for question {k!r}")
            ans_entry = answers[k]
            if not top_lm_recorded and isinstance(ans_entry, dict):
                q_diag = ans_entry.get("diagnostics")
                raw_q_lm = q_diag.get("label_mass") if isinstance(q_diag, dict) else ans_entry.get("label_mass")
                if raw_q_lm is not None:
                    q_lm = _safe_float(raw_q_lm, default=float("nan"))
                    if q_lm == q_lm and abs(q_lm) != float("inf"):
                        with self._infer_lock:
                            self._label_mass_sum += min(max(q_lm, 0.0), 1.0)
                            self._label_mass_count += 1
            dist_k, parsed_ok = parse_answer_checked(ans_entry, q.options)
            if not parsed_ok:
                _mark_skip_cache(k)
            out[k] = dist_k
        return out


def _need(pkg: str, hint: str):
    try:
        return __import__(pkg, fromlist=["_"])
    except ImportError as e:
        raise BackendUnavailable(f"`{pkg}` is not installed — {hint}") from e


def hf_systemone_judge(
    repo: str,
    *,
    cache_dir=None,
    trust_remote_code: bool = True,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
    **model_kw,
) -> InProcessSystemOne:
    """Any Hugging Face model exposing ``model.system_one(state=..., questions=...)`` (e.g. ``vllm-sr/d3-ultra``)."""
    if not isinstance(repo, str) or not repo.strip():
        raise ValueError(f"repo must be a non-empty string, got {repo!r}")
    if not isinstance(trust_remote_code, bool):
        raise ValueError(f"trust_remote_code must be a boolean, got {trust_remote_code!r}")
    repo = repo.strip()
    tf = _need("transformers", "pip install 'pairsort[hf]'")
    model = tf.AutoModel.from_pretrained(repo, trust_remote_code=trust_remote_code, **model_kw)
    if hasattr(model, "eval"):
        model.eval()
    if not hasattr(model, "system_one"):
        raise BackendUnavailable(f"{repo!r} does not expose .system_one(); use hf:{repo} for causal logit readout")

    def fn(state, questions):
        return model.system_one(state=state, questions=questions)

    return InProcessSystemOne(
        fn,
        f"hf-systemone:{repo}",
        cache_dir,
        max_cost_usd=max_cost_usd,
        max_requests=max_requests,
    )


def d3_judge(
    variant: str | None = None,
    *,
    cache_dir=None,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
    **model_kw,
) -> InProcessSystemOne:
    """vLLM Semantic Router Decision 3.0 models (``ultra`` | ``turbo`` | ``base`` | ``nano`` or full repo)."""
    key = (variant or "").strip() or "ultra"
    repo = D3_VARIANTS.get(key.lower(), key)
    return hf_systemone_judge(
        repo,
        cache_dir=cache_dir,
        max_cost_usd=max_cost_usd,
        max_requests=max_requests,
        **model_kw,
    )


def meteor_judge(
    path: str | None = None,
    *,
    device: str | None = None,
    cache_dir=None,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
) -> InProcessSystemOne:
    """PKU-KCL-Meteor (9B/4B/2B/0.8B) via ``meteor.Meteor().decide(state, questions)``."""
    if path is not None and not isinstance(path, str):
        raise ValueError(f"path must be a string or None, got {path!r}")
    if device is not None and not isinstance(device, str):
        raise ValueError(f"device must be a string or None, got {device!r}")
    clean_path = path.strip() if isinstance(path, str) else ""
    clean_device = device.strip() if isinstance(device, str) else ""
    mod = _need("meteor", "clone chiranko/PKU-KCL-Meteor-v1.5-9B and add it to PYTHONPATH")
    kw = {}
    if clean_path:
        kw["model_path"] = clean_path
    if clean_device:
        kw["device"] = clean_device
    model = mod.Meteor(**kw) if kw else mod.Meteor()
    return InProcessSystemOne(
        model.decide,
        f"meteor:{clean_path or 'default'}",
        cache_dir,
        max_cost_usd=max_cost_usd,
        max_requests=max_requests,
    )


def karpo_judge(
    repo: str = "MachinePulseAI/karpo-decision-31B",
    *,
    device: str = "cuda",
    cache_dir=None,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
) -> InProcessSystemOne:
    """MachinePulse karpo-decision-31B (Decision Index #3, Apache-2.0) in process."""
    from pathlib import Path

    if not isinstance(repo, str) or not repo.strip():
        raise ValueError(f"repo must be a non-empty string, got {repo!r}")
    if not isinstance(device, str) or not device.strip():
        raise ValueError(f"device must be a non-empty string, got {device!r}")
    repo = repo.strip()
    device = device.strip()
    mod = _need(
        "karpo_decision.decider",
        'pip install "karpo-decision @ git+https://github.com/machinepulse-ai/karpo-decision"',
    )
    path = repo
    if not Path(repo).exists():
        hub = _need("huggingface_hub", "pip install huggingface_hub")
        path = hub.snapshot_download(repo)
    decider = mod.Decider.from_pretrained(path, device=device)

    def fn(state, questions):
        return decider.decide({"state": state, "questions": questions})

    return InProcessSystemOne(
        fn,
        f"karpo:{repo}",
        cache_dir,
        max_cost_usd=max_cost_usd,
        max_requests=max_requests,
    )


def strands_judge(
    repo: str = "StrandsAgents/strands-decider-31B-gemma4-v2-2611",
    *,
    device: str = "cuda",
    cache_dir=None,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
) -> InProcessSystemOne:
    """Strands Agents Decider v2 (Decision Index #9) via ``pip install strands-decider``."""
    if not isinstance(repo, str) or not repo.strip():
        raise ValueError(f"repo must be a non-empty string, got {repo!r}")
    if not isinstance(device, str) or not device.strip():
        raise ValueError(f"device must be a non-empty string, got {device!r}")
    repo = repo.strip()
    device = device.strip()
    core = _need("strands_decider.core", "pip install strands-decider")
    decision = _need("strands_decider.decision", "pip install strands-decider")
    engine = decision.load_decision_engine(repo, device=device)

    def fn(state, questions):
        req = core.Request.model_validate({"state": state, "questions": questions})
        resp = engine.evaluate(req)
        return resp.model_dump() if hasattr(resp, "model_dump") else resp

    return InProcessSystemOne(
        fn,
        f"strands:{repo}",
        cache_dir,
        max_cost_usd=max_cost_usd,
        max_requests=max_requests,
    )


def laya_judge(
    cache_dir=None,
    model: str | None = None,
    *,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
) -> InProcessSystemOne:
    """convaiinnovations/laya via its Router (`pip install laya`)."""
    if model is not None and not isinstance(model, str):
        raise ValueError(f"model must be a string or None, got {model!r}")
    clean_model = model.strip() if isinstance(model, str) else ""
    laya = _need("laya", "pip install laya")
    router = laya.Router(preload=False)

    def fn(state, questions):
        # Laya takes the questions map as {key: {type, instructions, criteria}}.
        return router.predict(state, questions, model=clean_model) if clean_model else router.predict(state, questions)

    return InProcessSystemOne(
        fn,
        f"laya:{clean_model or 'router'}",
        cache_dir,
        max_cost_usd=max_cost_usd,
        max_requests=max_requests,
    )


def decider_judge(
    repo: str = "Mapika/decider-2b",
    cache_dir=None,
    *,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
) -> InProcessSystemOne:
    """Mapika/decider-* (decider-2b, decider-31b) via `decider.infer.Decider(...).system_one`."""
    if not isinstance(repo, str) or not repo.strip():
        raise ValueError(f"repo must be a non-empty string, got {repo!r}")
    repo = repo.strip()
    infer = _need("decider.infer", "install decider-ai (`pip install decider-ai`) or add Mapika/decider to PYTHONPATH")
    d = infer.Decider(repo)
    return InProcessSystemOne(
        d.system_one,
        f"decider:{repo}",
        cache_dir,
        max_cost_usd=max_cost_usd,
        max_requests=max_requests,
    )


def nanojev_judge(
    path: str | None = None,
    device: str = "cuda:0",
    cache_dir=None,
    *,
    max_cost_usd: float | None = None,
    max_requests: int | None = None,
) -> InProcessSystemOne:
    """C-Tianyu/NanoJev via its bundled `DecisionPredictor`."""
    if path is not None and not isinstance(path, str):
        raise ValueError(f"path must be a string or None, got {path!r}")
    if not isinstance(device, str) or not device.strip():
        raise ValueError(f"device must be a non-empty string, got {device!r}")
    device = device.strip()
    clean_path = path.strip() if isinstance(path, str) else ""
    if not clean_path:
        hub = _need("huggingface_hub", "pip install huggingface_hub")
        clean_path = hub.snapshot_download(
            "C-Tianyu/NanoJev",
            revision="unified-games-v1",
            allow_patterns=["best.safetensors", "config.json", "backbone_config/*", "tokenizer/*", "source/*"],
        )
    scripts_dir = f"{clean_path}/source/scripts"
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    mod = _need("predict_toy_decisions", "NanoJev source scripts not found in snapshot")
    model = mod.DecisionPredictor(clean_path, device_name=device, precision="bf16", disable_native_triton=True)

    def fn(state, questions):
        out = model.predict({"states": [{"id": "s", "state": state, "questions": questions}]})
        if isinstance(out, dict) and "states" in out:
            states = out["states"]
            if not isinstance(states, list) or not states:
                raise RuntimeError("nanojev: model.predict returned empty 'states'")
            out = states[0]
        if isinstance(out, list):
            if not out:
                raise RuntimeError("nanojev: model.predict returned empty list")
            out = out[0]
        return out

    return InProcessSystemOne(
        fn,
        "nanojev",
        cache_dir,
        max_cost_usd=max_cost_usd,
        max_requests=max_requests,
    )


class VerdictJudge(JudgeBackend):
    """heman10x/rlcd-modernbert-151m ("Verdict") via `rlcd.DecisionEngine`."""

    name = "verdict"
    prefers_shared_state = True
    max_questions_per_request = 64
    max_concurrency = 1

    def __init__(
        self,
        cache_dir=None,
        *,
        max_cost_usd: float | None = None,
        max_requests: int | None = None,
    ):
        super().__init__(cache_dir=cache_dir, max_cost_usd=max_cost_usd, max_requests=max_requests)
        self._rlcd = _need("rlcd", "git clone Heman10x-NGU/Verdict-open-jev && pip install -e .")
        self._engine = self._rlcd.DecisionEngine()
        self._infer_lock = threading.Lock()

    def _answer(self, state, questions):
        import json

        ctx = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        queries = []
        for q in questions.values():
            instr = q.instructions if isinstance(q.instructions, str) else json.dumps(q.instructions)
            opts = [self._rlcd.Option(id=k, description=str(v if v is not None else k)) for k, v in q.options.items()]
            queries.append(self._rlcd.Choice(question=instr, options=opts))
        with self._infer_lock:
            result = self._engine.evaluate(context=ctx, queries=queries)
        self.usage.add(requests=1)
        if len(result.results) != len(questions):
            raise RuntimeError(f"verdict: expected {len(questions)} results, got {len(result.results)}")
        out = {}
        for (k, q), r in zip(questions.items(), result.results):
            probs = getattr(r, "probabilities", None) or getattr(r, "probs", None)
            payload: dict = {}
            if isinstance(probs, (dict, list)):
                payload["probabilities"] = probs
            sel_id = getattr(r, "selected_option_id", None)
            if sel_id is not None:
                payload["choice"] = sel_id
            conf = getattr(r, "confidence", None)
            if conf is not None:
                payload["confidence"] = conf
            dist_k, parsed_ok = parse_answer_checked(payload, q.options)
            if not parsed_ok:
                _mark_skip_cache(k)
            out[k] = dist_k
        return out


class HFCausalChoiceJudge(JudgeBackend):
    """Any Hugging Face causal LM as a judge: next-token letter logits.

    The generic fallback for open checkpoints without a dedicated head. Uses
    the same prompt as the OpenRouter judge and reads the softmax over the
    option-letter tokens directly from the logits.
    """

    prefers_shared_state = False
    max_concurrency = 1

    def __init__(
        self,
        repo: str,
        device: str | None = None,
        cache_dir=None,
        *,
        max_cost_usd: float | None = None,
        max_requests: int | None = None,
    ):
        super().__init__(cache_dir=cache_dir, max_cost_usd=max_cost_usd, max_requests=max_requests)
        if not isinstance(repo, str) or not repo.strip():
            raise ValueError(f"repo must be a non-empty string, got {repo!r}")
        if device is not None and (not isinstance(device, str) or not device.strip()):
            raise ValueError(f"device must be a non-empty string or None, got {device!r}")
        self.repo = repo.strip()
        self.name = f"hf:{self.repo}"
        tf = _need("transformers", "pip install 'pairsort[hf]'")
        torch = _need("torch", "pip install torch")
        self._torch = torch
        self.tok = tf.AutoTokenizer.from_pretrained(self.repo)
        try:
            self.model = tf.AutoModelForCausalLM.from_pretrained(self.repo, dtype="auto")
        except TypeError:
            self.model = tf.AutoModelForCausalLM.from_pretrained(self.repo, torch_dtype="auto")
        self.device = device.strip() if isinstance(device, str) else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self._label_mass_sum: float = 0.0
        self._label_mass_count: int = 0
        self._infer_lock = threading.Lock()
        self._letter_id_groups: list[list[int]] = []
        for L in LETTERS:
            ids: list[int] = []
            for variant in (L, f" {L}", L.lower(), f" {L.lower()}"):
                toks = self.tok.encode(variant, add_special_tokens=False)
                if len(toks) == 1 and toks[0] not in ids:
                    ids.append(toks[0])
            if not ids:
                toks = self.tok.encode(L, add_special_tokens=False)
                if not toks:
                    raise RuntimeError(f"hf:{self.repo}: tokenizer produced no token ids for option letter {L!r}")
                ids.append(toks[-1])
            self._letter_id_groups.append(ids)

    @property
    def cache_id(self) -> str:
        from .providers import PROMPT_VERSION

        return f"hf:{self.repo}:{PROMPT_VERSION}"

    @property
    def mean_label_mass(self) -> float | None:
        with self._infer_lock:
            if not self._label_mass_count:
                return None
            return float(self._label_mass_sum / self._label_mass_count)

    def _answer(self, state, questions):
        from .openrouter import SYSTEM, render_prompt

        out = {}
        for k, q in questions.items():
            prompt, keys = render_prompt(state, q)
            if getattr(self.tok, "chat_template", None):
                msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
                try:
                    text = self.tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            else:
                text = f"{SYSTEM}\n\n{prompt}\n"
            with self._infer_lock:
                ids = self.tok(text, return_tensors="pt").to(self.device)
                with self._torch.no_grad():
                    logits = self.model(**ids).logits[0, -1].float()
                # Aggregate probability mass across single-token variants (e.g. "A", " A", "a", " a").
                group_logits = self._torch.stack([
                    self._torch.logsumexp(logits[grp], dim=0) for grp in self._letter_id_groups[: len(keys)]
                ])
                lm = float(self._torch.exp(self._torch.logsumexp(group_logits, dim=0) - self._torch.logsumexp(logits, dim=0)).item())
                if lm == lm and abs(lm) != float("inf"):
                    self._label_mass_sum += min(max(lm, 0.0), 1.0)
                    self._label_mass_count += 1
                sel = group_logits.softmax(-1).tolist()
            if len(sel) != len(keys) or not all(isinstance(v, (int, float)) and v == v and abs(v) != float("inf") for v in sel):
                _mark_skip_cache(k)
                sel = [1.0 / len(keys)] * len(keys)
            out[k] = dict(zip(keys, sel))
            self.usage.add(requests=1)
        return out
