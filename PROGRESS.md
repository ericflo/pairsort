# pairsort — progress

_Last updated: 2026-12-06_

## Works (all committed + pushed to github.com/ericflo/pairsort)
- **Core**: `pairwise.py` (P_ij matrix, symmetrize, clip), `couple.py` (PKPD Eq.7 — exact on consistent
  matrices; Bradley–Terry MM with stderr; win-rate baseline), `calibrate.py` (temperature scaling, ECE,
  reliability, profiles), `schedule.py` (round robin, balanced random, Swiss, active), `blend.py`
  (z / rank-gauss normalization, Option A logistic-regression blend, Option B meta-judge, Option C
  pairwise meta, Jev-as-referee), `sorter.py` (PairSorter: schedule → judge both orders → calibrate →
  couple → fuse → accept/abstain, full audit log).
- **Budgets / adaptive** (Addendum 2): `--max-pairs`, `--pair-strategy {round-robin,random,swiss,active,referee}`,
  adaptive stopping on Kendall-τ stability (`--tau-threshold`, `--patience`), referee Choice call with STOP,
  pairs_used/pairs_possible + stop reason in the audit log.
- **Backends**: Jev via OpenRouter (`typesafe/jev-1.13`, Decisions API `/api/alpha/decisions` default, System One
  `/api/v1/systemone` optional) as the default; generic LLM fallback `deepseek/deepseek-v4.1-flash` with token
  logprobs (`provider.require_parameters` so only logprob-capable providers serve it); TypeSafe direct;
  generic jev-wire client; in-process adapters for Laya, Decider, NanoJev, Verdict, HF causal LMs; registry
  incl. Decision-1.0 Kai/Nox, Solomon, scorer-v2b, openjev; `pairsort serve` /v1/systemone shim.
- **Eval + figures** (Addendum 1): `pairsort/eval.py` (synthetic offline + real-judge, AUC-ROC per dimension
  and fused, Kendall τ / Spearman, ECE, cost), `examples/make_plots.py` → `examples/figures/*.png`
  (ROC, AUC per stage, calibration, τ-vs-pairs, guards, paper ranking). Results JSON in `examples/results/`.
- **CLI**: `pairsort sort | insert | explain | diff | merge | compare | audit | calibrate | eval | agreement | backends | estimate | mcp | cache | serve | demo`.
- **Tests**: 207 passing (`pytest`, offline, ~5.5 s).
- **README** with figures, results tables, backends table, Jev wire mapping, reproduction commands.

## Real-judge results (DeepSeek-V4.1-Flash fallback, 16 papers, 720 judgments, $0.050)
AUC coupled: evidence 0.931, relevance 0.980, contribution 0.965; fused 0.989, Kendall τ 0.875.
Active + adaptive stop: τ 0.858 with 80/120 pairs.

## Summary Showdown (Addenda 4 + 5)
- `examples/summary_showdown.py` (collect → grade → rank → plots): top-100 most-used OpenRouter models (rankings
  dataset, 365-day window, cost-capped) summarized the PKPD paper ($0.78). Reference grader Claude Sonnet 5 with a
  9-fact checklist ($1.83, evaluation only). Ranking: 6 pairwise dimensions (3 with the paper in context), active
  schedule, max 400 of 4,950 pairs, jury of DeepSeek-V4.1-Flash + Gemma-4-31B + Nemotron-3.5-Lightning (same pairs),
  pooled BT per dimension. Jev joins automatically when reachable.
- `examples/showdown_plots.py`: figures, `examples/SHOWDOWN.md`, `docs/data/showdown.json`, and the README lead section
  (generated between `<!-- showdown:start/end -->` markers).
- GitHub Pages site in `docs/` (enabled: https://ericflo.github.io/pairsort/): hero leaderboard, pairwise voting game,
  "you agree most with X", prefilled-issue ballot submission (`.github/ISSUE_TEMPLATE/human-ballot.yml`), pluggable
  `submit_endpoint` in `docs/config.js`.
- `pairsort/agreement.py` + `pairsort agreement`: per-judge agreement rate (Wilson CI), Cohen's kappa, human-BT vs judge
  rank correlation, judge-vs-judge baseline, figure + `docs/data/agreement.json`.

## Jev
- Eric allowed the TypeSafe provider (2026-09-22). Jev via OpenRouter now works: 16-paper eval 720 judgments in 12
  requests for $0.0039 (fused AUC 0.994, referee said STOP at 24/120 pairs); showdown jury member 4,800 judgments in
  7 s for $0.107.

## Evals (all with ground truth stated on every figure and page)
- verifiable (exact planted counts, fictional docs), market (realized Fri→Mon returns from pre-open 8-Ks; Jev τ +0.14, p=0.035),
  degradation ladder (logged damage ops), code runtime (sandboxed timing, 25 solutions), cross-lingual (EN/ES/DE/JA from
  templates), weather (predictions for 2026-09-24 committed 05:26 UTC; resolve Action runs daily 13:30 UTC),
  synthetic + 16 fictional papers.
- Figures: one house style (examples/viz.py, Libre Franklin bundled); generators: eval_figs.py, showdown_figs.py, weather_plots.py.
- Docs: README is short; details in docs/*.md, rendered as Pages subpages (Jekyll, docs/_layouts/default.html).

## API ergonomics (2026-09-23)
- `pairsort.sort(items, "question")` one-liner, `pairsort.compare(a, b, q)`, `pairsort.sorter()` builder, `FunctionJudge`
  (any `f(question, a, b)` is a judge); questions/items/judges accepted in every natural shape; `SortResult.sorted/best/
  top/scores/ids`, iterable, pretty repr. `PairSorter` accepts the same easy forms. CLI: positional questions, stdin (`-`),
  `--top`, `--budget`, `--judge`, `--format text`, `pairsort compare`. Auto coupling uses BT for hard votes.
- docs/quickstart.md == examples/quickstart.py (fresh run 4.1 s on the real judges). tests/test_api.py (17 tests).

## Rename + PyPI (2026-09-23)
- Whole project renamed to pairsort (repo ericflo/pairsort, package, CLI, class PairSorter, site ericflo.github.io/pairsort/);
  no aliases; zero old-name references in the tree (grep-verified).
- PyPI: pairsort 0.1.0 (tag v0.1.0) , 0.2.0 (tag v0.2.0, keyword questions) and 0.3.0 (tag v0.3.0, question weights + blended table) published via trusted publishing.
  Next release: bump version in pyproject.toml + pairsort/__init__.py, push tag vX.Y.Z (only when Eric asks).

## Multi-question UX + site restructure (2026-09-23)
- Homepage is library-first and Jev-led (hero quickstart, "Several questions, one ranking", a replay of a real Jev run,
  Jev vs the other judges with costs, showdown taste, roadmap); the Summary Showdown lives at summary-showdown.html;
  evals hub at evals.html.
- Question weights: `Dimension(weight=)`, Python `useful=("Which ...?", 2)` / `{"question": ..., "weight": 2}`, CLI
  `useful:2="Which ...?"`. `SortResult.table()` shows P(best) + each question's rank; `SortResult.shares()`.
  CLI footer in plain English (blend shares, judgments + cost, clear/too-close verdict); help text without
  "(default: None)" noise; shell-split questions are rejected with a hint. Released as 0.3.0.

## Audit & Craft Cycles (2026-12-05)
- **Cycle 1 — Core Math, Algorithms & Speed**:
  - `couple.py`: safeguarded damped Newton–Raphson Bradley–Terry (converges in ~5–12 iters, exact MAP without mid-loop scale drift), exact centered Laplace covariance `Coupled.cov` + `pair_stderr()` + `ci()`, fast $O(1)$ overflow-safe `implied(i, j)`, and Wu–Lin–Weng (JMLR 2004, Eq. 14) coupler (`wlw`).
  - `schedule.py`: vectorized D-optimal batch `active_pairs` using full Laplace covariance $\Sigma_{ii}+\Sigma_{jj}-2\Sigma_{ij}$ with sequential Sherman–Morrison rank-1 batch updates (prevents batch clustering, auto-bridges disconnected components), `focus_top_k` acquisition weighting, large-$K$ ($>800$) candidate-pool fallback, and scale-invariant `swiss_pairs`.
  - `metrics.py` & `calibrate.py` & `pairwise.py`: $O(K \log K)$ Knight's algorithm for exact `kendall_tau` (~2,000× faster at $K=2000$), NaN-safe metrics, `ndcg` & `rbo`, safeguarded Newton `fit_temperature`, `adaptive_ece`, `brier_skill_score`, forward-compatible `Profile.load`, `position_bias`, `connected_components`, and exact matrix-trace `intransitivity_rate`.
  - `blend.py` & `sorter.py`: tie-preserving midrank `rank_gauss`, Armijo-damped `_logreg`, exact multi-dim covariance propagation in `LinearBlend.fuse()`, Bayesian Laplace `pairwise_meta` update (uses `meta_weight`, fixes overlapping-pair rank corruption), eliminated double BT fits & repeated `json.dumps`, per-run delta `usage`, `K=1` support, budget-safe `refine_rounds`, strict JSON `referee`, `SortResult.diagnostics()`, `win_prob(..., ci=True)`, correlated `rank_intervals()`, `markdown()`, and synthetic eval (`--quick --k 24`) sped up 2.7× (13.0s → 4.8s) with `active_adaptive` using fewer pairs (222 → 204) at higher τ (0.779 → 0.797).
- **Cycle 2 — Reliability, Security, Prompt Engineering & DX**:
  - Fixed `httpx.HTTPError` retry bypass in `jev.py` and `openrouter.py` + added HTTP `Retry-After` parsing, thread-safe `_http_lock` / `_probe_lock`, `close()` lifecycle, `BudgetExceededError` / `max_cost_usd` / `max_requests` circuit breakers, multi-process atomic disk caching + in-memory LRU + in-batch deduplication, and fixed a silent pre-existing cache-key bug where `sort_keys=True` collapsed `meta_fwd`/`meta_rev`.
  - Hardened prompts (`PROMPT_VERSION = "pairsort-choice-v2"`, XML delimiters & tag escaping, prefix-cache layout), whitespace-token-0 logprob rescue, non-greedy verbal JSON + valid-letter-only parsing, lazy zero-probe `FallbackJudge` with shared-state unpacking, and `HFCausalChoiceJudge` multi-token letter aggregation + base-model fallback.
  - Fixed `api.py` (immutable copy-on-write `Sorter` + weighted tuples, non-mutating `as_dimensions`, single-batch `compare()`, `FunctionJudge` validation, `reserved_names()`), `io.py` (`id=0`, uppercase suffixes, UTF-8), `cli.py` (`--top` table, `1 order` footer, accurate `--dry-run`, NaN-safe `calibrate`), `serve.py` (413 body limit, real delta usage, `/alpha/decisions`), and `agreement.py` (missing fields, overflow-safe `sigmoid`, tie tracking).
- **Cycle 3 — Direct Providers, Multi-Judge Juries & Native Async**:
  - Zero-dependency REST backends (`providers.py`): `OpenAICompatJudge` (13 presets: `openai`, `deepseek`, `groq`, `cerebras`, `together`, `fireworks`, `xai`/`grok`, `mistral`, `ollama`, `lmstudio`, `vllm`, `sglang`, `litellm`, plus `openai-compat:URL#MODEL`), `AnthropicJudge` (ephemeral prompt caching + forced tool output), `GeminiJudge` (`responseLogprobs` + JSON fallback), and `FastinoJudge` (`fastino` / GLiDE System One API). Caller-supplied `pricing=(in, out)` only (no hardcoded stale pricing tables).
  - `JuryJudge` (`jury.py`): parallel multi-judge ensemble with calibrated log-odds (`logit`) or linear (`mean`) pooling, per-judge temperatures, fault tolerance (`min_judges`), Jensen–Shannon disagreement tracking, `jury:A+B` spec, and `judge=[j1, j2]` list shorthand.
  - End-to-end native `async`/`await` (`asort`, `acompare`, `ainsert`, `PairSorter.asort`, `JudgeBackend.asystem_one`, `httpx.AsyncClient`), structured `on_event` hooks, and `pairsort.estimate` / `pairsort estimate`.
- **Cycle 4 — Optimal Agentic Use, MCP Server, Incremental Insertion & Jev Decision Index Refresh**:
  - Zero-dependency stdio MCP server (`pairsort/mcp.py`, `pairsort mcp`) + native OpenAI/Anthropic/Gemini agent tool schemas & dispatcher (`pairsort/tools.py`).
  - Incremental $O(M \log K)$ insertion (`pairsort.insert` / `ainsert` / `PairSorter.insert`) expanding existing `PairwiseMatrix` objects without re-judging old pairs.
  - Zero-dependency duck-typed `pairsort.sort_dataframe` (Pandas, Polars, list-of-dicts), CLI `--format jsonl|csv|markdown`, and `pairsort cache stats|clear`.
  - Refreshed `open_models.py` against the live December 2026 **Jev Decision Index** (edition 0.4.1, 300+ models): added `reax-1.4`, `karpo-31b`, `glide-27b/9b`, `strands-31b`, `d3-ultra/nano`, `nimble-27b`, `decider-31b`, `meteor-9b`, new `hf_systemone_judge` / `d3_judge` / `meteor_judge` adapters, and live `fetch_decision_index()` (`pairsort backends --leaderboard`).
- **Cycle 5 — Lossless Persistence, Statistical Confidence Stopping, CV Calibration & Architecture Deduplication**:
  - `sorter.py`: lossless `SortResult.save()` / `load()` / `from_dict()` persisting `pairwise_counts` and `fused_log_strength`; Bayesian Laplace top-$k$ separation stopping (`stop_confidence`) + top-$k$ RBO adaptive stopping when `focus_top_k` is set; shared sync/async state-machine helpers eliminating ~140 lines of duplication between `sort()` and `asort()`.
  - `calibrate.py` & `cli.py`: added `calibrate_profile()` with item-level out-of-fold cross-validated ECE, adaptive ECE, NLL, and Brier reporting (accepting both array and `{id: value}` dict labels) and wired into `pairsort calibrate --cv-folds`; added `pairsort insert RESULT.json NEW_ITEMS QUESTION...` stateful CLI subcommand and `--stop-confidence` across CLI, `Sorter`, and `pairsort/tools.py`.
  - `backends/providers.py`, `backends/open_models.py`, `backends/jev.py`: extracted `_HTTPJudgeBase` deduplicating sync/async HTTP client lifecycle across OpenAI-compat, Anthropic, and Gemini; added direct `karpo_judge` (`--judge karpo`, Decision Index #3) and `strands_judge` (`--judge strands`, Decision Index #9); fixed `parse_answer()` and `InProcessSystemOne` to handle direct `{option: prob}` maps and `"decisions"`/`"results"` response envelopes without silently falling back to uniform 0.5.
  - Typing craft: achieved 0 missing public return-type annotations across all modules (`109` tests passing).
- **Cycle 6 — Large-$K$ PCG Speedup, Partial Budget Results, Explainability, Polyglot HTTP API & Docs Refresh**:
  - `couple.py`, `schedule.py`, `sorter.py`: added Jacobi-preconditioned Conjugate Gradient (`_pcg_solve`) for Bradley–Terry Newton steps at $K \ge 64$ (extending exact Newton up to $K \le 2048$), round-to-round warm-starting (`init`), adaptive `compute_cov` ($K \le 128$ during active rounds, full `cov` on final fit up to $K \le 256$), and 1D candidate-shortlist Sherman–Morrison active updates — cutting $K=200$ active sorting from **4,076 ms → 271 ms (15× faster)** and $K=500$ (2,500 pairs) from **>10 s timeout → 858 ms**.
  - `backends/base.py`, `sorter.py`, `cli.py`: `BudgetExceededError.partial_result` now preserves the coupled `SortResult` of all completed pairs on mid-sort spend/request limit hits (both sync & async), and `pairsort sort --json` auto-saves the partial ranking before exiting with code 3.
  - `sorter.py` & `cli.py`: added `SortResult.explain(item=None)` and `SortResult.explain_text()` (rank CI, direct win/loss record, strongest wins, toughest losses, neighbor `win_prob` CIs, and overall #1 vs #2 + biggest upsets) plus `pairsort explain RESULT.json [ITEM_ID]`.
  - `serve.py`, `tools.py`, `mcp.py`: expanded `pairsort serve` with polyglot `POST /v1/sort`, `POST /v1/compare`, `POST /v1/estimate`, and `--cors` / `OPTIONS` preflight support; added MCP 2025-03-26 `ToolAnnotations` (`readOnlyHint`, `openWorldHint`, etc.) and a 16 MiB `Content-Length` OOM guard in `mcp.py`.
  - Refreshed `README.md`, `docs/judges.md`, `docs/usage.md`, and `docs/quickstart.md` to reflect all Cycles 1–6 capabilities and the Dec 2026 Jev Decision Index 0.4.1 ecosystem (`114` tests passing).
- **Cycle 7 — Concurrency Safety, Durable Chunk Caching, Bayesian Meta-Judge Pooling & Provider Hardening**:
  - `backends/jury.py` & `sorter.py`: fixed concurrent usage double-counting race condition in `JuryJudge._answer`/`_aanswer` via atomic lock-safe monotonic `_sync_member_usage()`, eliminated 3-level nested threadpool creation (`_allow_pool=False`), added `per_judge_usage()` and `disagreement_summary()`, and surfaced persistent `jury_disagreement` inside `SortResult.diagnostics()`.
  - `backends/base.py`: persisted each completed chunk immediately to disk cache inside `system_one`/`asystem_one` so paid answers are never lost when a sibling chunk hits `BudgetExceededError` or a transient error; added `1..26` candidate bounds checks on `judge()`/`ajudge()`.
  - `blend.py`: fixed Option B `_meta_judge_post` to perform true mass-preserving Bayesian log-pooling (`mass * softmax(score)`) instead of pasting permuted old posterior values (allowing decisive meta-judges to widen close top-2 gaps honestly and guaranteeing exact identity at `alpha=0`).
  - `backends/providers.py`: deduplicated all 6 HTTP retry loops onto `_HTTPJudgeBase._post_with_retry`/`_apost_with_retry`, scaled verbal/tool-use `max_tokens` dynamically with option count (`max(160, 24 * n_options + 64)`) to prevent multi-option `referee`/`meta` JSON truncation, and validated non-empty / `<= 26` options (`118` tests passing).
- **Cycle 8 — Strict RFC-8259 JSON, Pythonic `key=`, Order-Flip Rate, Ranking Diff & Unified HTTP Base**:
  - `sorter.py`, `serve.py`, `mcp.py`, `cli.py`: added recursive `_sanitize_json()` (`NaN`/`±Inf` → `None`) with `allow_nan=False` across `SortResult.to_dict()`/`to_json()`, `POST /v1/sort`, `pairsort mcp`, and `pairsort eval --out` — preventing invalid bare `NaN` tokens from breaking JS/TS/Go/Rust/MCP JSON parsers.
  - `api.py`: added Pythonic `key: Callable[[Any], Any] | None = None` to `as_items()`, `sort()`, `asort()`, `insert()`, `ainsert()`, and `Sorter.key(fn)` (just like built-in `sorted(objs, key=...)`) so custom dataclasses/Pydantic/ORM objects can be judged cleanly while returning the caller's exact objects.
  - `sorter.py` & `cli.py`: added `order_flip_rate` (overall & per-dim) to `SortResult.diagnostics()["position_bias"]` and `explain_text()`; added `SortResult.compare_with(other)` / `compare_text()` (Kendall τ, Spearman, RBO, top-$k$ overlap, pairwise agreement, mean $|\Delta P|$, biggest rank shifts) and `pairsort diff RESULT_A.json RESULT_B.json`.
  - `backends/_http.py`, `backends/jev.py`, `backends/providers.py`, `eval.py`: extracted shared `_HTTPJudgeBase` into `backends/_http.py` so all four REST backends (`JevWireJudge`, `OpenAICompatJudge`, `AnthropicJudge`, `GeminiJudge`) share one transport/retry implementation (~100 duplicated lines removed); closed backend cleanly in `cli.py:cmd_eval`; added `wlw_full`/`wlw_sparse` to `eval.py:synthetic_suite` (`123` tests passing).
- **Cycle 9 — Context-Window Guard, Sharded/Multi-Judge Merging, Disconnected BT Safety, BOM/TSV I/O & Expanded Providers**:
  - `sorter.py`: added `max_shared_chars=80_000` context-window guard so `state_mode="auto"` automatically switches to per-pair states on large long-document corpora while preserving shared-state batching and cache reuse for normal runs.
  - `pairwise.py`, `sorter.py`, `cli.py`: added pure `PairwiseMatrix.merge(other, weight=1.0)`, `SortResult.merge(other, weight=1.0)` (aligning items by ID across union item sets and re-coupling pooled observations across shared dimensions), and `pairsort merge RESULT_A.json RESULT_B.json ... --out MERGED.json`.
  - `couple.py`: fixed `bradley_terry(..., prior=0.0)` on disconnected comparison graphs by pinning component nullspaces cleanly without repeated `LinAlgError` fallback retries.
  - `io.py`: switched file reads to `utf-8-sig` (Excel/Windows BOM safe), skipped blank CSV/TSV rows, and added native `.tsv` support.
  - `backends/providers.py`, `backends/__init__.py`, `api.py`: added 4 zero-dependency OpenAI-compatible presets — `hf-router` (alias `huggingface`, Hugging Face Inference Providers via `HF_TOKEN`), `deepinfra`, `nebius`, and `perplexity` (`128` tests passing).
- **Cycle 10 — Negative Dimension Weights, Statistical Equivalence Tiers, OpenAI Reasoning Hardening & Zero-Hygiene Sweep**:
  - `sorter.py` & `cli.py`: fixed silent sign-drop bug in `PairSorter._fuse()` when dimensions carried equal negative weights (e.g. `weight=-1.0` to minimize cost/risk), added signed weight parsing (`cost:-1="Which costs more?"`) and signed blend-footer display in CLI.
  - `sorter.py`: added Chatbot-Arena-style statistical equivalence clustering via `SortResult.tiers(level=0.95)` (sequential Laplace CI separation from each tier leader) and integrated `tiers_95` into `SortResult.explain()` and `explain_text()`.
  - `backends/providers.py`: hardened OpenAI reasoning models (`o1`/`o3`/`o4`/`gpt-5`) by skipping wasted failing `logprobs` probes in `auto` mode, setting `reasoning_effort="low"`, and allocating `max_completion_tokens >= 512` so hidden reasoning tokens don't starve verbal JSON probabilities.
  - Hygiene & packaging: removed all 5 leftover unused imports (`0` unused imports, `0` missing public return annotations, `0` deprecation warnings), verified clean 143 KB wheel / 163 KB sdist build with `uv build`, and added adversarial fuzz regressions (`132` tests passing).
- **Cycle 11 — FallbackJudge Mid-Batch Hardening, Open-Model Polish, Coupling Agreement & Agent Output Enrichment**:
  - `backends/openrouter.py`: fixed `FallbackJudge.system_one_many`/`asystem_one_many` mid-batch fallback crash when request 0 hits primary's cache and a later request raises `BackendUnavailable`, and rolled `primary.usage` into `fallback.usage` once on fallback so caller delta usage can never go negative.
  - `backends/open_models.py`: added `model.eval()` in `hf_systemone_judge` (disabling dropout during inference), wrapped offline/HTTP errors in `fetch_decision_index` as clean `BackendUnavailable` (CLI exit code 2), and forwarded `**kw` (`max_cost_usd`, `max_requests`) in `InProcessSystemOne`.
  - `sorter.py`, `tools.py`, `docs/usage.md`: added concordance-style `coupling_agreement` to `SortResult.diagnostics()` and `explain_text()` (giving 0.5 credit to coupled ties on decisive observed pairs); exposed `top2` and `tiers_95` directly in `pairsort_sort` agent/MCP tool responses; empirically tested and rejected `both_orders="auto"` after benchmarking showed lower Kendall τ under moderate bias (`135` tests passing).
- **Cycle 12 — $O(M \cdot K)$ Active Insert, Bounded Referee Prompts & Gemini Structured Schema**:
  - `sorter.py`: replaced $O(K_0^2)$ skip-set allocation in `_insert_active_pairs` with a direct $O(M \cdot K)$ D-optimal Sherman–Morrison selector strictly over pairs touching newly inserted items (both old-vs-new and new-vs-new); warm-started `_couple_all_bt`, chunked Round-1 anchor batches, and attached `BudgetExceededError.partial_result` on mid-insertion budget hits (both sync & async).
  - `blend.py`: capped referee candidate options at `25` (`<= 26` total with `STOP`, preventing >26-letter crashes on LLM judges) and truncated `state["ranking"]` on large $K > 30$ to top-20 plus candidate endpoints to eliminate prompt bloat.
  - `backends/providers.py`: added native Gemini `responseSchema` in verbal mode for constrained JSON decoding, and expanded `_parse_verbal_response` to unwrap `{"scores": ...}`, `{"distribution": ...}`, and `{"choice": ..., "confidence": ...}` replies (`138` tests passing).
- **Cycle 13 — Read-Only Cache Resilience, HTTP `/v1/insert` Endpoint & CLI/Docs Polish**:
  - `backends/base.py`, `api.py`, `cli.py`: added `default_cache_dir()` (automatically falling back to `XDG_CACHE_HOME`/`~/.cache/pairsort` or `tempfile.gettempdir()` when CWD is read-only, such as Claude Desktop stdio MCP spawned in `/` or AWS Lambda) and graceful `OSError` degradation in `_cache_put()` (warns once per unwritable directory and continues with in-memory LRU without crashing).
  - `serve.py`: added `POST /v1/insert` (`handle_insert`) for polyglot stateful incremental ranking over HTTP, plus a 60 s per-connection socket `timeout` on `Handler` to prevent slowloris socket exhaustion.
  - `cli.py` & `docs/judges.md`: validated `--top >= 1`, added partial-result auto-save on `BudgetExceededError` inside `pairsort insert --json`, and aligned Anthropic/Gemini default models and added `hf-router`/`deepinfra`/`nebius`/`perplexity` presets in `docs/judges.md` (`141` tests passing).
- **Cycle 14 — Budget Enforcement Security, PKPD Covariance Caching, MCP/HTTP Partial Results & Analytics DX**:
  - `backends/base.py` & `api.py`: added non-mutating `BudgetedJudge` proxy so `as_judge(existing_backend, max_cost_usd=..., max_requests=...)` enforces per-call spend/request circuit breakers on pre-instantiated backends without mutating shared instances; preserved caller `originals` on `BudgetExceededError.partial_result` across `sort`/`asort`/`insert`/`ainsert`.
  - `tools.py`, `mcp.py`, `serve.py`: fixed cost-cap bypass in `dispatch_tool`/`adispatch_tool` via monotonic `_effective_max_cost()` (tool arguments can tighten `default_max_cost_usd`, never raise/clear it); preserved `BudgetExceededError.partial_result` in MCP `structuredContent` and HTTP `402 Payment Required` responses; added `redirect_stdout(sys.stderr)` stdio JSON-RPC framing guard in `mcp.py:serve_stdio`; added OpenAPI 3.0 sanitization in `gemini_tools()` and `top` score slicing in `pairsort_sort`.
  - `sorter.py`, `api.py`, `providers.py`, `cli.py`: cached fallback BT covariance in `SortResult._bt_fallback_fused()` (eliminating $(K-1)\times D$ redundant BT fits during `tiers()`/`explain()` on PKPD/WLW results and honoring `norm`); emitted symmetric `start`/`round`/`stop` `on_event` hooks & progress in `insert()`/`ainsert()`; added `SortResult.to_records()`, zero-dep `SortResult.to_dataframe()`, and fluent `Sorter.insert()`/`ainsert()`; added Gemini 2.5 `thinkingConfig` / `maxOutputTokens` safeguards in `GeminiJudge` (`148` tests passing).
- **Cycle 15 — Judge Pre-Flight Audit, Jev Cache Scoping, Fallback Unpacking & Jury Budget Safety**:
  - `eval.py`, `__init__.py`, `cli.py`: added `pairsort.audit_judge()` / `format_audit()` and `pairsort audit [--judge ...] [--items ...] [--strict] [--json]` — a fast 12-judgment pre-flight diagnostic measuring Kendall τ, pairwise accuracy, position bias, order-flip rate, overconfidence (`extreme_rate`), entropy, intransitivity, latency, and actionable `pass`/`warn`/`fail` recommendations before running large paid sorts.
  - `backends/jev.py`: scoped direct `JevWireJudge.cache_id` by `base_url` (`jev-wire:{base_url}:{model}`) to prevent local multi-server cache poisoning while keeping model-scoped sharing across hosted `TypeSafeJevJudge` & `OpenRouterJevJudge`; added `"decisions"`/`"results"` envelope support and descriptive per-question `"errors"` reporting.
  - `backends/openrouter.py`, `backends/jury.py`, `agreement.py`, `backends/__init__.py`: fixed `FallbackJudge` to consistently unpack shared states even after switching to `self.fallback` (sync & async); ensured `JuryJudge` immediately propagates member `BudgetExceededError` instead of swallowing it under `min_judges` and syncs member `cache_hits`; upgraded `agreement.py` JSON export to strict RFC-8259 (`_sanitize_json` + `allow_nan=False`) and updated `backends/__init__.py` docstring (`153` tests passing).
- **Cycle 16 — Flat-Dimension Laplace Covariance, Luce $k$-Way Projection, Calibration Balance & Docs Refresh**:
  - `blend.py`: fixed `LinearBlend._effective_multipliers` zero-covariance collapse when a dimension's coupled `log_strength` is flat (`std <= 1e-9`, e.g. ties or symmetric cycles), preserving honest non-zero Laplace CIs and active-pair variance signal.
  - `couple.py`: marked unobserved isolated items with `stderr = inf` under `bradley_terry(..., prior=0.0)` instead of false `1e-6`, and warm-started the `K > 2048` MM fallback with `init`.
  - `pairwise.py`: added `PairwiseMatrix.add_choice(indices, probs, weight=1.0)` (exact Luce / Plackett–Luce pairwise projection reducing to `add()` at $m=2$ and zero-phantom rank-breaking on top-1 picks) and `PairwiseMatrix.add_ranking(order, weight=1.0)`.
  - `calibrate.py`, `docs/usage.md`, `README.md`: balanced pair orientation and matched `result.config["norm"]` in `calibrate_profile()`, hardened `Profile.save()` (`mkdir`, strict RFC-8259 JSON), and refreshed `README.md` & `docs/usage.md` (`157` tests passing).
- **Cycle 17 — Native vLLM / OpenAI / LiteLLM Structured Decisions Protocol & Deep Documentation Audit**:
  - `backends/jev.py`, `backends/__init__.py`, `__init__.py`, `cli.py`, `tools.py`: upgraded `JevWireJudge` & `parse_answer()` to support `prompt_tokens`/`completion_tokens`, list-and-dict answer envelopes, `"selected"`/`"probability"` fields, and vLLM's `diagnostics.label_mass` (`mean_label_mass`); added `DecisionsJudge` (`POST /v1/decisions`, dict & list question schemas), `OpenAIDecisionsJudge` (`--judge openai-decisions[:MODEL]`, default `gpt-6-luna`), and auto-negotiating `VLLMJudge` (`--judge vllm[:URL[#MODEL]]`: prefers vLLM v0.32+ native `POST /v1/systemone` → `POST /v1/decisions` → `/v1/chat/completions` + logprobs fallback with shared-state unpacking; explicit `vllm-systemone`, `vllm-decisions`, `vllm-chat`, `decisions:URL#MODEL`).
  - `serve.py`: added `POST /v1/decisions` (`handle_decisions`) accepting both vLLM dict-shaped and OpenAI/LiteLLM list-shaped decision requests (`choice`, `noul`/`predicate`, `score` with ordinal `legend` or `min`/`max`).
  - **Documentation Lens pass**: updated all 5 stale algorithm descriptions in `docs/how-it-works.md` (Newton/PCG BT + Laplace cov, `wlw` & hard-vote `auto`, Bayesian Option B/C, D-optimal Sherman–Morrison `active` + `focus_top_k` + `stop_confidence`, Newton CV calibration), added Structured Decisions guide to `docs/judges.md`, and refreshed `docs/quickstart.md` & `docs/usage.md` (`162` tests passing).
- **Cycle 18 — Default-to-Success Optimal Defaults, Connected Warm-Start, Scale-Aware Abstention & Chunked Partial Progress**:
  - `api.py` & `cli.py`: added `resolve_default_judge()` & `PAIRSORT_JUDGE` env var so zero-config `pairsort.sort(items, "...")` and `pairsort sort` default to success (`PAIRSORT_JUDGE` → `OPENROUTER_API_KEY` → native decision keys `TYPESAFE_API_KEY`/`FASTINO_API_KEY` → direct frontier keys `GEMINI`/`OPENAI`/`ANTHROPIC`/...) with one clear notice, while never overriding explicit `judge="openrouter"`.
  - `sorter.py`: scaled default abstention `delta` as `min(0.02, 0.2 / K)` (exact `0.02` for $K \le 10$, eliminating false abstentions on large slates $K \ge 50$ while honoring explicit `delta`); upgraded default Round-1 warm-start to a connected Hamiltonian cycle (`min(budget, K)` when `batch_size is None`, strictly improving Kendall τ across $K=16..100$ and guaranteeing `connected_components == 1` on Round 1); committed sub-batches incrementally in `run()`/`arun()` so mid-Round-1 and mid-round-robin `BudgetExceededError` hits always preserve `partial_result` with zero extra Jev requests.
  - `api.py`, `docs/quickstart.md`, `docs/how-it-works.md`: updated `estimate()` for Decision Index / OpenAI Decisions models and the 80k-char `max_shared_chars` pair-mode switch; updated docs and verified clean wheel/sdist build (`166` tests passing).
- **Cycle 19 — Anti-Injection Prompt Escaping, vLLM Label-Mass Diagnostics, LiteLLM Decisions & DX Polish**:
  - `backends/providers.py`: hardened `_escape_tag()` with a case-insensitive, whitespace-tolerant regex escaping closing delimiters for all 4 prompt tags (`state`, `question`, `options`, `option`) to prevent cross-tag XML breakout prompt injections.
  - `sorter.py` & `eval.py`: surfaced vLLM / Decisions `diagnostics.label_mass` (`mean_label_mass`) into `SortResult.diagnostics()["label_mass"]`, `explain_text()` (with leakage warning below 90%), and `audit_judge()`.
  - `backends/__init__.py`, `api.py`, `io.py`, `blend.py`: added `litellm-decisions[:URL[#MODEL]]` (native list-format `/v1/decisions`); upgraded `compare()`/`acompare()` to extract clean text from `Item`, `dict`, and custom objects via `key=`; added filename/line-number JSONL error reporting and offending duplicate-ID diagnostics; capped Option B `meta_judge` at 26 candidates and validated `alpha` & `meta_temperature`; refreshed `README.md` & `docs/judges.md` (`172` tests passing).
- **Cycle 20 — Self-Contained `SortResult`, Zero-Repetition `insert()` & Calibration Preservation**:
  - `sorter.py`, `api.py`, `cli.py`, `serve.py`: persisted `"dimension_specs"` (`name`, `question`, `guidance`, `weight`, JSON-safe `context`) in `SortResult.config` (and filtered cleanly across `SortResult.merge()`) so `pairsort.insert(result, new_items)`, `await pairsort.ainsert(result, new_items)`, `pairsort insert board.json new.txt`, and `POST /v1/insert` all work with zero repeated questions while preserving exact guidance and signed weights.
  - `api.py` & `cli.py`: automatically restored saved `Profile(temperatures=...)` during incremental `insert()`/`ainsert()` whenever no explicit profile is passed, eliminating silent calibration drift between old and newly inserted pairs; guarded `len(p) > 1` in `cli._summary()` for single-item abstentions; refreshed `README.md` & `docs/usage.md` (`176` tests passing).
- **Cycle 21 — Provider Gateway Resilience, Cache Scoping & Clean `result.py` / `sorter.py` Separation**:
  - `backends/providers.py`: normalized scheme-less / `0.0.0.0` `OLLAMA_HOST` values (`0.0.0.0:11434` → `http://127.0.0.1:11434/v1`); fixed `AnthropicJudge` double-`/v1/v1/messages` bug and honored standard `ANTHROPIC_BASE_URL` and `OPENAI_BASE_URL` gateway overrides; scoped local & `openai-compat` `cache_id` by `base_url` to prevent multi-server cache collisions; broadened HTTP `400`/`422` logprob-rejection fallback in `mode="auto"`.
  - `result.py` & `sorter.py`: extracted `SortResult`, `Item`, `Dimension`, `PAPER_DIMENSIONS`, `PRESETS`, `_sanitize_json`, and `_effective_delta` into a clean, acyclic `pairsort/result.py` (1,080 lines) while keeping 100% re-export compatibility in `pairsort/sorter.py` (1,251 lines); updated `docs/usage.md` & `docs/judges.md` (`180` tests passing).
- **Cycle 22 — Fail-Fast CLI Validation, Strict RFC-8259 Audit JSONL, Structured Pair Context & Overflow Safety**:
  - `cli.py`: added fail-fast `_validate_run_args()` (`--top >= 1`, `--budget >= 1`, `--pairs-per-item >= 1`, `--max-cost >= 0`) running *before* backend construction so typos never burn paid API calls; enforced strict RFC-8259 JSON (`_sanitize_json` + `allow_nan=False`, eliminating bare `NaN` tokens) and automatic parent `mkdir` for `--audit`, `--format jsonl`, and `backends --leaderboard --json`.
  - `sorter.py`, `backends/mock.py`, `docs/guide.md`: preserved structured non-string `Dimension.context` dicts cleanly in pair mode (`{"objective": ..., "context": ...}` instead of `str(dict)`); replaced raw `np.exp(-z)` with overflow-safe `sigmoid(z)` in `SyntheticJudge`; refreshed `docs/guide.md` (`184` tests passing).
- **Cycle 23 — MCP Agent Instructions, `NO_COLOR`/Pipe-Safe CLI, Exact-Tie Compare & Read-Only `/tmp` Cache Fallback**:
  - `mcp.py` & `tools.py`: added MCP 2025-03-26 `initialize.instructions` guiding agents on pairwise ranking, `focus_top_k`, `stop_confidence`, and `top`; surfaced auto-selected `default_judge` / `default_judge_source` in `pairsort_backends` and listed `vllm` / `openai-decisions` in `pairsort_sort` schema docs.
  - `cli.py`: added TTY/`NO_COLOR`-aware ANSI styling (`_c`, `_use_color`) eliminating raw escape codes when piped or under `NO_COLOR=1`; fixed `pairsort compare` printing `"50% sure the second is better"` on exact `0.5` ties; added fail-fast validation to `cmd_compare` and `cmd_calibrate`.
  - `backends/base.py` & `docs/usage.md`: fixed read-only existing `$XDG_CACHE_HOME` bug in `default_cache_dir()` and added UID-scoped `tempfile.gettempdir()` fallback for serverless/Lambda containers; added copy-paste MCP server JSON snippet and env-var reference in `docs/usage.md` (`187` tests passing).
- **Cycle 24 — Signed-Weight Explain/Table Alignment, Fastino Cache Isolation, HTTP Non-JSON Hardening, Cloudflare Clef Decision Models & Chunked Serve**:
  - `result.py` & `eval.py`: fixed `SortResult.explain(item)` to weight observed per-dimension probabilities by `|weight|` and invert negative-weight dimensions (`1 - P`) so `p_observed`, `wins`/`losses`, and `strongest_wins`/`toughest_losses` honestly reflect the overall ranking objective (while preserving raw judge scores in `per_dim`); added `-` sign prefixes to negative-weight columns in `SortResult.table()` and `SortResult.markdown()`; replaced overflow-unsafe `1 / (1 + np.exp(...))` in `eval.py:sampled_outcomes()` with `sigmoid()`.
  - `backends/jev.py` & `backends/providers.py`: removed duplicate `@property def cache_id` on `FastinoJudge` that was silently overwriting `fastino:{model}` with `jev-wire:{model}`; hardened `OpenAICompatJudge`, `AnthropicJudge`, `GeminiJudge`, and `JevWireJudge` against non-JSON/HTML 4xx/5xx error pages (eliminating 63s retry storms on permanent 413/400 errors, preserving `mode="auto"` logprobs fallback on plain-text 400/422, validating dict 2xx JSON, and adding transient gateway codes `520`/`522`/`524`/`529`).
  - `backends/jev.py`, `backends/open_models.py`, `backends/__init__.py`, `api.py`, `tools.py`, `cli.py`, `docs/`: added native Cloudflare Workers AI **Clef** System One decision-model support (`CloudflareClefJudge`, `--judge cloudflare[:MODEL]` / `clef[:MODEL]` for `@cf/cloudflare/clef-omni`, `clef`, `clef-flash`, Cloudflare `{"result": ...}` envelope unwrapping, `resolve_default_judge()` auto-detection ahead of generic LLMs, `REGISTRY` entries, `pairsort backends`, `pairsort_backends`, and docs).
  - `serve.py`: added bounded `_read_request_body()` supporting `Transfer-Encoding: chunked` alongside `Content-Length` with strict `max_body_bytes` enforcement (`194` tests passing).
- **Cycle 25 — Exact-Tie Metric Symmetry, Unobserved Laplace Active Design, Option-C Covariance Tightening & Calibrated Norm Fidelity**:
  - `metrics.py`: vectorized `pairwise_accuracy()` over `triu_indices` and fixed an asymmetric exact-tie (`P == 0.5`) grading bug that scored all-tie matrices `1.0` on ascending ground truth and `0.0` on descending ground truth instead of `0.5`.
  - `couple.py` & `schedule.py`: fixed `Coupled.pair_stderr(i, j)` returning small finite covariance instead of `inf` for unobserved items under `bradley_terry(..., prior=0.0, compute_cov=True)` (due to `pinv(H)` nullspace zeros); aligned the `K > 2048` MM fallback to emit `stderr = inf` on unobserved items; updated `active_pairs()` and `_active_pairs_large()` so non-finite `stderr` items get high working variance and are immediately bridged instead of ignored or producing `NaN`.
  - `blend.py`: validated finite non-negative `meta_weight` in Option C `pairwise_meta` and propagated new direct pairwise evidence into the Laplace posterior `cov`/`stderr` via exact sequential Sherman–Morrison rank-1 updates (monotonically tightening CIs on refined close pairs).
  - `calibrate.py`, `sorter.py`, `io.py`, `api.py`, `docs/quickstart.md`: validated positive finite temperatures in `Profile.load()` and label lengths in `calibrate_profile()`; auto-inherited `profile.meta["norm"]` when `PairSorter(..., norm=None)` loads calibrated blend weights; fixed negative-weight tie-breaking direction in `PairSorter._build_result`; added `{id: text}` JSON file loading and null-`labels` safety in `io.py`; recognized Cloudflare Clef & open decision models in `estimate()` and refreshed `docs/quickstart.md` (`201` tests passing).
- **Cycle 26 — Refinement Budget Recovery, PKPD-Safe Insert, Live `BudgetedJudge` Forwarding & Degraded-Jury Cache Protection**:
  - `sorter.py`: guarded `_apply_meta()` and `refine_rounds` inside `BudgetExceededError` handlers across `sort()`, `asort()`, `insert()`, and `ainsert()` so hitting a spend/request cap during post-sort meta refinement preserves the paid ranking as `exc.partial_result`; added `_couple_all_safe()` so explicit `coupling="pkpd"` falls back cleanly to Bradley–Terry on sparse matrices during `insert()`/`ainsert()` and mid-sort partial recovery instead of crashing with `ValueError`.
  - `backends/base.py`: incremented `usage.questions` per completed chunk in `system_one()` and `asystem_one()` so interrupted batches report accurate question counts; turned `BudgetedJudge.prefers_shared_state`, `max_questions_per_request`, and `max_concurrency` into live forwarding properties for dynamic wrappers (`FallbackJudge`, `VLLMJudge`); added concurrency-safe `ContextVar` cache skipping (`_SKIP_CACHE_CUR`) for degraded partial responses.
  - `backends/jury.py` & `docs/guide.md`: prevented fault-tolerant degraded `JuryJudge` answers (`len(successes) < len(judges)`) from poisoning the full-jury disk/memory cache; unpacked shared-state placeholders for pair-only jury members when `state_mode="shared"`; forwarded `mean_label_mass` across jury members into `SortResult.diagnostics()`; updated `docs/guide.md` (`207` tests passing).

## Next
- Check the weather resolve Action after 2026-09-25 13:30 UTC; then add the result to README/landing.
- Collect human ballots (issues labeled `human-ballot`), then `pairsort agreement --github ericflo/pairsort` and commit
  `docs/data/agreement.json` + `docs/figures/agreement.png`.
- Exercise the in-process open-model adapters against real checkpoints (needs GPU + each project's package).
- Optional: PyPI release; a Worker/Supabase `submit_endpoint` for ballots.

Last commit: see `git log -1` (Audit cycle 26).
