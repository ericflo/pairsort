# Usage

Everything you need to sort your own things: CLI, input formats, Python API, calibration and a full worked example.

## Install and try

```bash
pip install pairsort       # or: uv tool install pairsort · or run without installing: uvx pairsort demo
export OPENROUTER_API_KEY=sk-or-...

pairsort demo                                            # 16 papers × 3 questions
pairsort sort examples/data/papers.json                  # same, via the general CLI
pairsort sort ideas.txt "Which idea would have more impact?" --budget 60
pairsort eval --synthetic                                # ROC/AUC, ECE, τ-vs-pairs — no key needed
python examples/make_plots.py                           # regenerate every figure in this README
```

Items can be `.txt` (one per line), `.csv`, `.tsv`, `.jsonl` or `.json` (`[{id, text}]` or
`{"objective": ..., "items": [{id, title, abstract}]}`).

## CLI at a glance

| command | what it does |
|---|---|
| `pairsort sort ITEMS "QUESTION"` | rank items (a file, or `-` for stdin) by one question; `--top N`, `--budget N`, `--focus-top-k K`, `--stop-confidence 0.95`, `--max-cost USD`, `--max-requests N` (`0` = cache-only replay), `--judge SPEC`, `--format table\|text\|ids\|json\|jsonl\|csv\|markdown` |
| `pairsort sort ITEMS name="QUESTION" name2:2="QUESTION" …` | several questions blended into one ranking; `:2` makes one count double |
| `pairsort insert BOARD.json NEW.txt [QUESTION…]` | incrementally insert new items into a saved `SortResult` JSON in $O(M \log K)$ pairs (reuses saved questions, weights, `--focus-top-k`, `--stop-confidence`, and abstention thresholds) |
| `pairsort explain BOARD.json [ITEM_ID]` | explain #1 vs #2, 95% tiers, diagnostics & biggest upsets — or a full dossier (rank CI, wins, losses, neighbors) for one item |
| `pairsort diff BOARD_A.json BOARD_B.json` | compare two saved rankings (Kendall τ, Spearman, RBO, top-$k$ overlap, pairwise agreement, biggest rank shifts) |
| `pairsort merge A.json B.json --out C.json` | pool pairwise observations from multiple saved shards or judges into one re-coupled ranking |
| `pairsort compare A B ["QUESTION"]` | one pairwise probability, asked both ways |
| `pairsort audit [--judge SPEC]` | fast 12-judgment judge diagnostic (accuracy, position bias, order-flip rate, calibration spread, latency) |
| `pairsort calibrate LABELED.json` | fit per-question temperatures + blend weights with out-of-fold CV ECE reporting → `profile.json` |
| `pairsort estimate N_ITEMS [--dims D]` | offline pre-flight estimate of pairs, judgments, and approximate token usage |
| `pairsort mcp [--judge SPEC] [--max-cost USD] [--max-requests N]` | zero-dependency stdio MCP server exposing `pairsort_sort`, `pairsort_compare`, `pairsort_estimate`, `pairsort_backends` |
| `pairsort cache stats\|clear [--json]` | inspect or clear the content-addressed disk judgment cache |
| `pairsort eval --synthetic` / `--data FILE` | AUC-ROC, calibration, τ-vs-pairs ([Evaluation](evaluation.md)) |
| `pairsort backends [--leaderboard] [--json]` | which judges are ready locally, or live Jev Decision Index rankings ([Judges](judges.md)) |
| `pairsort serve [--cors]` | expose any judge over HTTP (`/v1/models`, `/v1/systemone`, `/v1/decisions`, `/v1/sort`, `/v1/insert`, `/v1/compare`, `/v1/estimate`) |
| `pairsort agreement` | human-vs-judge agreement from ballots ([Humans vs judges](humans-vs-judges.md)) |
| `pairsort demo` | the 16-paper example, offline if no key |

Every command has `--help`.

## Python API

The [quickstart](quickstart.md) covers the easy path: `pairsort.sort`, `pairsort.compare` and the
`pairsort.sorter()` builder. Under them sits `PairSorter`, which takes the same flexible questions, items and judges
plus every option by keyword:

```python
import pairsort
from pairsort import PairSorter, SortResult

sorter = PairSorter(
    "llm:deepseek/deepseek-v4.1-flash",
    {"clarity": "Which explanation is clearer for a beginner?",
     "accuracy": "Which explanation is more technically accurate?"},
    objective="Explain how TCP congestion control works.",
    pair_strategy="active", max_pairs=80, focus_top_k=3, stop_confidence=0.95,
    fusion="linear+meta",
)
result = sorter.sort(explanations)
result.per_dim["accuracy"]      # Coupled: posterior, log_strength, stderr, cov, implied(i, j), ci()
result.win_prob(0, 1, ci=True)  # coupled P(0 beats 1) with 95% Laplace CI
result.rank_intervals()         # correlated Bayesian credible rank intervals + epistemic P(best)
result.explain_text("item1")    # direct record, strongest wins, toughest losses, neighbor CIs
result.save("board.json")       # lossless persistence (auto-compact for large K) -> SortResult.load("board.json")
```

Also available:
- **Custom Python objects**: `pairsort.sort(prs, "Which PR is most urgent?", key=lambda pr: pr.title)` (like built-in `sorted(key=...)`, returning your original objects)
- **Statistical tiers & ranking diff/merge**: `result.tiers(level=0.95)`, `result.compare_with(other)`, `result.merge(other)`
- **Signed weights**: `cost=("Which costs more?", -1)` (or CLI `cost:-1="..."`) to minimize a negative criterion
- **Native async**: `await pairsort.asort(...)`, `await pairsort.acompare(...)`, `await pairsort.ainsert(...)`
- **Incremental insertion**: `pairsort.insert(result, new_items)` ($O(M \log K)$ pairs, automatically reusing saved questions, weights, and calibration temperatures without re-judging old pairs)
- **DataFrames & tidy export (zero extra deps)**: `pairsort.sort_dataframe(df, "Which is better?", text_col="body")`, `result.to_records(include_ci=True)`, `result.to_dataframe(include_ci=True)`
- **Pre-flight judge audit**: `pairsort.audit_judge("openai")` (or CLI `pairsort audit --judge ollama:qwen3`)
- **Multi-judge juries**: `judge=["openai", "anthropic", "gemini"]` or `judge="jury:openai+anthropic"`
- **Agent tool schemas**: `from pairsort.tools import openai_tools, anthropic_tools, gemini_tools, dispatch_tool`
- **Spend & request circuit breakers**: `max_cost_usd=1.00`, `max_requests=50` (or `max_requests=0` for zero-spend cache-only replay; if exceeded mid-run, `BudgetExceededError.partial_result` holds the coupled ranking of completed pairs)
- **Lower level**: `PairwiseMatrix.add_choice(indices, probs)` (exact Luce $k$-way projection), `add_ranking(order)`, `pkpd(P)`, `bradley_terry(m)`, `wlw(m)`, `couple(m, "auto")`, `symmetrize(q_ij, q_ji)`,
  `fit_temperature(p, y)`, `calibrate_profile(result, labels)`, `LinearBlend().fit_pairwise(...)`, `backend.judge(...)`.

## Example: sorting research papers on three questions

![Sorting 16 papers with 3 pairwise questions](figures/paper_ranking.png)

`examples/sort_papers.py` sorts 16 abstracts against the objective *"reduce hallucinated statements in LLM-generated
discharge summaries without reducing completeness"* by asking, for every pair, in both orders:

1. **evidence** — *Given the stated research objective, which paper provides stronger supporting experimental evidence?*
2. **relevance** — *Which of these papers looks more relevant or promising for the stated research objective?*
3. **contribution** — *Which of these papers makes the more valid and significant scientific contribution?*

Each question also carries evidence pointers ("weigh sample size, controls, ablations, replication…"). The dataset
([`examples/data/papers.json`](https://github.com/ericflo/pairsort/blob/main/examples/data/papers.json)) is **fictional by design**: each abstract was written with
ground-truth levels (1–5) per dimension so ranking quality can be measured. There's a rigorous RCT, a hype paper with
20 cherry-picked examples, a rock-solid study on the *wrong* domain, a theory paper with no experiments, and so on.

```text
$ pairsort sort examples/data/papers.json --judge llm --pair-strategy active --budget 60 --fusion linear+meta

  #  id   P(best)  evidence  relevance  contribution  item
--------------------------------------------------------------------------------------------
  1  P10    34.2%        #2         #2            #1  Contrastive fine-tuning on clinician edits: a…
  2  P01    31.8%        #1         #1            #2  Retrieval-grounded decoding for discharge sum…
  3  P02    11.5%        #3         #3            #4  Citation-constrained generation cuts unsuppor…
  ...
  8  P04     1.4%        #8        #13            #7  Scaling laws for factual consistency in news…
 11  P12     0.9%       #11         #6           #13  Knowledge-graph grounded summarization of EHR…
 12  P15     0.6%       #16        #14            #8  On the impossibility of hallucination-free la…
  ...
 16  P09     0.2%       #13        #16           #14  Diffusion models for retinal vessel segmentat…

blend: evidence 33% + relevance 33% + contribution 33%
60/120 pairs x 3 questions x 2 orders: 362 judgments, $0.0287; max_pairs budget (60) reached
meta-judge over the top 5: P10=0.97, P01=0.03, P02=0.00, P16=0.00, P08=0.00
✓ #1 is 34% likely to be the best, 2% ahead of #2
```

Read across a row to see why a paper landed where it did. The news-summarization scaling-law study (P04) has solid
*evidence* (#8) but is off-topic (*relevance* #13). The knowledge-graph pilot (P12) is on-topic (#6) but has little
evidence (#11). The impossibility proof (P15) is a real *contribution* (#8) with no experiments (*evidence* #16).
Blending the three questions puts all of them below the solid, on-topic trials.

To make one question count more, give it a weight: `evidence:2="..."` on the CLI, or
`pairsort.sort(papers, evidence=("...", 2), ...)` in Python.

## Reproduce everything

```bash
git clone https://github.com/ericflo/pairsort && cd pairsort
uv venv && uv pip install -e '.[dev]'
pytest                                                   # 600+ tests, ~14 s, offline
pairsort eval --synthetic --out examples/results/synthetic_eval.json
pairsort eval --data examples/data/papers.json --out examples/results/real_eval_jev.json   # needs a key
python examples/make_plots.py                            # -> figures/*.png
python examples/sort_papers.py                           # the worked example with the full audit log
```

## Agent / MCP setup & environment variables

Drop `pairsort` straight into Claude Code, Cursor, Codex, Windsurf, or Antigravity as a zero-dependency stdio MCP server:

```json
{
  "mcpServers": {
    "pairsort": {
      "command": "pairsort",
      "args": ["mcp", "--max-cost", "0.50", "--max-requests", "100"]
    }
  }
}
```

Key environment variables:
- `PAIRSORT_JUDGE` — pin a global default judge across Python, CLI, and MCP (e.g. `vllm:http://127.0.0.1:8000#vllm-sr/d3` or `anthropic`). When unset, `pairsort` uses `OPENROUTER_API_KEY` (Jev) first and otherwise auto-detects any configured provider key (`TYPESAFE_API_KEY`, `FASTINO_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`+`CLOUDFLARE_API_TOKEN`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, ...).
- `PAIRSORT_CACHE` — override the disk judgment cache path (empty string disables disk caching; automatically falls back to `$XDG_CACHE_HOME/pairsort` or `$TMPDIR` on read-only CWDs).
- `NO_COLOR` — disable ANSI colors in CLI output (also automatically disabled when stdout/stderr is piped).

## Layout

```
pairsort/pairwise.py    P_ij matrix, symmetrize, position_bias, connectivity, intransitivity
pairsort/couple.py      PKPD Eq. 7, damped Newton/PCG Bradley–Terry + Laplace cov, Wu–Lin–Weng (wlw)
pairsort/calibrate.py   temperature scaling, ECE, adaptive ECE, reliability, CV calibrate_profile, profiles
pairsort/schedule.py    round robin, random, Swiss, D-optimal Sherman–Morrison active pairs (+ focus_top_k)
pairsort/blend.py       normalization (z / rankgauss), Option A/B/C, covariance propagation, referee
pairsort/result.py      SortResult, Item, Dimension, explain/diff/merge/tiers/CIs, save/load, to_dataframe
pairsort/sorter.py      PairSorter (sync + async + incremental insert scheduling/judging/fusion engine)
pairsort/tools.py       OpenAI / Anthropic / Gemini agent tool schemas & sync/async dispatcher
pairsort/mcp.py         zero-dependency stdio MCP server (JSON-RPC 2.0)
pairsort/eval.py        synthetic + real-judge harness (AUC-ROC, τ, NDCG, RBO, ECE, cost)
pairsort/backends/      Jev (OpenRouter/TypeSafe/Fastino/Cloudflare Clef), vLLM/OpenAI Decisions, direct providers, JuryJudge, open models, mock
pairsort/serve.py       zero-dependency HTTP server (/v1/models, /v1/systemone, /v1/decisions, /v1/sort, /v1/insert, /v1/compare, /v1/estimate)
```


---

← [Summary Showdown results](showdown.md) · [How it works](how-it-works.md) → · [All docs](guide.md)
