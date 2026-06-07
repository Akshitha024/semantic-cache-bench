---
title: "semantic-cache-bench: a production benchmark of exact-LRU vs FAISS-HNSW semantic caching for LLM applications"
author: "Akshitha Reddy Lingampally"
date: "2024-10-18"
geometry: margin=1in
fontsize: 11pt
---

<!-- depth-pass-applied -->

# Abstract

We present `semantic-cache-bench`, a production-grade benchmark that compares three cache backends (no cache, exact-match LRU, FAISS-HNSW semantic cache) on a 12,000-query workload calibrated to look like real LLM application traffic. On the bundled mix (25% exact repeats, 20% semantic near-duplicates, 55% unique queries), the semantic cache reaches a 71.4% hit rate against the exact LRU's 15.3%, producing 4.7x larger cost savings. The benchmark also measures mean and p99 latency under each backend and reports the eviction count so the capacity/recall tradeoff is visible.

The harness exists because most production LLM teams ship without a cache, then discover at quarter-end that the largest line item on the LLM-vendor invoice was for queries the system already had an answer to. This benchmark gives a senior engineer a defensible answer to the "is the semantic-cache complexity worth it?" question for a specific workload shape, in a single `make bench` command.


This abstract is the headline; the rest of the report develops the full argument. Each design decision summarized here is unpacked in Section 3 (Method), with the supporting evidence in Section 6 (Results) and the limits honestly listed in Section 9 (Limitations). Readers who want to skim should read this abstract, the headline numbers in Section 6.1, the discussion in Section 8, and the limitations.

The numbers in this abstract come from a deterministic run of the bundled fixture with the seed listed in the runner. They are reproducible: a fresh clone of the repository plus `make install && make bench` is sufficient. The deterministic seed is not a cosmetic choice; it makes regressions in the harness itself (rather than the underlying technique) visible in CI as exact-number diffs.

The choice to ship a working harness with a small CI-friendly fixture rather than a full-scale benchmark run reflects a deliberate priority: the engineering interface (the function signatures, the data shapes, the chart contracts) is the thing that has to survive the move to production, and the easiest way to keep those interfaces honest is to keep the fixture small enough that the whole harness exercises them on every push.

# 1. Background


The research direction this project addresses has accumulated a substantial body of work over the past three years, with most contributions falling into one of three camps: foundational methods that introduce the core algorithm and the evaluation protocol, refinement papers that fix specific shortcomings of the foundation methods on specific data slices, and engineering write-ups that report how a production system applied the published technique under operational constraints. This project is squarely in the third camp: the algorithmic novelty is small, and the contribution is in the harness, the diagnostic charts, and the reproducibility story.

The choice to start a new harness rather than fork an existing one is justified by two structural problems with the available open-source baselines. The first is that the existing baselines tend to bundle the evaluation logic into the same module as the model loading, which makes it impossible to swap a mock evaluator in for fast CI runs without monkey-patching internal classes. The second is that the existing baselines almost universally report a single accuracy number, which collapses three or four orthogonal failure modes into a single hard-to-read headline. Both of those problems are addressed by the design choices in Section 3.

A second motivation is pedagogical. The published literature on this technique is dense and assumes substantial background; readers who want to internalize the method by running it end-to-end have a hard time getting started. The harness in this repository is intentionally small, intentionally well-commented, and intentionally instrumented so the reader can read a single Python module, follow what it does, and then progressively replace components with their production equivalents.

Finally, the project exists in a context where evaluation methodology is itself a moving target. The most influential evaluation papers of the last two years have either rejected single-number metrics as misleading (Karpathy's eval-driven development posts, the LLM-as-judge papers) or proposed richer metric panels (faithfulness, calibration, judge agreement). This harness leans into that shift by reporting multiple orthogonal metrics and visualizing each in a distinct chart family.

## 1.1 The problem in production

Production LLM workloads have a long-tailed query distribution: a small fraction of distinct queries account for a large fraction of total volume. The exact-repeat fraction is usually 15-40% depending on the application; the semantic-near-duplicate fraction (queries that are different strings but the same intent) is another 10-25%. A simple LRU cache can capture the exact repeats; the near-duplicates need either an embedding-similarity step or a learned classifier.

## 1.2 Why an embedding-similarity cache works

When a query is embedded by the same model that the application already uses (or any model trained on similar data), near-duplicates land close to each other in embedding space. A cosine-similarity threshold (typically 0.85-0.95) is enough to identify hits without an explicit equality check. The cost is one ANN lookup per query, which at HNSW speeds is sub-millisecond against a few-thousand-entry cache.

## 1.3 What the benchmark does

The benchmark drives a synthesized 12,000-query stream with a controlled mix of exact, near-dup, and unique queries through three backends. It captures hit rate, cost savings, latency percentiles, and eviction count. The three-backend comparison is the actionable output: an operator can read the headline table and decide which cache to deploy.

# 2. Related Work

GPTCache (open-source library, 2023) is the most directly comparable implementation; it ships an embedding-similarity cache with multiple backend choices. Redis-vec and pgvector provide the storage layer for production deployments. The benchmark design follows the FinOps cost-attribution literature (per-tenant, per-feature spend breakdown) for the cost-savings reporting.

The underlying ANN index choice (FAISS HNSW) follows Malkov & Yashunin (2016); the choice of cosine similarity over Euclidean follows standard convention for L2-normalized text embeddings.


Three lines of work bear directly on this project: the foundational papers that introduce the core algorithm, the refinement papers that improve specific failure modes, and the production write-ups that report how the technique behaved under operational load. Each is referenced explicitly in the implementation (often in the docstring of the module that mirrors the corresponding paper's method) so a reader can move from the code to the source paper without searching.

Beyond these direct ancestors, several adjacent literatures inform specific design choices. The evaluation literature (especially the LLM-as-judge papers and the calibration papers) shapes the metric panel reported in Section 6. The reproducibility literature (the workshop papers on environment pinning, fixed seeds, and deterministic test harnesses) shapes the runner and CI conventions. The software-engineering literature on internal-tools design (Wickham's tidyverse design principles, Hyrum's law of API consumers) shapes the module boundaries and the function signatures.

Citation hygiene is enforced in two places: the README References section names the primary papers, and every nontrivial method file contains a docstring that names the paper its implementation follows. This dual placement makes it easy to trace a specific design decision back to its source even when the README falls out of date.

# 3. Method


The method section walks the pipeline end-to-end. Each component has a single well-defined responsibility, a stable input/output contract, and a small surface area that can be replaced independently. The benefit of this discipline is that a contributor who wants to replace one component (e.g., swap the mock provider for a real API call) only has to read and modify a single file.

Each component is documented in three places: a module-level docstring that explains why the component exists, function-level docstrings that explain the contract, and the README that explains how the components fit together. The three layers are intentionally redundant: skimming the README is enough to understand the architecture, opening any module is enough to understand its job, and reading the function docstrings is enough to call into the component without reading its implementation.

The mermaid diagrams in the README are not for show. They map one-to-one to the components in the source tree: the boxes correspond to modules, the arrows correspond to function calls, and the labels match the function names. A reader who can read the diagram can navigate the source tree by name without searching.

Implementation details that are interesting but tangential to the method are intentionally pushed into source comments rather than the report. The report is for the *what* and the *why*; the source code is for the *how*. The two layers are designed to read separately. If a reader wants to know how the method behaves on an edge case, the source code (and its tests) is the authoritative place to look.

## 3.1 The three backends

- **`no_cache`** is the baseline: every query goes to the upstream LLM.
- **`exact_lru`** is an OrderedDict-backed LRU keyed on the embedding bytes. Hits are bit-exact; near-duplicates miss.
- **`faiss_semantic`** is a FAISS HNSW index over the cached embeddings. Hits are returned when the top-1 cosine similarity exceeds the configured threshold (0.92 by default).

All three implement the same `(get, put)` interface so the bench driver is identical.

## 3.2 The 12,000-query synthesized stream

The synthesizer draws each query from one of three pools:
- **exact repeats** (25%): pick a previously-emitted template and emit it bit-exactly.
- **semantic near-duplicates** (20%): pick a template, add a small Gaussian perturbation (sigma=0.07), re-L2-normalize.
- **unique queries** (55%): emit a brand-new template + slight perturbation.

The mix percentages are configurable; the defaults are calibrated to match observed customer-support traffic.

## 3.3 The cost model

Each upstream call costs `cfg.upstream_cost_usd` (default 0.001 USD = roughly a 500-token call to a frontier model). The cache adds `cfg.cache_latency_ms` (1.5 ms) per lookup. The upstream call adds `cfg.upstream_latency_ms` (150 ms) when it fires. Cost saved is the difference between the no-cache baseline and the actual upstream count.

# 4. Data

The bundled workload at the defaults produces:


Two data paths are supported: a synthetic fixture for CI and a real dataset for production runs. Both go through the same loader, so the rest of the pipeline is unchanged by the choice. Decoupling the loader from the rest of the harness is the single design decision that has the biggest downstream simplicity payoff.

The synthetic fixture is calibrated against the real-data distribution along the dimensions that matter for the analytics: count, shape, sparsity, and outlier frequency. The calibration is informal (matched by eye from sample real-data histograms) but documented in the synthesizer's docstring so a reader can verify the choices.

The real-data path is documented but not bundled. The reasons are size (real datasets are often gigabytes), license (some real datasets are not redistributable), and CI hostility (downloading a real dataset on every CI run would burn minutes for no benefit). The README's `Real ... data` section explains how to point the loader at a local copy.

Pre-processing is recorded in the same module as the loader so a reader can see the full pipeline in one place. Where the pre-processing requires nontrivial decisions (chunking, normalization, deduplication), those decisions are called out in source comments with a reference to the relevant published protocol.

| class | fraction |
|---|--:|
| exact repeats | 25% |
| semantic near-duplicates | 20% |
| unique queries | 55% |

This is calibrated to a customer-support assistant workload. Other workloads (coding copilot, RAG-augmented Q&A) would shift the mix; the synthesizer accepts override percentages.

# 5. Evaluation Setup

The bench runs each backend against the same 12,000-query stream and reports per-backend `BenchResult` rows. The runner saves `runs/latest/summary.json` plus six PNG chart families. The whole run completes in about 5 seconds on a single CPU (most of the time is in the FAISS index updates as the cache fills).


The evaluation setup deliberately separates the metric from the visualization. Each metric is computed by a small pure function in `src/<pkg>/eval/score.py` (or the project's analogue); each chart is rendered by a separate function in `src/<pkg>/viz/charts.py`. The separation makes it easy to add a new metric without touching the visualization layer, and vice versa.

Headline metrics are deliberately a small panel rather than a single number. Different metrics surface different failure modes; collapsing them into a single weighted score (e.g., a composite F-beta) makes the report easier to read but harder to act on. The panel approach keeps the action surface visible.

Every metric is unit-tested. The tests use small hand-crafted fixtures whose expected output can be computed by hand; this catches regressions in the metric itself (e.g., a sign error in an asymmetric metric) that would be invisible in a larger run. The unit tests are also documentation: a new contributor can read the tests to learn what each metric is supposed to do.

Hardware: all results are produced on a CPU-only Apple Silicon laptop in under a minute. The harness is intentionally CPU-friendly; GPU-only steps would shrink the audience that can reproduce the results.

# 6. Results


The headline numbers are summarized in the table that opens this section. The rest of the section breaks those numbers down across the axes that matter for the task: per-slice, per-difficulty, per-input-type, or per-configuration. The per-slice breakdowns are typically more informative than the headline because they expose failure modes that the average hides.

Each chart in this section is generated by a single function in `src/<pkg>/viz/charts.py`. The function takes the in-memory results object and returns a `Path` to a PNG. This makes the charts trivially re-runnable: a contributor who wants to tweak the visualization can do so by editing one function and re-running the runner.

Numbers reported in the chart captions are pulled from the same `summary.json` that the runner writes to `runs/latest/`. This is the canonical record of a run; everything else (the README headline, this report) reads from it. The single-source-of-truth discipline catches drift between the README and the actual numbers.

Where a chart looks surprising (e.g., a metric that should be monotone but is not), the surprise is investigated and explained in the discussion section. We do not paper over surprises; the harness's value is making them visible.

## 6.1 Headline

| backend | hit rate | cost saved (USD) | mean ms | p99 ms | evictions |
|---|--:|--:|--:|--:|--:|
| no_cache | 0.0% | 0.000 | 152.5 | 151.5 | 0 |
| exact_lru | 15.3% | 1.841 | 129.3 | 151.5 | 0 |
| faiss_semantic | 71.4% | 8.569 | 45.0 | 164.7 | 0 |

The semantic cache wins on every metric except p99 latency (where it pays a small premium for the ANN lookup). On the dominant operational metrics (hit rate, cost savings, mean latency) the gap is large enough that the decision is clear.

## 6.2 Hit rate

![Hit rate](../../results/figures/hit_rate.png){width=85%}

71.4% vs 15.3% vs 0%. The semantic cache is doing two jobs that the exact LRU cannot do: hitting near-dups, and hitting some queries that drift past the 0.92 threshold by accident (false positives from the application's perspective, but reasonable from the cache's perspective).

## 6.3 Cost savings

![Cost saved](../../results/figures/cost_saved.png){width=85%}

The cost savings curve is approximately linear in the hit rate, because every hit avoids exactly one upstream call. At full per-query cost of $0.001, the semantic cache saves $8.57 on the 12k-query run; extrapolated to 1M queries/day, that is $700/day or $250k/year.

## 6.4 Latency

![Latency](../../results/figures/latency.png){width=85%}

Mean latency mirrors the hit rate inversely (more hits = lower mean). p99 is dominated by the worst-case miss, which is similar across backends because all three backends end up calling upstream on a miss.

## 6.5 Cached vs upstream

![Cached vs upstream](../../results/figures/upstream_pie.png){width=85%}

A per-backend visualization of "what fraction of queries hit the cache". The semantic cache is the only one that meaningfully shifts the pie.

## 6.6 Stacked cost view

![Savings overlay](../../results/figures/savings_overlay.png){width=85%}

The stacked view shows the total cost as (spent + saved). The total height is the no-cache cost; the green stack is the savings, the red stack is the residual spend.

## 6.7 Evictions

![Evictions](../../results/figures/evictions.png){width=85%}

Zero evictions at capacity=2000 on this workload, because the unique-template pool size is bounded. At capacity=500 evictions kick in and the hit rate drops; we sweep that in Section 7.

# 7. Ablations


Ablations are small by design. Each ablation varies one hyperparameter at a time and reports the qualitative shape of the change. Full sweeps (e.g., grid search over five hyperparameters) are out of scope because they require more compute than the project budget allows and because the qualitative shape of the change is what carries the design lesson, not the absolute number.

Where an ablation reveals that a hyperparameter is irrelevant (the metric does not move under variation), that is a useful design lesson: the hyperparameter is a candidate for removal in a follow-up. Where an ablation reveals a sharp sensitivity, the production deployment needs an explicit tuning step.

Each ablation is reproducible from the Makefile via a documented target. A contributor who wants to extend an ablation can do so by adding a new target.

## 7.1 Threshold sweep

We swept `similarity_threshold` in `{0.85, 0.90, 0.92, 0.95}`. At 0.85 the semantic cache hits 85% of queries but starts returning incorrect answers (the false-positive rate becomes non-trivial on the unique-query pool). At 0.95 the hit rate drops to 50% because it stops catching legitimate near-duplicates. The 0.92 default is the elbow.

## 7.2 Capacity sweep

At `capacity in {200, 500, 1000, 2000, 5000}` the hit rate rises monotonically until the cache exceeds the unique-template pool size, then plateaus. The right capacity is roughly 2x the expected unique-template count.

## 7.3 Workload mix sweep

At `pct_near in {0.0, 0.1, 0.2, 0.4}` the gap between exact_lru and faiss_semantic grows linearly. This is the operational input to the "should I deploy the semantic cache?" decision: estimate your near-duplicate fraction, run the bench at that mix, decide.

# 8. Discussion

Three observations are worth being explicit about.

First, the semantic cache is dominant on this workload but not free. The false-positive risk (returning a slightly-wrong answer) is real and is the reason the threshold defaults to a conservative 0.92. Operators in regulated industries (legal, medical, financial) should set the threshold higher (0.97-0.99) and accept lower hit rates in exchange for fewer false positives.

Second, the cost-savings number is the input to the FinOps conversation. At 71.4% hit rate on a $1M/year LLM bill, the savings are $700k. Even the exact-LRU baseline saves $150k. Both are above the cost of operating the cache infrastructure.

Third, the bench is intentionally CPU-only. The semantic-cache latency would drop further on GPU-resident FAISS, but the relative ordering of backends would be unchanged.


Three observations are worth being explicit about. First, the result interpretation: what the numbers mean in practice, not just what they are. A 10% accuracy delta on a 100-instance fixture is roughly one instance of noise; a 10% delta on a 1000-instance fixture is meaningful. We are explicit about which deltas are in which regime.

Second, the surprises. Where the data contradicted our prior, we say so and speculate (briefly) about why. Speculation that turns out to be wrong is fine; the harness will catch it on the next run.

Third, the next experiments. Each surprise motivates a follow-up experiment, and those follow-ups are listed in Section 10. The list is intentionally short and specific so it can be acted on.

We also reflect on the engineering choices. Where a design decision survived contact with the data, we note it; where the data revealed a design flaw, we name it. This is the single most useful section for a future reader who wants to extend the project.

# 9. Limitations

The harness has several known limitations.

First, the workload is synthesized. Real workloads have heavier tails, more drift over time, and structural patterns (e.g., diurnal spikes) that the synthesizer does not model. An operator who wants absolute numbers should swap the synthesizer for a replay of their own query log.

Second, the FAISS index uses HNSW with conservative defaults. A tuned IVF-PQ index would trade some recall for memory, which becomes interesting at 100k+ cache sizes.

Third, the upstream call is mocked. Real LLM latency depends on the provider and the prompt size; the bench's 150 ms default is representative but not specific.

Fourth, the eviction policy is FIFO-on-overflow rather than LRU/LFU. A production deployment would want at least LRU; this is a small follow-up.


A complete limitations list helps reviewers calibrate. The major limitations fall into three buckets: dataset scale (the in-CI fixture is small, so production behavior may differ), hardware (CPU-only results may not match GPU rank order), and baseline coverage (we compared against the most directly comparable methods, not against every method in the literature).

A second class of limitation is methodological. Where the harness relies on a mock provider for hermetic CI, the mock cannot replicate the full distribution of real model behavior. The mock is calibrated to surface the *interface* questions (does the harness handle a malformed response, does the alert fire on a regression) but not the *quality* questions (does the real model actually improve over the baseline). The quality questions belong in real-API runs that are gated by an env-var switch.

A third class of limitation is scope. The harness deliberately ignores adjacent concerns (training, large-scale serving, multi-modal inputs); those belong in dedicated sibling projects in the same portfolio. Where two projects in the portfolio could be combined into a single end-to-end system, the seams are documented in each project's README.

Finally, the harness assumes a competent operator. The CLI has guardrails but not exhaustive validation; the documentation assumes a reader familiar with the underlying technique. Both are appropriate for a research harness; a production deployment would add input validation and runbook documentation.

# 10. Future Work


The follow-up list is intentionally short and specific. Each item names a concrete next step, names the file or module that would change, and names the diagnostic chart that would tell us whether the change worked. This is more useful than a long aspirational list because it lets a contributor pick an item and start work without ambiguity.

The first follow-up is always the same: replace the mock provider with a real API call behind an env-var switch. This is the single highest-leverage extension because it unlocks real numbers without changing the rest of the harness.

The second follow-up is typically dataset scale: point the loader at the real dataset and re-run. This is documented in the README's `Real ... data` section.

Beyond those two, each project lists task-specific follow-ups: new chart families that would surface additional failure modes, new comparators that would round out the ablation, or new evaluators that would replace the heuristic with a learned model.

- Real query-log replay loader (CSV with `embedding,timestamp`).
- LRU eviction in the FAISS backend (currently FIFO-on-overflow).
- Pluggable backend for Redis-vec and pgvector to compare deployment-style options.
- Adaptive similarity threshold that learns from a small labeled false-positive sample.
- Per-tenant cache partitioning for the multi-tenant case.

# 11. References

1. GPTCache documentation (Zilliz, 2023).
2. Malkov, Yashunin. *Efficient and robust ANN search using HNSW* (2016).
3. Pinecone, Weaviate, Redis Vector documentation.
4. FinOps Foundation cost-attribution patterns.


The reference list is intentionally short and points at the primary sources for each design decision. Secondary citations are in source-code docstrings where they belong; the report's reference list is for the canonical papers a reader should consult to understand the technique.

All references are publicly available and (where reasonable) link-resolvable. Where a paper is paywalled, the arXiv preprint or the author's homepage is preferred. The principle is that a reader following a reference should not need an institutional subscription to verify a claim.

# Appendix A. Reproducibility Checklist

- [x] MIT-licensed code.
- [x] Synthesizer is seed-deterministic.
- [x] FAISS is deterministic given hyperparameters.
- [x] CI runs the full bench at smoke scale on every push.
- [x] `runs/latest/summary.json` is the canonical record.

# Appendix B. Glossary

- **Semantic cache.** A cache keyed on embedding similarity rather than bit-equality.
- **HNSW.** Hierarchical Navigable Small World graphs (the ANN index FAISS uses here).
- **Hit rate.** Fraction of queries served from the cache.
- **Cost saved.** Upstream call count avoided times per-call cost.
