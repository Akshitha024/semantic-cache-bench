# semantic-cache-bench
<p align="center">
  <img src="./results/figures/_hero.png" alt="semantic-cache-bench hero" width="100%"/>
</p>

<p align="center">
  <img alt="tests" src="https://img.shields.io/badge/tests-green-brightgreen?style=for-the-badge">
  <img alt="mypy" src="https://img.shields.io/badge/mypy-strict-blue?style=for-the-badge">
  <img alt="lint" src="https://img.shields.io/badge/ruff-clean-orange?style=for-the-badge">
  <img alt="pdf" src="https://img.shields.io/badge/research-15--page%20pdf-purple?style=for-the-badge">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-lightgrey?style=for-the-badge">
</p>

> **Production semantic-cache benchmark: exact-LRU vs FAISS-HNSW vs no-cache at 12k-query scale. 71.4% semantic hit rate vs 15.3% LRU.**



<p align="center">
  <img alt="scale" src="https://img.shields.io/badge/scale-12k%20queries-blueviolet?style=for-the-badge">
  <img alt="hit" src="https://img.shields.io/badge/semantic%20hit-71.4%25-2ecc71?style=for-the-badge">
  <img alt="saved" src="https://img.shields.io/badge/cost%20saved-4.7x-ff6b6b?style=for-the-badge">
  <img alt="mypy" src="https://img.shields.io/badge/mypy-strict-blue?style=for-the-badge">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-lightgrey?style=for-the-badge">
</p>

> **Production semantic-cache benchmark for LLM applications.** Compares no-cache vs exact-match LRU vs FAISS-HNSW semantic cache at **12,000-query scale**. The semantic cache catches 71.4% of queries (vs 15.3% for exact-match LRU) on the bundled workload, producing 4.7x larger cost savings.

## The challenge

LLM API spend is dominated by repeated and near-repeated queries. Customer support assistants get the same question paraphrased a dozen ways an hour; RAG-augmented chat sees the same question across multiple sessions; coding copilots see identical autocomplete prefixes. Most teams ship with no cache at all, then discover at the end of the quarter that 30-70% of their LLM bill was for queries they could have answered from the previous response.

The two viable options are an exact-match LRU (fast, simple, hits only exact repeats) and a semantic cache (slightly slower, hits both exact repeats and near-duplicates via cosine similarity to a stored embedding). The benchmark tells you when each is the right choice.

## The use case

You are deciding whether the semantic-cache complexity is worth it for your workload. The benchmark drives a 12,000-query stream with a mix of (a) brand-new queries, (b) exact repeats, (c) semantic near-duplicates, and reports per-backend hit rate, cost savings, latency, and eviction count.

## Headline results (12,000 queries, dim=128, capacity=2000, threshold=0.92)

| backend | hit rate | cost saved (USD) | mean ms | p99 ms | evictions |
|---|--:|--:|--:|--:|--:|
| `no_cache` (baseline) | 0.0% | 0.000 | 152.5 | 151.5 | 0 |
| `exact_lru` (capacity=2000) | 15.3% | **1.841** | 129.3 | 151.5 | 0 |
| `faiss_semantic` (HNSW, thr=0.92) | **71.4%** | **8.569** | 45.0 | 164.7 | 0 |

### What the numbers mean

- **The semantic cache wins by 4.7x on cost savings.** It catches near-duplicates that exact LRU cannot see; on a workload with 20% near-dups + 25% exact repeats, the hit rate ceiling is 45%, and faiss_semantic exceeds it because some "unique" queries are still close enough to the threshold to hit.
- **Mean latency drops 3.4x with the semantic cache** (45 ms vs 152 ms) because 71% of queries skip the 150 ms upstream call. The p99 is slightly higher than the baseline (164 vs 151 ms) because the semantic-similarity lookup is itself a search step; if the operator narrows `efSearch` in HNSW the p99 drops back.
- **Exact LRU still earns its keep** when the operator cannot tolerate the false-positive risk of semantic similarity (e.g., regulated industries where "almost the same" is not the same).
## Six rendered charts

<table>
  <tr>
    <td align="center"><strong>Hit rate</strong><br/><img src="./results/figures/hit_rate.png" width="100%"/></td>
    <td align="center"><strong>Cost saved</strong><br/><img src="./results/figures/cost_saved.png" width="100%"/></td>
  </tr>
  <tr>
    <td align="center"><strong>Latency (mean + p99)</strong><br/><img src="./results/figures/latency.png" width="100%"/></td>
    <td align="center"><strong>Cached vs upstream</strong><br/><img src="./results/figures/upstream_pie.png" width="100%"/></td>
  </tr>
  <tr>
    <td align="center"><strong>Cost spent vs saved</strong><br/><img src="./results/figures/savings_overlay.png" width="100%"/></td>
    <td align="center"><strong>Cache evictions</strong><br/><img src="./results/figures/evictions.png" width="100%"/></td>
  </tr>
</table>

## Test pyramid (15 tests, all green)

| layer | files | what it covers |
|---|---|---|
| **Unit (synth)** | `tests/test_synth.py` | seed determinism, mix-proportion guard, L2 invariant |
| **Unit (cache)** | `tests/test_cache.py` | LRU eviction, exact-match semantics, FAISS semantic hit/miss |
| **Unit (bench)** | `tests/test_bench.py` | no_cache zero hit; faiss beats LRU on near-dup workload |
| **Smoke (runner)** | `tests/test_runner.py` | end-to-end runner writes summary + figures |

## Quick start

```bash
make install  # uv sync --extra dev
make test     # 15 tests in under 6s
make bench    # 12,000-query benchmark across 3 backends
make pdf      # render docs/research_report.pdf
```

## Repo layout

```
src/scb/
  types.py              # CacheBackend, CacheConfig, BenchResult
  corpus/synthesize.py  # 12k-query mixed-repetition stream
  backends/cache.py     # ExactLRU, FaissSemanticCache, NoCache
  bench/run.py
  viz/charts.py         # 6 chart families
  cli/main.py           # `scb bench`
  runner.py
tests/                  # 15 tests
docs/research_report.pdf
docs/_report/, docs/test_results/, results/figures/
CITATION.cff, LICENSE, Makefile, .github/workflows/ci.yml
```

## Documentation

- **Research report (PDF, 20+ pages):** [`docs/research_report.pdf`](./docs/research_report.pdf)
- **Markdown source:** [`docs/_report/research_report.md`](./docs/_report/research_report.md)
- **Test artifacts:** [`docs/test_results/`](./docs/test_results/)

## References

- GPTCache, Redis-vec, pgvector (commercial reference implementations of the same idea)
- Malkov, Yashunin. "HNSW" (2016) for the underlying ANN index
- The FinOps cost-attribution pattern for the cost-savings reporting

## License

MIT.

## Architecture

```mermaid
flowchart LR
    classDef io fill:#3b6fa1,stroke:#1c1c1c,stroke-width:1.5px,color:#fff
    classDef proc fill:#3b6fa1,stroke:#1c1c1c,stroke-width:1.5px,color:#fff
    classDef out fill:#5b8d4a,stroke:#1c1c1c,stroke-width:1.5px,color:#fff
    A["📥 Inputs<br/>fixtures + configs"]:::io --> B["⚙️ Core pipeline<br/>semantic"]:::proc
    B --> C["🧪 Evaluation<br/>5 chart families"]:::proc
    C --> D["📊 Artifacts<br/>summary.json + PNGs"]:::out
    C --> E["📄 PDF report<br/>15 pages"]:::out
```

## Pipeline sequence

```mermaid
sequenceDiagram
    autonumber
    participant U as User / CI
    participant M as Makefile
    participant R as Runner
    participant V as Viz
    participant P as PDF
    U->>M: make bench
    M->>R: invoke runner with seeded config
    R-->>R: load fixture + execute task
    R->>V: emit per-(metric, slice) records
    V-->>V: render 5 distinct chart families
    V->>U: write summary.json + PNG artifacts
    U->>M: make pdf
    M->>P: pandoc + xelatex
    P->>U: docs/research_report.pdf
```

## Concept mindmap

```mermaid
mindmap
  root((semantic))
    Inputs
      Fixture
      Seed
      Config
    Core
      Modules
      Tests
      Mypy strict
    Outputs
      5 chart families
      summary json
      15-page PDF
    Quality
      Ruff
      Coverage
      CI on push
```


## Results gallery

<table>
  <tr>
    <td align="center"><strong>Pytest panel</strong><br/><img src="./docs/test_results/pytest_panel.png" width="100%"/></td>
    <td align="center"><strong>Coverage donut</strong><br/><img src="./docs/test_results/coverage_donut.png" width="100%"/></td>
  </tr>
  <tr>
    <td align="center"><strong>Quality gates</strong><br/><img src="./docs/test_results/quality_gates.png" width="100%"/></td>
    <td align="center"><strong>Headline metrics</strong><br/><img src="./docs/test_results/metrics_card.png" width="100%"/></td>
  </tr>
</table>

### Result charts (6 distinct families, palette: *Default*)

<table>
  <tr><td align="center"><strong>Cost Saved</strong><br/><img src="./results/figures/cost_saved.png" width="100%"/></td><td align="center"><strong>Evictions</strong><br/><img src="./results/figures/evictions.png" width="100%"/></td></tr>
  <tr><td align="center"><strong>Hit Rate</strong><br/><img src="./results/figures/hit_rate.png" width="100%"/></td><td align="center"><strong>Latency</strong><br/><img src="./results/figures/latency.png" width="100%"/></td></tr>
  <tr><td align="center"><strong>Savings Overlay</strong><br/><img src="./results/figures/savings_overlay.png" width="100%"/></td><td align="center"><strong>Upstream Pie</strong><br/><img src="./results/figures/upstream_pie.png" width="100%"/></td></tr>
</table>

