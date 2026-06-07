"""End-to-end runner."""

from __future__ import annotations

import json
from pathlib import Path

from scb.bench.run import run_one
from scb.corpus.synthesize import synthesize
from scb.types import BenchResult, CacheBackend, CacheConfig
from scb.viz.charts import (
    cost_savings,
    evictions_bar,
    hit_rate_bars,
    latency_bars,
    savings_overlay,
    upstream_calls_pie,
)


def run(
    out_dir: Path, n_queries: int = 12_000, dim: int = 128, seed: int = 17
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = Path("results/figures")
    stream = synthesize(n=n_queries, dim=dim, seed=seed)
    cfg = CacheConfig(capacity=2000, similarity_threshold=0.92)
    rows: list[BenchResult] = []
    for b in [CacheBackend.NO_CACHE, CacheBackend.EXACT_LRU, CacheBackend.FAISS_SEMANTIC]:
        rows.append(run_one(stream, b, cfg))

    hit_rate_bars(rows, figs / "hit_rate.png")
    cost_savings(rows, figs / "cost_saved.png")
    latency_bars(rows, figs / "latency.png")
    upstream_calls_pie(rows, figs / "upstream_pie.png")
    savings_overlay(rows, figs / "savings_overlay.png")
    evictions_bar(rows, figs / "evictions.png")

    summary: dict[str, object] = {
        "n_queries": n_queries,
        "config": cfg.model_dump(),
        "results": [r.model_dump() for r in rows],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
