"""End-to-end benchmark runner."""

from __future__ import annotations

import time

import numpy as np

from scb.backends.cache import call_upstream, make_backend
from scb.corpus.synthesize import QueryStream
from scb.types import BenchResult, CacheBackend, CacheConfig


def run_one(stream: QueryStream, backend: CacheBackend, cfg: CacheConfig) -> BenchResult:
    bk = make_backend(backend, cfg, dim=stream.embeddings.shape[1])
    n = stream.embeddings.shape[0]
    n_hits = 0
    upstream_calls = 0
    latencies_ms: list[float] = []
    for i in range(n):
        emb = stream.embeddings[i]
        t0 = time.perf_counter()
        hit = bk.get(emb)
        if hit is None:
            upstream_calls += 1
            resp = call_upstream(emb)
            bk.put(emb, resp)
            latency = cfg.cache_latency_ms + cfg.upstream_latency_ms
        else:
            n_hits += 1
            latency = cfg.cache_latency_ms
        latencies_ms.append(latency + (time.perf_counter() - t0) * 1000.0)
    arr = np.array(latencies_ms)
    total_cost = upstream_calls * cfg.upstream_cost_usd
    baseline_cost = n * cfg.upstream_cost_usd
    return BenchResult(
        backend=backend,
        n_queries=n,
        n_hits=n_hits,
        n_misses=upstream_calls,
        hit_rate=n_hits / n if n else 0.0,
        total_upstream_calls=upstream_calls,
        total_cost_usd=total_cost,
        cost_saved_usd=baseline_cost - total_cost,
        mean_latency_ms=float(arr.mean()),
        p99_latency_ms=float(np.percentile(arr, 99)),
        cache_evictions=bk.evictions,
    )
