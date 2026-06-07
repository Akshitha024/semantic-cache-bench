"""Bench tests."""

from __future__ import annotations

import pytest

from scb.bench.run import run_one
from scb.corpus.synthesize import synthesize
from scb.types import CacheBackend, CacheConfig


def test_no_cache_zero_hit_rate() -> None:
    s = synthesize(n=200, dim=32)
    cfg = CacheConfig(capacity=100, upstream_latency_ms=1.0)
    r = run_one(s, CacheBackend.NO_CACHE, cfg)
    assert r.hit_rate == 0.0
    assert r.cost_saved_usd == 0.0


def test_exact_lru_hits_exact_repeats() -> None:
    s = synthesize(n=500, dim=32, pct_exact=0.4, pct_near=0.0, seed=1)
    cfg = CacheConfig(capacity=600, upstream_latency_ms=1.0)
    r = run_one(s, CacheBackend.EXACT_LRU, cfg)
    # Should hit on most of the exact repeats once seen.
    assert r.hit_rate > 0.1


@pytest.mark.integration
def test_faiss_semantic_beats_exact_lru_on_near_dups() -> None:
    pytest.importorskip("faiss")
    s = synthesize(n=400, dim=32, pct_exact=0.0, pct_near=0.5, seed=3)
    cfg = CacheConfig(capacity=500, similarity_threshold=0.85, upstream_latency_ms=1.0)
    lru = run_one(s, CacheBackend.EXACT_LRU, cfg)
    sem = run_one(s, CacheBackend.FAISS_SEMANTIC, cfg)
    assert sem.hit_rate > lru.hit_rate
