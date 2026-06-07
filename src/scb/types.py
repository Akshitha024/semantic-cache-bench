"""Types."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class CacheBackend(StrEnum):
    EXACT_LRU = "exact_lru"
    FAISS_SEMANTIC = "faiss_semantic"
    NO_CACHE = "no_cache"


class CacheConfig(BaseModel):
    capacity: int = Field(default=2000, ge=1)
    similarity_threshold: float = Field(default=0.92, ge=0, le=1)
    upstream_cost_usd: float = Field(default=0.001, ge=0)
    upstream_latency_ms: float = Field(default=150.0, ge=0)
    cache_latency_ms: float = Field(default=1.5, ge=0)


class QueryEvent(BaseModel):
    qid: int
    query_text: str
    embedding_idx: int  # index into the precomputed query embedding matrix


class BenchResult(BaseModel):
    backend: CacheBackend
    n_queries: int
    n_hits: int
    n_misses: int
    hit_rate: float
    total_upstream_calls: int
    total_cost_usd: float
    cost_saved_usd: float
    mean_latency_ms: float
    p99_latency_ms: float
    cache_evictions: int
