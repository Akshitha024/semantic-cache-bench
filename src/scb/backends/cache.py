"""Cache backends with a common (get/put) interface."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from scb.types import CacheBackend, CacheConfig


@dataclass
class ExactLRU:
    """Exact-match LRU keyed on the embedding hash."""

    config: CacheConfig
    name: CacheBackend = CacheBackend.EXACT_LRU
    _store: OrderedDict[bytes, str] = field(default_factory=OrderedDict)
    evictions: int = 0

    def _key(self, emb: np.ndarray) -> bytes:
        return emb.tobytes()

    def get(self, emb: np.ndarray) -> str | None:
        k = self._key(emb)
        if k in self._store:
            self._store.move_to_end(k)
            return self._store[k]
        return None

    def put(self, emb: np.ndarray, value: str) -> None:
        k = self._key(emb)
        if k in self._store:
            self._store.move_to_end(k)
            self._store[k] = value
            return
        self._store[k] = value
        while len(self._store) > self.config.capacity:
            self._store.popitem(last=False)
            self.evictions += 1


@dataclass
class FaissSemanticCache:
    """FAISS-HNSW based semantic cache. Stored vectors are L2-normalized;
    cosine similarity is computed via inner product."""

    config: CacheConfig
    dim: int
    name: CacheBackend = CacheBackend.FAISS_SEMANTIC
    evictions: int = 0
    _index: object | None = field(default=None)
    _values: list[str] = field(default_factory=list)
    _vecs: list[np.ndarray] = field(default_factory=list)

    def _ensure_index(self) -> None:
        if self._index is None:
            import faiss

            self._index = faiss.IndexHNSWFlat(self.dim, 32, faiss.METRIC_INNER_PRODUCT)
            self._index.hnsw.efConstruction = 64
            self._index.hnsw.efSearch = 32

    def get(self, emb: np.ndarray) -> str | None:
        if not self._values:
            return None
        self._ensure_index()
        scores, ids = self._index.search(emb.reshape(1, -1).astype("float32"), 1)  # type: ignore[attr-defined]
        score = float(scores[0, 0])
        idx = int(ids[0, 0])
        if idx >= 0 and idx < len(self._values) and score >= self.config.similarity_threshold:
            return self._values[idx]
        return None

    def put(self, emb: np.ndarray, value: str) -> None:
        self._ensure_index()
        self._index.add(emb.reshape(1, -1).astype("float32"))  # type: ignore[attr-defined]
        self._values.append(value)
        self._vecs.append(emb.astype("float32"))
        # Naive eviction: if over capacity, rebuild the index without the oldest items.
        if len(self._values) > self.config.capacity:
            drop = len(self._values) - self.config.capacity
            self._values = self._values[drop:]
            self._vecs = self._vecs[drop:]
            self.evictions += drop
            self._index = None  # rebuild lazily
            self._ensure_index()
            if self._vecs:
                self._index.add(np.stack(self._vecs).astype("float32"))  # type: ignore[attr-defined]


@dataclass
class NoCache:
    config: CacheConfig
    name: CacheBackend = CacheBackend.NO_CACHE
    evictions: int = 0

    def get(self, emb: np.ndarray) -> str | None:
        return None

    def put(self, emb: np.ndarray, value: str) -> None:
        pass


def make_backend(
    kind: CacheBackend, cfg: CacheConfig, dim: int
) -> ExactLRU | FaissSemanticCache | NoCache:
    if kind == CacheBackend.EXACT_LRU:
        return ExactLRU(config=cfg)
    if kind == CacheBackend.FAISS_SEMANTIC:
        return FaissSemanticCache(config=cfg, dim=dim)
    return NoCache(config=cfg)


def call_upstream(emb: np.ndarray) -> str:
    """Mock upstream LLM call. The 'response' is deterministic from the emb hash."""
    return f"resp-{abs(hash(emb.tobytes())) % 1_000_000:06d}"


def simulated_upstream_latency(cfg: CacheConfig) -> float:
    """Add deterministic 'work' time so wall-clock latency reflects the cache savings."""
    time.sleep(cfg.upstream_latency_ms / 1000.0 * 0.01)  # 1% of real latency, for fast bench
    return cfg.upstream_latency_ms
