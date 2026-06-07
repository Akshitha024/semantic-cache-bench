"""Cache backend tests."""

from __future__ import annotations

import numpy as np
import pytest

from scb.backends.cache import ExactLRU, FaissSemanticCache, NoCache
from scb.types import CacheConfig


def _emb(seed: int, dim: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=dim).astype("float32")
    return (x / np.linalg.norm(x)).astype("float32")


def test_exact_lru_returns_stored_value() -> None:
    c = ExactLRU(config=CacheConfig(capacity=10))
    e = _emb(1)
    assert c.get(e) is None
    c.put(e, "v1")
    assert c.get(e) == "v1"


def test_exact_lru_evicts_oldest() -> None:
    c = ExactLRU(config=CacheConfig(capacity=2))
    e1, e2, e3 = _emb(1), _emb(2), _emb(3)
    c.put(e1, "a")
    c.put(e2, "b")
    c.put(e3, "c")
    assert c.get(e1) is None  # evicted
    assert c.get(e3) == "c"
    assert c.evictions == 1


def test_exact_lru_no_semantic_hit() -> None:
    c = ExactLRU(config=CacheConfig(capacity=10))
    e = _emb(1)
    near = e + 0.05 * np.random.default_rng(2).normal(size=e.shape).astype("float32")
    near = (near / np.linalg.norm(near)).astype("float32")
    c.put(e, "v")
    assert c.get(near) is None  # different bytes


@pytest.mark.integration
def test_faiss_semantic_returns_near_dup_hit() -> None:
    pytest.importorskip("faiss")
    c = FaissSemanticCache(config=CacheConfig(capacity=100, similarity_threshold=0.85), dim=32)
    e = _emb(1)
    c.put(e, "v")
    near = e + 0.03 * np.random.default_rng(2).normal(size=e.shape).astype("float32")
    near = (near / np.linalg.norm(near)).astype("float32")
    # Should hit because near has cosine ~0.99 with e
    assert c.get(near) == "v"


@pytest.mark.integration
def test_faiss_semantic_misses_far_query() -> None:
    pytest.importorskip("faiss")
    c = FaissSemanticCache(config=CacheConfig(capacity=100, similarity_threshold=0.92), dim=32)
    c.put(_emb(1), "a")
    assert c.get(_emb(99)) is None


def test_no_cache_always_misses() -> None:
    c = NoCache(config=CacheConfig())
    e = _emb(1)
    c.put(e, "v")
    assert c.get(e) is None
