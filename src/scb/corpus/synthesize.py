"""Synthesize a query stream with controlled repetition + semantic overlap.

Real semantic-cache workloads have three classes of query: exact repeats
(20-30%), semantic near-duplicates (10-20%), and unique queries (50-70%).
The synthesizer generates 12,000+ queries with this mix so the bench
exercises both the exact-LRU path and the semantic-similarity path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QueryStream:
    embeddings: np.ndarray  # (n, dim) L2-normalized
    is_exact_repeat: np.ndarray  # bool (n,)
    is_semantic_near: np.ndarray  # bool (n,)


def _norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    out: np.ndarray = x / n
    return out


def synthesize(
    n: int = 12_000,
    dim: int = 128,
    n_unique_templates: int = 500,
    pct_exact: float = 0.25,
    pct_near: float = 0.20,
    seed: int = 17,
) -> QueryStream:
    rng = np.random.default_rng(seed)
    # Generate template embeddings (the canonical "unique" queries).
    templates = _norm(rng.normal(size=(n_unique_templates, dim)).astype("float32"))
    out = np.empty((n, dim), dtype="float32")
    is_exact = np.zeros(n, dtype=bool)
    is_near = np.zeros(n, dtype=bool)
    for i in range(n):
        r = rng.random()
        if r < pct_exact:
            # Pick a previously-seen template exactly.
            tpl_idx = rng.integers(0, min(i + 1, n_unique_templates))
            out[i] = templates[tpl_idx]
            is_exact[i] = True
        elif r < pct_exact + pct_near:
            # Near-duplicate of a seen template.
            tpl_idx = rng.integers(0, min(i + 1, n_unique_templates))
            noisy = templates[tpl_idx] + 0.07 * rng.normal(size=dim).astype("float32")
            out[i] = noisy / max(np.linalg.norm(noisy), 1e-9)
            is_near[i] = True
        else:
            # Brand new template.
            tpl_idx = rng.integers(0, n_unique_templates)
            out[i] = templates[tpl_idx] + 0.02 * rng.normal(size=dim).astype("float32")
            out[i] = out[i] / max(np.linalg.norm(out[i]), 1e-9)
    return QueryStream(
        embeddings=out.astype("float32"), is_exact_repeat=is_exact, is_semantic_near=is_near
    )
