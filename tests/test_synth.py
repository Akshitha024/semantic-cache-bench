"""Synthesizer tests."""

from __future__ import annotations

import pytest

from scb.corpus.synthesize import synthesize


@pytest.mark.parametrize("seed", [11, 17, 23])
def test_seed_determinism(seed: int) -> None:
    import numpy as np

    a = synthesize(n=300, dim=32, seed=seed)
    b = synthesize(n=300, dim=32, seed=seed)
    assert np.allclose(a.embeddings, b.embeddings)


def test_mix_proportions_roughly_match() -> None:
    s = synthesize(n=2000, dim=32, pct_exact=0.25, pct_near=0.20)
    exact = s.is_exact_repeat.sum() / 2000
    near = s.is_semantic_near.sum() / 2000
    assert abs(exact - 0.25) < 0.05
    assert abs(near - 0.20) < 0.05


def test_embeddings_l2_normalized() -> None:
    import numpy as np

    s = synthesize(n=500, dim=64)
    norms = np.linalg.norm(s.embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)
