"""Runner smoke test."""

from __future__ import annotations

from pathlib import Path

import pytest

from scb.runner import run


def test_runner_smoke(tmp_path: Path) -> None:
    pytest.importorskip("faiss")
    s = run(tmp_path / "out", n_queries=500, dim=32, seed=1)
    assert len(s["results"]) == 3  # 3 backends
    assert (tmp_path / "out" / "summary.json").exists()
