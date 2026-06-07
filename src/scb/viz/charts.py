"""Six chart families."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from scb.types import BenchResult


def _save(fig: Figure, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def hit_rate_bars(rows: list[BenchResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    backs = [r.backend.value for r in rows]
    rates = [r.hit_rate for r in rows]
    bars = ax.bar(backs, rates, color=["#3b6fa1", "#5b8d4a", "#7a7a7a"][: len(rows)])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("hit rate")
    ax.set_title("Hit rate by cache backend")
    for b, r in zip(bars, rates, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, r + 0.02, f"{r:.1%}", ha="center", fontsize=9)
    return _save(fig, out)


def cost_savings(rows: list[BenchResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    backs = [r.backend.value for r in rows]
    saved = [r.cost_saved_usd * 1e3 for r in rows]
    ax.bar(backs, saved, color="#5b8d4a")
    ax.set_ylabel("cost saved (USD x 1e3)")
    ax.set_title("Cost savings by cache backend")
    for i, v in enumerate(saved):
        ax.text(i, v, f"${v / 1000:.4f}", ha="center", va="bottom", fontsize=9)
    return _save(fig, out)


def latency_bars(rows: list[BenchResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 4))
    backs = [r.backend.value for r in rows]
    x = np.arange(len(backs))
    w = 0.4
    ax.bar(x - w / 2, [r.mean_latency_ms for r in rows], w, label="mean")
    ax.bar(x + w / 2, [r.p99_latency_ms for r in rows], w, label="p99")
    ax.set_xticks(x)
    ax.set_xticklabels(backs)
    ax.set_ylabel("latency (ms)")
    ax.set_title("Mean and p99 latency by backend")
    ax.legend()
    return _save(fig, out)


def upstream_calls_pie(rows: list[BenchResult], out: Path) -> Path:
    fig, axes = plt.subplots(1, len(rows), figsize=(5 * len(rows), 4))
    if len(rows) == 1:
        axes = [axes]
    for ax, r in zip(axes, rows, strict=True):
        sizes = [r.n_hits, r.total_upstream_calls]
        ax.pie(
            sizes, labels=["cached", "upstream"], autopct="%1.0f%%", colors=["#5b8d4a", "#c25a4f"]
        )
        ax.set_title(r.backend.value)
    return _save(fig, out)


def savings_overlay(rows: list[BenchResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    backs = [r.backend.value for r in rows]
    cost = [r.total_cost_usd for r in rows]
    saved = [r.cost_saved_usd for r in rows]
    x = np.arange(len(backs))
    ax.bar(x, cost, color="#c25a4f", label="spent")
    ax.bar(x, saved, bottom=cost, color="#5b8d4a", label="saved")
    ax.set_xticks(x)
    ax.set_xticklabels(backs)
    ax.set_ylabel("USD")
    ax.set_title("Cost spent vs cost saved (stacked)")
    ax.legend()
    return _save(fig, out)


def evictions_bar(rows: list[BenchResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    backs = [r.backend.value for r in rows]
    ev = [r.cache_evictions for r in rows]
    ax.bar(backs, ev, color="#3b6fa1")
    ax.set_ylabel("evictions")
    ax.set_title("Cache evictions by backend")
    return _save(fig, out)
