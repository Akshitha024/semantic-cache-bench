"""Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console

from scb.runner import run

app = typer.Typer(no_args_is_help=True, help="Semantic-cache benchmark.")
console = Console()


@app.command()
def info() -> None:
    console.print("semantic-cache-bench: see `scb bench --help`.")


@app.command()
def bench(
    out_dir: Path = typer.Option(Path("runs/latest")),
    n: int = typer.Option(12_000),
    dim: int = typer.Option(128),
    seed: int = typer.Option(17),
) -> None:
    res = run(out_dir, n_queries=n, dim=dim, seed=seed)
    results_any = res["results"]
    assert isinstance(results_any, list)
    headline = [
        {
            "backend": r["backend"],
            "hit_rate": r["hit_rate"],
            "cost_saved_usd": r["cost_saved_usd"],
            "p99_ms": r["p99_latency_ms"],
        }
        for r in results_any
    ]
    console.print_json(json.dumps(headline, default=str))


if __name__ == "__main__":
    app()
