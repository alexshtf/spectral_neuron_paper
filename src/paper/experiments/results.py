"""Parquet files for raw runs and per-curve statistics for the notebooks."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import pandas as pd

from paper.io import atomic_path

type WriteMode = Literal["overwrite", "append"]

# Jupyter starts kernels in notebooks/, while Make runs in the repository root.
PROJECT_ROOT = Path("..") if Path.cwd().name == "notebooks" else Path(".")
DEFAULT_RUNS_DIR = PROJECT_ROOT / "local-runs"
WRITE_MODES: tuple[WriteMode, ...] = ("overwrite", "append")


def result_path(
    name: str, profile: str, variant: str | None = None, *, directory: Path = DEFAULT_RUNS_DIR
) -> Path:
    suffix = f"_{variant}" if variant else ""
    return directory / f"{name}_{profile}{suffix}.parquet"


def write_results(rows: pd.DataFrame, path: Path, *, write_mode: WriteMode = "overwrite") -> None:
    """Replace the results file atomically, optionally adding a model family.

    Only the small scaling tables are run in shards. Appending rewrites the
    whole table so the previous file stays readable until the write succeeds.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if write_mode == "append" and path.exists():
        previous = pd.read_parquet(path)
        if not previous.columns.equals(rows.columns):
            raise ValueError("cannot append results with different columns")
        rows = pd.concat([previous, rows], ignore_index=True)
    with atomic_path(path) as partial:
        rows.to_parquet(partial, index=False, compression="zstd")


def summarize_quantiles(
    rows: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    metrics: Sequence[str],
) -> pd.DataFrame:
    """Report the median, quartiles and number of runs at each point on a curve."""
    metrics = tuple(metrics)
    aggregations: dict[str, tuple[str, str | Callable]] = {}
    for metric in metrics:
        aggregations[f"median_{metric}"] = (metric, "median")
        aggregations[f"q25_{metric}"] = (metric, lambda s: s.quantile(0.25))
        aggregations[f"q75_{metric}"] = (metric, lambda s: s.quantile(0.75))
    aggregations["n"] = (metrics[0], "size")

    return rows.groupby(list(group_columns)).agg(**aggregations).reset_index()
