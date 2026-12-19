"""Raw experiment results and summaries of repeated fits.

The Parquet files preserve individual runs so the notebooks can reconstruct
the selection of checkpoints and learning rates before aggregating scores
across seeds.
"""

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
    """Write the measurements to a Parquet file, replacing it by default.

    With `write_mode="append"`, the existing and new rows must have the
    same columns in the same order. Both modes write the complete table
    to a temporary file before replacing the destination.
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
    """Return the median and quartiles of each metric within each group.

    The columns in `group_columns` identify a point on a curve, typically
    a model, dimension and training size. The column `n` counts the runs
    contributing to that point.
    """
    metrics = tuple(metrics)
    aggregations: dict[str, tuple[str, str | Callable]] = {}
    for metric in metrics:
        aggregations[f"median_{metric}"] = (metric, "median")
        aggregations[f"q25_{metric}"] = (metric, lambda s: s.quantile(0.25))
        aggregations[f"q75_{metric}"] = (metric, lambda s: s.quantile(0.75))
    aggregations["n"] = (metrics[0], "size")

    return rows.groupby(list(group_columns)).agg(**aggregations).reset_index()
