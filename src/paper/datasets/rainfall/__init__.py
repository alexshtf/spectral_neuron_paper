"""Canadian rainfall maxima and exceedance queries at held-out stations."""

from pathlib import Path

from .task import GRID_MM, NUM_FEATURES, QueryGrid, RainfallTask, StationSplit, prepare_task

DEFAULT_DATA = Path.home() / "datasets/rainfall/annual_maxima.parquet"

__all__ = [
    "DEFAULT_DATA",
    "GRID_MM",
    "NUM_FEATURES",
    "QueryGrid",
    "RainfallTask",
    "StationSplit",
    "prepare_task",
]
