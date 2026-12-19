"""Estimate the probability of exceeding a rainfall depth at a new station.

Run python -m paper.datasets.rainfall.prepare to build annual_maxima.parquet.
Each row gives the maximum depth in mm for one Canadian station, year and
duration. For example, a 32 mm maximum over 60 minutes gives a positive
label at 32 mm and a negative label at 64 mm.

StationSplit reserves roughly 15% of stations each for validation and
test. prepare_task draws nested subsets of the remaining stations. It
standardizes three location coordinates, elevation, year and log duration
using only observations from the chosen training stations.

RainfallTask draws a fresh threshold h log-uniformly from 1 to 256 mm for
each example. Its seventh input is standardized −log(h). An increasing
constraint on the last two inputs then favors higher probabilities for
longer durations and lower probabilities for higher thresholds. QueryGrid
uses the same 17 thresholds for every held-out row so we can test both
relationships directly.
"""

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
