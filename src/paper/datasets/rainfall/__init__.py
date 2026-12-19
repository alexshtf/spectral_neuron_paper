"""Estimating rainfall exceedance probabilities at unseen weather stations.

Each observation gives the annual maximum rainfall depth for one Canadian
station, year and duration. A one-hour maximum of 32 mm gives a positive
label at a threshold of 32 mm and a negative label at 64 mm. We count
equality as an exceedance.

The probability of reaching a threshold h should be nondecreasing in
duration and nonincreasing in h. We therefore use log duration and
−log(h) as the last two inputs, so both constraints require a
nondecreasing response. The other inputs are the station's location
and elevation, and the year of observation.

`python -m paper.datasets.rainfall.prepare` creates `annual_maxima.parquet`
from records covering nine durations between five minutes and 24 hours.
To evaluate generalization to new locations, `StationSplit` reserves
about 15% of stations for validation and another 15% for testing.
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
