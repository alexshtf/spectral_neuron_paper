"""Predict DC power on later days at the NIST ground-mounted solar array.

Run python -m paper.datasets.nist.prepare to build ground.parquet. Each
row is one valid operating minute. It records local time, ambient and
module temperatures, wind speed, irradiance and DC power in kW.

prepare_split sorts by time and divides whole operating days at the 80%
and 90% marks. prepare_task takes a prefix of a seeded permutation of the
training days. This keeps smaller samples nested in larger ones even when
days have different numbers of observations.

The model sees ambient temperature, wind speed, irradiance and negated
module temperature, standardized on the selected minutes. The sign makes
an increasing constraint on the last two inputs express higher power in
brighter sunlight and lower power as modules heat up. Targets are fractions
of the array's rated power. Multiply RMSE by RATED_DC_KW to report kW.
"""

from pathlib import Path

from .task import FEATURES, RATED_DC_KW, DaySplit, PowerHoldout, prepare_split, prepare_task

DEFAULT_DATA = Path.home() / "datasets/nist_ground/ground.parquet"

__all__ = [
    "DEFAULT_DATA",
    "FEATURES",
    "RATED_DC_KW",
    "DaySplit",
    "PowerHoldout",
    "prepare_split",
    "prepare_task",
]
