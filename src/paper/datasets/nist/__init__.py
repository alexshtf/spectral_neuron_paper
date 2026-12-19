"""Predicting DC power at the NIST ground-mounted photovoltaic array.

Each row of `ground.parquet` describes one minute of operation. The
response is mean DC power in kW. The predictors are ambient temperature,
wind speed, solar irradiance and module temperature.

Holding the other predictors fixed, we expect power to increase with
irradiance and decrease with module temperature. Negating the module
temperature lets us impose both constraints by requiring the prediction
to be nondecreasing in the last two inputs.

The command `python -m paper.datasets.nist.prepare` creates the Parquet
file. The function `prepare_split` partitions whole days chronologically
into training, validation and test sets (80%, 10% and 10%). For each fit,
`prepare_task` standardizes the predictors using the sampled training
days. We normalize DC power by the array's rated output of 271 kW, so
multiplying the reported RMSE by `RATED_DC_KW` converts it back to kW.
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
