"""Predict rainfall exceedances at unseen stations as the training network grows."""

from functools import partial
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from paper.experiments.sample_efficiency import (
    Experiment,
    Profile,
    profiles,
    run_cli,
    run_grid,
)
from paper.rainfall import DEFAULT_DIR
from paper.rainfall_data import NUM_FEATURES, StationSplit, prepare_task
from paper.training import BINARY_OBJECTIVE


DEFAULT_DATA = DEFAULT_DIR / "annual_maxima.parquet"
SPLIT_SEED = 2026
EXPERIMENT = Experiment(
    "train_stations", NUM_FEATURES, BINARY_OBJECTIVE, "val_logloss", 1e-4
)
PROFILES = profiles((4, 8, 16, 32, 64, 128, 256, 512))


def run_profile(
    profile: Profile,
    *,
    data: Path = DEFAULT_DATA,
    workers: int = 1,
    progress: bool = False,
) -> pd.DataFrame:
    ids = pq.read_table(data, columns=["station_id"])["station_id"].unique().to_pylist()
    split = StationSplit.from_ids(ids, SPLIT_SEED)
    if max(profile.train_sizes) > len(split.pool):
        raise ValueError(f"Only {len(split.pool)} stations available for training")

    results = run_grid(
        EXPERIMENT,
        profile,
        partial(prepare_task, data, split),
        workers=workers,
        progress=progress,
    )
    results.insert(1, "split_seed", SPLIT_SEED)
    return results


if __name__ == "__main__":
    run_cli("rainfall", PROFILES, DEFAULT_DATA, run_profile)
