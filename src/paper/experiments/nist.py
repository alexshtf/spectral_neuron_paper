"""Predict solar power on later dates as the number of training days grows."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from paper.experiments.sample_efficiency import (
    Experiment,
    Profile,
    profiles,
    run_cli,
    run_grid,
)
from paper.nist_data import FEATURES, prepare_split, prepare_task
from paper.nist_ground import DEFAULT_DIR
from paper.training import REGRESSION_OBJECTIVE


DEFAULT_DATA = DEFAULT_DIR / "ground.parquet"
EXPERIMENT = Experiment(
    "train_days", len(FEATURES), REGRESSION_OBJECTIVE, "val_rmse", 1e-5
)
PROFILES = profiles((4, 8, 16, 32, 64, 128, 256, 512, 1024))


def run_profile(
    profile: Profile,
    *,
    data: Path = DEFAULT_DATA,
    workers: int = 1,
    progress: bool = False,
) -> pd.DataFrame:
    with TemporaryDirectory() as directory:
        split = prepare_split(data, Path(directory))
        if max(profile.train_sizes) > split.pool_size:
            raise ValueError(f"Only {split.pool_size} days available for training")
        results = run_grid(
            EXPERIMENT,
            profile,
            partial(prepare_task, split),
            workers=workers,
            progress=progress,
        )
    return results.assign(
        first_validation_date=split.first_validation_date,
        first_test_date=split.first_test_date,
    )


if __name__ == "__main__":
    run_cli("nist_days", PROFILES, DEFAULT_DATA, run_profile)
