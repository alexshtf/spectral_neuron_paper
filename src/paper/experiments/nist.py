"""Predict solar power on later dates as the number of training days grows."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from paper.experiments.results import result_path, write_results
from paper.experiments.sample_efficiency import (
    Experiment,
    Profile,
    cli_parser,
    profiles,
    run_grid,
)
from paper.nist_data import FEATURES, prepare_split, prepare_task
from paper.nist_ground import DEFAULT_DIR
from paper.training import REGRESSION_OBJECTIVE

DEFAULT_DATA = DEFAULT_DIR / "ground.parquet"
EXPERIMENT = Experiment("train_days", len(FEATURES), REGRESSION_OBJECTIVE, 1e-5)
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
    args = cli_parser(PROFILES, DEFAULT_DATA).parse_args()
    results = run_profile(
        PROFILES[args.profile],
        data=args.data.expanduser(),
        workers=args.workers,
        progress=not args.quiet,
    )
    out = args.out or result_path("nist", args.profile, directory=args.out_dir)
    write_results(results, out)
