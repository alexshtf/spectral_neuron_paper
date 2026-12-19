"""Solar power prediction as a function of the number of training days.

We compare an unconstrained spectral neuron, a monotone spectral neuron
and a smooth min-max network on the same samples of operating days. The
last two models constrain power to be nondecreasing in irradiance and
nonincreasing in module temperature. Test RMSE measures the error on a
fixed period at the end of the record.
"""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from paper.datasets.nist import DEFAULT_DATA, FEATURES, prepare_split, prepare_task
from paper.experiments import result_path, write_results
from paper.experiments.sample_efficiency import (
    Experiment,
    Profile,
    cli_parser,
    profiles,
    run_grid,
)
from paper.training import REGRESSION_OBJECTIVE

EXPERIMENT = Experiment("train_days", len(FEATURES), REGRESSION_OBJECTIVE)
PROFILES = profiles((4, 8, 16, 32, 64, 128, 256, 512, 1024), min_delta=1e-5)


def main(argv: list[str] | None = None) -> None:
    args = cli_parser(PROFILES, DEFAULT_DATA).parse_args(argv)
    results = run_profile(
        PROFILES[args.profile],
        data=args.data.expanduser(),
        workers=args.workers,
        progress=not args.quiet,
    )
    out = args.out or result_path("nist", args.profile, directory=args.out_dir)
    write_results(results, out)


def run_profile(
    profile: Profile,
    *,
    data: Path = DEFAULT_DATA,
    workers: int = 1,
    progress: bool = False,
) -> pd.DataFrame:
    """Return the solar power fits with the start dates of the validation and test periods.

    These dates help identify seasonal differences between the two
    periods. The workers share a temporary array of measurements sorted
    by time for the duration of the experiment.
    """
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
    main()
