"""Rainfall prediction as a function of the number of training stations.

We compare an unconstrained spectral neuron, a monotone spectral neuron
and a smooth min-max network on a fixed set of unseen stations. In
addition to log loss and the Brier score, we measure violations of
monotonicity in duration and rainfall threshold.
"""

from functools import partial
from pathlib import Path

import pandas as pd

from paper.datasets.rainfall import DEFAULT_DATA, NUM_FEATURES, StationSplit, prepare_task
from paper.experiments import run_cli, sample_efficiency
from paper.experiments.sample_efficiency import Profile
from paper.training import BINARY_OBJECTIVE

SPLIT_SEED = 2026
PROFILES = sample_efficiency.profiles(
    size_column="train_stations",
    num_features=NUM_FEATURES,
    objective=BINARY_OBJECTIVE,
    full_sizes=tuple(2**k for k in range(2, 10)),
    min_delta=1e-4,
)


def main(argv: list[str] | None = None) -> None:
    args = sample_efficiency.cli_parser(PROFILES, DEFAULT_DATA).parse_args(argv)
    run_cli("rainfall", PROFILES, run_profile, args, data=args.data.expanduser())


def run_profile(
    profile: Profile,
    *,
    data: Path = DEFAULT_DATA,
    workers: int = 1,
    progress: bool = False,
) -> pd.DataFrame:
    """Train all three models on the same nested samples of stations.

    We partition the stations once, then draw each training sample from
    that fixed pool. The split seed in the results identifies which
    stations were reserved for validation and testing.
    """
    stations = pd.read_parquet(data, columns=["station_id"]).station_id
    split = StationSplit.from_ids(stations.unique().tolist(), SPLIT_SEED)
    if max(profile.train_sizes) > len(split.pool):
        raise ValueError(f"Only {len(split.pool)} stations available for training")

    results = sample_efficiency.run_grid(
        profile,
        partial(prepare_task, data, split),
        workers=workers,
        progress=progress,
    )
    return results.assign(split_seed=SPLIT_SEED)


def select_evaluations(raw: pd.DataFrame, profile: Profile) -> pd.DataFrame:
    """Return comparable fits on the station split used in this study."""
    if not raw.split_seed.eq(SPLIT_SEED).all():
        raise ValueError("Unexpected rainfall station split seed")
    return sample_efficiency.select_evaluations(raw, profile)


if __name__ == "__main__":
    main()
