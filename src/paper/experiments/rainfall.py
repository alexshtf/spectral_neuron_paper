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
from paper.experiments import result_path, sample_efficiency, write_results
from paper.experiments.sample_efficiency import Arm, Profile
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
    parser = sample_efficiency.cli_parser(PROFILES, DEFAULT_DATA)
    parser.add_argument("--reuse-spectral", type=Path, help="Saved two-arm rainfall run")
    args = parser.parse_args(argv)
    results = run_profile(
        PROFILES[args.profile],
        data=args.data.expanduser(),
        reuse_spectral=args.reuse_spectral,
        workers=args.workers,
        progress=not args.quiet,
    )
    out = args.out or result_path("rainfall", args.profile, directory=args.out_dir)
    write_results(results, out)


def run_profile(
    profile: Profile,
    *,
    data: Path = DEFAULT_DATA,
    reuse_spectral: Path | None = None,
    workers: int = 1,
    progress: bool = False,
) -> pd.DataFrame:
    """Fit the requested models on a common partition of the stations.

    If `reuse_spectral` specifies saved results for the spectral neurons,
    we fit only the smooth min-max network. The returned table includes
    the tuning and evaluation fits for all three models.
    """
    stations = pd.read_parquet(data, columns=["station_id"]).station_id
    split = StationSplit.from_ids(stations.unique().tolist(), SPLIT_SEED)
    if max(profile.train_sizes) > len(split.pool):
        raise ValueError(f"Only {len(split.pool)} stations available for training")

    saved = None
    if reuse_spectral is not None:
        saved = load_spectral_results(reuse_spectral, profile, split, stations.value_counts())
        if progress:
            print(f"Reusing {len(saved):,} spectral fits from {reuse_spectral}. Training SMM only.")

    results = sample_efficiency.run_grid(
        profile,
        partial(prepare_task, data, split),
        workers=workers,
        progress=progress,
        arms=(Arm.SMM,) if saved is not None else tuple(Arm),
    )
    results.insert(1, "split_seed", SPLIT_SEED)
    if saved is not None:
        results = pd.concat([saved, results], ignore_index=True)
    return results


def load_spectral_results(
    path: Path, profile: Profile, split: StationSplit, station_rows: pd.Series
) -> pd.DataFrame:
    """Validate the saved spectral fits against the current experiment.

    We check the station split seed, the grid of fits and the selected
    learning rates. We also reconstruct each training sample to verify
    its observation count.
    """
    saved = pd.read_csv(path, float_precision="round_trip").rename(
        columns={"spectral_model": "model"}
    )
    select_evaluations(saved, profile, arms=(Arm.SYMMETRIC, Arm.GRAM))
    subsets = saved[["train_stations", "data_seed", "train_rows"]].drop_duplicates()
    for size, seed, count in subsets.itertuples(index=False):
        ids = split.training_ids(size, seed)
        if station_rows.loc[ids].sum() != count:
            raise ValueError("Rainfall training rows differ from the saved run")
    return saved


def select_evaluations(
    raw: pd.DataFrame, profile: Profile, *, arms: tuple[Arm, ...] = tuple(Arm)
) -> pd.DataFrame:
    """Return comparable fits on the station split used in this study."""
    if not raw.split_seed.eq(SPLIT_SEED).all():
        raise ValueError("Rainfall station split seed differs from the saved run")
    return sample_efficiency.select_evaluations(raw, profile, arms=arms)


if __name__ == "__main__":
    main()
