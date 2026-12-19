"""Approximating known functions with spectral neurons.

Each run fits one model to a fixed target at a constant learning rate.
We record the root mean squared error (RMSE) on the validation and test
sets at several checkpoints.

For a budget of 320 examples, for instance, we first select the checkpoint
with the lowest validation RMSE among those that used at most 320 examples.
We do this separately for each run. We then select the learning rate with
the lowest median validation RMSE across target and initialization seeds.
Only the test errors at the selected checkpoints and rate contribute to
the reported curve.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import product
from math import prod
from typing import TextIO

import fitstream as fts
import numpy as np
import pandas as pd
from torch import nn

from paper.datasets.synthetic import (
    SyntheticTask,
    TargetKind,
    TargetSpec,
    make_synthetic_task,
    make_target,
)
from paper.experiments import (
    experiment_parser,
    result_path,
    run_many,
    select_learning_rates,
    select_rows_at_learning_rates,
    summarize_quantiles,
    write_results,
)
from paper.models import SpectralNeuron, make_seeded_model
from paper.training import REGRESSION_OBJECTIVE, rmse, train_events, validate_checkpoints

FIT_COLUMNS = [
    "model",
    "target_kind",
    "complexity",
    "noise_std",
    "n_monotone",
    "dim",
    "batch_size",
]
RUN_ID_COLUMNS = [*FIT_COLUMNS, "target_seed", "init_seed", "lr"]
CURVE_COLUMNS = [*FIT_COLUMNS, "train_size"]
METRIC_COLUMNS = ["val_rmse", "test_rmse"]
RAW_COLUMNS = [*RUN_ID_COLUMNS, "step", "train_size", *METRIC_COLUMNS]


@dataclass(frozen=True)
class FitSpec:
    """A target family and the shape constraint on the fitted model.

    For example, `FitSpec("monotone", 0)` specifies an unconstrained fit
    to a monotone target. Setting `n_monotone=1` requires the fit to be
    nondecreasing in the last coordinate.
    """

    target_kind: TargetKind
    n_monotone: int

    @property
    def model(self) -> str:
        return "triangular-gram" if self.n_monotone else "symmetric"


FITS = (FitSpec("general", 0), FitSpec("monotone", 0), FitSpec("monotone", 1))

_DEFAULT_BATCH_SIZE = 32


@dataclass(frozen=True)
class Profile:
    """The targets, model sizes, learning rates, seeds and checkpoints for a study."""

    complexities: tuple[int, ...]
    target_seeds: range
    init_seeds: range
    dims: tuple[int, ...]
    lrs: tuple[float, ...]
    train_sizes: tuple[int, ...]
    batch_size: int = _DEFAULT_BATCH_SIZE
    noise_stds: tuple[float, ...] = (0.0,)
    fits: tuple[FitSpec, ...] = FITS

    def __post_init__(self):
        validate_checkpoints(self.train_sizes, batch_size=self.batch_size)
        if self.train_sizes[-1] % self.batch_size:
            raise ValueError("synthetic train sizes must be divisible by batch_size")


def run_profile(
    profile: Profile,
    *,
    input_dim: int,
    val_size: int = 4096,
    test_size: int = 4096,
    workers: int = 1,
    progress: bool = False,
    progress_file: TextIO | None = None,
) -> pd.DataFrame:
    """Run every fit in the profile and return one row per training checkpoint."""
    run = partial(
        run_one, profile=profile, input_dim=input_dim, val_size=val_size, test_size=test_size
    )
    runs = run_many(
        run,
        RunGrid(profile),
        workers=workers,
        progress=progress,
        unit="experiment",
        progress_file=progress_file,
    )
    return pd.concat(runs, ignore_index=True)


def run_one(
    run: Run, *, profile: Profile, input_dim: int, val_size: int, test_size: int
) -> pd.DataFrame:
    """Fit one model and return its error history.

    The experiment uses `target_seed` for both the target function and
    the validation sample, and `init_seed` for both the initial parameters
    and the training sample. This pairs runs across learning rates.
    """
    spec = TargetSpec(run.fit.target_kind, run.complexity, run.target_seed)
    task = make_synthetic_task(
        make_target(spec, input_dim=input_dim),
        input_dim=input_dim,
        lower=spec.lower,
        upper=spec.upper,
        batch_size=profile.batch_size,
        val_size=val_size,
        test_size=test_size,
        validation_seed=spec.seed,
        train_seed=run.init_seed,
        noise_std=run.noise_std,
    )
    model = make_seeded_model(
        SpectralNeuron,
        input_dim,
        run.dim,
        n_monotone=run.fit.n_monotone,
        init_radius=max(abs(spec.lower), abs(spec.upper)),
        seed=run.init_seed,
    )
    history = fit(task, model, lr=run.lr, checkpoints=profile.train_sizes)
    return history.assign(**run.metadata(profile.batch_size)).loc[:, RAW_COLUMNS]


def fit(
    task: SyntheticTask, model: nn.Module, *, lr: float, checkpoints: Sequence[int]
) -> pd.DataFrame:
    """Train one model and record its validation and test RMSE at each checkpoint."""
    events = fts.pipe(
        train_events(task, model, lr=lr, checkpoints=checkpoints, loss=REGRESSION_OBJECTIVE.loss),
        fts.augment(fts.evaluate((task.x_val, task.y_val), metrics={"val_rmse": rmse})),
        fts.augment(fts.evaluate((task.x_test, task.y_test), metrics={"test_rmse": rmse})),
    )
    return fts.collect_pd(events)


@dataclass(frozen=True)
class RunGrid:
    """The combinations of settings that require separate training runs.

    Adding a learning rate adds a run for each combination of target,
    model, noise level and seeds. Adding a training size adds another
    checkpoint within each existing run.
    """

    profile: Profile

    def __len__(self) -> int:
        return prod(map(len, self.axes))

    def __iter__(self) -> Iterator[Run]:
        return (Run(*point) for point in product(*self.axes))

    @property
    def axes(self):
        p = self.profile
        return p.dims, p.complexities, p.target_seeds, p.fits, p.noise_stds, p.lrs, p.init_seeds


@dataclass(frozen=True)
class Run:
    """The settings for one fit, shared by all of its checkpoints."""

    dim: int
    complexity: int
    target_seed: int
    fit: FitSpec
    noise_std: float
    lr: float
    init_seed: int

    def metadata(self, batch_size: int) -> dict:
        return dict(
            model=self.fit.model,
            target_kind=self.fit.target_kind,
            complexity=self.complexity,
            noise_std=self.noise_std,
            n_monotone=self.fit.n_monotone,
            dim=self.dim,
            batch_size=batch_size,
            target_seed=self.target_seed,
            init_seed=self.init_seed,
            lr=self.lr,
        )


def summarize_results(raw: pd.DataFrame, profile: Profile) -> pd.DataFrame:
    """Return the median and quartiles of test RMSE after checkpoint and learning rate selection."""
    validate_raw(raw, profile)
    checkpoints = select_checkpoints(raw, profile.train_sizes)
    return summarize_quantiles(
        select_evaluations(checkpoints),
        group_columns=(*CURVE_COLUMNS, "selected_lr"),
        metrics=("test_rmse",),
    )


def validate_raw(raw: pd.DataFrame, profile: Profile) -> None:
    """Check that the run and checkpoint grids match the profile and that all errors are finite.

    The synthetic summaries require a complete error history for each
    run so that checkpoint selection uses the same budgets for all seeds.
    """
    if raw.columns.tolist() != RAW_COLUMNS:
        raise ValueError("synthetic result columns do not match the raw schema")

    expected = pd.DataFrame(run.metadata(profile.batch_size) for run in RunGrid(profile))
    actual = raw.loc[:, RUN_ID_COLUMNS].drop_duplicates()
    if (
        not pd.MultiIndex.from_frame(actual)
        .sort_values()
        .equals(pd.MultiIndex.from_frame(expected).sort_values())
    ):
        raise ValueError("synthetic run grid does not match the profile")

    if raw.duplicated([*RUN_ID_COLUMNS, "train_size"]).any():
        raise ValueError("synthetic results contain duplicate checkpoints")
    expected_rows = len(expected) * len(profile.train_sizes)
    if tuple(sorted(raw.train_size.unique())) != profile.train_sizes or len(raw) != expected_rows:
        raise ValueError("synthetic checkpoint grids do not match the profile")
    if not (raw["train_size"] == raw["step"] * raw["batch_size"]).all():
        raise ValueError("synthetic train sizes do not match their steps")
    if not np.isfinite(raw[METRIC_COLUMNS]).all().all():
        raise ValueError("synthetic metrics must be finite")


def select_checkpoints(raw: pd.DataFrame, budgets: Sequence[int]) -> pd.DataFrame:
    """Select the checkpoint with the lowest validation RMSE for each run and budget.

    Ties go to the earliest checkpoint. The result records the budget in
    `train_size` and the selected update in `step`. With batches of 32, a
    row with `train_size=320` and `step=5` represents a model selected after
    160 examples out of an allowed 320.
    """
    ranked = raw.sort_values([*RUN_ID_COLUMNS, "val_rmse", "step"])
    selected = [
        ranked.loc[ranked.train_size <= budget]
        .drop_duplicates(RUN_ID_COLUMNS)
        .assign(train_size=budget)
        for budget in budgets
    ]
    return pd.concat(selected, ignore_index=True)


def select_evaluations(checkpoints: pd.DataFrame) -> pd.DataFrame:
    """Return the selected checkpoints for all seed pairs at the chosen learning rate."""
    learning_rates = select_learning_rates(
        checkpoints,
        curve_columns=CURVE_COLUMNS,
        validation_metric="val_rmse",
    )
    return select_rows_at_learning_rates(
        checkpoints,
        learning_rates,
        curve_columns=CURVE_COLUMNS,
    )


def standard_profiles(
    complexities: tuple[int, ...], *, fits: tuple[FitSpec, ...] = FITS
) -> dict[str, Profile]:
    """Return the `sanity`, `small` and `full` profiles for the specified targets."""
    return {
        "sanity": Profile(
            fits=fits,
            complexities=complexities[:1],
            target_seeds=range(2),
            init_seeds=range(1),
            dims=(5, 9),
            lrs=(1e-3, 1e-2),
            train_sizes=_train_sizes(1, 2, 5, 10, 30),
        ),
        "small": Profile(
            fits=fits,
            complexities=complexities,
            target_seeds=range(8),
            init_seeds=range(2),
            dims=(5, 9, 15),
            lrs=tuple(np.geomspace(1e-4, 1e-1, 4).tolist()),
            train_sizes=_train_sizes(1, 2, 5, 10, 20, 50, 100, 200),
        ),
        "full": Profile(
            fits=fits,
            complexities=complexities,
            target_seeds=range(32),
            init_seeds=range(3),
            dims=(5, 9, 15),
            lrs=tuple(np.geomspace(1e-4, 1e-1, 8).tolist()),
            train_sizes=_train_sizes(1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000),
            noise_stds=(0.0, 1e-1),
        ),
    }


def _train_sizes(*steps: int) -> tuple[int, ...]:
    return tuple(_DEFAULT_BATCH_SIZE * step for step in steps)


def run_cli(
    experiment_name: str,
    profiles: Mapping[str, Profile],
    run_profile: Callable[..., pd.DataFrame],
    *,
    argv: list[str] | None = None,
) -> None:
    args = experiment_parser(profiles).parse_args(argv)

    profile = profiles[args.profile]
    out = args.out or result_path(experiment_name, args.profile, directory=args.out_dir)
    if not args.quiet:
        print(f"{experiment_name}: {len(RunGrid(profile)):,} fits → {out}")
        for fit in profile.fits:
            print(f"  {fit.target_kind}, n_monotone={fit.n_monotone}: {fit.model}")
    raw = run_profile(profile, workers=args.workers, progress=not args.quiet)
    write_results(raw, out)
