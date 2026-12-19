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

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import chain, product
from math import ceil
from typing import NamedTuple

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
    select_learning_rates,
    summarize_quantiles,
    worker_pool,
    write_results,
)
from paper.models import SpectralNeuron, make_seeded_model
from paper.training import REGRESSION_OBJECTIVE, rmse, train_blocks, validate_checkpoints


class Run(NamedTuple):
    """The settings shared by all checkpoints in a single training run."""

    model: str
    target_kind: TargetKind
    complexity: int
    noise_std: float
    n_monotone: int
    dim: int
    batch_size: int
    target_seed: int
    init_seed: int
    lr: float


RUN_ID_COLUMNS = list(Run._fields)
CURVE_COLUMNS = [
    "model",
    "target_kind",
    "complexity",
    "noise_std",
    "n_monotone",
    "dim",
    "batch_size",
    "train_size",
]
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

    def runs(self) -> list[Run]:
        """Return one run per combination of target, model, noise level, rate and seeds.

        Each run supplies all the checkpoints in `train_sizes`, so adding a
        budget does not require training another model.
        """
        settings = product(
            self.dims,
            self.complexities,
            self.target_seeds,
            self.fits,
            self.noise_stds,
            self.lrs,
            self.init_seeds,
        )
        return [
            Run(
                model=fit.model,
                target_kind=fit.target_kind,
                complexity=complexity,
                noise_std=noise,
                n_monotone=fit.n_monotone,
                dim=dim,
                batch_size=self.batch_size,
                target_seed=target_seed,
                init_seed=init_seed,
                lr=lr,
            )
            for dim, complexity, target_seed, fit, noise, lr, init_seed in settings
        ]


def run_profile(
    profile: Profile,
    *,
    input_dim: int,
    val_size: int = 4096,
    test_size: int = 4096,
    workers: int = 1,
    progress: bool = False,
) -> pd.DataFrame:
    """Run every fit in the profile and return one row per training checkpoint."""
    run = partial(
        run_one,
        checkpoints=profile.train_sizes,
        input_dim=input_dim,
        val_size=val_size,
        test_size=test_size,
    )
    with worker_pool(workers, progress=progress) as run_many:
        histories = run_many(run, profile.runs())
    return pd.DataFrame.from_records(chain.from_iterable(histories), columns=RAW_COLUMNS)


def run_one(
    run: Run, *, checkpoints: Sequence[int], input_dim: int, val_size: int, test_size: int
) -> list[dict]:
    """Fit one model and return its error history.

    The experiment uses `target_seed` for both the target function and
    the validation sample, and `init_seed` for both the initial parameters
    and the training sample. This pairs runs across learning rates.
    """
    spec = TargetSpec(run.target_kind, run.complexity, run.target_seed)
    task = make_synthetic_task(
        make_target(spec, input_dim=input_dim),
        input_dim=input_dim,
        lower=spec.lower,
        upper=spec.upper,
        batch_size=run.batch_size,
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
        n_monotone=run.n_monotone,
        init_radius=max(abs(spec.lower), abs(spec.upper)),
        seed=run.init_seed,
    )
    events = fit(task, model, lr=run.lr, checkpoints=checkpoints)
    metadata = run._asdict()
    scores = fts.collect(events, include=["step", "train_size", *METRIC_COLUMNS])
    return [metadata | row for row in scores]


def fit(
    task: SyntheticTask, model: nn.Module, *, lr: float, checkpoints: Sequence[int]
) -> Iterable[dict]:
    """Measure validation and test RMSE after each prescribed number of examples.

    FitStream counts passes over the successive blocks of observations.
    For the learning curves we report the cumulative number of examples
    and the number of optimizer updates instead.
    """

    def checkpoint(event):
        size = checkpoints[event["step"] - 1]
        return {"train_size": size, "step": ceil(size / task.batch_size)}

    return fts.pipe(
        train_blocks(
            task.training_blocks(checkpoints),
            model,
            lr=lr,
            batch_size=task.batch_size,
            loss=REGRESSION_OBJECTIVE.loss,
        ),
        fts.augment(checkpoint),
        fts.augment(fts.evaluate((task.x_val, task.y_val), metrics={"val_rmse": rmse})),
        fts.augment(fts.evaluate((task.x_test, task.y_test), metrics={"test_rmse": rmse})),
    )


def summarize_results(raw: pd.DataFrame, profile: Profile) -> pd.DataFrame:
    """Return the median and quartiles of test RMSE after checkpoint and learning rate selection."""
    validate_raw(raw, profile)
    checkpoints = select_checkpoints(raw)
    return summarize_quantiles(
        select_evaluations(checkpoints),
        group_columns=(*CURVE_COLUMNS, "lr"),
        metrics=("test_rmse",),
    ).rename(columns={"lr": "selected_lr"})


def validate_raw(raw: pd.DataFrame, profile: Profile) -> None:
    """Check that the run and checkpoint grids match the profile and that all errors are finite.

    The synthetic summaries require a complete error history for each
    run so that checkpoint selection uses the same budgets for all seeds.
    """
    expected = pd.MultiIndex.from_tuples(profile.runs(), names=RUN_ID_COLUMNS)
    counts = raw.groupby(RUN_ID_COLUMNS, dropna=False).size()
    if not counts.index.equals(expected.sort_values()):
        raise ValueError("synthetic run grid does not match the profile")

    if (
        not counts.eq(len(profile.train_sizes)).all()
        or not raw.train_size.isin(profile.train_sizes).all()
        or raw.duplicated([*RUN_ID_COLUMNS, "train_size"]).any()
    ):
        raise ValueError("synthetic checkpoint grids do not match the profile")
    if not raw.train_size.eq(raw.step * raw.batch_size).all():
        raise ValueError("synthetic train sizes do not match their steps")
    if not np.isfinite(raw[METRIC_COLUMNS].to_numpy()).all():
        raise ValueError("synthetic metrics must be finite")


def select_checkpoints(raw: pd.DataFrame) -> pd.DataFrame:
    """Select the checkpoint with the lowest validation RMSE for each run and recorded budget.

    Ties go to the earliest checkpoint. The result records the budget in
    `train_size` and the selected update in `step`. With batches of 32, a
    row with `train_size=320` and `step=5` represents a model selected after
    160 examples out of an allowed 320.
    """
    # Give the best checkpoint rank zero, breaking ties by update number.
    ranked = raw.sort_values(["val_rmse", "step"], ignore_index=True)
    chronological = ranked.sort_values("train_size").reset_index(names="rank")
    # Within a run the smallest rank seen so far identifies the selected row.
    best = chronological.groupby(RUN_ID_COLUMNS, sort=False)["rank"].cummin()
    return ranked.iloc[best].reset_index(drop=True).assign(train_size=chronological.train_size)


def select_evaluations(checkpoints: pd.DataFrame) -> pd.DataFrame:
    """Return the selected checkpoints for all seed pairs at the chosen learning rate."""
    learning_rates = select_learning_rates(
        checkpoints,
        curve_columns=CURVE_COLUMNS,
        validation_metric="val_rmse",
    )
    return checkpoints.merge(
        learning_rates,
        on=[*CURVE_COLUMNS, "lr"],
        validate="many_to_one",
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
        print(f"{experiment_name} → {out}")
        for fit in profile.fits:
            print(f"  {fit.target_kind}, n_monotone={fit.n_monotone}: {fit.model}")
    raw = run_profile(profile, workers=args.workers, progress=not args.quiet)
    write_results(raw, out)
