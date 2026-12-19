"""Measure the value of additional training days or stations.

For each data seed, smaller subsets are prefixes of the same shuffled pool.
The number of observations per day or station varies, so each row records
both the subset size and the number of training rows it produced.

Each size gets a fresh fit with its own early stopping time. Validation
scores first choose a learning rate per size, model and dimension. We then
retrain on the evaluation seeds and test only the restored best models.
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from itertools import product
from pathlib import Path

import pandas as pd
from torch import nn

from paper.experiments import (
    SeedGrid,
    TuningGrid,
    experiment_parser,
    run_many,
    select_learning_rates,
)
from paper.models import (
    SmoothMinMax,
    SpectralNeuron,
    count_parameters,
    make_seeded_model,
    spectral_parameter_count,
)
from paper.training import Objective, fit_until_plateau


class Arm(StrEnum):
    """Models compared at the same spectral dimension and similar parameter counts."""

    SYMMETRIC = "symmetric"
    GRAM = "triangular-gram"
    SMM = "smm"

    def make_model(self, num_features: int, dim: int) -> nn.Module:
        """Match one SMM affine piece to each free entry of a symmetric matrix.

        The smooth min-max model also learns a scalar inverse temperature.
        """
        if self is Arm.SMM:
            if dim % 2 == 0:
                raise ValueError("Matching SMM to a spectral neuron requires odd dim")
            return SmoothMinMax(num_features, groups=dim, width=(dim + 1) // 2, n_monotone=2)
        return SpectralNeuron(num_features, dim, n_monotone=self.n_monotone)

    @property
    def n_monotone(self) -> int:
        return 0 if self is Arm.SYMMETRIC else 2


@dataclass(frozen=True)
class Profile(TuningGrid):
    """The tuning grid and how long a fit may train before validation stops it."""

    batch_size: int = 512
    min_steps_per_check: int = 128
    patience: int = 6
    max_checks: int = 60


def run_grid(
    experiment: Experiment,
    profile: Profile,
    prepare_task: Callable,
    *,
    workers: int,
    progress: bool,
    arms: tuple[Arm, ...] = tuple(Arm),
) -> pd.DataFrame:
    """Compare all rates on the same subsets, then test the chosen rates on fresh fits."""
    fit = partial(run_one, experiment=experiment, profile=profile, prepare_task=prepare_task)
    run_phase = partial(_run_phase, fit, workers=workers, progress=progress)

    candidates = [
        Run(size, dim, arm, lr, seed, init)
        for size, dim, arm, lr, (seed, init) in product(
            profile.train_sizes,
            profile.dims,
            arms,
            profile.lrs,
            profile.tuning_seeds,
        )
    ]
    tuning = run_phase(candidates, evaluation=False)
    rates = experiment.select_learning_rates(tuning)
    choices = rates[[*experiment.curve_columns, "selected_lr"]]
    selected = [
        Run(size, dim, Arm(model), lr, seed, init)
        for size, dim, model, lr in choices.itertuples(index=False)
        for seed, init in profile.evaluation_seeds
    ]
    evaluation = run_phase(selected, evaluation=True)
    return pd.concat([tuning, evaluation], ignore_index=True)


def _run_phase(
    fit: Callable, runs: list[Run], *, evaluation: bool, workers: int, progress: bool
) -> pd.DataFrame:
    rows = run_many(
        partial(fit, evaluation=evaluation),
        runs,
        workers=workers,
        progress=progress,
        unit="fit",
        desc="Evaluation (retrain + test)" if evaluation else "Tuning (validation)",
    )
    return pd.DataFrame(rows)


def run_one(
    run: Run,
    *,
    experiment: Experiment,
    prepare_task: Callable,
    profile: Profile,
    evaluation: bool,
) -> dict:
    """Fit until validation stalls. Only evaluation tasks supply a test split."""
    task, validation, test = prepare_task(
        run.size,
        seed=run.data_seed,
        batch_size=profile.batch_size,
        evaluation=evaluation,
    )
    model = make_seeded_model(
        run.arm.make_model,
        experiment.num_features,
        run.dim,
        seed=run.init_seed,
    )
    result = fit_until_plateau(
        model,
        task,
        validation.batches,
        objective=experiment.objective,
        lr=run.lr,
        min_steps_per_check=profile.min_steps_per_check,
        max_checks=profile.max_checks,
        patience=profile.patience,
        min_delta=experiment.min_delta,
    )
    if test is not None:
        result.update(test.evaluate(model))
    return {
        "phase": "evaluation" if evaluation else "tuning",
        experiment.size_column: run.size,
        "train_rows": len(task.features),
        "model": run.arm.value,
        "dim": run.dim,
        "n_monotone": run.arm.n_monotone,
        "num_parameters": count_parameters(model),
        "data_seed": run.data_seed,
        "init_seed": run.init_seed,
        "lr": run.lr,
        **result,
    }


@dataclass(frozen=True)
class Run:
    """One fit on a particular subset, including the seed for model initialization."""

    size: int
    dim: int
    arm: Arm
    lr: float
    data_seed: int
    init_seed: int


@dataclass(frozen=True)
class Experiment:
    """The unit of training size, input shape and scoring rules for one dataset."""

    size_column: str
    num_features: int
    objective: Objective
    min_delta: float

    def select_learning_rates(self, tuning):
        return select_learning_rates(
            tuning,
            curve_columns=self.curve_columns,
            validation_metric=self.objective.validation_metric,
        )

    @property
    def curve_columns(self) -> list[str]:
        return [self.size_column, "dim", "model"]


def select_evaluations(
    results: pd.DataFrame,
    experiment: Experiment,
    profile: Profile,
    *,
    arms: tuple[Arm, ...] = tuple(Arm),
) -> pd.DataFrame:
    """Validate both seed grids and the validation-only choice of learning rate."""
    monotone = results.model.map({arm.value: arm.n_monotone for arm in arms})
    if not results.n_monotone.eq(monotone).all():
        raise ValueError("Inconsistent model and monotonicity constraints")
    count = spectral_parameter_count(experiment.num_features, results.dim)
    if not results.num_parameters.eq(count + results.model.eq(Arm.SMM)).all():
        raise ValueError("Unexpected parameter count for model and dimension")
    subsets = results.groupby([experiment.size_column, "data_seed"])
    if subsets.train_rows.nunique().gt(1).any():
        raise ValueError("Mismatched training subsets")

    return profile.select_evaluations(
        results,
        models=list(product(arms, profile.dims)),
        size_column=experiment.size_column,
        validation_metric=experiment.objective.validation_metric,
    )


def profiles(full_sizes: tuple[int, ...]) -> dict[str, Profile]:
    """Use common sanity and small grids and the dataset's own full range of sizes."""
    return {
        "sanity": Profile(
            train_sizes=(4, 8),
            dims=(3,),
            lrs=(0.01,),
            tuning_seeds=SeedGrid(),
            evaluation_seeds=SeedGrid(range(1, 2), range(1, 2)),
            min_steps_per_check=1,
            patience=2,
            max_checks=3,
        ),
        "small": Profile(
            train_sizes=(4, 32, 256),
            dims=(3, 7),
            lrs=(0.003, 0.03),
            tuning_seeds=SeedGrid(range(2), range(1)),
            evaluation_seeds=SeedGrid(range(2, 4), range(1, 3)),
            max_checks=30,
        ),
        "full": Profile(
            train_sizes=full_sizes,
            dims=(3, 7, 11),
            lrs=(0.003, 0.01, 0.03),
            tuning_seeds=SeedGrid(range(4), range(2)),
            evaluation_seeds=SeedGrid(range(4, 12), range(2, 8)),
        ),
    }


def cli_parser(profiles: dict[str, Profile], default_data: Path) -> argparse.ArgumentParser:
    parser = experiment_parser(profiles)
    parser.add_argument("--data", type=Path, default=default_data)
    return parser
