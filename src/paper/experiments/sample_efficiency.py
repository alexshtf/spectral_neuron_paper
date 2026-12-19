"""Sample efficiency of monotone models for solar power and rainfall.

For each data seed we draw nested subsets of operating days or weather
stations. We train a new model at each sample size and use validation
scores to choose the learning rate and stopping epoch.

The number of observations varies across days and stations. We record
both the sample size in days or stations and the number of observations
in `train_rows` so that we can check which fits are comparable.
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
    """One of three models compared on the same training samples.

    `SYMMETRIC` is an unconstrained spectral neuron. `GRAM` is a spectral
    neuron constrained to be nondecreasing in the last two inputs. `SMM`
    is a smooth min-max network with those same constraints.
    """

    SYMMETRIC = "symmetric"
    GRAM = "triangular-gram"
    SMM = "smm"

    def make_model(self, num_features: int, dim: int) -> nn.Module:
        """Construct a model for the comparison at spectral dimension `dim`.

        For odd d, the smooth min-max network has d groups of (d + 1)/2
        affine functions, one function per independent entry of a symmetric
        d × d matrix. Its parameter count therefore exceeds that of a
        spectral neuron by just one, the learned inverse temperature.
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
    """The settings for learning rate selection, validation frequency and early stopping."""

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
    """Select a learning rate for each model, dimension and sample size, then retrain.

    We compare all candidate rates on the same samples and retrain at
    the selected rates with the evaluation seeds. The result includes
    one row per fit from both phases.
    """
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
    """Fit one model and report its best validation score and training duration.

    For evaluation runs, we also measure test performance after restoring
    the model with the lowest finite validation score.
    """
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
    """The model, sample size, learning rate and pair of random seeds for one fit."""

    size: int
    dim: int
    arm: Arm
    lr: float
    data_seed: int
    init_seed: int


@dataclass(frozen=True)
class Experiment:
    """The sample size column, input dimension and scoring rules for one dataset.

    The objective determines which validation score to minimize. The
    early stopping counter resets only for improvements beyond `min_delta`.
    """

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
    """Validate the results and return the evaluation fits.

    We check the constraints and parameter counts for each model, the
    training row counts across paired fits and the learning rates selected
    by validation.
    """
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
    """Return two short profiles and a full profile covering the sizes in `full_sizes`."""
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
