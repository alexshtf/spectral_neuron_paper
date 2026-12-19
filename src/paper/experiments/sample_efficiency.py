"""Compare models on nested subsets of stations or days."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from itertools import islice, product
from math import ceil, isfinite
from pathlib import Path

import fitstream as fts
import pandas as pd
import torch
from torch import nn

from paper.experiments.runner import experiment_parser, run_many
from paper.models import (
    SmoothMinMax,
    SpectralNeuron,
    count_parameters,
    make_seeded_model,
    spectral_parameter_count,
)
from paper.rainfall_data import RainfallTask
from paper.tasks import TensorTask
from paper.training import BatchFactory, Objective, evaluate_on, train_events
from paper.tuning import SeedGrid, TuningGrid, select_learning_rates


class Arm(StrEnum):
    SYMMETRIC = "symmetric"
    GRAM = "triangular-gram"
    SMM = "smm"

    @property
    def n_monotone(self) -> int:
        return 0 if self is Arm.SYMMETRIC else 2

    def make_model(self, num_features: int, dim: int) -> nn.Module:
        if self is Arm.SMM:
            if dim % 2 == 0:
                raise ValueError("Matching SMM to a spectral neuron requires odd dim")
            return SmoothMinMax(num_features, groups=dim, width=(dim + 1) // 2, n_monotone=2)
        return SpectralNeuron(num_features, dim, n_monotone=self.n_monotone)


@dataclass(frozen=True)
class Experiment:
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


@dataclass(frozen=True)
class Profile(TuningGrid):
    batch_size: int = 512
    min_steps_per_check: int = 128
    patience: int = 6
    max_checks: int = 60


def profiles(full_sizes: tuple[int, ...]) -> dict[str, Profile]:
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


@dataclass(frozen=True)
class Run:
    size: int
    dim: int
    arm: Arm
    lr: float
    data_seed: int
    init_seed: int


def training_checks(
    task: TensorTask | RainfallTask,
    model: nn.Module,
    *,
    lr: float,
    objective: Objective,
    epochs_per_check: int,
    max_checks: int,
):
    """Yield the model after each block of complete epochs."""
    if isinstance(task, TensorTask):
        epochs = fts.epoch_stream(
            (task.features, task.targets),
            model,
            torch.optim.Adam(model.parameters(), lr=lr),
            objective.loss,
            batch_size=task.batch_size,
            generator=torch.Generator().manual_seed(task.seed),
        )
        checks = islice(epochs, epochs_per_check - 1, None, epochs_per_check)
        return fts.take(max_checks)(checks)

    # Rainfall resamples thresholds inside every minibatch.
    interval = len(task.features) * epochs_per_check
    return train_events(
        task,
        model,
        lr=lr,
        loss=objective.loss,
        checkpoints=range(interval, interval * (max_checks + 1), interval),
    )


def fit_until_plateau(
    model: nn.Module,
    task: TensorTask | RainfallTask,
    validation: BatchFactory,
    *,
    experiment: Experiment,
    lr: float,
    profile: Profile,
) -> dict:
    metric = experiment.objective.validation_metric
    steps_per_epoch = ceil(len(task.features) / task.batch_size)
    epochs_per_check = ceil(profile.min_steps_per_check / steps_per_epoch)
    best_model = fts.best_model(metric)

    def snapshot(event):
        # Failed checks count toward patience but cannot replace a finite checkpoint.
        return best_model(event) if isfinite(event[metric]) else {"best_state": None}

    events = fts.pipe(
        training_checks(
            task,
            model,
            lr=lr,
            objective=experiment.objective,
            epochs_per_check=epochs_per_check,
            max_checks=profile.max_checks,
        ),
        fts.augment(evaluate_on("val", validation, experiment.objective.validation)),
        fts.early_stop(metric, patience=profile.patience, min_delta=experiment.min_delta),
        fts.augment(snapshot),
    )
    # Patience uses min_delta. The snapshot always follows the strict minimum.
    history, best = fts.collect(
        events,
        include=[metric],
        reducers={"best_state": lambda previous, current: previous if current is None else current},
    )
    if best["best_state"] is None:
        raise ValueError("No finite validation score during training")
    model.load_state_dict(best["best_state"])
    best_score, best_check = min(
        (row[metric], index) for index, row in enumerate(history, 1) if isfinite(row[metric])
    )
    epochs = len(history) * epochs_per_check
    return {
        metric: best_score,
        "best_epoch": best_check * epochs_per_check,
        "epochs_trained": epochs,
        "steps_trained": epochs * steps_per_epoch,
        "reached_cap": len(history) == profile.max_checks,
    }


def run_one(
    run: Run,
    *,
    experiment: Experiment,
    prepare_task: Callable,
    profile: Profile,
    evaluation: bool,
) -> dict:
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
        experiment=experiment,
        lr=run.lr,
        profile=profile,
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


def run_grid(
    experiment: Experiment,
    profile: Profile,
    prepare_task: Callable,
    *,
    workers: int,
    progress: bool,
    arms: tuple[Arm, ...] = tuple(Arm),
) -> pd.DataFrame:
    def run_phase(runs: list[Run], *, evaluation: bool) -> pd.DataFrame:
        fit = partial(
            run_one,
            experiment=experiment,
            prepare_task=prepare_task,
            profile=profile,
            evaluation=evaluation,
        )
        rows = run_many(
            fit,
            runs,
            workers=workers,
            progress=progress,
            unit="fit",
            desc="Evaluation (retrain + test)" if evaluation else "Tuning (validation)",
        )
        return pd.DataFrame(rows)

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
    selected = [
        Run(size, dim, Arm(model), lr, seed, init)
        for size, dim, model, lr in rates[[*experiment.curve_columns, "selected_lr"]].itertuples(
            index=False
        )
        for seed, init in profile.evaluation_seeds
    ]
    evaluation = run_phase(selected, evaluation=True)
    return pd.concat([tuning, evaluation], ignore_index=True)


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


def cli_parser(profiles: dict[str, Profile], default_data: Path) -> argparse.ArgumentParser:
    parser = experiment_parser(profiles)
    parser.add_argument("--data", type=Path, default=default_data)
    return parser
