"""Retrain paired spectral neurons on nested subsets of stations or days."""

import argparse
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from itertools import product
from math import ceil
from pathlib import Path

import fitstream as fts
import numpy as np
import pandas as pd
import torch
from torch import nn

from paper.experiments.results import DEFAULT_RUNS_DIR, write_csv
from paper.experiments.runner import run_many
from paper.experiments.scaling import SeedGrid
from paper.models import ModelSpec, make_model, make_seeded_model
from paper.tasks import TrainTask
from paper.training import BatchFactory, Objective, evaluate_on, train_events
from paper.tuning import select_learning_rates


@dataclass(frozen=True)
class Experiment:
    size_column: str
    num_features: int
    objective: Objective
    validation_metric: str
    min_delta: float

    @property
    def curve_columns(self) -> list[str]:
        return [self.size_column, "dim", "n_monotone"]


@dataclass(frozen=True)
class Profile:
    train_sizes: tuple[int, ...]
    dims: tuple[int, ...]
    lrs: tuple[float, ...]
    tuning_seeds: SeedGrid
    evaluation_seeds: SeedGrid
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
    spec: ModelSpec
    lr: float
    data_seed: int
    init_seed: int


def fit_until_plateau(
    model: nn.Module,
    task: TrainTask,
    validation: BatchFactory,
    *,
    rows: int,
    experiment: Experiment,
    lr: float,
    profile: Profile,
) -> dict:
    # Always visit every training observation before checking validation.
    metric = experiment.validation_metric
    steps_per_epoch = ceil(rows / profile.batch_size)
    epochs_per_check = ceil(profile.min_steps_per_check / steps_per_epoch)
    interval = rows * epochs_per_check
    events = fts.pipe(
        train_events(
            task,
            model,
            lr=lr,
            loss=experiment.objective.loss,
            checkpoints=range(interval, interval * (profile.max_checks + 1), interval),
        ),
        fts.augment(
            evaluate_on("val", validation, experiment.objective.validation_metrics)
        ),
        fts.early_stop(metric, patience=profile.patience, min_delta=experiment.min_delta),
    )
    best_loss = float("inf")
    best_state = None
    for check, event in enumerate(events, start=1):
        if event[metric] < best_loss:
            best_loss = event[metric]
            best_epoch = check * epochs_per_check
            best_state = deepcopy(model.state_dict())

    if best_state is None:
        raise ValueError("No finite validation score during training")
    model.load_state_dict(best_state)
    return {
        metric: best_loss,
        "best_epoch": best_epoch,
        "epochs_trained": check * epochs_per_check,
        "steps_trained": event["step"],
        "reached_cap": check == profile.max_checks,
    }


def run_one(
    run: Run,
    *,
    experiment: Experiment,
    prepare_task: Callable,
    profile: Profile,
    evaluation: bool,
    parallel: bool,
) -> dict:
    if parallel:
        torch.set_num_threads(1)
    task, validation, test = prepare_task(
        run.size,
        seed=run.data_seed,
        batch_size=profile.batch_size,
        evaluation=evaluation,
    )
    model = make_seeded_model(
        partial(make_model, run.spec, experiment.num_features), seed=run.init_seed
    )
    rows = len(task.features)
    result = fit_until_plateau(
        model, task, validation.batches,
        rows=rows, experiment=experiment, lr=run.lr, profile=profile,
    )
    if test is not None:
        result.update(test.evaluate(model))
    return {
        "phase": "evaluation" if evaluation else "tuning",
        experiment.size_column: run.size,
        "train_rows": rows,
        "spectral_model": run.spec.spectral_model,
        "dim": run.spec.dim,
        "n_monotone": run.spec.n_monotone,
        "num_parameters": sum(p.numel() for p in model.parameters()),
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
) -> pd.DataFrame:
    def run_phase(runs: list[Run], *, evaluation: bool) -> pd.DataFrame:
        fit = partial(
            run_one,
            experiment=experiment,
            prepare_task=prepare_task,
            profile=profile,
            evaluation=evaluation,
            parallel=workers > 1,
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

    tuning = run_phase(
        [
            Run(count, ModelSpec(dim, n), lr, seed, init)
            for count, dim, n, lr, (seed, init) in product(
                profile.train_sizes,
                profile.dims,
                (0, 2),
                profile.lrs,
                profile.tuning_seeds,
            )
        ],
        evaluation=False,
    )
    selected = select_learning_rates(
        tuning,
        curve_columns=experiment.curve_columns,
        validation_metric=experiment.validation_metric,
    )
    evaluation = run_phase(
        [
            Run(
                getattr(row, experiment.size_column),
                ModelSpec(row.dim, row.n_monotone),
                row.selected_lr,
                seed,
                init,
            )
            for row in selected.itertuples()
            for seed, init in profile.evaluation_seeds
        ],
        evaluation=True,
    )
    return pd.concat([tuning, evaluation], ignore_index=True)


def select_evaluations(
    results: pd.DataFrame, experiment: Experiment, profile: Profile
) -> pd.DataFrame:
    """Validate both seed grids and the validation-only choice of learning rate."""
    tuning = results.loc[results.phase == "tuning"]
    fits = results.loc[results.phase == "evaluation"]
    if len(tuning) + len(fits) != len(results):
        raise ValueError("Unknown phase in results")
    for rows, seeds, phase in [
        (tuning, profile.tuning_seeds, "tuning"),
        (fits, profile.evaluation_seeds, "evaluation"),
    ]:
        axes = {
            experiment.size_column: profile.train_sizes,
            "dim": profile.dims,
            "n_monotone": (0, 2),
            "data_seed": seeds.data_seeds,
            "init_seed": seeds.init_seeds,
        }
        if phase == "tuning":
            axes["lr"] = profile.lrs
        expected = pd.MultiIndex.from_product(axes.values(), names=axes.keys())
        actual = pd.MultiIndex.from_frame(rows[list(axes)])
        if not actual.sort_values().equals(expected.sort_values()):
            raise ValueError(f"Missing, duplicate or unexpected {phase} fits")

    selected = select_learning_rates(
        tuning,
        curve_columns=experiment.curve_columns,
        validation_metric=experiment.validation_metric,
    )
    fits = fits.merge(selected, on=experiment.curve_columns, validate="many_to_one")
    if not fits.lr.eq(fits.selected_lr).all():
        raise ValueError("Evaluation learning rates differ from validation choices")
    scores = results.filter(regex="^test_").columns
    if experiment.validation_metric.replace("val_", "test_") not in scores:
        raise ValueError("Missing test score")
    if tuning[scores].notna().any().any() or not np.isfinite(fits[scores]).all().all():
        raise ValueError("Expected finite test scores only for evaluation fits")
    return fits


def run_cli(
    name: str,
    profiles: dict[str, Profile],
    default_data: Path,
    run_profile: Callable,
) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=profiles, default="sanity")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--data", type=Path, default=default_data)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    results = run_profile(
        profiles[args.profile],
        data=args.data.expanduser(),
        workers=args.workers,
        progress=not args.quiet,
    )
    write_csv(results, args.out_dir / f"{name}_{args.profile}.csv.zst")
