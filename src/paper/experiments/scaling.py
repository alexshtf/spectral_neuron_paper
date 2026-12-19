"""Measure HIGGS and Criteo performance as training and model capacity grow.

Here train_size counts examples processed, including repeated passes over
the training pool. A single training trajectory can therefore supply many
points on a curve. The dataset modules supply the task and model for a run.

run_grid first scores all rates on validation data at every budget. It then
retrains on the evaluation seed grid, measuring test scores only at budgets
that selected that trajectory's rate. Both phases share one raw table.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from itertools import product
from math import ceil
from pathlib import Path
from typing import ClassVar, Self, TextIO

import fitstream as fts
import pandas as pd
from torch import nn
from tqdm import tqdm

from paper.datasets import Corpus, default_cache_dir
from paper.experiments import (
    SeedGrid,
    TuningGrid,
    experiment_parser,
    result_path,
    run_many,
    select_learning_rates,
    summarize_quantiles,
    write_results,
)
from paper.experiments.results import WRITE_MODES
from paper.training import (
    BINARY_OBJECTIVE,
    SplitTask,
    evaluate_on,
    train_events,
    validate_checkpoints,
)

CURVE_COLUMNS = ["model", "dim", "train_size"]
TEST_METRICS = ["test_logloss", "test_brier"]
RAW_COLUMNS = [
    "train_pool_size",
    "phase",
    "train_size",
    "data_seed",
    "model",
    "dim",
    "lr",
    "init_seed",
    BINARY_OBJECTIVE.validation_metric,
    *TEST_METRICS,
]


@dataclass(frozen=True)
class Profile(TuningGrid):
    """Checkpoint budgets, capacities, rates and seeds shared by all model families."""

    batch_size: int = 4096

    def __post_init__(self):
        validate_checkpoints(self.train_sizes, batch_size=self.batch_size)

    def prepare_orders(self, corpus: Corpus, *, evaluation_only: bool = False):
        """Cache enough shuffled epochs for every worker to reach the last checkpoint."""
        seeds = set(self.evaluation_seeds.data_seeds)
        if not evaluation_only:
            seeds.update(self.tuning_seeds.data_seeds)
        orders = {seed: corpus.shuffled_epochs(seed) for seed in sorted(seeds)}
        for order in orders.values():
            order.prepare(ceil(self.train_sizes[-1] / corpus.train_stop))
        return orders


def run_grid(
    profile: Profile,
    specs: Sequence[ModelSpec],
    prepare_run: Callable,
    *,
    train_pool_size: int,
    workers: int,
    progress: bool,
    progress_file: TextIO | None,
) -> pd.DataFrame:
    """Tune each curve point, then retrain the selected trajectories for testing."""
    run_phase = partial(
        _run_phase,
        prepare_run=prepare_run,
        workers=workers,
        progress=progress,
        progress_file=progress_file,
    )
    seeds = profile.tuning_seeds
    candidates = [
        Run(data, spec, lr, init, profile.train_sizes)
        for data, spec, lr, init in product(seeds.data_seeds, specs, profile.lrs, seeds.init_seeds)
    ]
    tuning = run_phase("tuning", candidates)
    selected = select_evaluation_runs(tuning, profile.evaluation_seeds, specs)
    evaluation = run_phase("evaluation", selected)
    results = pd.concat([tuning, evaluation], ignore_index=True)
    return results.assign(train_pool_size=train_pool_size).loc[:, RAW_COLUMNS]


def select_evaluation_runs[T: ModelSpec](
    tuning: pd.DataFrame,
    evaluation_seeds: SeedGrid,
    specs: Sequence[T],
) -> tuple[Run[T], ...]:
    """Share a trajectory across budgets that selected the same learning rate.

    For example, if budgets 10, 20 and 30 select rates A, B and A, each
    evaluation seed pair needs two runs. Measure A at 10 and 30 and B
    at 20. The first 10 examples of the longer A run reproduce the fit
    we would get by training A separately to 10.
    """
    models = {(spec.variant, spec.dim): spec for spec in specs}
    rates = select_learning_rates(
        tuning, curve_columns=CURVE_COLUMNS, validation_metric=BINARY_OBJECTIVE.validation_metric
    )
    groups = rates.groupby(["model", "dim", "selected_lr"], sort=False).train_size
    return tuple(
        Run(data, models[model, dim], lr, init, tuple(sorted(sizes)))
        for (model, dim, lr), sizes in groups
        for data, init in evaluation_seeds
    )


def _run_phase(phase, runs, *, prepare_run, workers, progress, progress_file):
    desc = "Tuning (train + validation)" if phase == "tuning" else "Evaluation (retrain + test)"
    frames = run_many(
        partial(run_one, prepare_run=prepare_run, phase=phase),
        runs,
        workers=workers,
        desc=desc,
        unit="trajectory",
        progress=progress,
        progress_file=progress_file,
    )
    if progress:
        _report_timings(phase, frames, progress_file)
    return pd.concat(frames, ignore_index=True)


def run_one(run: Run, *, prepare_run: Callable[[Run], tuple[SplitTask, nn.Module]], phase: str):
    """Collect one row per checkpoint, evaluating only the split for this phase."""
    task, model = prepare_run(run)
    objective = BINARY_OBJECTIVE
    if phase == "tuning":
        metrics = evaluate_on("val", task.val_batches, objective.validation)
    else:
        metrics = evaluate_on("test", task.test_batches, objective.test)
    events = fts.pipe(
        train_events(task, model, lr=run.lr, checkpoints=run.checkpoints, loss=objective.loss),
        fts.augment(metrics),
    )
    return fts.collect_pd(events).assign(
        phase=phase,
        data_seed=run.data_seed,
        init_seed=run.init_seed,
        lr=run.lr,
        model=run.model_spec.variant,
        dim=run.model_spec.dim,
    )


def _report_timings(
    phase: str,
    results: list[pd.DataFrame],
    progress_file: TextIO | None,
) -> None:
    """Sum cumulative times at the last checkpoint of each trajectory."""
    evaluation_prefix = "val" if phase == "tuning" else "test"
    train_seconds = sum(result["train_seconds"].iloc[-1] for result in results)
    evaluation_seconds = sum(result[f"{evaluation_prefix}_seconds"].iloc[-1] for result in results)
    evaluation = "validation" if evaluation_prefix == "val" else "test"
    tqdm.write(
        f"{phase.title()} aggregate trajectory time: "
        f"training={timedelta(seconds=round(train_seconds))}, "
        f"{evaluation}={timedelta(seconds=round(evaluation_seconds))}",
        file=sys.stderr if progress_file is None else progress_file,
    )


@dataclass(frozen=True)
class Run[T]:
    """One initialization and data order trained at a fixed rate for one or more budgets."""

    data_seed: int
    model_spec: T
    lr: float
    init_seed: int
    checkpoints: tuple[int, ...]


@dataclass(frozen=True)
class ModelSpec:
    """A model family and its reference spectral dimension, zero for a baseline.

    Dataset subclasses list the baselines that run once and the variants
    that scale with dimension. The same lists determine the command-line
    choices, the models to construct and the rows expected in a saved grid.
    """

    variant: str
    dim: int = 0

    baselines: ClassVar[tuple[str, ...]] = ("linear",)
    scaled: ClassVar[tuple[str, ...]] = ("spectral",)

    @classmethod
    def grid(cls, profile: Profile, variant: str | None = None) -> list[Self]:
        """Include each baseline once and compare the other models at each capacity."""
        specs = [cls(name) for name in cls.baselines]
        specs.extend(cls(name, dim) for dim, name in product(profile.dims, cls.scaled))
        if variant is None:
            return specs
        if variant not in cls.variants():
            raise ValueError(f"unknown variant {variant!r}")
        return [spec for spec in specs if spec.variant == variant]

    def __post_init__(self):
        if self.variant not in self.variants():
            raise ValueError(f"unknown variant {self.variant!r}")
        if self.dim < 0 or (self.variant in self.baselines) != (self.dim == 0):
            raise ValueError("use dim=0 for linear baselines and a positive dim otherwise")

    @classmethod
    def variants(cls) -> tuple[str, ...]:
        return cls.baselines + cls.scaled


def summarize_results(
    raw: pd.DataFrame, profile: Profile, specs: Sequence[ModelSpec]
) -> pd.DataFrame:
    """Aggregate test scores over evaluation seeds at each budget and capacity."""
    return summarize_quantiles(
        select_evaluations(raw, profile, specs),
        group_columns=["train_pool_size", *CURVE_COLUMNS, "selected_lr"],
        metrics=TEST_METRICS,
    )


def select_evaluations(
    raw: pd.DataFrame, profile: Profile, specs: Sequence[ModelSpec]
) -> pd.DataFrame:
    """Check the two seed grids and the validation-only choice of learning rate."""
    if list(raw) != RAW_COLUMNS:
        raise ValueError("incompatible scaling result schema")
    if raw.train_pool_size.nunique(dropna=False) != 1:
        raise ValueError("inconsistent training pools")
    if raw.loc[raw.phase == "evaluation", BINARY_OBJECTIVE.validation_metric].notna().any():
        raise ValueError("validation metrics belong only to tuning")
    return profile.select_evaluations(
        raw,
        models=[(spec.variant, spec.dim) for spec in specs],
        size_column="train_size",
        validation_metric=BINARY_OBJECTIVE.validation_metric,
    )


def run_cli(name, args, profiles, run_profile):
    raw = run_profile(
        profiles[args.profile],
        raw_path=args.data,
        cache_dir=args.cache_dir or default_cache_dir(args.data),
        chunk_size=args.chunk_size,
        workers=args.workers,
        variant=args.variant,
        progress=not args.quiet,
    )
    out = args.out or result_path(name, args.profile, args.variant, directory=args.out_dir)
    write_results(raw, out, write_mode=args.write_mode)


def build_arg_parser(profiles, variants, chunk_size) -> argparse.ArgumentParser:
    parser = experiment_parser(profiles)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--variant", choices=variants)
    parser.add_argument("--chunk-size", type=int, default=chunk_size)
    parser.add_argument("--write-mode", choices=WRITE_MODES, default="overwrite")
    return parser
