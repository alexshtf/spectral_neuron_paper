"""Learning curves for HIGGS and Criteo classifiers.

We vary the size of the model and the number of examples it processes.
The training set itself is fixed. For example, after two passes through
a million observations, `train_pool_size` is one million and `train_size`
is two million.

During tuning we measure validation log loss at several checkpoints in
each run. We choose a learning rate separately for each model, dimension
and checkpoint. During evaluation we train new models at those rates
and measure test performance. When several checkpoints call for the
same rate, a single run can supply all their test scores.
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
    """The model sizes, learning rates, seeds, batch size and checkpoints for a comparison."""

    batch_size: int = 4096

    def __post_init__(self):
        validate_checkpoints(self.train_sizes, batch_size=self.batch_size)

    def prepare_orders(self, corpus: Corpus, *, evaluation_only: bool = False):
        """Cache the row permutations needed to reach the last checkpoint.

        With `evaluation_only=True`, omit seeds used exclusively for tuning.
        """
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
    """Tune and evaluate the requested classifiers, returning one row per checkpoint.

    The `phase` column distinguishes the fits used to select learning
    rates from the fits used for testing. Each row contains only the
    scores measured during that phase.
    """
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
    """Group checkpoints that can share a single run at a constant learning rate.

    Suppose validation selects 0.01, 0.03 and 0.01 after 10, 20 and 30
    batches, respectively. For each pair of evaluation seeds we train one
    model at 0.01 and test it after batches 10 and 30. A second model
    trains at 0.03 and is tested only after batch 20.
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
    """Train a classifier at a fixed learning rate and record its scores at each checkpoint.

    Tuning runs report validation log loss. Evaluation runs report
    test log loss and the Brier score.
    """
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
    """Report the total time workers spent on training and evaluation.

    The times at successive checkpoints are cumulative, so each run
    contributes only its final reading. The sum can exceed wall-clock
    time when several workers run in parallel.
    """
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
    """One fit with a fixed learning rate, training order and initialization."""

    data_seed: int
    model_spec: T
    lr: float
    init_seed: int
    checkpoints: tuple[int, ...]


@dataclass(frozen=True)
class ModelSpec:
    """A classifier and the reference spectral dimension used to set its size.

    For a spectral neuron, `dim` is the dimension of its coefficient
    matrices. A multilayer perceptron matches the total parameter count
    as closely as its integer width permits. A factorization machine
    matches the count per feature. Linear baselines have a fixed size
    and use `dim=0`.
    """

    variant: str
    dim: int = 0

    baselines: ClassVar[tuple[str, ...]] = ("linear",)
    scaled: ClassVar[tuple[str, ...]] = ("spectral",)

    @classmethod
    def grid(cls, profile: Profile, variant: str | None = None) -> list[Self]:
        """Return model specifications for a complete comparison or a single `variant`.

        Each linear baseline appears once. Each other model appears at
        every reference dimension in the profile.
        """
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
    """Return the median and quartiles of the test scores across evaluation runs."""
    return summarize_quantiles(
        select_evaluations(raw, profile, specs),
        group_columns=["train_pool_size", *CURVE_COLUMNS, "selected_lr"],
        metrics=TEST_METRICS,
    )


def select_evaluations(
    raw: pd.DataFrame, profile: Profile, specs: Sequence[ModelSpec]
) -> pd.DataFrame:
    """Validate the scaling table and return the evaluation fits.

    All runs must use the same training pool size. Validation scores
    belong to tuning runs, and evaluation runs must use the learning
    rates selected from those scores.
    """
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
