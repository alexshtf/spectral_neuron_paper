"""Choosing learning rates from repeated validation runs.

At a fixed model size and training budget, different samples or
initializations may favor different learning rates. We select a single
rate by minimizing the median validation score across seeds. Ties go to
the smaller rate.

A nonfinite validation score disqualifies a rate for that comparison.
Omitting individual failures could favor an unstable rate by excluding
its worst runs.

For synthetic targets we retain the selected measurements. The scaling
and sample efficiency studies retrain at the selected rates. In those
studies `TuningGrid.select_evaluations` reconstructs the selection from
the saved tuning runs before reporting test scores.
"""

import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import chain, product

import numpy as np
import pandas as pd

from paper.training import Objective

from .runner import worker_pool

CURVE_COLUMNS = ["model", "dim", "train_size"]


@dataclass(frozen=True)
class SeedGrid:
    """The Cartesian product of data seeds and model initialization seeds.

    A data seed determines the training order in HIGGS and Criteo or the
    sample of days or stations in the solar power and rainfall studies.
    """

    data_seeds: range = range(1)
    init_seeds: range = range(1)

    def __len__(self) -> int:
        return len(self.data_seeds) * len(self.init_seeds)

    def __iter__(self) -> Iterator[tuple[int, int]]:
        return product(self.data_seeds, self.init_seeds)


@dataclass(frozen=True)
class Run:
    """One model trained at a constant learning rate with a fixed pair of seeds.

    On NIST and rainfall, `train_sizes` contains one sample size. On HIGGS
    and Criteo a fit can supply scores at several checkpoints.
    """

    model: str
    dim: int
    lr: float
    data_seed: int
    init_seed: int
    train_sizes: tuple[int, ...]

    def record(self, **measurements) -> dict:
        """Identify a set of measurements by the model, learning rate and seeds."""
        return dict(
            model=self.model,
            dim=self.dim,
            lr=self.lr,
            data_seed=self.data_seed,
            init_seed=self.init_seed,
            **measurements,
        )


@dataclass(frozen=True)
class TuningGrid:
    """The settings for learning rate selection and evaluation.

    We try all candidate rates with `tuning_seeds`, then retrain at the
    selected rates with `evaluation_seeds`. We use the same validation
    metric to select the rates during training and to reconstruct that
    decision from the saved results.
    """

    train_sizes: tuple[int, ...]
    dims: tuple[int, ...]
    lrs: tuple[float, ...]
    tuning_seeds: SeedGrid
    evaluation_seeds: SeedGrid
    size_column: str
    objective: Objective

    def run(
        self,
        models: Sequence[tuple[str, int]],
        fit: Callable,
        *,
        workers: int,
        progress: bool,
    ) -> pd.DataFrame:
        """Tune each model at each size and retrain at the selected learning rates.

        A row in `rates` specifies a model, dimension, training size and
        learning rate. The study's `runs` method decides which of these
        measurements can come from the same fit. Both phases use the
        same rule and differ only in the rates, seeds and scores requested.
        """
        candidates = pd.DataFrame(
            [(*model, size, lr) for model, size, lr in product(models, self.train_sizes, self.lrs)],
            columns=[*CURVE_COLUMNS, "lr"],
        )
        with worker_pool(workers, progress=progress) as run_many:
            tuning = self._run_phase(run_many, fit, "tuning", candidates, self.tuning_seeds)
            rates = select_learning_rates(
                tuning,
                curve_columns=CURVE_COLUMNS,
                validation_metric=self.objective.validation_metric,
            )
            evaluation = self._run_phase(run_many, fit, "evaluation", rates, self.evaluation_seeds)
        results = pd.concat([tuning, evaluation], ignore_index=True)
        return results.rename(columns={"train_size": self.size_column})

    def _run_phase(self, run_many, fit, phase, rates, seeds):
        runs = self.runs(rates, seeds)
        histories = run_many(partial(fit, phase=phase), runs, desc=phase.title())
        return pd.DataFrame.from_records(chain.from_iterable(histories)).assign(phase=phase)

    def runs(self, rates: pd.DataFrame, seeds: SeedGrid) -> list[Run]:
        """Fit each sample size independently, using all pairs of seeds at every rate."""
        return [
            Run(row.model, row.dim, row.lr, data, init, (row.train_size,))
            for row in rates.itertuples()
            for data, init in seeds
        ]

    def select_evaluations(
        self,
        raw: pd.DataFrame,
        *,
        models: Sequence[tuple[str, int]],
    ) -> pd.DataFrame:
        """Return evaluation fits with the selected rate and its median validation score.

        A missing tuning run could change the selection. We check both phases
        for missing or duplicate fits before recomputing the selected rates
        and comparing them with those used for evaluation.
        """
        tuning = raw.loc[raw.phase == "tuning"]
        fits = raw.loc[raw.phase == "evaluation"]
        if len(tuning) + len(fits) != len(raw):
            raise ValueError("unknown experiment phase")
        self._check_fits(tuning, fits, models)
        validation_metric = self.objective.validation_metric
        _check_test_metrics(tuning, fits, validation_metric)

        curves = [self.size_column, "dim", "model"]
        rates = select_learning_rates(
            tuning, curve_columns=curves, validation_metric=validation_metric
        )
        selected = fits.merge(rates, on=[*curves, "lr"], validate="many_to_one")
        if len(selected) != len(fits):
            raise ValueError("evaluation learning rates differ from the selected learning rates")
        return selected

    def _check_fits(self, tuning, fits, models):
        """Check for all candidate rates per seed pair in tuning and exactly one in evaluation."""
        # Each baseline occurs once, while the other models can vary with dimension.
        for rows, seeds, phase in (
            (tuning, self.tuning_seeds, "tuning"),
            (fits, self.evaluation_seeds, "evaluation"),
        ):
            axes = {
                "spec": models,
                self.size_column: self.train_sizes,
                "data_seed": seeds.data_seeds,
                "init_seed": seeds.init_seeds,
            }
            if phase == "tuning":
                axes["lr"] = self.lrs
            check_grid(rows.assign(spec=list(zip(rows.model, rows.dim))), f"{phase} fits", **axes)


def _check_test_metrics(tuning: pd.DataFrame, fits: pd.DataFrame, validation_metric: str) -> None:
    """Check that only evaluation fits have test scores and that those scores are finite."""
    metrics = fits.filter(regex="^test_").columns
    if validation_metric.replace("val_", "test_") not in metrics:
        raise ValueError("missing test metric")
    has_tuning_scores = tuning[metrics].notna().to_numpy().any()
    if has_tuning_scores or not np.isfinite(fits[metrics].to_numpy()).all():
        raise ValueError("expected finite test metrics only for evaluation fits")


def check_grid(rows: pd.DataFrame, name: str, **axes) -> None:
    """Check that each combination of the supplied settings occurs exactly once in `rows`."""
    expected = pd.MultiIndex.from_product(list(axes.values()), names=list(axes))
    actual = pd.MultiIndex.from_frame(rows.loc[:, list(axes)])
    if not actual.sort_values().equals(expected.sort_values()):
        raise ValueError(f"Missing, duplicate or unexpected {name}")


def select_learning_rates(
    tuning: pd.DataFrame,
    *,
    curve_columns: Sequence[str],
    validation_metric: str,
) -> pd.DataFrame:
    """Return the rate with the lowest median validation score in each group.

    The columns in `curve_columns` identify the groups. The result reports
    `lr` and its median score, for example `median_val_rmse`.
    Ties go to the smaller rate. Any nonfinite score disqualifies that
    rate within the group. If no eligible rate remains, the function
    raises `ValueError`.
    """
    if tuning.empty:
        raise ValueError("tuning results must not be empty")

    curves = list(curve_columns)
    finite = np.isfinite(tuning[validation_metric])
    if not finite.all():
        warnings.warn(
            f"{(~finite).sum()} nonfinite {validation_metric} values reject their LR candidates",
            RuntimeWarning,
            stacklevel=2,
        )
    scores = (
        tuning.assign(finite=finite)
        .groupby([*curves, "lr"])
        .agg(score=(validation_metric, "median"), eligible=("finite", "all"))
        .reset_index()
    )
    # NaN sorts last, so a missing winning score means every rate failed.
    scores["score"] = scores.score.where(scores.eligible)
    best = scores.sort_values([*curves, "score", "lr"]).drop_duplicates(curves)
    missing = best.loc[best.score.isna(), curves]
    if not missing.empty:
        raise ValueError(f"no finite validation candidate for {missing.to_dict('records')}")
    return best.drop(columns="eligible").rename(columns={"score": f"median_{validation_metric}"})
