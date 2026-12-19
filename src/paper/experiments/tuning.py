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
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd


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
class TuningGrid:
    """The settings for learning rate selection and evaluation.

    We try all candidate rates with `tuning_seeds`, then retrain at the
    selected rates with `evaluation_seeds`.
    """

    train_sizes: tuple[int, ...]
    dims: tuple[int, ...]
    lrs: tuple[float, ...]
    tuning_seeds: SeedGrid
    evaluation_seeds: SeedGrid

    def select_evaluations(
        self,
        raw: pd.DataFrame,
        *,
        models: Sequence[tuple[str, int]],
        size_column: str,
        validation_metric: str,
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
        self._check_fits(tuning, fits, models, size_column)
        _check_test_metrics(tuning, fits, validation_metric)

        curves = [size_column, "dim", "model"]
        rates = select_learning_rates(
            tuning, curve_columns=curves, validation_metric=validation_metric
        )
        fits = fits.merge(rates, on=curves, validate="many_to_one")
        if not fits.lr.eq(fits.selected_lr).all():
            raise ValueError("evaluation learning rates differ from the selected learning rates")
        return fits

    def _check_fits(self, tuning, fits, models, size_column):
        """Check for all candidate rates per seed pair in tuning and exactly one in evaluation."""
        # Each baseline occurs once, while the other models can vary with dimension.
        for rows, seeds, phase in (
            (tuning, self.tuning_seeds, "tuning"),
            (fits, self.evaluation_seeds, "evaluation"),
        ):
            axes = {
                "spec": models,
                size_column: self.train_sizes,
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
    `selected_lr` and its median score, for example `median_val_rmse`.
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
    return best.drop(columns="eligible").rename(
        columns={"lr": "selected_lr", "score": f"median_{validation_metric}"}
    )


def select_rows_at_learning_rates(
    rows: pd.DataFrame,
    learning_rates: pd.DataFrame,
    *,
    curve_columns: Sequence[str],
) -> pd.DataFrame:
    """Return all runs at each selected rate with the corresponding validation summary."""
    return rows.merge(
        learning_rates,
        left_on=[*curve_columns, "lr"],
        right_on=[*curve_columns, "selected_lr"],
        validate="many_to_one",
    )
