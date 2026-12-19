import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SeedGrid:
    data_seeds: range = range(1)
    init_seeds: range = range(1)

    def __len__(self) -> int:
        return len(self.data_seeds) * len(self.init_seeds)

    def __iter__(self) -> Iterator[tuple[int, int]]:
        return product(self.data_seeds, self.init_seeds)


def check_grid(rows: pd.DataFrame, name: str, **axes) -> None:
    """Require one row for each point of a Cartesian product, in any order."""
    expected = pd.MultiIndex.from_product(list(axes.values()), names=list(axes))
    actual = pd.MultiIndex.from_frame(rows.loc[:, list(axes)])
    if not actual.sort_values().equals(expected.sort_values()):
        raise ValueError(f"Missing, duplicate or unexpected {name}")


@dataclass(frozen=True)
class TuningGrid:
    """Compare each model and training size on one seed grid and retrain on another."""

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
        """Check the paired fits before comparing their test scores."""
        tuning = raw.loc[raw.phase == "tuning"]
        fits = raw.loc[raw.phase == "evaluation"]
        if len(tuning) + len(fits) != len(raw):
            raise ValueError("unknown experiment phase")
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

        metrics = raw.filter(regex="^test_").columns
        if validation_metric.replace("val_", "test_") not in metrics:
            raise ValueError("missing test metric")
        if tuning[metrics].notna().any().any() or not np.isfinite(fits[metrics]).all().all():
            raise ValueError("expected finite test metrics only for evaluation fits")

        curves = [size_column, "dim", "model"]
        rates = select_learning_rates(
            tuning, curve_columns=curves, validation_metric=validation_metric
        )
        fits = fits.merge(rates, on=curves, validate="many_to_one")
        if not fits.lr.eq(fits.selected_lr).all():
            raise ValueError("evaluation learning rates differ from the selected learning rates")
        return fits


def select_learning_rates(
    tuning: pd.DataFrame,
    *,
    curve_columns: Sequence[str],
    validation_metric: str,
) -> pd.DataFrame:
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
    # A single failed seed disqualifies the rate. Missing scores sort last.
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
    return rows.merge(
        learning_rates,
        left_on=[*curve_columns, "lr"],
        right_on=[*curve_columns, "selected_lr"],
        validate="many_to_one",
    )


def same_learning_rates(actual: pd.Series, expected: Sequence[float]) -> bool:
    values = np.sort(actual.unique())
    return len(values) == len(expected) and np.allclose(
        values, expected, rtol=1e-12, atol=0
    )
