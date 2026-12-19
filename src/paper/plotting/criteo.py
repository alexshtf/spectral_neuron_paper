"""Learning curves for click prediction on Criteo.

The plots take the output of `criteo_scaling.summarize_results` and show
test log loss (`metric="logloss"`) or the Brier score (`metric="brier"`)
against the number of impressions processed.
"""

from typing import Literal

import pandas as pd
from matplotlib.figure import Figure

from paper.models import matched_fm_rank

from ._common import CurveStyle, plot_dimensions, plot_models

_CRITEO_MODEL_STYLES = {
    "linear-bucketed": CurveStyle("Linear (bucketed)", "#555555", "o"),
    "linear-continuous": CurveStyle("Linear (continuous)", "#CC78BC", "P", (2, 2)),
    "fm": CurveStyle("FM", "#0173B2", "s"),
    "spectral-bucketed": CurveStyle("Spectral (bucketed)", "#DE8F05", "^", (4, 2)),
    "spectral-continuous": CurveStyle("Spectral (continuous)", "#029E73", "D"),
}

type CriteoSpectralVariant = Literal[
    "spectral-bucketed",
    "spectral-continuous",
]


def plot_criteo_models_by_dimension(summary: pd.DataFrame, *, metric: str = "logloss") -> Figure:
    """Compare the five combinations of classifier and encoding at each matrix dimension.

    The two linear models appear in every panel. The factorization machine
    has the same number of parameters per feature as the spectral neuron
    in that panel.
    """
    return plot_models(
        summary, _CRITEO_MODEL_STYLES, metric=metric, title="Criteo {metric}: matched models"
    )


def plot_criteo_spectral_comparison(summary: pd.DataFrame, *, metric: str = "logloss") -> Figure:
    """Compare the two numeric encodings at each spectral dimension."""
    spectral = {
        name: style for name, style in _CRITEO_MODEL_STYLES.items() if name.startswith("spectral")
    }
    return plot_models(
        summary, spectral, metric=metric, title="Criteo {metric}: spectral preprocessing"
    )


def plot_criteo_spectral_dimensions(
    summary: pd.DataFrame,
    variant: CriteoSpectralVariant,
    *,
    metric: str = "logloss",
    xlim: tuple[float, float] | None = None,
) -> Figure:
    """Compare spectral neurons of different dimensions using the encoding in `variant`."""
    label = _CRITEO_MODEL_STYLES[variant].label
    return plot_dimensions(
        summary.loc[summary.model == variant],
        metric=metric,
        xlim=xlim,
        title=f"Criteo {{metric}}: {label} across dimensions",
    )


def plot_criteo_fm_dimensions(
    summary: pd.DataFrame,
    *,
    metric: str = "logloss",
    xlim: tuple[float, float] | None = None,
) -> Figure:
    """Compare factorization machines of different ranks.

    The legend gives the actual rank. For example, a model matched to a
    3 × 3 spectral neuron has five factors and one linear weight per
    feature, so its curve is labeled 5.
    """
    fm = summary.loc[summary.model == "fm"]
    return plot_dimensions(
        fm.assign(rank=fm.dim.map(matched_fm_rank)),
        by="rank",
        metric=metric,
        xlim=xlim,
        title="Criteo {metric}: FM across embedding dimensions",
    )
