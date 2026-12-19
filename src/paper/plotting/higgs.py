"""Learning curves for HIGGS classifiers.

The plots take the output of `higgs_scaling.summarize_results` and show
test log loss (`metric="logloss"`) or the Brier score (`metric="brier"`)
against the number of collision events processed.
"""

import pandas as pd
from matplotlib.figure import Figure

from ._common import CurveStyle, plot_dimensions, plot_models

_HIGGS_MODEL_STYLES = {
    "linear": CurveStyle("Linear", "#555555", "o"),
    "spectral": CurveStyle("Spectral", "#029E73", "^"),
    "mlp-1": CurveStyle("MLP-1", "#0173B2", "s", (4, 2)),
    "mlp-2": CurveStyle("MLP-2", "#DE8F05", "D", (2, 2)),
    "mlp-3": CurveStyle("MLP-3", "#CC78BC", "P", (4, 2, 1, 2)),
}


def plot_higgs_models_by_dimension(summary: pd.DataFrame, *, metric: str = "logloss") -> Figure:
    """Compare spectral neurons, multilayer perceptrons and a linear classifier.

    Each panel corresponds to one matrix dimension. Its title gives the
    actual network widths and parameter counts after matching model sizes.
    """
    return plot_models(
        summary,
        _HIGGS_MODEL_STYLES,
        metric=metric,
        capacity_title=_higgs_capacity_title,
        title="HIGGS {metric}: matched model families",
    )


def _higgs_capacity_title(summary: pd.DataFrame, dim: int) -> str:
    """Format the layer counts, widths and parameter counts for a single panel."""
    capacity = (
        summary.loc[
            (summary["dim"] == dim) & (summary["model"] != "linear"),
            ["model", "width", "num_parameters"],
        ]
        .drop_duplicates()
        .set_index("model")
    )
    spectral_parameters = int(capacity.at["spectral", "num_parameters"])
    entries = tuple(
        f"{model.removeprefix('mlp-')}×{int(capacity.at[model, 'width'])} "
        f"({int(capacity.at[model, 'num_parameters']):,}p)"
        for model in ("mlp-1", "mlp-2", "mlp-3")
    )
    return (
        f"dim={dim} · Spectral {spectral_parameters:,}p\n"
        f"MLP {entries[0]} · {entries[1]}\n"
        f"MLP {entries[2]}"
    )


def plot_higgs_spectral_dimensions(
    summary: pd.DataFrame,
    *,
    metric: str = "logloss",
    xlim: tuple[float, float] | None = None,
) -> Figure:
    """Compare the learning curves of spectral neurons with different matrix dimensions."""
    return plot_dimensions(
        summary.loc[summary.model == "spectral"],
        metric=metric,
        xlim=xlim,
        title="HIGGS {metric}: spectral neurons across dimensions",
    )
