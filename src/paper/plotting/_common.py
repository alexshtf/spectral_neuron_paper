"""Learning curves for the HIGGS and Criteo classification experiments.

Each row of the summary describes one model at a given matrix
dimension and number of training examples. A dimension of zero
identifies a linear classifier. Its predictions are independent of
the reference dimension, so the same curve appears in every panel.
"""

from dataclasses import dataclass
from itertools import cycle

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

BINARY_METRIC_LABELS = {"logloss": "test log loss", "brier": "test Brier score"}
# Seaborn's colorblind palette, also used in the HIGGS sensitivity histograms.
DIMENSION_COLORS = (
    "#0173b2",
    "#de8f05",
    "#029e73",
    "#d55e00",
    "#cc78bc",
    "#ca9161",
    "#fbafe4",
    "#949494",
    "#ece133",
    "#56b4e9",
)
_DIMENSION_MARKERS = ("o", "s", "^", "D", "P", "X", "v", "<", ">", "*")


@dataclass(frozen=True)
class CurveStyle:
    """The legend label and line style for a model family or a matrix dimension."""

    label: str | int
    color: str
    marker: str
    dashes: tuple[int, ...] = ()

    def plot(self, ax: Axes, curve: pd.DataFrame, metric: str) -> None:
        """Plot the median and shade the interquartile range where we have repeated fits."""
        curve = curve.sort_values("train_size")
        ax.plot(
            curve.train_size,
            curve[f"median_test_{metric}"],
            label=self.label,
            color=self.color,
            marker=self.marker,
            dashes=self.dashes,
            linewidth=2,
            markeredgewidth=0.75,
            markeredgecolor="w",
        )
        ax.fill_between(
            curve.train_size,
            curve[f"q25_test_{metric}"],
            curve[f"q75_test_{metric}"],
            where=curve.n > 1,
            color=self.color,
            alpha=0.15,
        )


def plot_models(summary, styles, *, metric, title, capacity_title=None) -> Figure:
    """Compare model families at each reference dimension, with at most two panels per row."""
    rows = summary.loc[summary.model.isin(styles)]
    missing = styles.keys() - set(rows.model)
    if missing:
        raise ValueError(f"summary is missing models: {sorted(missing)}")

    dims = sorted(set(rows.dim) - {0})
    nrows, ncols = (len(dims) + 1) // 2, min(2, len(dims))
    spare_panel = nrows * ncols > len(dims)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
        figsize=(4.4 * ncols + (0 if spare_panel else 2), 3.8 * nrows),
    )
    for ax, dim in zip(axes.flat, dims):
        panel = rows.loc[rows.dim.isin([0, dim])]
        if set(panel.model) != styles.keys():
            raise ValueError("summary has an incomplete model/dimension grid")
        for model, style in styles.items():
            style.plot(ax, panel.loc[panel.model == model], metric)
        if capacity_title:
            ax.set_title(capacity_title(panel, dim), fontsize="small")
        else:
            ax.set_title(f"dim={dim}")
        _label_axes(ax, metric)
        ax.label_outer()

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if spare_panel:
        axes[-2, -1].tick_params(labelbottom=True)
        legend_ax = axes[-1, -1]
        legend_ax.set_axis_off()
        legend_ax.legend(handles, labels, title="model", loc="center", frameon=False)
    else:
        fig.legend(handles, labels, title="model", loc="outside right center", frameon=False)
    fig.suptitle(title.format(metric=BINARY_METRIC_LABELS[metric]))
    return fig


def plot_dimensions(summary, *, metric, title, xlim, by="dim") -> Figure:
    """Compare sizes of the same model, indexed by matrix dimension or factorization rank."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
    for (dim, curve), color, marker in zip(
        summary.groupby(by), cycle(DIMENSION_COLORS), cycle(_DIMENSION_MARKERS)
    ):
        CurveStyle(dim, color, marker).plot(ax, curve, metric)

    _label_axes(ax, metric)
    if xlim is not None:
        ax.set_xlim(xlim)
    fig.legend(title="dimension" if by == "dim" else by, loc="outside right center", frameon=False)
    fig.suptitle(title.format(metric=BINARY_METRIC_LABELS[metric]))
    return fig


def _label_axes(ax, metric):
    ax.set_xscale("log", base=2)
    ax.set_xlabel("training examples processed")
    ax.set_ylabel(f"{BINARY_METRIC_LABELS[metric]} ↓")
    ax.grid(True, alpha=0.25)
    ax.spines[["right", "top"]].set_visible(False)
