"""Learning curves for the scaling and sample efficiency studies.

Each point shows the median score of repeated fits. The shaded band
extends from the first to the third quartile. All studies use the column
names produced by `summarize_quantiles`.

For HIGGS and Criteo, a dimension of zero identifies a linear classifier.
Its predictions are independent of the reference dimension, so we repeat
its curve in every panel.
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

    def plot_band(self, ax: Axes, curve: pd.DataFrame, metric: str, *, size="train_size") -> None:
        """Plot the median and shade the interquartile range across fits at each sample size."""
        curve = curve.sort_values(size)
        x = curve[size]
        self.plot(ax, x, curve[f"median_{metric}"], markeredgewidth=0.75, markeredgecolor="w")
        ax.fill_between(
            x,
            curve[f"q25_{metric}"],
            curve[f"q75_{metric}"],
            where=curve.n > 1,
            color=self.color,
            alpha=0.15,
            linewidth=0,
        )

    def plot(self, ax, x, y, **kwargs):
        ax.plot(
            x,
            y,
            label=self.label,
            color=self.color,
            marker=self.marker,
            dashes=self.dashes,
            linewidth=2,
            **kwargs,
        )


SPECTRAL_STYLES = {
    "symmetric": CurveStyle("Unconstrained", "#1763a0", "o"),
    "triangular-gram": CurveStyle("Triangular Gram", "#cb5016", "s", (4, 2)),
}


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
            style.plot_band(ax, panel.loc[panel.model == model], f"test_{metric}")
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
        CurveStyle(dim, color, marker).plot_band(ax, curve, f"test_{metric}")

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
