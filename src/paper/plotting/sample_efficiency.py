"""Paired comparisons on samples of operating days or weather stations.

To isolate the effect of the model, we compare fits with the same data
and initialization seeds. The notebooks compute a difference in RMSE
for solar power and a relative change in log loss for rainfall. We take
the median of these changes across pairs, preserving the pairing even
when the difficulty of the training samples varies.
"""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

ARMS = (
    ("symmetric", "#1763a0", "o-", "Unconstrained"),
    ("triangular-gram", "#cb5016", "s--", "Triangular Gram"),
    ("smm", "#047e74", "^:", "SMM"),
)


def paired_scores(fits: pd.DataFrame, size: str, metric: str) -> pd.DataFrame:
    """Align the scores of the three models for each sample and pair of seeds.

    Each row corresponds to a matrix dimension, a sample size and a pair
    of data and initialization seeds. The columns `Unconstrained`,
    `Triangular Gram` and `SMM` contain the values of `metric`. Use
    `size="train_days"` for solar power and `size="train_stations"` for
    rainfall.
    """
    index = ["dim", size, "data_seed", "init_seed"]
    names = {arm: label for arm, _, _, label in ARMS}
    paired = fits.pivot(index=index, columns="model", values=metric)
    return paired.loc[:, list(names)].rename(columns=names).rename_axis(columns=None)


def plot_scores(fits: pd.DataFrame, size: str, metrics: dict[str, str], title: str) -> Figure:
    """Plot the median and interquartile range of each score across evaluation fits.

    `metrics` maps the column names in `fits` to labels for the vertical
    axes. Each score occupies one row of panels and each reference
    matrix dimension occupies one column.
    """
    fig, axes, dims = _panels(fits, size, title, len(metrics))
    for row, (metric, label) in enumerate(metrics.items()):
        axes[row, 0].set_ylabel(label)
        for col, dim in enumerate(dims):
            for model, color, style, name in ARMS:
                arm = fits[(fits.dim == dim) & (fits.model == model)]
                _band(axes[row, col], arm.groupby(size)[metric], color, style, name)
    _legend(fig, axes[0, 0])
    return fig


def plot_differences(
    fits: pd.DataFrame,
    size: str,
    differences: pd.DataFrame,
    title: str,
    *,
    duration_violations: bool = False,
) -> Figure:
    """Summarize each column of `differences` by its median and interquartile range.

    The columns must retain the index returned by `paired_scores`.
    For rainfall, `duration_violations=True` adds the fraction of fits
    with at least one violation of monotonicity in duration.
    """
    rows = len(differences.columns) + int(duration_violations)
    fig, axes, dims = _panels(fits, size, title, rows)
    for row, (label, change) in enumerate(differences.items()):
        axes[row, 0].set_ylabel(label)
        for col, dim in enumerate(dims):
            ax = axes[row, col]
            ax.axhline(0, color="#4a5260", linestyle="--", linewidth=1)
            _band(ax, change.loc[dim].groupby(level=size), "#cb5016", "s-")

    if duration_violations:
        _plot_duration_violations(axes[-1], fits, size, dims)
        _legend(fig, axes[-1, 0])
    return fig


def _plot_duration_violations(axes, fits, size, dims):
    """Plot the fraction of fits in which any predicted probability falls as duration increases."""
    axes[0].set_ylabel("Fits with a duration violation")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, 0))
    for col, dim in enumerate(dims):
        for model, color, style, name in ARMS:
            arm = fits[(fits.dim == dim) & (fits.model == model)]
            rate = arm.duration_violation_rate.gt(0).groupby(arm[size]).mean()
            # Open squares keep both constrained arms visible at zero.
            axes[col].plot(
                rate.index,
                rate,
                style,
                color=color,
                linewidth=2,
                label=name,
                markersize=8 if model == "triangular-gram" else 5,
                markerfacecolor="none" if model == "triangular-gram" else color,
                clip_on=False,
            )
    axes[0].set_ylim(bottom=0)


def _panels(fits: pd.DataFrame, size: str, title: str, rows: int):
    dims = sorted(fits.dim.unique())
    sizes = sorted(fits[size].unique())
    fig, axes = plt.subplots(
        rows,
        len(dims),
        figsize=(max(10.5, 4.2 * len(dims)), 1.4 + 2.25 * rows),
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    fig.subplots_adjust(
        left=0.09,
        right=0.98,
        top=1 - 0.95 / fig.get_figheight(),
        bottom=0.65 / fig.get_figheight(),
        wspace=0.12,
        hspace=0.16,
    )
    fig.suptitle(title, x=0.09, ha="left", weight="bold", fontsize=15, color="#182a40")
    fig.supxlabel(size.replace("train_", "Training "), fontsize=11)
    for col, dim in enumerate(dims):
        axes[0, col].set_title(f"$d = {dim}$", fontsize=12)
    for ax in axes.flat:
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, sizes)
        ax.grid(axis="y", color="#dae0e6", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#a0a9b3")
    return fig, axes, dims


def _band(ax, grouped, color, style, label=None):
    median = grouped.median()
    ax.fill_between(
        median.index,
        grouped.quantile(0.25),
        grouped.quantile(0.75),
        color=color,
        alpha=0.16,
        linewidth=0,
    )
    ax.plot(median.index, median, style, color=color, linewidth=2, markersize=5, label=label)


def _legend(fig, ax):
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.99, 1),
        ncol=3,
        frameon=False,
    )
