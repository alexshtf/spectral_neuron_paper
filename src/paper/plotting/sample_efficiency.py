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

from paper.experiments import summarize_quantiles

from ._common import SPECTRAL_STYLES, CurveStyle

STYLES = {**SPECTRAL_STYLES, "smm": CurveStyle("SMM", "#047e74", "^", (1, 2))}


def paired_scores(fits: pd.DataFrame, size: str, metric: str) -> pd.DataFrame:
    """Align the scores of the three models for each sample and pair of seeds.

    Each row corresponds to a matrix dimension, a sample size and a pair
    of data and initialization seeds. The columns `Unconstrained`,
    `Triangular Gram` and `SMM` contain the values of `metric`. Use
    `size="train_days"` for solar power and `size="train_stations"` for
    rainfall.
    """
    index = ["dim", size, "data_seed", "init_seed"]
    names = {model: style.label for model, style in STYLES.items()}
    paired = fits.pivot(index=index, columns="model", values=metric)
    return paired.loc[:, list(names)].rename(columns=names).rename_axis(columns=None)


def plot_scores(fits: pd.DataFrame, size: str, metrics: dict[str, str], title: str) -> Figure:
    """Plot the median and interquartile range of each score across evaluation fits.

    `metrics` maps the column names in `fits` to labels for the vertical
    axes. Each score occupies one row of panels and each reference
    matrix dimension occupies one column.
    """
    summary = summarize_quantiles(fits, group_columns=["dim", "model", size], metrics=list(metrics))
    fig, axes, dims = _panels(fits, size, title, len(metrics))
    for col, dim in enumerate(dims):
        for model, style in STYLES.items():
            curve = summary.loc[(summary.dim == dim) & (summary.model == model)]
            for row, metric in enumerate(metrics):
                style.plot_band(axes[row, col], curve, metric, size=size)
    for ax, label in zip(axes[:, 0], metrics.values(), strict=True):
        ax.set_ylabel(label)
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
    summary = summarize_quantiles(
        differences.reset_index(), group_columns=["dim", size], metrics=differences.columns
    )
    rows = len(differences.columns) + int(duration_violations)
    fig, axes, dims = _panels(fits, size, title, rows)
    gram = STYLES["triangular-gram"]
    for row, label in enumerate(differences):
        axes[row, 0].set_ylabel(label)
        for col, dim in enumerate(dims):
            ax = axes[row, col]
            ax.axhline(0, color="#4a5260", linestyle="--", linewidth=1)
            gram.plot_band(ax, summary.loc[summary.dim == dim], label, size=size)

    if duration_violations:
        _plot_duration_violations(axes[-1], fits, size, dims)
        _legend(fig, axes[-1, 0])
    return fig


def _plot_duration_violations(axes, fits, size, dims):
    """Plot the fraction of fits in which any predicted probability falls as duration increases."""
    axes[0].set_ylabel("Fits with a duration violation")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, 0))
    violations = fits.duration_violation_rate.gt(0)
    rates = violations.groupby([fits.dim, fits.model, fits[size]]).mean()
    for col, dim in enumerate(dims):
        for model, style in STYLES.items():
            rate = rates.loc[dim, model]
            # Open squares keep both constrained models visible at zero.
            marker = (
                dict(markersize=8, markerfacecolor="none") if model == "triangular-gram" else {}
            )
            style.plot(axes[col], rate.index, rate, clip_on=False, **marker)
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
        layout="constrained",
    )
    fig.suptitle(title, x=0.05, ha="left", weight="bold", fontsize=15, color="#182a40")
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


def _legend(fig, ax):
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper right",
        ncol=3,
        frameon=False,
    )
