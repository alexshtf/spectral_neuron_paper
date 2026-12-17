"""Held-out scores and matched comparisons for the station and day experiments."""

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import pandas as pd


ARMS = (
    (0, "#1763a0", "o-", "Unconstrained"),
    (2, "#cb5016", "s--", "Triangular Gram"),
)


def paired_scores(fits: pd.DataFrame, size: str, metric: str) -> pd.DataFrame:
    """Keep the two scores from a common subset and initialization together."""
    index = ["dim", size, "data_seed", "init_seed"]
    return fits.pivot(index=index, columns="n_monotone", values=metric).rename(
        columns={0: "Unconstrained", 2: "Triangular Gram"}
    ).rename_axis(columns=None)


def _panels(fits: pd.DataFrame, size: str, title: str, rows: int):
    dims = sorted(fits.dim.unique())
    sizes = sorted(fits[size].unique())
    fig, axes = plt.subplots(
        rows, len(dims), figsize=(max(8, 4.2 * len(dims)), 1.4 + 2.25 * rows),
        sharex=True, sharey="row", squeeze=False,
    )
    fig.subplots_adjust(
        left=0.09, right=0.98, top=1 - 0.95 / fig.get_figheight(),
        bottom=0.65 / fig.get_figheight(), wspace=0.12, hspace=0.16,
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
        median.index, grouped.quantile(0.25), grouped.quantile(0.75),
        color=color, alpha=0.16, linewidth=0,
    )
    ax.plot(median.index, median, style, color=color, linewidth=2, markersize=5, label=label)


def _legend(fig, ax):
    fig.legend(
        *ax.get_legend_handles_labels(), loc="upper right",
        bbox_to_anchor=(0.99, 1), ncol=2, frameon=False,
    )


def plot_scores(
    fits: pd.DataFrame, size: str, metrics: dict[str, str], title: str
) -> Figure:
    fig, axes, dims = _panels(fits, size, title, len(metrics))
    for row, (metric, label) in enumerate(metrics.items()):
        axes[row, 0].set_ylabel(label)
        for col, dim in enumerate(dims):
            for n, color, style, name in ARMS:
                arm = fits[(fits.dim == dim) & (fits.n_monotone == n)]
                _band(axes[row, col], arm.groupby(size)[metric], color, style, name)
    _legend(fig, axes[0, 0])
    return fig


def plot_differences(
    fits: pd.DataFrame,
    size: str,
    differences: pd.Series,
    title: str,
    label: str,
    *,
    duration_violations: bool = False,
) -> Figure:
    fig, axes, dims = _panels(fits, size, title, 2 if duration_violations else 1)
    axes[0, 0].set_ylabel(label)
    for col, dim in enumerate(dims):
        ax = axes[0, col]
        ax.axhline(0, color="#4a5260", linestyle="--", linewidth=1)
        _band(ax, differences.loc[dim].groupby(level=size), "#047e74", "o-")

    if duration_violations:
        axes[1, 0].set_ylabel("Fits with a duration violation")
        axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1, 0))
        for col, dim in enumerate(dims):
            for n, color, style, name in ARMS:
                arm = fits[(fits.dim == dim) & (fits.n_monotone == n)]
                any_violation = arm.duration_violation_rate.gt(0)
                rate = any_violation.groupby(arm[size]).mean()
                axes[1, col].plot(
                    rate.index, rate, style, color=color, linewidth=2, label=name
                )
        _legend(fig, axes[1, 0])
    return fig
