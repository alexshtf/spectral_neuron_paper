from itertools import cycle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ._common import dimension_colors


def _draw_histograms(ax, curves, styles, edges):
    """Draw one feature and magnitude range, with a common scale across dimensions."""
    peak = curves.max().max()
    ax.set(xlim=(0, 1), ylim=(0, peak / 0.85 if peak > 0 else 1))
    for dim, heights in zip(curves.index, curves.to_numpy(), strict=True):
        if np.isnan(heights).all():
            continue
        style = styles[dim]
        heights = np.nan_to_num(np.r_[heights, heights[-1]])
        ax.fill_between(
            edges, 0, heights, step="post", color=style["color"], alpha=0.07, linewidth=0
        )
        ax.step(edges, heights, where="post", linewidth=1.1, **style)
    ax.axhline(0, color="#d9d9d9", linewidth=0.4, zorder=0)
    ax.axvline(1, color="#555555", linestyle="--", linewidth=0.8)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([])
    ax.grid(axis="x", alpha=0.2, linewidth=0.5)
    sns.despine(ax=ax, left=True)


def _mean_higgs_deviation_shells(
    results: pd.DataFrame,
    *,
    shell_count: int,
):
    noise_levels = results["noise_level"].unique()
    if len(noise_levels) != 1:
        raise ValueError(
            "plot_higgs_deviation_shell_grid expects one noise_level; "
            f"got {sorted(map(float, noise_levels))}"
        )
    magnitude_bins = sorted(map(int, results["magnitude_bin_index"].unique()))
    if magnitude_bins != list(range(len(magnitude_bins))):
        raise ValueError("magnitude bins must be contiguous and zero-based")
    if shell_count <= 0 or len(magnitude_bins) % shell_count:
        raise ValueError(f"shell_count must be a positive divisor of {len(magnitude_bins)}")

    # Normalize within each run before averaging so every seed has equal weight.
    shell = results.magnitude_bin_index // (len(magnitude_bins) // shell_count)
    axes = ["feature_index", "shell_index", "dim"]
    groups = [
        results.feature_index,
        shell.rename("shell_index"),
        results.dim,
        results.data_seed,
        results.init_seed,
    ]
    counts = pd.DataFrame(np.stack(results.ratio_counts.to_numpy()), index=results.index)
    counts["defined"] = results.total_count - results.zero_bound_count
    totals = counts.groupby(groups).agg("sum")
    defined = totals.pop("defined")
    probabilities = totals.div(defined.where(defined > 0), axis=0)
    return float(noise_levels[0]), probabilities.groupby(level=axes).agg("mean")


def plot_higgs_deviation_shell_grid(
    results: pd.DataFrame,
    *,
    shell_count: int = 4,
    feature_column_width_mm: float = 24.0,
    shell_row_height_mm: float = 18.0,
) -> Figure:
    """Plot dimension curves in two shell-by-feature subfigures."""
    noise_level, cells = _mean_higgs_deviation_shells(results, shell_count=shell_count)
    dimensions = sorted(cells.index.unique("dim"))
    colors = dimension_colors(dimensions)
    lines = cycle(("-", "--", ":", "-."))
    styles: dict[int, dict] = {
        dim: dict(color=color, linestyle=line)
        for dim, color, line in zip(dimensions, colors, lines)
    }
    features = (
        results.loc[:, ["feature_index", "feature_name"]]
        .drop_duplicates()
        .sort_values("feature_index", kind="stable")
    )
    ratio_edges = np.linspace(0, 1, cells.shape[1] + 1)
    shell_edges = np.linspace(0, noise_level, shell_count + 1)
    shell_labels = [
        (
            f"|δ| ∈ [{shell_edges[index]:g}, {shell_edges[index + 1]:g}"
            f"{']' if index == shell_count - 1 else ')'}"
        )
        for index in range(shell_count)
    ]
    feature_split = (len(features) + 1) // 2
    feature_groups = (
        features.iloc[:feature_split],
        features.iloc[feature_split:],
    )

    fig = plt.figure(
        figsize=(
            feature_column_width_mm * max(map(len, feature_groups)) / 25.4,
            2 * (shell_row_height_mm * shell_count + 40) / 25.4,
        ),
        layout="constrained",
    )
    subfigures = fig.subfigures(2, 1, squeeze=False).ravel()
    for subfigure, feature_group in zip(subfigures, feature_groups, strict=True):
        axes = subfigure.subplots(
            shell_count,
            len(feature_group),
            sharex=True,
            squeeze=False,
        )
        subfigure.supylabel("Perturbation-magnitude shell", fontsize=8)
        for shell_index, row_axes in enumerate(axes):
            for feature_column, (feature, ax) in enumerate(
                zip(feature_group.itertuples(index=False), row_axes, strict=True)
            ):
                curves = cells.loc[feature.feature_index, shell_index, :]
                _draw_histograms(ax, curves, styles, ratio_edges)
                ax.set_box_aspect(shell_row_height_mm / feature_column_width_mm)
                ax.tick_params(
                    axis="x",
                    labelsize=7,
                    labelbottom=shell_index == shell_count - 1,
                )
                if feature_column == 0:
                    ax.set_ylabel(
                        shell_labels[shell_index],
                        fontsize=8,
                        rotation=0,
                        ha="right",
                        va="center",
                        labelpad=3,
                    )
                if shell_index == 0:
                    ax.set_title(
                        feature.feature_name,
                        fontsize=8,
                        rotation=45,
                        ha="left",
                        va="bottom",
                        pad=4,
                    )

    fig.suptitle(
        (f"HIGGS deviation ratios under δ ∼ Uniform(−ε, ε), ε = {noise_level:g}"),
        x=0.01,
        ha="left",
        fontsize=9,
    )
    fig.supxlabel("Deviation ratio  |Δf| / (|δ| ‖Aⱼ‖₂)", fontsize=8)

    handles = [
        Line2D([], [], linewidth=1.2, label=str(dim), **style) for dim, style in styles.items()
    ]
    fig.legend(
        handles=handles,
        title="Matrix dimension",
        loc="outside upper right",
        ncols=len(handles),
        frameon=False,
        fontsize=7,
        title_fontsize=7,
    )
    return fig
