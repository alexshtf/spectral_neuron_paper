"""Test RMSE as a function of the training budget for synthetic regression.

The horizontal axis gives the maximum number of examples allowed.
Validation can select an earlier checkpoint within that budget. The
test error always refers to the noiseless target on a regular grid.

Each panel corresponds to a training noise level. Rows vary the target
complexity and columns vary the spectral dimension.
"""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure, SubFigure
from matplotlib.layout_engine import ConstrainedLayoutEngine

# Compare free symmetric coefficients with a PSD Gram monotone tail.
CURVE_STYLES = {
    "symmetric": ("Symmetric", "#1f77b4", "-"),
    "triangular-gram": ("PSD Gram", "#444444", "--"),
}
SYNTHETIC_TRAIN_SIZE_LABEL = "training-sample budget"


def plot_general_scaling(summary: pd.DataFrame) -> Figure:
    """Plot the test errors for targets in the `"general"` family."""
    _check_target_kind(summary, "general")
    return _plot_scaling(summary)


def plot_monotone_scaling(summary: pd.DataFrame) -> Figure:
    """Compare constrained and unconstrained fits to the same monotone targets.

    The summary must contain both models and a single target family,
    either `"monotone"` or `"monotone-both"`.
    """
    _check_target_kind(summary, "monotone", "monotone-both")
    if set(summary.model) != CURVE_STYLES.keys():
        raise ValueError("monotone scaling expects unconstrained and monotone models")
    return _plot_scaling(summary)


def _check_target_kind(summary: pd.DataFrame, *expected: str) -> None:
    unknown = set(summary.model) - CURVE_STYLES.keys()
    if unknown:
        raise ValueError(f"unknown spectral models: {sorted(unknown)}")
    target_kinds = sorted(summary["target_kind"].dropna().unique())
    if len(target_kinds) != 1 or target_kinds[0] not in expected:
        raise ValueError(f"expected target_kind to be one of {expected}, got {target_kinds}")


def _plot_scaling(summary: pd.DataFrame) -> Figure:
    noise_levels = summary.groupby("noise_std")
    width = 4 * summary.dim.nunique()
    height = 3 * summary.complexity.nunique() * len(noise_levels)
    layout = ConstrainedLayoutEngine(h_pad=0.12 if len(noise_levels) > 1 else None)
    fig = plt.figure(figsize=(width, height), layout=layout)
    if len(noise_levels) == 1:
        _plot_panel(fig, summary)
    else:
        panels = fig.subfigures(len(noise_levels), 1, squeeze=False).ravel()
        for (noise, rows), panel in zip(noise_levels, panels):
            panel.suptitle(_noise_title(noise), fontsize="x-large")
            _plot_panel(panel, rows)
    return fig


def _noise_title(noise_std) -> str:
    if noise_std == 0:
        return "Noiseless training (σ = 0)"
    return f"Noisy training (σ = {noise_std:g})"


def _plot_panel(fig: Figure | SubFigure, summary: pd.DataFrame) -> None:
    complexities = sorted(summary.complexity.unique())
    dims = sorted(summary.dim.unique())
    axes = fig.subplots(len(complexities), len(dims), squeeze=False)

    for row, complexity in enumerate(complexities):
        for col, dim in enumerate(dims):
            ax = axes[row, col]
            cell = summary.loc[(summary["complexity"] == complexity) & (summary["dim"] == dim)]
            if cell.empty:
                ax.set_visible(False)
                continue

            for model, style in CURVE_STYLES.items():
                group = cell.loc[cell.model == model]
                if not group.empty:
                    _plot_curve(ax, group, *style)

            ax.set_title(f"complexity={complexity}, dim={dim}")
            _finish_scaling_axis(ax, cell)

    _add_shared_legend(
        fig,
        axes.ravel(),
        borderaxespad=2 if isinstance(fig, SubFigure) else 0.5,
    )


def _plot_curve(ax, group, label, color, linestyle):
    curve = group.sort_values("train_size")
    x = curve.train_size
    ax.plot(x, curve.median_test_rmse, marker="o", label=label, color=color, linestyle=linestyle)
    ax.fill_between(
        x, curve.q25_test_rmse, curve.q75_test_rmse, alpha=0.15, color=color, linewidth=0
    )


def _finish_scaling_axis(ax, data: pd.DataFrame) -> None:
    ax.set_xlabel(SYNTHETIC_TRAIN_SIZE_LABEL)
    ax.set_ylabel("test RMSE")
    ax.set_xscale("log")
    if (data["median_test_rmse"] > 0).all():
        ax.set_yscale("log")
    ax.grid(True, alpha=0.25)


def _add_shared_legend(fig, axes, *, borderaxespad: float = 0.5) -> None:
    lines = {line.get_label(): line for ax in axes for line in ax.lines}
    fig.legend(
        list(lines.values()),
        list(lines),
        loc="outside upper center",
        ncols=min(4, len(lines)),
        frameon=False,
        borderaxespad=borderaxespad,
    )
