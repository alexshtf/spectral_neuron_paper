"""Shared learning curve plots for HIGGS and Criteo.

`plot_models` compares model families at a fixed reference dimension in
each panel. `plot_dimensions` compares several sizes of the same model
on a single set of axes. Both use one summary row per model, reference
dimension and number of examples processed.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import cycle, product
from typing import cast

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

BINARY_METRIC_LABELS = {
    "logloss": "test log loss",
    "brier": "test Brier score",
}
TRAIN_SIZE_LABEL = "training samples processed by optimizer"


@dataclass(frozen=True)
class CurveStyle:
    """The label and line properties shared by a curve and its legend entry."""

    label: str | int
    color: str | tuple[float, float, float]
    marker: str
    dashes: tuple[int, ...] = ()

    @property
    def line_kwargs(self) -> dict:
        return dict(color=self.color, marker=self.marker, dashes=self.dashes, linewidth=2)


_DIMENSION_MARKERS = ("o", "s", "^", "D", "P", "X", "v", "<", ">", "*")


def plot_models(summary, styles, *, metric, title, capacity_title=None) -> Figure:
    """Compare classifiers in a separate panel for each reference matrix dimension."""
    curves, dims = matched_curves(summary, styles)
    grid = _scaling_grid(
        curves,
        metric=metric,
        by="model_label",
        styles=tuple(styles.values()),
        dimensions=dims,
        height=3.8 if capacity_title else 3.5,
    )
    grid.set_titles("dim={col_name}")
    if capacity_title:
        for dim, ax in zip(dims, grid.axes.flat, strict=True):
            ax.set_title(capacity_title(summary, dim), fontsize="small")
        grid.figure.subplots_adjust(top=0.72 if len(dims) <= 2 else 0.88, hspace=0.55)
    return _finish_grid(grid, metric, title, "model", top=0.99 if capacity_title else 1.02)


def matched_curves(summary: pd.DataFrame, styles: dict[str, CurveStyle]):
    """Replicate the linear baselines across panels of matched models.

    The baseline rows retain `dim=0`. A separate column, `dimension`,
    identifies the panel in which to display each row. Every other
    model must have results at all reference dimensions.
    """
    missing = styles.keys() - set(summary.model)
    if missing:
        raise ValueError(f"summary is missing models: {sorted(missing)}")

    rows = summary.loc[summary.model.isin(styles)]
    linear = rows.dim == 0
    nonlinear = rows.loc[~linear]
    dimensions = sorted(nonlinear.dim.unique())
    families = [key for key in styles if not key.startswith("linear")]
    if set(zip(nonlinear.model, nonlinear.dim)) != set(product(families, dimensions)):
        raise ValueError("summary has an incomplete model/dimension grid")

    baselines = rows.loc[linear].merge(pd.DataFrame({"dimension": dimensions}), how="cross")
    curves = pd.concat([baselines, nonlinear.assign(dimension=nonlinear.dim)], ignore_index=True)
    curves["model_label"] = curves.model.map({key: style.label for key, style in styles.items()})
    return curves, dimensions


def plot_dimensions(summary, *, metric, title, xlim, by="dim") -> Figure:
    """Plot the learning curves for several sizes of the same model on a common scale."""
    styles = _dimension_curve_styles(sorted(summary[by].unique()))
    grid = _scaling_grid(summary, metric=metric, by=by, styles=styles)
    return _finish_grid(grid, metric, title, "dimension", xlim=xlim)


def _dimension_curve_styles(dimensions: list[int]) -> tuple[CurveStyle, ...]:
    colors = dimension_colors(dimensions)
    return tuple(
        CurveStyle(dim, color, marker)
        for dim, color, marker in zip(dimensions, colors, cycle(_DIMENSION_MARKERS))
    )


def dimension_colors(dimensions: Sequence[int]) -> list:
    return cast(list, sns.color_palette("colorblind", len(dimensions)))


def _scaling_grid(
    summary: pd.DataFrame,
    *,
    metric: str,
    by: str,
    styles: Sequence[CurveStyle],
    dimensions: Sequence[int] = (),
    height: float = 3.5,
) -> sns.FacetGrid:
    median, q25, q75 = (f"{stat}_test_{metric}" for stat in ("median", "q25", "q75"))

    # Keep FacetGrid's early layout independent of internal column-name lengths.
    plot_data = summary.rename(columns={"train_size": "_x", median: "_y"})
    layout: dict = dict(height=height, aspect=1.25)
    if dimensions:
        layout.update(col="dimension", col_order=dimensions, col_wrap=min(2, len(dimensions)))
    grid = sns.FacetGrid(data=plot_data, **layout)
    grid.map_dataframe(
        _draw_summary_curves,
        x="_x",
        y="_y",
        by=by,
        styles=styles,
        q25=q25,
        q75=q75,
    )
    _add_legend(grid, styles, by, len(dimensions))
    return grid


def _draw_summary_curves(
    *,
    data: pd.DataFrame,
    x: str,
    y: str,
    by: str,
    styles: Sequence[CurveStyle],
    q25: str,
    q75: str,
    **_: object,
) -> None:
    """Draw median scores and shade the interquartile range where there are repeated fits."""
    ax = plt.gca()
    for style in styles:
        curve = data.loc[data[by] == style.label].sort_values(x)
        if curve.empty:
            continue
        ax.plot(curve[x], curve[y], markeredgewidth=0.75, markeredgecolor="w", **style.line_kwargs)
        repeated = curve["n"] > 1
        ax.fill_between(
            curve[x],
            curve[q25].where(repeated),
            curve[q75].where(repeated),
            color=style.color,
            alpha=0.15,
        )


def _add_legend(grid, styles, by, panels):
    """Place the legend in the last panel if it is empty, or outside the grid otherwise."""
    labels = [style.label for style in styles]
    legend_data = {style.label: Line2D([], [], **style.line_kwargs) for style in styles}
    if panels > 1 and panels % 2:
        spec = grid.axes[-1].get_subplotspec().get_gridspec()
        legend_ax = grid.figure.add_subplot(spec[-1])
        legend_ax.set_axis_off()
        legend_ax.legend(legend_data.values(), labels, title=by, loc="center", frameon=False)
        return

    grid.add_legend(
        legend_data=legend_data,
        label_order=labels,
        title=by,
        adjust_subtitles=True,
    )


def _finish_grid(grid, metric, title, legend_title, *, xlim=None, top=1.02):
    label = BINARY_METRIC_LABELS[metric]
    grid.set_axis_labels(TRAIN_SIZE_LABEL, f"{label} ↓")
    for ax in grid.axes.flat:
        ax.set_xscale("log", base=2)
        if xlim is not None:
            ax.set_xlim(xlim)
        ax.grid(True, alpha=0.25)
    if grid.legend is not None:
        grid.legend.set_title(legend_title)
    else:
        grid.figure.axes[-1].get_legend().set_title(legend_title)
    grid.figure.suptitle(title.format(metric=label), y=top)
    return grid.figure
