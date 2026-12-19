"""The curves and surfaces used to generate synthetic observations.

Each panel shows the true function before any noise is added. The title
gives the family, complexity and seed needed to reproduce the function
on the same domain.
"""

from math import ceil, sqrt

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from paper.datasets.synthetic import TargetSpec, make_bivariate_target, make_target


def plot_target_gallery(specs: list[TargetSpec]) -> Figure:
    """Plot each curve at 1,000 equally spaced points over its full interval."""
    fig, axes = _gallery_grid(len(specs), cell_width=4, cell_height=3)

    for spec, ax in zip(specs, axes):
        target = make_target(spec)
        xs = np.linspace(spec.lower, spec.upper, 1000)
        ax.plot(xs, target(xs))
        ax.set_title(f"{spec.kind}, complexity={spec.complexity}, seed={spec.seed}")

    return fig


def plot_bivariate_target_gallery(specs: list[TargetSpec], *, resolution: int = 200) -> Figure:
    """Draw a filled contour plot of each surface on a square grid.

    `resolution` is the number of points on each axis. Each panel has its
    own color scale, so the same color can represent different values in
    different panels.
    """
    if resolution < 2:
        raise ValueError(f"resolution must be at least 2; got {resolution}")

    fig, axes = _gallery_grid(len(specs), cell_width=4.5, cell_height=4)

    for spec, ax in zip(specs, axes):
        target = make_bivariate_target(spec)
        grid = np.linspace(spec.lower, spec.upper, resolution)
        x1, x2 = np.meshgrid(grid, grid, indexing="ij")
        values = target(np.stack((x1, x2), axis=-1))
        contour = ax.contourf(x1, x2, values, levels=20)
        fig.colorbar(contour, ax=ax)
        ax.set_title(f"{spec.kind}, complexity={spec.complexity}, seed={spec.seed}")
        ax.set(xlabel="$x_1$", ylabel="$x_2$")
        ax.set_aspect("equal")

    return fig


def _gallery_grid(count: int, *, cell_width: float, cell_height: float):
    if not count:
        raise ValueError("at least one target is required")
    cols = ceil(sqrt(count))
    rows = ceil(count / cols)
    fig, axes = plt.subplots(
        rows,
        cols,
        squeeze=False,
        figsize=(cell_width * cols, cell_height * rows),
        layout="constrained",
    )
    for ax in axes.flat[count:]:
        ax.set_visible(False)
    return fig, axes.flat
