"""The curves and surfaces used to generate synthetic observations.

Each panel shows the true function before any noise is added. The title
gives the family, complexity and seed needed to reproduce the function
on the same domain.
"""

from math import ceil, sqrt

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from paper.datasets.synthetic import TargetSpec, make_target


def plot_target_gallery(specs: list[TargetSpec], *, resolution: int = 200) -> Figure:
    """Plot the curves or surfaces specified by `specs`.

    We evaluate each curve at 1,000 equally spaced points. For a surface,
    `resolution` gives the number of points per axis of the contour grid.
    Each surface has its own color scale.

    For example, `plot_target_gallery(profile.targets("monotone"))` shows
    one increasing curve or surface at each complexity in a synthetic
    experiment profile.
    """
    width, height = (4, 3) if specs[0].input_dim == 1 else (4.5, 4)
    cols = ceil(sqrt(len(specs)))
    rows = ceil(len(specs) / cols)
    fig, axes = plt.subplots(
        rows, cols, squeeze=False, figsize=(width * cols, height * rows), layout="constrained"
    )
    for spec, ax in zip(specs, axes.flat):
        target = make_target(spec)
        if spec.input_dim == 1:
            x = np.linspace(spec.lower, spec.upper, 1000)
            ax.plot(x, target(x))
        else:
            grid = np.linspace(spec.lower, spec.upper, resolution)
            x1, x2 = np.meshgrid(grid, grid, indexing="ij")
            values = target(np.stack((x1, x2), axis=-1))
            contour = ax.contourf(x1, x2, values, levels=20)
            fig.colorbar(contour, ax=ax)
            ax.set(xlabel="$x_1$", ylabel="$x_2$", aspect="equal")
        ax.set_title(f"{spec.kind}, complexity={spec.complexity}, seed={spec.seed}")

    for ax in axes.flat[len(specs) :]:
        ax.set_visible(False)
    return fig
