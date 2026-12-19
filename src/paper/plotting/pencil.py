"""Ordered eigenvalues of a symmetric matrix pencil A + xB.

Each curve follows an eigenvalue by its position in the sorted spectrum.
At a crossing the order of two eigenvalues can change, so a curve can
have a corner even though every matrix entry is affine in x.
"""

from math import ceil

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure


def plot_eigenvalues(x: np.ndarray, values: np.ndarray, *, separate: bool = False) -> Figure:
    """Plot all eigenvalues on common axes or in separate panels.

    Row `i` of `values` contains the eigenvalues at `x[i]` in ascending
    order, as returned by `np.linalg.eigvalsh`. Use `separate=True` to
    give each eigenvalue its own vertical scale.
    """
    dim = values.shape[1]
    labels = [rf"$\lambda_{{{k}}}(A + xB)$" for k in range(1, dim + 1)]
    if separate:
        cols = min(3, dim)
        rows = ceil(dim / cols)
        fig, axes = plt.subplots(
            rows, cols, figsize=(5.9 * cols / 3, 1.5 * rows), squeeze=False, layout="constrained"
        )
        for ax, y, label in zip(axes.flat, values.T, labels):
            ax.plot(x, y)
            ax.set_title(label)
        for ax in axes.flat[dim:]:
            ax.set_visible(False)
    else:
        fig, ax = plt.subplots(figsize=(3.8, 3), layout="constrained")
        colors = plt.colormaps["berlin"](np.linspace(0, 1, dim + 2)[1:-1])
        widths = np.linspace(1.5, 2.5, dim)
        for y, label, color, width in zip(values.T, labels, colors, widths, strict=True):
            ax.plot(x, y, label=label, linewidth=width, color=color)
        ax.grid()
        ax.legend()
    return fig
