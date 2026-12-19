"""The target gallery should show the functions sampled during training."""

import numpy as np

from paper.datasets.synthetic import TargetSpec, make_target
from paper.experiments import univariate
from paper.plotting import plot_target_gallery


def test_gallery_curves_reproduce_the_targets_at_each_complexity():
    specs = univariate.PROFILES["full"].targets("monotone", seed=7)
    fig = plot_target_gallery(specs)
    for ax, spec in zip(fig.axes, specs):
        (line,) = ax.lines
        np.testing.assert_array_equal(
            line.get_ydata(), make_target(spec)(line.get_xdata()[:, None])
        )


def test_plot_target_gallery_draws_contours():
    specs = [
        TargetSpec(kind="general", complexity=5, seed=0, input_dim=2),
        TargetSpec(kind="monotone", complexity=5, seed=0, input_dim=2),
        TargetSpec(kind="monotone-both", complexity=5, seed=0, input_dim=2),
    ]

    fig = plot_target_gallery(specs, resolution=20)
    axes = [ax for ax in fig.axes if ax.get_title()]

    assert [ax.get_title() for ax in axes] == [
        "general, complexity=5, seed=0",
        "monotone, complexity=5, seed=0",
        "monotone-both, complexity=5, seed=0",
    ]
    assert all(ax.collections for ax in axes)
    assert all(ax.get_xlabel() == "$x_1$" for ax in axes)
    assert all(ax.get_ylabel() == "$x_2$" for ax in axes)
