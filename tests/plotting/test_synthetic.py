"""Synthetic learning curves must distinguish the target family, model and training noise level."""

import pandas as pd
import pytest

from paper.plotting import (
    plot_general_scaling,
    plot_monotone_scaling,
)

# Allowed target families and model pairs


@pytest.mark.parametrize(
    ("plotter", "target_kind"),
    [
        (plot_general_scaling, "monotone"),
        (plot_monotone_scaling, "general"),
    ],
)
def test_scaling_plots_reject_the_wrong_target_kind(plotter, target_kind):
    summary = _summary(targets=(target_kind,), models=("symmetric",))

    with pytest.raises(ValueError, match="expected target_kind"):
        plotter(summary)


def test_monotone_scaling_requires_the_intended_model_pair():
    summary = _summary(models=("symmetric", "triangular-gram", "extra"), dims=(3,))

    with pytest.raises(ValueError, match="unknown spectral models"):
        plot_monotone_scaling(summary)


def test_monotone_scaling_rejects_mixed_target_families():
    summary = _summary(targets=("monotone", "monotone-both"), budgets=(32,))

    with pytest.raises(ValueError, match="expected target_kind"):
        plot_monotone_scaling(summary)


# Separate model curves within each panel and separate panels by noise level


@pytest.mark.parametrize("target_kind", ["general", "monotone", "monotone-both"])
def test_scaling_plots_compare_symmetric_and_gram_without_merging_curves(target_kind):
    variants = {
        "symmetric": ("Unconstrained", "-"),
    }
    if target_kind != "general":
        variants["triangular-gram"] = ("Triangular Gram", "--")
    summary = _summary(
        targets=(target_kind,), models=tuple(variants), complexities=(5, 10), dims=(3, 5)
    )
    plotter = plot_general_scaling if target_kind == "general" else plot_monotone_scaling
    fig = plotter(summary)
    axes = [ax for ax in fig.axes if ax.get_visible()]
    assert len(axes) == 4
    assert {ax.get_title() for ax in axes} == {
        "complexity=5, dim=3",
        "complexity=5, dim=5",
        "complexity=10, dim=3",
        "complexity=10, dim=5",
    }
    for ax in axes:
        lines = {line.get_label(): line for line in ax.lines}
        assert {label: line.get_linestyle() for label, line in lines.items()} == dict(
            variants.values()
        )
        for index, (label, _) in enumerate(variants.values()):
            assert lines[label].get_xdata().tolist() == [32, 64]
            assert lines[label].get_ydata().tolist() == [(index + 1) / 32, (index + 1) / 64]
    assert len(fig.legends) == 1
    assert all(ax.get_legend() is None for ax in axes)
    assert all(ax.get_xlabel() == "training-sample budget" for ax in axes)


@pytest.mark.parametrize(
    ("plotter", "target_kind", "models", "expected_axes"),
    [
        (
            plot_monotone_scaling,
            "monotone",
            ("symmetric", "triangular-gram"),
            4,
        ),
        (
            plot_monotone_scaling,
            "monotone-both",
            ("symmetric", "triangular-gram"),
            4,
        ),
        (plot_general_scaling, "general", ("symmetric",), 4),
    ],
)
def test_scaling_plots_separate_noise_levels(plotter, target_kind, models, expected_axes):
    summary = _summary(
        targets=(target_kind,),
        models=models,
        complexities=(5, 10),
        dims=(3, 5),
        noise_levels=(0.0, 0.1, 0.2),
    )

    fig = plotter(summary)
    assert [subfigure.get_suptitle() for subfigure in fig.subfigs] == [
        "Noiseless training (σ = 0)",
        "Noisy training (σ = 0.1)",
        "Noisy training (σ = 0.2)",
    ]
    for subfigure in fig.subfigs:
        axes = [ax for ax in subfigure.axes if ax.get_visible()]
        assert len(axes) == expected_axes
        assert len(subfigure.legends) == 1
        assert all(ax.get_legend() is None for ax in axes)


def _summary(
    *,
    targets=("monotone",),
    models=("symmetric", "triangular-gram"),
    complexities=(5,),
    dims=(5,),
    budgets=(32, 64),
    noise_levels=(0.0,),
):
    """Give each model a distinct curve so that combining the models would change the plot."""
    grid = pd.MultiIndex.from_product(
        [targets, noise_levels, complexities, dims, models, budgets],
        names=["target_kind", "noise_std", "complexity", "dim", "model", "train_size"],
    ).to_frame(index=False)
    scale = grid.model.map({model: index for index, model in enumerate(models, 1)})
    return grid.assign(
        n=4,
        median_test_rmse=scale / grid.train_size,
        q25_test_rmse=0.8 * scale / grid.train_size,
        q75_test_rmse=1.2 * scale / grid.train_size,
    )
