import pandas as pd
import pytest

from paper.plotting import (
    plot_general_scaling,
    plot_monotone_scaling,
)


def _row(
    *,
    complexity: int,
    dim: int,
    model: str,
    train_size: int,
    target_kind: str = "monotone",
    noise_std: float = 0.0,
) -> dict:
    return {
        "spectral_model": {"unconstrained": "symmetric", "monotone": "triangular-gram"}.get(model, model),
        "target_kind": target_kind,
        "complexity": complexity,
        "noise_std": noise_std,
        "model": model,
        "dim": dim,
        "train_size": train_size,
        "median_test_rmse": 1.0 / train_size,
        "q25_test_rmse": 0.8 / train_size,
        "q75_test_rmse": 1.2 / train_size,
    }


@pytest.mark.parametrize("target_kind", ["general", "monotone", "monotone-both"])
def test_scaling_plots_compare_symmetric_and_gram_without_merging_curves(target_kind):
    variants = {
        "symmetric": ("Symmetric", "-"),
    }
    if target_kind != "general":
        variants["triangular-gram"] = ("PSD Gram", "--")
    summary = pd.DataFrame([
        _row(complexity=complexity, dim=dim,
             model="monotone" if "triangular-gram" in variant else "unconstrained",
             train_size=budget, target_kind=target_kind)
        | {"spectral_model": variant, "median_test_rmse": (index + 1) / budget}
        for complexity in (5, 10)
        for dim in (3, 5)
        for index, variant in enumerate(variants)
        for budget in (32, 64)
    ])
    plotter = plot_general_scaling if target_kind == "general" else plot_monotone_scaling
    fig = plotter(summary)
    axes = [ax for ax in fig.axes if ax.get_visible()]
    assert len(axes) == 4
    assert {ax.get_title() for ax in axes} == {
        "complexity=5, dim=3", "complexity=5, dim=5",
        "complexity=10, dim=3", "complexity=10, dim=5",
    }
    for ax in axes:
        lines = {line.get_label(): line for line in ax.lines}
        assert {label: line.get_linestyle() for label, line in lines.items()} == dict(variants.values())
        for index, (label, _) in enumerate(variants.values()):
            assert lines[label].get_xdata().tolist() == [32, 64]
            assert lines[label].get_ydata().tolist() == [(index + 1) / 32, (index + 1) / 64]
    assert len(fig.legends) == 1
    assert all(ax.get_legend() is None for ax in axes)
    assert all(ax.get_xlabel() == "training-sample budget" for ax in axes)


@pytest.mark.parametrize(
    ("plotter", "target_kind"),
    [
        (plot_general_scaling, "monotone"),
        (plot_monotone_scaling, "general"),
    ],
)
def test_scaling_plots_reject_the_wrong_target_kind(plotter, target_kind):
    summary = pd.DataFrame(
        [
            _row(
                complexity=5,
                dim=5,
                model="unconstrained",
                train_size=train_size,
                target_kind=target_kind,
            )
            for train_size in (32, 64)
        ]
    )

    with pytest.raises(ValueError, match="expected target_kind"):
        plotter(summary)


def test_monotone_scaling_requires_the_intended_model_pair():
    summary = pd.DataFrame(
        [
            _row(
                complexity=5,
                model=model,
                dim=3,
                train_size=train_size,
                target_kind="monotone",
            )
            for model in ("unconstrained", "monotone", "extra")
            for train_size in (32, 64)
        ]
    )

    with pytest.raises(ValueError, match="unknown spectral models"):
        plot_monotone_scaling(summary)


def test_monotone_scaling_rejects_mixed_target_families():
    summary = pd.DataFrame(
        [
            _row(
                complexity=5, dim=5, model=model, train_size=32,
                target_kind=target_kind,
            )
            for target_kind in ("monotone", "monotone-both")
            for model in ("unconstrained", "monotone")
        ]
    )

    with pytest.raises(ValueError, match="expected target_kind"):
        plot_monotone_scaling(summary)


@pytest.mark.parametrize(
    ("plotter", "target_kind", "models", "expected_axes"),
    [
        (
            plot_monotone_scaling,
            "monotone",
            ("unconstrained", "monotone"),
            4,
        ),
        (
            plot_monotone_scaling,
            "monotone-both",
            ("unconstrained", "monotone"),
            4,
        ),
        (plot_general_scaling, "general", ("unconstrained",), 4),
    ],
)
def test_scaling_plots_separate_noise_levels(
    plotter, target_kind, models, expected_axes
):
    summary = pd.DataFrame(
        [
            _row(
                complexity=complexity,
                dim=dim,
                model=model,
                train_size=train_size,
                target_kind=target_kind,
                noise_std=noise_std,
            )
            for noise_std in (0.0, 0.1, 0.2)
            for complexity in (5, 10)
            for dim in (3, 5)
            for model in models
            for train_size in (32, 64)
        ]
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
