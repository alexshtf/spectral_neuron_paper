"""HIGGS plots must report the actual network sizes matched to each spectral neuron."""

from itertools import product

import pandas as pd
import pytest

from paper.plotting import (
    plot_higgs_models_by_dimension,
    plot_higgs_spectral_dimensions,
)
from paper.plotting._common import matched_curves
from paper.plotting.higgs import _HIGGS_MODEL_STYLES, _higgs_capacity_title
from tests.plotting import legend_labels

# Recorded widths and placement of the linear baseline


def test_capacity_title_uses_recorded_summary_metadata():
    summary = _higgs_summary()
    summary.loc[
        (summary["model"] == "mlp-1") & (summary["dim"] == 3),
        ["width", "num_parameters"],
    ] = (7, 211)

    assert _higgs_capacity_title(summary, 3) == (
        "dim=3 · Spectral 174p\nMLP 1×7 (211p) · 2×5 (181p)\nMLP 3×4 (161p)"
    )


def test_matched_model_curves_replicate_only_the_linear_baseline():
    faceted, _ = matched_curves(_higgs_summary(), _HIGGS_MODEL_STYLES)

    linears = faceted.loc[faceted["model"] == "linear"]
    assert set(linears["dimension"]) == {3, 5}
    assert len(linears) == 4
    assert len(faceted) == 20


# Single-axis spectral curves and the matched model grid


def test_plot_higgs_spectral_dimensions_supports_brier_and_zoom():
    xlim = (2**14, 2**18)
    fig = plot_higgs_spectral_dimensions(_higgs_summary(), metric="brier", xlim=xlim)

    assert len(fig.axes) == 1
    assert legend_labels(fig) == ["3", "5"]
    assert fig.legends[0].get_title().get_text() == "dimension"
    assert fig.axes[0].get_ylabel() == "test Brier score ↓"
    assert fig.axes[0].get_xlim() == pytest.approx(xlim)
    assert fig.get_suptitle() == ("HIGGS test Brier score: spectral neurons across dimensions")


def test_plot_higgs_spectral_dimensions_scales_style_sequence():
    dimensions = [3, 5, 7, 9, 11]
    base = _higgs_summary().loc[lambda df: (df["model"] == "spectral") & (df["dim"] == 3)]
    summary = pd.concat(
        (base.assign(dim=dim) for dim in dimensions),
        ignore_index=True,
    )

    fig = plot_higgs_spectral_dimensions(summary)

    assert legend_labels(fig) == list(map(str, dimensions))


def test_plot_higgs_models_preserves_facets_capacity_and_styles():
    fig = plot_higgs_models_by_dimension(_higgs_summary(), metric="brier")

    assert [ax.get_title() for ax in fig.axes] == [
        "dim=3 · Spectral 174p\nMLP 1×6 (181p) · 2×5 (181p)\nMLP 3×4 (161p)",
        "dim=5 · Spectral 435p\nMLP 1×14 (421p) · 2×10 (411p)\nMLP 3×9 (451p)",
    ]
    assert legend_labels(fig) == [
        "Linear",
        "Spectral",
        "MLP-1",
        "MLP-2",
        "MLP-3",
    ]
    assert all(ax.get_xscale() == "log" for ax in fig.axes)
    assert fig.axes[0].get_ylabel() == "test Brier score ↓"
    assert fig.get_suptitle() == "HIGGS test Brier score: matched model families"


# Example summary


def _higgs_summary() -> pd.DataFrame:
    # Family, reference dimension, hidden width, actual parameter count.
    capacities = [
        ("linear", 0, 0, 29),
        ("spectral", 3, 0, 174),
        ("mlp-1", 3, 6, 181),
        ("mlp-2", 3, 5, 181),
        ("mlp-3", 3, 4, 161),
        ("spectral", 5, 0, 435),
        ("mlp-1", 5, 14, 421),
        ("mlp-2", 5, 10, 411),
        ("mlp-3", 5, 9, 451),
    ]
    rows = []
    for size, (model, dim, width, parameters) in product((2**14, 2**18), capacities):
        if model == "linear":
            logloss = 0.6 - size / 10**7
            brier = 0.2 - size / 10**8
        else:
            logloss = 0.5 + dim / 100 - size / 10**8
            brier = 0.15 + dim / 1000 - size / 10**9
        rows.append(
            dict(
                train_size=size,
                model=model,
                dim=dim,
                width=width,
                num_parameters=parameters,
                median_test_logloss=logloss,
                q25_test_logloss=logloss - 0.01,
                q75_test_logloss=logloss + 0.01,
                median_test_brier=brier,
                q25_test_brier=brier - 0.01,
                q75_test_brier=brier + 0.01,
                n=3,
            )
        )
    return pd.DataFrame(rows)
