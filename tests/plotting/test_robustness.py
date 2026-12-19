"""The HIGGS sensitivity plots give each fitted model equal weight.

Small histograms with known counts let us check the probabilities and
the placement of each curve in the figure independently.
"""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from paper.plotting import plot_higgs_deviation_shell_grid
from paper.plotting.robustness import _mean_higgs_deviation_shells
from tests.plotting import legend_labels

# Forming shells and giving each run equal weight


def test_mean_higgs_deviation_shells_aggregates_disjoint_shells():
    rows = [_histogram(counts, magnitude=i) for i, counts in enumerate(np.eye(4, dtype=int))]

    noise_level, shells = _mean_higgs_deviation_shells(pd.DataFrame(rows), shell_count=2)

    assert noise_level == 0.5
    np.testing.assert_allclose(
        shells.sort_index(level="shell_index"),
        [[0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5]],
    )


def test_mean_higgs_deviation_shells_weights_runs_equally():
    rows = [_histogram((8, 2), seed=0), _histogram((0, 100), seed=1)]

    _, shells = _mean_higgs_deviation_shells(pd.DataFrame(rows), shell_count=1)
    probabilities = shells.iloc[0].to_numpy()

    # The two seeds contribute equally despite having 10 and 100 observations.
    np.testing.assert_allclose(probabilities, [0.4, 0.6])


def test_mean_higgs_deviation_shells_rejects_mixed_noise_and_bad_shell_count():
    with pytest.raises(ValueError, match="one noise_level"):
        _mean_higgs_deviation_shells(
            _higgs_deviation_results(noise_levels=(0.25, 0.5)), shell_count=4
        )
    with pytest.raises(ValueError, match="divisor"):
        _mean_higgs_deviation_shells(_higgs_deviation_results(), shell_count=3)


# Empty cells, vertical scales and the complete grid


def test_empty_shell_has_no_density_curve():
    results = _higgs_deviation_results()
    results.loc[results.magnitude_bin_index == 0, "zero_bound_count"] = results.total_count
    fig = plot_higgs_deviation_shell_grid(results, shell_count=4)
    assert not fig.axes[0].collections
    assert np.isfinite(fig.axes[0].get_ylim()).all()


def test_higgs_deviation_shells_preserve_probabilities_and_cell_limits():
    rows = [
        _histogram((9, 1), feature=(0, "sharp"), magnitude=0),
        _histogram((1, 1), feature=(0, "sharp"), magnitude=1),
        _histogram((1, 1), feature=(1, "flat"), magnitude=0),
        _histogram((1, 1), feature=(1, "flat"), magnitude=1),
    ]

    results = pd.DataFrame(rows)
    _, shells = _mean_higgs_deviation_shells(results, shell_count=2)
    probabilities = shells.droplevel("dim")
    np.testing.assert_allclose(probabilities.loc[(0, 0)], [0.9, 0.1])
    np.testing.assert_allclose(probabilities.loc[(0, 1)], [0.5, 0.5])

    fig = plot_higgs_deviation_shell_grid(results, shell_count=2)
    sharp_first, sharp_second, flat_first, flat_second = fig.axes
    assert sharp_first.get_ylim()[1] == pytest.approx(0.9 / 0.85)
    assert sharp_second.get_ylim()[1] == pytest.approx(0.5 / 0.85)
    assert flat_first.get_ylim()[1] == pytest.approx(0.5 / 0.85)
    assert flat_second.get_ylim()[1] == pytest.approx(0.5 / 0.85)


def test_plot_higgs_deviation_shell_grid_uses_disjoint_ranges_and_feature_order():
    fig = plot_higgs_deviation_shell_grid(_higgs_deviation_results(), shell_count=4)
    ax = fig.axes[0]

    assert len(fig.subfigs) == 2
    assert len(fig.axes) == 8
    assert [fig.axes[index].get_title() for index in (0, 4)] == [
        "lepton pT",
        "lepton η",
    ]
    assert ax.get_xlim() == pytest.approx((0, 1))
    assert fig.get_supxlabel() == "Deviation ratio  |Δf| / (|δ| ‖Aⱼ‖₂)"
    assert [subfigure.get_supylabel() for subfigure in fig.subfigs] == [
        "Perturbation-magnitude shell",
        "Perturbation-magnitude shell",
    ]
    assert [axis.get_ylabel() for axis in fig.axes[:4]] == [
        "|δ| ∈ [0, 0.125)",
        "|δ| ∈ [0.125, 0.25)",
        "|δ| ∈ [0.25, 0.375)",
        "|δ| ∈ [0.375, 0.5]",
    ]
    assert legend_labels(fig) == ["3", "7"]
    assert fig.legends[0].get_title().get_text() == "Matrix dimension"
    assert fig.get_figwidth() == pytest.approx(24 / 25.4)
    assert fig.get_figheight() == pytest.approx(224 / 25.4)
    assert ax.get_box_aspect() == pytest.approx(18 / 24)
    assert fig.axes[0].yaxis.label.get_fontsize() == 8
    np.testing.assert_allclose(
        ax.lines[0].get_ydata(),
        [0.1, 0.2, 0.3, 0.4, 0.4],
    )
    np.testing.assert_allclose(
        ax.lines[1].get_ydata(),
        [0.4, 0.1, 0.2, 0.3, 0.3],
    )


# Example histograms


def _higgs_deviation_results(*, noise_levels=(0.5,)) -> pd.DataFrame:
    """Shift the counts between bins so each matrix dimension has a distinct curve."""
    features = [(0, "lepton pT"), (1, "lepton η")]
    rows = []
    for noise, (shift, dim), seed, feature, magnitude in product(
        noise_levels, enumerate((3, 7)), range(2), features, range(4)
    ):
        counts = np.roll(np.arange(1, 5), shift) * (magnitude + 1)
        row = _histogram(counts, feature=feature, magnitude=magnitude, seed=seed)
        # Add one event with zero bound to each cell.
        row.update(
            dim=dim, noise_level=noise, total_count=row["total_count"] + 1, zero_bound_count=1
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _histogram(counts, *, feature=(0, "lepton pT"), magnitude=0, seed=0):
    """Return the counts for one feature and one range of perturbations, with all ratios defined."""
    index, name = feature
    return dict(
        dim=3,
        data_seed=0,
        init_seed=seed,
        noise_level=0.5,
        feature_index=index,
        feature_name=name,
        magnitude_bin_index=magnitude,
        ratio_counts=counts,
        total_count=sum(counts),
        zero_bound_count=0,
    )
