"""Comparisons across identical training samples and initializations."""

import pandas as pd

from paper.plotting import paired_scores, plot_differences


def test_plot_aggregates_differences_after_pairing_the_fits():
    # The paired differences are 4, −2 and 4, but the difference of medians is −2.
    scores = pd.DataFrame(
        {"symmetric": [1, 8, 10], "triangular-gram": [5, 6, 14], "smm": [1, 1, 1]}
    )
    fits = (
        scores.rename_axis("data_seed")
        .reset_index()
        .melt(id_vars="data_seed", var_name="model", value_name="rmse")
        .assign(dim=3, train_days=8, init_seed=0)
        .sample(frac=1, random_state=0)
    )

    paired = paired_scores(fits, "train_days", "rmse")
    differences = paired["Triangular Gram"] - paired["Unconstrained"]
    fig = plot_differences(fits, "train_days", differences.to_frame("RMSE change"), "Solar power")

    curve = fig.axes[0].lines[-1]
    assert curve.get_xdata().tolist() == [8]
    assert curve.get_ydata().tolist() == [4]
