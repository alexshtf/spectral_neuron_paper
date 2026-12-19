"""Learning rate selection must resolve ties consistently and exclude rates with failed fits."""

import numpy as np
import pandas as pd
import pytest

from paper.experiments import select_learning_rates


def test_learning_rate_selection_uses_median_validation_score_and_lower_ties():
    tuning = pd.DataFrame(
        {
            "curve": ["a"] * 4,
            "lr": [0.1, 0.1, 0.01, 0.01],
            "validation": [0.0, 2.0, 1.0, 1.0],
        }
    )

    selected = select_learning_rates(
        tuning,
        curve_columns=["curve"],
        validation_metric="validation",
    )

    assert selected.to_dict("records") == [
        {"curve": "a", "selected_lr": 0.01, "median_validation": 1.0}
    ]


def test_learning_rate_is_rejected_if_any_validation_trial_is_nonfinite():
    tuning = pd.DataFrame(
        {
            "curve": ["a"] * 4,
            "lr": [0.01, 0.01, 0.1, 0.1],
            "validation": [0.1, np.nan, 1.0, 1.0],
        }
    )

    with pytest.warns(RuntimeWarning, match="nonfinite"):
        selected = select_learning_rates(
            tuning,
            curve_columns=["curve"],
            validation_metric="validation",
        )

    assert selected["selected_lr"].tolist() == [0.1]
