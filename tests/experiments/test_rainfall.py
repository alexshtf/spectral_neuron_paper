"""The three rainfall models share station samples and use validation alone to select rates."""

from dataclasses import replace

import numpy as np
import pytest

from paper.experiments import rainfall


def test_rainfall_tuning_and_paired_evaluation(rainfall_data):
    path, _ = rainfall_data
    profile = replace(rainfall.PROFILES["sanity"], lrs=(0.003, 0.03))
    raw = rainfall.run_profile(profile, data=path)

    tuning = raw[raw.phase == "tuning"]
    evaluation = rainfall.select_evaluations(raw, profile)
    assert tuning.test_logloss.isna().all()
    assert len(evaluation) == 6
    assert np.isfinite(evaluation[["test_logloss", "test_brier"]]).all().all()
    for row in evaluation.itertuples():
        candidates = tuning[
            (tuning.train_stations == row.train_stations) & (tuning.model == row.model)
        ]
        assert row.lr == candidates.loc[candidates.val_logloss.idxmin(), "lr"]

    pairs = evaluation.groupby(["train_stations", "data_seed", "init_seed"])
    assert pairs.model.nunique().tolist() == [3, 3]
    assert pairs.train_rows.nunique().eq(1).all()

    monotone = evaluation[evaluation.n_monotone == 2]
    assert set(monotone.model) == {"triangular-gram", "smm"}
    rates = monotone[["duration_violation_rate", "threshold_violation_rate"]]
    assert (rates == 0).all().all()

    with pytest.raises(ValueError, match="split seed"):
        rainfall.select_evaluations(raw.assign(split_seed=0), profile)

    raw.loc[raw.phase == "evaluation", "lr"] = 0.5
    with pytest.raises(ValueError, match="learning rates"):
        rainfall.select_evaluations(raw, profile)
