"""Reusing the spectral fits must reproduce the results of training all three rainfall models."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from paper.experiments import rainfall, sample_efficiency


def test_rainfall_tuning_and_paired_evaluation(rainfall_data):
    path, _ = rainfall_data
    profile = replace(rainfall.PROFILES["sanity"], lrs=(0.003, 0.03))
    raw = rainfall.run_profile(profile, data=path)

    tuning = raw[raw.phase == "tuning"]
    evaluation = sample_efficiency.select_evaluations(raw, rainfall.EXPERIMENT, profile)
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

    raw.loc[raw.phase == "evaluation", "lr"] = 0.5
    with pytest.raises(ValueError, match="learning rates"):
        sample_efficiency.select_evaluations(raw, rainfall.EXPERIMENT, profile)


def test_rainfall_reuse_trains_only_smm(rainfall_data, tmp_path, monkeypatch):
    path, _ = rainfall_data
    profile = rainfall.PROFILES["sanity"]
    fresh = rainfall.run_profile(profile, data=path)
    source = tmp_path / "spectral.csv.zst"
    saved = fresh[fresh.model != "smm"].rename(columns={"model": "spectral_model"})
    saved.to_csv(source, index=False)

    def unexpected_spectral_fit(*args, **kwargs):
        pytest.fail("The previous run already contains both spectral models")

    monkeypatch.setattr(sample_efficiency, "SpectralNeuron", unexpected_spectral_fit)
    combined = rainfall.run_profile(profile, data=path, reuse_spectral=source)
    keys = ["phase", "model", "train_stations"]
    pd.testing.assert_frame_equal(
        fresh.sort_values(keys, ignore_index=True),
        combined.sort_values(keys, ignore_index=True),
        check_exact=True,
    )

    saved.iloc[:-1].to_csv(source, index=False)
    with pytest.raises(ValueError, match="evaluation fits"):
        rainfall.run_profile(profile, data=path, reuse_spectral=source)

    saved.assign(split_seed=0).to_csv(source, index=False)
    with pytest.raises(ValueError, match="split seed"):
        rainfall.run_profile(profile, data=path, reuse_spectral=source)
