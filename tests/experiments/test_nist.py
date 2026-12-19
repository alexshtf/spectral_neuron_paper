"""The NIST models must use equal numbers of observations for the same sample of days."""

import numpy as np
import pytest

from paper.experiments import nist


def test_nist_tuning_and_paired_evaluation(power_data):
    path, _ = power_data
    profile = nist.PROFILES["sanity"]
    results = nist.run_profile(profile, data=path)

    assert results.loc[results.phase == "tuning", "test_rmse"].isna().all()
    fits = nist.select_evaluations(results, profile)
    assert np.isfinite(fits.test_rmse).all()
    assert (fits.best_epoch <= fits.epochs_trained).all()

    pairs = fits.groupby(["train_days", "data_seed", "init_seed"])
    assert pairs.model.nunique().tolist() == [3, 3]
    assert set(fits.model) == {"symmetric", "triangular-gram", "smm"}
    assert pairs.train_rows.nunique().eq(1).all()
    # One training day has only one observation.
    assert fits.loc[fits.train_days == 8, "train_rows"].eq(15).all()

    counts = fits.groupby("model").num_parameters.first()
    assert counts["symmetric"] == counts["triangular-gram"] == counts["smm"] - 1

    with pytest.raises(ValueError, match="evaluation fits"):
        nist.select_evaluations(results.iloc[:-1], profile)

    mixed = results.copy()
    mixed.loc[0, "first_test_date"] = mixed.loc[0, "first_validation_date"]
    with pytest.raises(ValueError, match="test periods"):
        nist.select_evaluations(mixed, profile)
