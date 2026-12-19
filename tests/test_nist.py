from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch

from paper import nist_ground
from paper.experiments import nist, sample_efficiency
from paper.nist_data import RATED_DC_KW, prepare_split, prepare_task
from paper.training import REGRESSION_OBJECTIVE


def test_ground_measurements(tmp_path, monkeypatch):
    # Two observations per day, with additional bad minutes on the last day.
    dates = pd.date_range("2018-01-01 11:00", periods=10, tz="-05:00")
    times = dates.union(dates + pd.Timedelta(minutes=1))
    times = times.append(pd.date_range(times[-1], periods=7, freq="min")[1:])
    raw = pd.DataFrame({
        "TIMESTAMP": times,
        "AmbTemp_C_Avg": times.day,
        "WindSpeedAve_ms": 1.5,
        "WindValid_Avg": -1,
        "RefCell1_Wm2_Avg": 500,
        "InvPDC_kW_Avg": 135.5,
        "InvOpStatus_Avg": 5,
        "InvMainFault_Max": 0,
        **{name: 30 for name in nist_ground.BACKSHEET},
        "RTD_C_Avg_10": 80,
    })
    raw.loc[0, nist_ground.BACKSHEET[:4]] = [-173, 7999, 35, 36]
    raw.loc[20, "WindValid_Avg"] = 0
    raw.loc[21, "InvOpStatus_Avg"] = 12
    raw.loc[22, "RefCell1_Wm2_Avg"] = 2
    raw.loc[23, "InvPDC_kW_Avg"] = -999
    raw.loc[24, "InvMainFault_Max"] = 8
    raw.loc[25, nist_ground.BACKSHEET[:5]] = 7999

    monkeypatch.setattr(nist_ground, "ARCHIVES", {2018: 1})
    (tmp_path / "raw").mkdir()
    with ZipFile(tmp_path / "raw/onemin-Ground-2018.zip", "w") as archive:
        archive.writestr("2018/01/ground.csv", raw.iloc[::-1].to_csv(index=False))
    nist_ground.prepare(tmp_path)
    path = tmp_path / "ground.parquet"
    assert pq.read_metadata(path).row_group(0).column(0).compression == "ZSTD"
    data = pd.read_parquet(path)
    assert data.timestamp.tolist() == times[:20].tolist()
    assert data.module_c.iloc[0] == 30
    np.testing.assert_allclose(data.dc_kw, 135.5)


@pytest.fixture
def power_data(tmp_path):
    # Unequal day lengths, including observations past midnight in UTC.
    dates = pd.date_range("2018-01-01 11:00", periods=10, tz="-05:00")
    times = dates.union(dates + pd.Timedelta(hours=9)).delete(1)
    data = pd.DataFrame({
        "timestamp": times,
        "ambient_c": times.day,
        "wind_m_s": 1.5,
        "irradiance_w_m2": 100 * times.day,
        "module_c": 20 + times.day,
        "dc_kw": times.day * RATED_DC_KW / 10,
    })
    path = tmp_path / "power.parquet"
    data.iloc[::-1].to_parquet(path, index=False)
    return path, data


def test_whole_days_and_training_only_scaling(power_data, tmp_path):
    path, data = power_data
    split = prepare_split(path, tmp_path)
    assert split.pool_size == 8
    assert str(split.first_validation_date) == "2018-01-09"
    assert str(split.first_test_date) == "2018-01-10"
    selected = split.training_days(4, seed=1)
    np.testing.assert_array_equal(selected, split.training_days(8, seed=1)[:4])

    args = dict(days=4, seed=1, batch_size=3)
    task, val, test = prepare_task(split, **args, evaluation=True)
    other, _, held_out = prepare_task(split, **args, evaluation=False)
    assert held_out is None
    days = data.timestamp.dt.day
    train = days[days.isin(selected + 1)]
    np.testing.assert_allclose(task.targets.sort().values, train / 10)
    np.testing.assert_allclose(val.targets, [0.9, 0.9])
    np.testing.assert_allclose(test.targets, [1, 1])
    for holdout, day in [(val, 9), (test, 10)]:
        z = (day - train.mean()) / train.std(ddof=0)
        np.testing.assert_allclose(holdout.features[0], [z, 0, z, -z], rtol=1e-6)

    # Two epochs per check, including the partial final batch. Consuming the
    # bounded stream must not advance the optimizer past the last check.
    def train_epochs(data):
        seen = []
        model = torch.nn.Sequential(torch.nn.Linear(4, 1), torch.nn.Flatten(start_dim=0))
        model.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
        checks = sample_efficiency.training_checks(
            data,
            model,
            lr=0.01,
            objective=REGRESSION_OBJECTIVE,
            epochs_per_check=2,
            max_checks=2,
        )
        assert not seen
        assert [event["step"] for event in checks] == [2, 4]
        return torch.cat(seen).reshape(4, len(train), 4)

    epochs = train_epochs(task)
    torch.testing.assert_close(epochs, train_epochs(other))
    for x in epochs:
        torch.testing.assert_close(x.sort(dim=0).values, task.features.sort(dim=0).values)


def test_nist_tuning_and_paired_evaluation(power_data):
    path, _ = power_data
    profile = nist.PROFILES["sanity"]
    results = nist.run_profile(profile, data=path)
    assert results.loc[results.phase == "tuning", "test_rmse"].isna().all()
    fits = sample_efficiency.select_evaluations(results, nist.EXPERIMENT, profile)
    assert np.isfinite(fits.test_rmse).all()
    assert (fits.best_epoch <= fits.epochs_trained).all()
    pairs = fits.groupby(["train_days", "data_seed", "init_seed"])
    assert pairs.model.nunique().tolist() == [3, 3]
    assert set(fits.model) == {"symmetric", "triangular-gram", "smm"}
    assert pairs.train_rows.nunique().eq(1).all()
    counts = fits.groupby("model").num_parameters.first()
    assert counts["symmetric"] == counts["triangular-gram"] == counts["smm"] - 1
    assert fits.loc[fits.train_days == 8, "train_rows"].eq(15).all()

    with pytest.raises(ValueError, match="evaluation fits"):
        sample_efficiency.select_evaluations(results.iloc[:-1], nist.EXPERIMENT, profile)
