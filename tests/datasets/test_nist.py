"""The solar power tests cover whole-day sampling, feature scaling and sensor quality filters."""

from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from paper.datasets.nist import prepare as nist
from paper.datasets.nist import prepare_split, prepare_task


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
    torch.testing.assert_close(task.features, other.features)
    torch.testing.assert_close(task.targets, other.targets)


def test_ground_measurements(tmp_path, monkeypatch):
    monkeypatch.setattr(nist, "ARCHIVES", {2018: 1})
    times = _write_ground_archive(tmp_path)
    nist.prepare(tmp_path)
    path = tmp_path / "ground.parquet"
    assert pq.read_metadata(path).row_group(0).column(0).compression == "ZSTD"
    data = pd.read_parquet(path)
    assert data.timestamp.tolist() == times[:20].tolist()
    assert data.module_c.iloc[0] == 30
    np.testing.assert_allclose(data.dc_kw, 135.5)


def _write_ground_archive(tmp_path):
    # Two observations per day, with additional bad minutes on the last day.
    dates = pd.date_range("2018-01-01 11:00", periods=10, tz="-05:00")
    times = dates.union(dates + pd.Timedelta(minutes=1))
    times = times.append(pd.date_range(times[-1], periods=7, freq="min")[1:])
    raw = pd.DataFrame(
        {
            "TIMESTAMP": times,
            "AmbTemp_C_Avg": times.day,
            "WindSpeedAve_ms": 1.5,
            "WindValid_Avg": -1,
            "RefCell1_Wm2_Avg": 500,
            "InvPDC_kW_Avg": 135.5,
            "InvOpStatus_Avg": 5,
            "InvMainFault_Max": 0,
            **{name: 30 for name in nist.BACKSHEET},
            "RTD_C_Avg_10": 80,
        }
    )
    raw.loc[0, nist.BACKSHEET[:4]] = [-173, 7999, 35, 36]
    raw.loc[20, "WindValid_Avg"] = 0
    raw.loc[21, "InvOpStatus_Avg"] = 12
    raw.loc[22, "RefCell1_Wm2_Avg"] = 2
    raw.loc[23, "InvPDC_kW_Avg"] = -999
    raw.loc[24, "InvMainFault_Max"] = 8
    raw.loc[25, nist.BACKSHEET[:5]] = 7999

    (tmp_path / "raw").mkdir()
    with ZipFile(tmp_path / "raw/onemin-Ground-2018.zip", "w") as archive:
        archive.writestr("2018/01/ground.csv", raw.iloc[::-1].to_csv(index=False))
    return times
