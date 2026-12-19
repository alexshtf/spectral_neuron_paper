"""Small Parquet inputs shared by the dataset and experiment tests."""

import numpy as np
import pandas as pd
import pytest

from paper.datasets.nist import RATED_DC_KW


@pytest.fixture
def power_data(tmp_path):
    # Unequal day lengths, including observations past midnight in UTC.
    dates = pd.date_range("2018-01-01 11:00", periods=10, tz="-05:00")
    times = dates.union(dates + pd.Timedelta(hours=9)).delete(1)
    data = pd.DataFrame(
        {
            "timestamp": times,
            "ambient_c": times.day,
            "wind_m_s": 1.5,
            "irradiance_w_m2": 100 * times.day,
            "module_c": 20 + times.day,
            "dc_kw": times.day * RATED_DC_KW / 10,
        }
    )
    path = tmp_path / "power.parquet"
    data.iloc[::-1].to_parquet(path, index=False)
    return path, data


@pytest.fixture
def rainfall_data(tmp_path):
    # Two years with different observed durations, in reverse file order.
    rows = pd.DataFrame(
        {
            "station_id": np.repeat([f"S{i}" for i in range(16)], 3),
            "geo_x": np.repeat(np.arange(16), 3),
            "geo_y": 0.0,
            "geo_z": 0.5,
            "elevation_m": 100,
            "year": [2000, 2000, 2001] * 16,
            "log_duration": np.log([5, 60, 5] * 16),
            "rainfall_mm": [4.0, 32.0, 8.0] * 16,
        }
    )
    path = tmp_path / "rainfall.parquet"
    rows.iloc[::-1].to_parquet(path, index=False)
    return path, rows
