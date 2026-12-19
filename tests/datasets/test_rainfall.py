"""Rainfall measurements must stay associated with the correct station and year.

We split the data by station and compare predictions at different
durations only within a single year at one station.
"""

from io import BytesIO
from itertools import islice
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch
from torch import nn

from paper.datasets.rainfall import (
    GRID_MM,
    QueryGrid,
    StationSplit,
    prepare_task,
)
from paper.datasets.rainfall.prepare import ARCHIVE, prepare


def test_violation_directions_and_station_year_boundaries():
    # Increasing threshold always raises the probability. Duration only drops
    # between years, where comparisons are invalid.
    logits = torch.tensor([[0.0, 1.0], [1.0, 2.0], [-2.0, -1.0]])
    grid = QueryGrid(logits, torch.zeros_like(logits), torch.tensor([True, False]))
    model = nn.Identity()
    metrics = grid.evaluate(model)
    assert model.training
    assert metrics["threshold_violation_rate"] == 1
    expected = logits.sigmoid().diff().mean().item()
    assert metrics["threshold_mean_violation"] == pytest.approx(expected)
    assert metrics["duration_violation_rate"] == 0
    assert metrics["test_brier"] == pytest.approx(logits.sigmoid().square().mean())


def test_station_subsets_queries_and_training_only_scaling(rainfall_data):
    path, rows = rainfall_data
    split = StationSplit.from_ids(rows.station_id.tolist(), seed=42)
    subset = split.training_ids(4, seed=1)
    assert subset == split.training_ids(8, seed=1)[:4]
    assert len(set(split.pool + split.validation + split.test)) == 16
    assert set(split.pool).isdisjoint(split.test + split.validation)
    assert set(split.validation).isdisjoint(split.test)

    args = dict(stations=4, seed=1, batch_size=5)
    task, val, test = prepare_task(path, split, **args, evaluation=True)
    other, _, held_out = prepare_task(path, split, **args, evaluation=False)
    assert held_out is None
    assert len(task.depth) == 12
    train_x = rows.loc[rows.station_id.isin(subset), "geo_x"]
    expected = (int(min(split.test)[1:]) - train_x.mean()) / train_x.std(ddof=0)
    assert test.features[0, 0, 0].item() == pytest.approx(expected)
    assert torch.isfinite(val.features).all()
    # Log-spaced thresholds become equally spaced after standardization.
    expected_h = np.linspace(np.sqrt(3), -np.sqrt(3), len(GRID_MM))
    for grid in (val, test):
        np.testing.assert_allclose(grid.features[0, :, -1], expected_h, atol=1e-6)
    assert val.features[1, 0, -2] > val.features[0, 0, -2]
    np.testing.assert_array_equal(val.labels[0], GRID_MM <= 4)
    assert val.labels[1, 10] == 1  # A 32 mm observation meets the 32 mm threshold.
    assert val.same_station_year.tolist() == [True, False, False, True, False]

    epochs = list(islice(task.epochs(), 2))
    torch.testing.assert_close(epochs, list(islice(other.epochs(), 2)))
    (first, _), (second, _) = epochs
    torch.testing.assert_close(first[:, :-1].sort(dim=0).values, second[:, :-1].sort(dim=0).values)
    assert not torch.equal(first[:, -1].sort().values, second[:, -1].sort().values)


def test_prepare_rainfall(tmp_path):
    _write_station_archive(tmp_path)
    prepare(tmp_path)
    path = tmp_path / "annual_maxima.parquet"
    assert pq.read_metadata(path).row_group(0).column(0).compression == "ZSTD"
    data = pd.read_parquet(path)
    assert len(data) == 16
    assert data.station_id.unique().tolist() == ["2100LRP"]
    first = data[data.year == 1990]
    assert first.duration_min.tolist() == [5, 10, 15, 30, 120, 360, 1440]
    assert first.rainfall_mm.tolist() == [1, 2, 3, 4, 6, 7, 9]
    np.testing.assert_allclose(data.log_duration, np.log(data.duration_min))
    np.testing.assert_allclose(data.geo_x, 0, atol=1e-12)
    np.testing.assert_allclose(data.geo_y, -0.5)
    np.testing.assert_allclose(data.geo_z, np.sqrt(3) / 2)


def _write_station_archive(tmp_path):
    """Write a station report with two missing measurements and a warning after the table.

    The station index lists the same location twice with different
    record lengths. Joining it to the report should preserve the number
    of observations.
    """
    index = BytesIO()
    with ZipFile(index, "w") as archive:
        archive.writestr(
            "metadata/idf_log_included.txt",
            " Index, ID, Lat, Lon, Elv-Alt, Yrs-Ans\n"
            "1, 2100LRP, 60, -90, 175, 36\n"
            "2, 2100LRP, 60, -90, 175, 38\n",
        )
    region = BytesIO()
    with ZipFile(region, "w") as archive:
        archive.writestr(
            "YT/idf_v3-40_2025_12_5_210_YT_2100LRP_DAWSON.txt",
            """Table 1 : Annual Maximum (mm)
            Year  5 min 10 min 15 min 30 min 1 h 2 h 6 h 12 h 24 h
            1990  1 2 3 4 -99.9 6 7 -99.0 9
            1991  1 2 3 4 5 6 7 8 9
            # Yrs. 2 2 2 2 1 2 2 1 2
            Warning: annual maximum amount greater than 100-yr return period amount
            1991 24 h 9 8
            """,
        )

    (tmp_path / "raw").mkdir()
    with ZipFile(tmp_path / "raw" / ARCHIVE, "w") as archive:
        archive.writestr("IDF_Additional_Additionnel_v3-40.zip", index.getvalue())
        archive.writestr("YT.zip", region.getvalue())
