from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from paper.experiments import rainfall, sample_efficiency
from paper.experiments.sample_efficiency import Arm
from paper.rainfall_data import (
    GRID_MM,
    NUM_FEATURES,
    QueryGrid,
    StationSplit,
    prepare_task,
)


@pytest.fixture
def measurements(tmp_path):
    # Two years with different observed durations, in reverse file order.
    rows = pd.DataFrame({
        "station_id": np.repeat([f"S{i}" for i in range(16)], 3),
        "geo_x": np.repeat(np.arange(16), 3),
        "geo_y": 0.0,
        "geo_z": 0.5,
        "elevation_m": 100,
        "year": [2000, 2000, 2001] * 16,
        "log_duration": np.log([5, 60, 5] * 16),
        "rainfall_mm": [4.0, 32.0, 8.0] * 16,
    })
    path = tmp_path / "rainfall.parquet"
    rows.iloc[::-1].to_parquet(path, index=False)
    return path, rows


def test_station_subsets_queries_and_training_only_scaling(measurements):
    path, rows = measurements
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

    batches = list(task.train_batches(24))
    torch.testing.assert_close(batches, list(other.train_batches(24)))
    x = torch.cat([inputs for (inputs,), _ in batches])
    assert not torch.equal(x[:12, -1].sort().values, x[12:, -1].sort().values)


def test_violation_directions_and_station_year_boundaries():
    # Increasing threshold always raises the probability. Duration only drops
    # between years, where comparisons are invalid.
    logits = torch.tensor([[0., 1.], [1., 2.], [-2., -1.]])
    grid = QueryGrid(logits, torch.zeros_like(logits), torch.tensor([True, False]))
    model = nn.Identity()
    metrics = grid.evaluate(model)
    assert model.training
    assert metrics["threshold_violation_rate"] == 1
    expected = logits.sigmoid().diff().mean().item()
    assert metrics["threshold_mean_violation"] == pytest.approx(expected)
    assert metrics["duration_violation_rate"] == 0
    assert metrics["test_brier"] == pytest.approx(logits.sigmoid().square().mean())


@pytest.mark.parametrize(
    ("scores", "best_epoch"),
    [
        ([0.6, 0.3, 0.4, 0.5], 2),
        ([0.6, 0.3, float("nan"), float("inf")], 2),
        # A tiny improvement updates the snapshot without resetting patience.
        ([0.6, 0.3, 0.29999, 0.29999], 3),
    ],
)
def test_stopping_restores_validation_minimum(measurements, monkeypatch, scores, best_epoch):
    path, rows = measurements
    split = StationSplit.from_ids(rows.station_id.tolist(), seed=42)
    task, val, _ = prepare_task(
        path, split, stations=4, seed=1, batch_size=16, evaluation=False
    )
    model = nn.Linear(NUM_FEATURES, 1, bias=False)

    def events(*args, **kwargs):
        for step in range(1, 7):
            with torch.no_grad():
                model.weight.fill_(step)
            yield {"model": model, "step": step}

    losses = iter(scores)
    monkeypatch.setattr(sample_efficiency, "train_events", events)
    monkeypatch.setattr(
        sample_efficiency, "evaluate_on",
        lambda *args: lambda event: {"val_logloss": next(losses)},
    )
    profile = replace(rainfall.PROFILES["sanity"], max_checks=6)
    result = sample_efficiency.fit_until_plateau(
        model,
        task,
        val.batches,
        experiment=rainfall.EXPERIMENT,
        lr=0.01,
        profile=profile,
    )
    assert result["steps_trained"] == 4
    assert result["best_epoch"] == best_epoch
    assert result["val_logloss"] == min(scores)
    assert not result["reached_cap"]
    assert (model.weight == best_epoch).all()


def test_rainfall_tuning_and_paired_evaluation(measurements):
    path, _ = measurements
    profile = replace(rainfall.PROFILES["sanity"], lrs=(0.003, 0.03))
    raw = rainfall.run_profile(profile, data=path)
    tuning = raw[raw.phase == "tuning"]
    evaluation = sample_efficiency.select_evaluations(raw, rainfall.EXPERIMENT, profile)
    assert tuning.test_logloss.isna().all()
    assert len(evaluation) == 6
    assert np.isfinite(evaluation[["test_logloss", "test_brier"]]).all().all()
    for row in evaluation.itertuples():
        candidates = tuning[
            (tuning.train_stations == row.train_stations)
            & (tuning.model == row.model)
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


@pytest.mark.parametrize("dim", [3, 7, 11])
@pytest.mark.parametrize("features", [4, 7])
def test_smm_matches_spectral_capacity_except_temperature(dim, features):
    smm = Arm.SMM.make_model(features, dim)
    assert (smm.groups, smm.width) == (dim, (dim + 1) // 2)
    count = sum(p.numel() for p in smm.parameters())
    for arm in (Arm.SYMMETRIC, Arm.GRAM):
        model = arm.make_model(features, dim)
        assert count == sum(p.numel() for p in model.parameters()) + 1


def test_rainfall_reuse_trains_only_smm(measurements, tmp_path, monkeypatch):
    path, _ = measurements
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
