"""Synthetic experiments must select both checkpoints and learning rates using validation error."""

from dataclasses import replace
from io import StringIO
from typing import TextIO

import fitstream as fts
import numpy as np
import pandas as pd
import pytest
import torch

from paper.datasets.synthetic import make_bivariate_task
from paper.experiments import bivariate, univariate
from paper.experiments.synthetic import (
    Profile,
    fit,
    select_checkpoints,
    select_evaluations,
    summarize_results,
    validate_raw,
)
from paper.experiments.univariate import run_profile as run_univariate
from paper.models import SpectralNeuron, make_seeded_model

_EXPECTED_FIT_PAIRS = {
    ("general", "symmetric"),
    ("monotone", "symmetric"),
    ("monotone", "triangular-gram"),
}


# Run grid and validation decisions


def test_run_grid_declares_the_scientific_fit_pairs():
    runs = _tiny_profile().runs()

    assert {(run.target_kind, run.model) for run in runs} == _EXPECTED_FIT_PAIRS
    assert len(runs) == 3


def test_checkpoint_selection_uses_validation_not_test():
    raw = pd.DataFrame(
        [
            _row(step=1, train_size=4, val_rmse=0.5, test_rmse=10.0),
            _row(step=2, train_size=8, val_rmse=1.0, test_rmse=0.1),
        ]
    )

    selected = select_checkpoints(raw)

    assert selected["step"].tolist() == [1, 1]


def test_checkpoint_selection_is_per_run_and_keeps_the_earliest_tie():
    raw = pd.DataFrame(
        [
            _row(
                step=step,
                train_size=4 * step,
                target_seed=seed,
                val_rmse=score,
                test_rmse=0.0,
            )
            for seed, scores in enumerate(((0.5, 0.5), (0.6, 0.4)))
            for step, score in enumerate(scores, start=1)
        ]
    ).sample(frac=1, random_state=0)

    selected = select_checkpoints(raw).sort_values(["train_size", "target_seed"])

    assert selected["step"].tolist() == [1, 1, 1, 2]


def test_learning_rate_selection_is_per_representation_and_uses_validation():
    checkpoints = pd.DataFrame(
        [
            _row(step=1, train_size=4, lr=lr, val_rmse=validation, test_rmse=test)
            | {"model": representation}
            for representation, scores in (
                ("symmetric", ((2.0, 0.1), (1.0, 10.0))),
                ("triangular-gram", ((1.0, 10.0), (2.0, 0.1))),
            )
            for lr, (validation, test) in zip((0.01, 0.1), scores)
        ]
    )

    selected = select_evaluations(checkpoints).set_index("model")
    assert selected.lr.equals(selected.selected_lr)
    assert selected["selected_lr"].to_dict() == {
        "symmetric": 0.1,
        "triangular-gram": 0.01,
    }


def _row(
    *,
    step: int,
    train_size: int,
    val_rmse: float,
    test_rmse: float,
    lr: float = 0.01,
    target_seed: int = 0,
):
    """One checkpoint with all unrelated fit settings held fixed."""
    return {
        "target_kind": "monotone",
        "complexity": 5,
        "target_seed": target_seed,
        "noise_std": 0.0,
        "model": "symmetric",
        "n_monotone": 0,
        "dim": 5,
        "lr": lr,
        "init_seed": 0,
        "batch_size": 4,
        "step": step,
        "train_size": train_size,
        "val_rmse": val_rmse,
        "test_rmse": test_rmse,
    }


# A single training trajectory


def test_monotone_model_trains_with_finite_gradients_and_metrics():
    task = make_bivariate_task(
        lambda x: x[..., 0] + 2 * x[..., 1],
        lower=-2,
        upper=2,
        batch_size=8,
        val_size=16,
        test_size=25,
        validation_seed=2,
        train_seed=3,
    )
    model = make_seeded_model(SpectralNeuron, 2, 3, n_monotone=1, seed=1)
    initial = model.feature_tril.detach().clone()
    events = fit(
        task,
        model,
        lr=1e-2,
        checkpoints=(8, 16, 32),
    )

    metrics = fts.collect_pd(events)
    assert metrics["train_size"].tolist() == [8, 16, 32]
    assert np.isfinite(metrics[["val_rmse", "test_rmse", "train_seconds"]]).all().all()
    off_diagonal = ~model.embedding.diagonal
    assert initial[-1, off_diagonal].count_nonzero() == 0
    assert torch.all(model.feature_tril[-1, off_diagonal] != 0)
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


# Profiles, summaries and command-line runs


def test_profile_reports_progress():
    progress = StringIO()

    _run_tiny_profile(progress=True, progress_file=progress)

    output = progress.getvalue()
    assert "3/3" in output
    assert "experiment" in output


def test_validation_rejects_an_incomplete_profile():
    raw = _run_tiny_profile()

    with pytest.raises(ValueError, match="checkpoint grids"):
        validate_raw(raw.iloc[:-1], _tiny_profile())


def test_summary_orders_each_curve_by_training_budget():
    raw = _run_tiny_profile().sample(frac=1, random_state=0)
    summary = summarize_results(raw, _tiny_profile())
    curves = summary.groupby(["target_kind", "model"]).train_size.agg(list)
    assert curves.to_dict() == {pair: [4, 8] for pair in _EXPECTED_FIT_PAIRS}


@pytest.mark.parametrize("experiment", [univariate, bivariate])
def test_cli_profiles_construct_expected_models_and_produce_valid_logs(
    experiment, monkeypatch, tmp_path
):
    from paper.experiments import synthetic

    constructed = []
    make_model = synthetic.SpectralNeuron

    def record(*args, **kwargs):
        model = make_model(*args, **kwargs)
        assert isinstance(model, SpectralNeuron)
        constructed.append(model.n_monotone)
        return model

    monkeypatch.setattr(synthetic, "SpectralNeuron", record)
    profile = replace(_tiny_profile(), fits=experiment.PROFILES["full"].fits)
    monkeypatch.setattr(experiment, "PROFILES", {"tiny": profile})
    output = tmp_path / "results.parquet"
    experiment.main(["--profile", "tiny", "--quiet", "--out", str(output)])
    raw = pd.read_parquet(output)
    assert not summarize_results(raw, profile).empty
    assert sorted(constructed) == [0, 0, 1]
    assert set(raw.model) == {"symmetric", "triangular-gram"}
    assert raw.groupby(["target_kind", "model"]).size().eq(2).all()
    assert raw["n_monotone"].eq(raw["model"].eq("triangular-gram").astype(int)).all()


def test_parallel_profile_matches_serial_results():
    serial = _run_tiny_profile()
    parallel = _run_tiny_profile(workers=2)

    pd.testing.assert_frame_equal(serial, parallel)


# Shared small profile


def _run_tiny_profile(
    *,
    workers: int = 1,
    progress: bool = False,
    progress_file: TextIO | None = None,
) -> pd.DataFrame:
    return run_univariate(
        _tiny_profile(),
        val_size=16,
        test_size=16,
        workers=workers,
        progress=progress,
        progress_file=progress_file,
    )


def _tiny_profile() -> Profile:
    return Profile(
        complexities=(3,),
        target_seeds=range(1),
        init_seeds=range(1),
        dims=(3,),
        lrs=(1e-2,),
        train_sizes=(4, 8),
        batch_size=4,
    )
