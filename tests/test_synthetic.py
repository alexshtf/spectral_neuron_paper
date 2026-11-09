from dataclasses import replace
from io import StringIO
from typing import TextIO

import pandas as pd
import pytest

from paper.experiments import bivariate, univariate
from paper.experiments.synthetic import (
    Profile,
    RunGrid,
    select_checkpoints,
    select_evaluations,
    summarize_results,
    validate_raw,
)
from paper.experiments.univariate import run_profile as run_univariate
from paper.models import KthEigvalMonotone


_EXPECTED_FIT_PAIRS = {
    ("general", "unconstrained"),
    ("monotone", "unconstrained"),
    ("monotone", "monotone"),
}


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


def _run_tiny_profile(
    *,
    runner=run_univariate,
    workers: int = 1,
    progress: bool = False,
    progress_file: TextIO | None = None,
) -> pd.DataFrame:
    return runner(
        _tiny_profile(),
        val_size=16,
        test_size=16,
        workers=workers,
        progress=progress,
        progress_file=progress_file,
    )


def _row(
    *,
    step: int,
    train_size: int,
    val_rmse: float,
    test_rmse: float,
    lr: float = 0.01,
    target_seed: int = 0,
    init_seed: int = 0,
):
    return {
        "spectral_model": "symmetric",
        "target_kind": "monotone",
        "complexity": 5,
        "target_seed": target_seed,
        "noise_std": 0.0,
        "model": "unconstrained",
        "n_monotone": 0,
        "dim": 5,
        "lr": lr,
        "init_seed": init_seed,
        "batch_size": 4,
        "step": step,
        "train_size": train_size,
        "val_rmse": val_rmse,
        "test_rmse": test_rmse,
    }


@pytest.mark.parametrize("experiment", [univariate, bivariate])
def test_cli_profiles_construct_expected_models_and_produce_valid_logs(experiment, monkeypatch, tmp_path):
    from paper.experiments import synthetic

    constructed = []
    make_model = synthetic.make_model

    def record(*args, **kwargs):
        model = make_model(*args, **kwargs)
        assert isinstance(model, KthEigvalMonotone)
        constructed.append(model.n_monotone)
        return model

    monkeypatch.setattr(synthetic, "make_model", record)
    profile = replace(_tiny_profile(), fits=experiment.PROFILES["full"].fits)
    monkeypatch.setattr(experiment, "PROFILES", {"tiny": profile})
    output = tmp_path / "results.csv.zst"
    experiment.main(["--profile", "tiny", "--quiet", "--out", str(output)])
    raw = pd.read_csv(output)
    validate_raw(raw, profile)

    assert not summarize_results(raw).empty
    assert sorted(constructed) == [0, 0, 1]
    assert set(raw.spectral_model) == {"symmetric", "triangular-gram"}
    assert raw.groupby(["target_kind", "spectral_model"]).size().eq(2).all()
    assert raw["n_monotone"].eq(raw["model"].eq("monotone").astype(int)).all()


def test_validation_rejects_an_incomplete_profile():
    raw = _run_tiny_profile()

    with pytest.raises(ValueError, match="checkpoint grids"):
        validate_raw(raw.iloc[:-1], _tiny_profile())


def test_run_grid_declares_the_scientific_fit_pairs():
    grid = RunGrid(_tiny_profile())
    configs = list(grid)

    assert {
        (config.target_spec.kind, config.model_spec.kind) for config in configs
    } == _EXPECTED_FIT_PAIRS
    assert len(configs) == len(grid) == 3


def test_profile_reports_progress():
    progress = StringIO()

    _run_tiny_profile(progress=True, progress_file=progress)

    output = progress.getvalue()
    assert "3/3" in output
    assert "experiment" in output


def test_parallel_profile_matches_serial_results():
    serial = _run_tiny_profile()
    parallel = _run_tiny_profile(workers=2)

    pd.testing.assert_frame_equal(serial, parallel)


def test_checkpoint_selection_uses_validation_not_test():
    raw = pd.DataFrame(
        [
            _row(step=1, train_size=4, val_rmse=0.5, test_rmse=10.0),
            _row(step=2, train_size=8, val_rmse=1.0, test_rmse=0.1),
        ]
    )

    selected = select_checkpoints(raw, [8])

    assert selected["step"].tolist() == [1]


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

    selected = select_checkpoints(raw, [4, 8]).sort_values(
        ["train_size", "target_seed"]
    )

    assert selected["step"].tolist() == [1, 1, 1, 2]


def test_learning_rate_selection_is_per_representation_and_uses_validation():
    checkpoints = pd.DataFrame([
        _row(step=1, train_size=4, lr=lr, val_rmse=validation, test_rmse=test)
        | {"spectral_model": representation}
        for representation, scores in (
            ("symmetric", ((2.0, 0.1), (1.0, 10.0))),
            ("triangular-gram", ((1.0, 10.0), (2.0, 0.1))),
        )
        for lr, (validation, test) in zip((0.01, 0.1), scores)
    ])

    selected = select_evaluations(checkpoints).set_index("spectral_model")
    assert selected["selected_lr"].to_dict() == {
        "symmetric": 0.1, "triangular-gram": 0.01,
    }


def test_summary_uses_the_checkpoint_grid_in_the_raw_results():
    raw = pd.DataFrame(
        [
            _row(step=1, train_size=4, val_rmse=0.5, test_rmse=0.5),
            _row(step=2, train_size=8, val_rmse=0.4, test_rmse=0.4),
        ]
    )

    summary = summarize_results(raw)

    assert summary["train_size"].tolist() == [4, 8]


def test_summary_orders_each_curve_by_training_budget():
    raw = pd.DataFrame(
        [
            _row(
                step=step,
                train_size=4 * step,
                val_rmse=1 / step,
                test_rmse=1 / step,
            )
            | {
                "model": model,
                "n_monotone": int(model == "monotone"),
                "spectral_model": (
                    "triangular-gram" if model == "monotone" else "symmetric"
                ),
            }
            for model in ("unconstrained", "monotone")
            for step in (1, 2)
        ]
    ).sample(frac=1, random_state=0)

    summary = summarize_results(raw)

    assert summary.groupby("model")["train_size"].agg(list).to_dict() == {
        "monotone": [4, 8],
        "unconstrained": [4, 8],
    }


def test_summary_rejects_inconsistent_checkpoint_grids():
    raw = pd.DataFrame(
        [
            _row(step=1, train_size=4, val_rmse=0.5, test_rmse=0.5),
            _row(step=2, train_size=8, val_rmse=0.4, test_rmse=0.4),
            _row(
                step=1,
                train_size=4,
                target_seed=1,
                val_rmse=0.5,
                test_rmse=0.5,
            ),
        ]
    )

    with pytest.raises(ValueError, match="inconsistent train_size checkpoints"):
        summarize_results(raw)
