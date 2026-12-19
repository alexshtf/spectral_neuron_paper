"""Tests of learning rate selection and retraining for HIGGS and Criteo.

The examples include checkpoints that select the same rate, so we can
verify that one training run supplies several test scores without reading
the test set during tuning.
"""

from itertools import product

import numpy as np
import pandas as pd
import pytest
import torch

from paper.experiments import Run, SeedGrid, select_learning_rates
from paper.experiments.scaling import (
    RAW_COLUMNS,
    ModelSpec,
    Profile,
    run_one,
    select_evaluations,
    summarize_results,
)

TRAIN_SIZES = (10, 20)
LEARNING_RATES = (0.01, 0.1)
TUNING_SEEDS = SeedGrid(init_seeds=range(2))
EVALUATION_SEEDS = SeedGrid(data_seeds=range(1, 2), init_seeds=range(2, 4))
PROFILE = Profile(TRAIN_SIZES, (3,), LEARNING_RATES, TUNING_SEEDS, EVALUATION_SEEDS, batch_size=10)
SPECS = ModelSpec.grid(PROFILE)


# Combining checkpoints into evaluation runs


def test_evaluation_runs_coalesce_checkpoints_with_the_same_learning_rate():
    with pytest.warns(RuntimeWarning, match="nonfinite"):
        rates = select_learning_rates(
            _tuning(), curve_columns=["model", "dim", "train_size"], validation_metric="val_logloss"
        )
    runs = PROFILE.runs(
        rates,
        SeedGrid(data_seeds=range(2, 4), init_seeds=range(5, 6)),
    )

    observed = {(run.data_seed, run.lr): run.train_sizes for run in runs}
    assert observed == {
        (2, 0.01): (10, 30),
        (2, 0.1): (20,),
        (3, 0.01): (10, 30),
        (3, 0.1): (20,),
    }
    assert {run.init_seed for run in runs} == {5}


def _tuning() -> pd.DataFrame:
    """The smaller rate ties after 10 examples, fails after 20 and wins after 30."""
    scores = {
        10: {0.01: (0.4, 0.4), 0.1: (0.3, 0.5)},
        20: {0.01: (np.nan, np.inf), 0.1: (0.2, 0.3)},
        30: {0.01: (0.1, 0.2), 0.1: (0.4, 0.5)},
    }
    return pd.DataFrame(
        dict(model="spectral", dim=3, train_size=size, lr=lr, init_seed=seed, val_logloss=score)
        for size, by_rate in scores.items()
        for lr, values in by_rate.items()
        for seed, score in enumerate(values)
    )


# Which split is evaluated at each checkpoint


@pytest.mark.parametrize(("phase", "sizes"), [("tuning", (3, 5, 7)), ("evaluation", (3, 7))])
def test_scaling_reads_only_the_requested_split_and_checkpoints(phase, sizes):
    task = _RecordingTask()
    run = Run("linear", 0, 0.1, 0, 0, sizes)
    history = run_one(run, prepare_run=lambda _: (task, torch.nn.Linear(1, 1)), phase=phase)
    assert task.seen == list(range(7))
    assert task.calls == [(phase, size) for size in sizes]
    assert [row["train_size"] for row in history] == list(sizes)


class _RecordingTask:
    """A task that records how many examples the model has seen at each evaluation."""

    def __init__(self):
        self.batch = torch.zeros(1, 1), torch.zeros(1, 1)
        self.seen = []
        self.calls = []

    def train_batches(self, max_examples):
        for i in range(max_examples):
            self.seen.append(i)
            yield self.batch

    def val_batches(self):
        self.calls.append(("tuning", len(self.seen)))
        yield self.batch

    def test_batches(self):
        self.calls.append(("evaluation", len(self.seen)))
        yield self.batch


# Auditing the full table and summarizing held-out scores


def test_rejects_mixed_training_pools(complete_raw):
    complete_raw.loc[0, "train_pool_size"] = 100
    with pytest.raises(ValueError, match="training pools"):
        _validate(complete_raw)


@pytest.mark.parametrize("phase", ["tuning", "evaluation"])
def test_rejects_incomplete_duplicate_and_unexpected_fits(complete_raw, phase):
    index = complete_raw.index[complete_raw.phase == phase][0]
    duplicate = pd.concat([complete_raw, complete_raw.loc[[index]]])
    wrong_seed = complete_raw.copy()
    wrong_seed.loc[index, "init_seed"] = 99
    for invalid in (complete_raw.drop(index), duplicate, wrong_seed):
        with pytest.raises(ValueError, match=phase):
            _validate(invalid)


def test_validate_results_separates_phase_metrics(complete_raw):
    leaked_test = complete_raw.copy()
    leaked_test.loc[leaked_test["phase"] == "tuning", "test_logloss"] = 0.5
    with pytest.raises(ValueError, match="test metrics"):
        _validate(leaked_test)

    leaked_validation = complete_raw.copy()
    leaked_validation.loc[leaked_validation["phase"] == "evaluation", "val_logloss"] = 0.5
    with pytest.raises(ValueError, match="validation metrics"):
        _validate(leaked_validation)

    nonfinite_test = complete_raw.copy()
    index = nonfinite_test.index[nonfinite_test["phase"] == "evaluation"][0]
    nonfinite_test.loc[index, "test_logloss"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        _validate(nonfinite_test)


def test_validate_results_checks_selected_and_finite_learning_rates(complete_raw):
    tuning_curve = (
        (complete_raw["phase"] == "tuning")
        & (complete_raw["model"] == "spectral")
        & (complete_raw["train_size"] == TRAIN_SIZES[0])
    )
    nonfinite_candidate = complete_raw.copy()
    nonfinite_candidate.loc[
        tuning_curve & (complete_raw["lr"] == LEARNING_RATES[-1]), "val_logloss"
    ] = np.nan
    with pytest.warns(RuntimeWarning, match="nonfinite"):
        _validate(nonfinite_candidate)

    no_finite_candidate = complete_raw.copy()
    no_finite_candidate.loc[tuning_curve, "val_logloss"] = np.nan
    with pytest.warns(RuntimeWarning, match="nonfinite"):
        with pytest.raises(ValueError, match="no finite validation"):
            _validate(no_finite_candidate)

    wrong_lr = complete_raw.copy()
    evaluation_curve = (
        (wrong_lr["phase"] == "evaluation")
        & (wrong_lr["model"] == "spectral")
        & (wrong_lr["train_size"] == TRAIN_SIZES[0])
    )
    wrong_lr.loc[evaluation_curve, "lr"] = LEARNING_RATES[-1]
    with pytest.raises(ValueError, match="learning rates"):
        _validate(wrong_lr)


def test_summary_uses_validation_to_select_rates_and_aggregates_evaluation_seeds(complete_raw):
    summary = summarize_results(complete_raw, PROFILE, SPECS)
    assert len(summary) == len(SPECS) * len(TRAIN_SIZES)
    assert summary.selected_lr.eq(0.01).all()
    assert summary.n.eq(2).all()
    assert summary.median_test_logloss.eq(2).all()
    assert summary.q25_test_logloss.eq(1.5).all()
    assert summary.q75_test_logloss.eq(2.5).all()


def _validate(raw: pd.DataFrame) -> pd.DataFrame:
    return select_evaluations(raw, PROFILE, SPECS)


@pytest.fixture
def complete_raw() -> pd.DataFrame:
    """The smaller rate wins at both checkpoints. The two test scores, 1 and 3, have median 2."""
    rows = []
    for spec, size in product(SPECS, TRAIN_SIZES):
        common = dict(train_pool_size=20, model=spec.variant, dim=spec.dim, train_size=size)
        for lr, (data, init) in product(LEARNING_RATES, TUNING_SEEDS):
            rows.append(
                dict(
                    **common,
                    phase="tuning",
                    data_seed=data,
                    init_seed=init,
                    lr=lr,
                    val_logloss=size / 100 + lr,
                )
            )
        for data, init in EVALUATION_SEEDS:
            rows.append(
                dict(
                    **common,
                    phase="evaluation",
                    data_seed=data,
                    init_seed=init,
                    lr=LEARNING_RATES[0],
                    test_logloss=2 * init - 3,
                    test_brier=0.25,
                )
            )
    return pd.DataFrame(rows)[RAW_COLUMNS]
