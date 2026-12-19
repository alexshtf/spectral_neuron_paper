"""Validation checks occur after whole epochs, and the lowest finite score determines the model.

A small improvement may change which model is restored without changing
when training stops.
"""

from dataclasses import replace
from math import isfinite

import pytest
import torch
from torch import nn

from paper.training import (
    BINARY_OBJECTIVE,
    REGRESSION_OBJECTIVE,
    EarlyStopping,
    TensorTask,
)


def test_checkpoints_cover_whole_epochs_without_consuming_extra_batches():
    task = TensorTask(torch.arange(28.0).reshape(7, 4), torch.ones(7), seed=1, batch_size=3)
    epochs = _train_epochs(task)
    torch.testing.assert_close(epochs, _train_epochs(task))
    for x in epochs:
        torch.testing.assert_close(x.sort(dim=0).values, task.features.sort(dim=0).values)


def _train_epochs(data):
    """Record the inputs to each forward pass, including the final short batch of each epoch."""
    seen = []
    model = torch.nn.Sequential(torch.nn.Linear(4, 1), torch.nn.Flatten(start_dim=0))
    model.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    # Three steps per epoch, so four requested steps require two complete epochs.
    rule = EarlyStopping(min_delta=0, min_steps_per_check=4, max_checks=2)
    objective = replace(REGRESSION_OBJECTIVE, validation=lambda *_: {"rmse": 0.5})
    result = rule.fit(model, data, validation=lambda: (), lr=0.01, objective=objective)
    assert result["best_epoch"] == 2
    assert result["epochs_trained"] == 4
    assert result["steps_trained"] == 12
    assert result["reached_cap"]
    return torch.cat(seen).reshape(4, len(data.features), 4)


@pytest.mark.parametrize(
    ("scores", "best_epoch"),
    [
        ([0.6, 0.3, 0.4, 0.5], 2),
        ([0.6, 0.3, float("nan"), float("inf")], 2),
        # The first finite score establishes a reference even if the first check failed.
        ([float("nan"), 0.3, 0.4, 0.5], 2),
        # A tiny improvement updates the snapshot without resetting patience.
        ([0.6, 0.3, 0.29999, 0.29999], 3),
    ],
)
def test_stopping_restores_validation_minimum(scores, best_epoch):
    task = TensorTask(torch.ones(4, 1), torch.ones(4, 1), seed=1, batch_size=4)
    model = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(model.weight)
    checkpoints = []

    def validate(model, batches):
        checkpoints.append(model.weight.detach().clone())
        return {"logloss": scores[len(checkpoints) - 1]}

    rule = EarlyStopping(min_steps_per_check=1, max_checks=6, patience=2, min_delta=1e-4)
    result = rule.fit(
        model,
        task,
        validation=lambda: (),
        objective=replace(BINARY_OBJECTIVE, validation=validate),
        lr=0.01,
    )
    assert result["steps_trained"] == 4
    assert result["best_epoch"] == best_epoch
    assert result["val_logloss"] == min(filter(isfinite, scores))
    assert not result["reached_cap"]
    torch.testing.assert_close(model.weight, checkpoints[best_epoch - 1])
