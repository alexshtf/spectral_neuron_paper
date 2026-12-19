"""Evaluation must preserve each module's training mode and weight every observation equally."""

import pytest
import torch
from torch import nn

from paper.training import evaluate_binary, evaluate_regression


@pytest.mark.parametrize("training", [False, True])
def test_evaluation_restores_model_mode(training):
    model = ModeRecorder()
    x = torch.zeros(2, 1)
    y = torch.zeros(2)

    model.train(training)
    evaluate_binary(model, [((x.long(), x), y)])
    assert model.modes.pop() is False
    assert model.training is training

    model.train(training)
    evaluate_regression(model, [((x,), y)])
    assert model.modes.pop() is False
    assert model.training is training


def test_regression_metrics_are_global_over_uneven_batches():
    model = ModeRecorder()
    batches = [
        ((torch.zeros(1, 1),), torch.tensor([3.0])),
        ((torch.zeros(3, 1),), torch.tensor([4.0, 0.0, 0.0])),
    ]

    metrics = evaluate_regression(model, batches)

    assert metrics == {"rmse": 2.5}


class ModeRecorder(nn.Module):
    def __init__(self):
        super().__init__()
        self.modes: list[bool] = []

    def forward(self, x: torch.Tensor, *_: torch.Tensor) -> torch.Tensor:
        self.modes.append(self.training)
        return torch.zeros(x.shape[:-1])
