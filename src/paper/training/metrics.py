"""Losses for training and metrics for model selection and reporting.

Regression minimizes mean squared error and reports RMSE. Binary
classification minimizes log loss and also reports the Brier score
on the test set. We aggregate errors over observations before averaging,
so a short final batch receives the appropriate weight.
"""

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .batches import Batch, predict_batch

type Loss = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
type Evaluator = Callable[[nn.Module, Iterable[Batch]], dict[str, float]]


@dataclass(frozen=True)
class Objective:
    """A training loss, validation and test evaluators, and the metric to minimize.

    `validation_metric` names the score after `evaluate_on` adds the split
    prefix. For example, `evaluate_regression` returns `rmse` and the
    selection criterion is `val_rmse`.
    """

    loss: Loss
    validation: Evaluator
    test: Evaluator
    validation_metric: str


def evaluate_binary(
    model: nn.Module, batches: Iterable[Batch], *, include_brier: bool = True
) -> dict[str, float]:
    """Return mean log loss and, by default, the Brier score.

    We compute log loss directly from the logits. For the Brier score
    we apply the sigmoid and average the squared differences between
    the predicted probabilities and the labels. Set `include_brier=False`
    to skip this second calculation.
    """
    logloss = brier = 0.0
    count = 0
    with evaluating(model):
        for batch in batches:
            logits, labels = predict_batch(model, batch)
            logloss += F.binary_cross_entropy_with_logits(logits, labels, reduction="sum").item()
            if include_brier:
                brier += (logits.sigmoid() - labels).square().sum().item()
            count += len(labels)
    metrics = {"logloss": logloss / count}
    if include_brier:
        metrics["brier"] = brier / count
    return metrics


def evaluate_regression(model: nn.Module, batches: Iterable[Batch]) -> dict[str, float]:
    """Return the square root of the mean squared error over all observations in `batches`."""
    squared_error = torch.zeros(())
    count = 0
    with evaluating(model):
        for batch in batches:
            predictions, labels = predict_batch(model, batch)
            squared_error = squared_error + (predictions - labels).square().sum()
            count += labels.numel()
        return {"rmse": (squared_error / count).sqrt().item()}


def rmse(predictions: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute the root mean squared error when all predictions and labels fit in memory."""
    return F.mse_loss(predictions, labels).sqrt()


@contextmanager
def evaluating(model: nn.Module):
    """Run inference and restore each module's original training mode on exit.

    We restore the flags individually because different submodules can
    be in different modes.
    """
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.inference_mode():
            yield
    finally:
        for module, training in modes:
            module.training = training


BINARY_OBJECTIVE = Objective(
    loss=F.binary_cross_entropy_with_logits,
    validation=partial(evaluate_binary, include_brier=False),
    test=evaluate_binary,
    validation_metric="val_logloss",
)
REGRESSION_OBJECTIVE = Objective(
    loss=F.mse_loss,
    validation=evaluate_regression,
    test=evaluate_regression,
    validation_metric="val_rmse",
)
