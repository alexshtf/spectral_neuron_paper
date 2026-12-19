"""Define training losses and the metrics used for selection and reporting.

Batched evaluators sum errors over observations before dividing, so
a short final batch has its proper weight. The objectives at the end
of the module pair each loss with its validation and test metrics.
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
    """Specify the differentiable loss, both scoring passes and the key to minimize."""

    loss: Loss
    validation: Evaluator
    test: Evaluator
    validation_metric: str


def evaluate_binary(
    model: nn.Module, batches: Iterable[Batch], *, include_brier: bool = True
) -> dict[str, float]:
    """Score logits by mean log loss and optionally the Brier score of the probabilities."""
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
    """Compute a single RMSE over all targets in the split."""
    squared_error = torch.zeros(())
    count = 0
    with evaluating(model):
        for batch in batches:
            predictions, labels = predict_batch(model, batch)
            squared_error = squared_error + (predictions - labels).square().sum()
            count += labels.numel()
        return {"rmse": (squared_error / count).sqrt().item()}


def rmse(predictions: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Score a complete in-memory tensor pair for FitStream's evaluate augmenter."""
    return F.mse_loss(predictions, labels).sqrt()


@contextmanager
def evaluating(model: nn.Module):
    """Run inference and then restore the training flag of every submodule."""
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
