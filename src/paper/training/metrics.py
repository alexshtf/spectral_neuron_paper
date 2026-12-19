"""Objectives and batched evaluation for classification and regression."""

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


@contextmanager
def evaluating(model: nn.Module):
    """Temporarily disable training behavior and gradient tracking."""
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.inference_mode():
            yield
    finally:
        for module, training in modes:
            module.training = training


def evaluate_binary(
    model: nn.Module, batches: Iterable[Batch], *, include_brier: bool = True
) -> dict[str, float]:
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


def rmse(predictions: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(predictions, labels).sqrt()


def evaluate_regression(model: nn.Module, batches: Iterable[Batch]) -> dict[str, float]:
    squared_error = torch.zeros(())
    count = 0
    with evaluating(model):
        for batch in batches:
            predictions, labels = predict_batch(model, batch)
            squared_error = squared_error + (predictions - labels).square().sum()
            count += labels.numel()
        return {"rmse": (squared_error / count).sqrt().item()}


@dataclass(frozen=True)
class Objective:
    loss: Loss
    validation: Evaluator
    test: Evaluator
    validation_metric: str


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
