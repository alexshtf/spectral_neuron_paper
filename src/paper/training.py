"""FitStream sources and metrics for training budgets measured in examples."""

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from time import perf_counter
from typing import Any

import fitstream as fts
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from paper.tasks import Batch, Task, TrainTask

type EventRecord = dict[str, Any]
type BatchFactory = Callable[[], Iterable[Batch]]
type Loss = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
type Evaluator = Callable[[nn.Module, Iterable[Batch]], dict[str, float]]


def _checkpoints(values: Iterable[int]) -> tuple[int, ...]:
    checkpoints = tuple(map(int, values))
    if not checkpoints or checkpoints != tuple(sorted(set(checkpoints))):
        raise ValueError("checkpoints must be non-empty, unique, and increasing")
    if checkpoints[0] <= 0:
        raise ValueError("checkpoints must be positive")
    return checkpoints


def training_checkpoints(
    values: Iterable[int],
    *,
    batch_size: int,
) -> tuple[int, ...]:
    checkpoints = _checkpoints(values)
    if any(size % batch_size for size in checkpoints[:-1]):
        raise ValueError("nonterminal checkpoints must be divisible by batch_size")
    return checkpoints


def validate_checkpoints(values: Sequence[int], *, batch_size: int) -> None:
    if not values or values[0] <= 0 or any(a >= b for a, b in pairwise(values)):
        raise ValueError("checkpoints must be positive and strictly increasing")
    if any(size % batch_size for size in values[:-1]):
        raise ValueError("nonterminal checkpoints must be divisible by batch_size")


def _adam_optimizers(model: nn.Module, *, lr: float) -> Iterator[torch.optim.Optimizer]:
    sparse = {
        layer.weight
        for layer in model.modules()
        if isinstance(layer, nn.Embedding) and layer.sparse
    }
    # Keep model order within each optimizer.
    dense = [p for p in model.parameters() if p not in sparse]
    if dense:
        yield torch.optim.Adam(dense, lr=lr)
    if sparse:
        yield torch.optim.SparseAdam((p for p in model.parameters() if p in sparse), lr=lr)


def _predict(model: nn.Module, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    inputs, labels = batch
    predictions = model(*inputs)
    if predictions.shape != labels.shape:
        raise ValueError(f"prediction and label shapes differ: {predictions.shape}, {labels.shape}")
    return predictions, labels


def train_events(
    task: TrainTask,
    model: nn.Module,
    *,
    lr: float,
    checkpoints: Sequence[int],
    loss: Loss,
) -> Iterator[fts.Event]:
    """Train one continuous stream, yielding the live model after each requested update."""
    optimizers = tuple(_adam_optimizers(model, lr=lr))
    batches = task.train_batches(checkpoints[-1])
    step = seen = 0
    elapsed = 0.0
    for checkpoint in checkpoints:
        model.train()
        start = perf_counter()
        for batch in batches:
            predictions, labels = _predict(model, batch)
            model.zero_grad(set_to_none=True)
            loss(predictions, labels).backward()
            for optimizer in optimizers:
                optimizer.step()
            step += 1
            seen += len(labels)
            if seen >= checkpoint:
                break

        elapsed += perf_counter() - start
        assert seen == checkpoint, (
            f"training stream reached {seen} examples; expected checkpoint {checkpoint}"
        )
        yield fts.Event(step=step, train_size=seen, train_seconds=elapsed, model=model)

    assert next(batches, None) is None, f"training stream yielded more than {seen} examples"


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
            logits, labels = _predict(model, batch)
            logloss += F.binary_cross_entropy_with_logits(logits, labels, reduction="sum").item()
            if include_brier:
                brier += (logits.sigmoid() - labels).square().sum().item()
            count += len(labels)
    metrics = {"logloss": logloss / count}
    if include_brier:
        metrics["brier"] = brier / count
    return metrics


def evaluate_regression(model: nn.Module, batches: Iterable[Batch]) -> dict[str, float]:
    squared_error = torch.zeros(())
    count = 0
    with evaluating(model):
        for batch in batches:
            predictions, labels = _predict(model, batch)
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


def evaluate_on(name: str, batches: BatchFactory, evaluate: Evaluator):
    """Build a FitStream augmenter. Each evaluation gets a fresh pass over the split."""
    elapsed = 0.0

    def augment(event):
        nonlocal elapsed
        start = perf_counter()
        metrics = evaluate(event["model"], batches())
        elapsed += perf_counter() - start
        return {f"{name}_{key}": value for key, value in metrics.items()} | {
            f"{name}_seconds": elapsed
        }

    return augment


def fit_and_evaluate(
    task: Task,
    model: nn.Module,
    *,
    objective: Objective,
    lr: float,
    checkpoints: Iterable[int],
) -> pd.DataFrame:
    events = fts.pipe(
        train_events(
            task,
            model,
            lr=lr,
            checkpoints=checkpoints,
            loss=objective.loss,
        ),
        fts.augment(
            evaluate_on("val", task.val_batches, objective.validation)
        ),
        fts.augment(evaluate_on("test", task.test_batches, objective.test)),
    )
    return fts.collect_pd(events)


def at_train_sizes(
    train_sizes: Iterable[int],
) -> Callable[[Iterable[EventRecord]], Iterator[EventRecord]]:
    selected = frozenset(train_sizes)

    def transform(events: Iterable[EventRecord]) -> Iterator[EventRecord]:
        for event in events:
            if event["train_size"] in selected:
                yield event

    return transform


def _fit_metric_trajectory(
    task: Task,
    model: nn.Module,
    *,
    lr: float,
    checkpoints: Iterable[int],
    selected_checkpoints: Iterable[int] | None,
    loss: Loss,
    metric_name: str,
    batches: BatchFactory,
    evaluate: Evaluator,
) -> pd.DataFrame:
    checkpoints = _checkpoints(checkpoints)
    selected = (
        checkpoints
        if selected_checkpoints is None
        else tuple(map(int, selected_checkpoints))
    )
    if not set(selected) <= set(checkpoints):
        raise ValueError("metric checkpoints must be drawn from checkpoints")

    events = fts.pipe(
        train_events(
            task,
            model,
            lr=lr,
            checkpoints=checkpoints,
            loss=loss,
        ),
        at_train_sizes(selected),
        fts.augment(evaluate_on(metric_name, batches, evaluate)),
    )
    return fts.collect_pd(events)


def fit_validation_trajectory(
    task: Task,
    model: nn.Module,
    *,
    objective: Objective,
    lr: float,
    checkpoints: Iterable[int],
) -> pd.DataFrame:
    return _fit_metric_trajectory(
        task,
        model,
        lr=lr,
        checkpoints=checkpoints,
        selected_checkpoints=None,
        loss=objective.loss,
        metric_name="val",
        batches=task.val_batches,
        evaluate=objective.validation,
    )


def fit_test_trajectory(
    task: Task,
    model: nn.Module,
    *,
    objective: Objective,
    lr: float,
    checkpoints: Iterable[int],
    test_checkpoints: Iterable[int],
) -> pd.DataFrame:
    return _fit_metric_trajectory(
        task,
        model,
        lr=lr,
        checkpoints=checkpoints,
        selected_checkpoints=test_checkpoints,
        loss=objective.loss,
        metric_name="test",
        batches=task.test_batches,
        evaluate=objective.test,
    )
