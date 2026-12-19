"""Validation and early stopping after blocks of complete epochs."""

from itertools import islice
from math import ceil, isfinite

import fitstream as fts
import torch
from torch import nn

from .batches import BatchFactory, ResampledTask, TensorTask
from .events import evaluate_on, train_events
from .metrics import Objective


def epoch_checkpoints(
    task: TensorTask | ResampledTask,
    model: nn.Module,
    *,
    lr: float,
    objective: Objective,
    epochs_per_check: int,
    max_checks: int,
):
    """Yield the model after each block of complete epochs."""
    if isinstance(task, TensorTask):
        epochs = fts.epoch_stream(
            (task.features, task.targets),
            model,
            torch.optim.Adam(model.parameters(), lr=lr),
            objective.loss,
            batch_size=task.batch_size,
            generator=torch.Generator().manual_seed(task.seed),
        )
        checks = islice(epochs, epochs_per_check - 1, None, epochs_per_check)
        return fts.take(max_checks)(checks)

    # Resampled tasks construct new examples inside each minibatch.
    interval = len(task.features) * epochs_per_check
    return train_events(
        task,
        model,
        lr=lr,
        loss=objective.loss,
        checkpoints=range(interval, interval * (max_checks + 1), interval),
    )


def fit_until_plateau(
    model: nn.Module,
    task: TensorTask | ResampledTask,
    validation: BatchFactory,
    *,
    objective: Objective,
    lr: float,
    min_steps_per_check: int,
    max_checks: int,
    patience: int,
    min_delta: float,
) -> dict:
    """Stop on validation plateaus and restore the best finite checkpoint."""
    metric = objective.validation_metric
    steps_per_epoch = ceil(len(task.features) / task.batch_size)
    epochs_per_check = ceil(min_steps_per_check / steps_per_epoch)
    best_model = fts.best_model(metric)

    def snapshot(event):
        # Failed checks count toward patience but cannot replace a finite checkpoint.
        return best_model(event) if isfinite(event[metric]) else {"best_state": None}

    events = fts.pipe(
        epoch_checkpoints(
            task,
            model,
            lr=lr,
            objective=objective,
            epochs_per_check=epochs_per_check,
            max_checks=max_checks,
        ),
        fts.augment(evaluate_on("val", validation, objective.validation)),
        fts.early_stop(metric, patience=patience, min_delta=min_delta),
        fts.augment(snapshot),
    )
    # Patience uses min_delta. The snapshot always follows the strict minimum.
    history, best = fts.collect(
        events,
        include=[metric],
        reducers={"best_state": lambda previous, current: previous if current is None else current},
    )
    if best["best_state"] is None:
        raise ValueError("No finite validation score during training")
    model.load_state_dict(best["best_state"])
    best_score, best_check = min(
        (row[metric], index) for index, row in enumerate(history, 1) if isfinite(row[metric])
    )
    epochs = len(history) * epochs_per_check
    return {
        metric: best_score,
        "best_epoch": best_check * epochs_per_check,
        "epochs_trained": epochs,
        "steps_trained": epochs * steps_per_epoch,
        "reached_cap": len(history) == max_checks,
    }
