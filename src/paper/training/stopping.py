"""Early stopping and selection of the best checkpoint.

Suppose the validation loss drops from 0.30000 to 0.29999. The new
model may be the best so far even if the improvement is too small to
justify extending training.

FitStream's `fts.early_stop` resets its counter only when the score
decreases by more than `min_delta` relative to the last reset. If that
reset was at 0.30000 and `min_delta=0.0001`, the decrease above counts
toward the stopping limit.

We use `fts.best_model` to track the lowest finite score independently.
It saves the model on every strict improvement, including one at the
final validation check.
"""

from itertools import islice
from math import ceil, isfinite

import fitstream as fts
import torch
from torch import nn

from .batches import BatchFactory, ResampledTask, TensorTask
from .events import evaluate_on, train_events
from .metrics import Objective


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
    """Train with early stopping and restore the best model in place.

    Between validation checks we train for the fewest whole epochs that
    give at least `min_steps_per_check` updates. Training ends after
    `patience` consecutive checks without sufficient improvement or
    `max_checks` checks in total, whichever comes first.

    The result reports the lowest finite score and the first epoch at
    which we observed it (`best_epoch`). The totals `epochs_trained` and
    `steps_trained` include any subsequent training. The flag `reached_cap`
    indicates whether we used all `max_checks` checks. If no score is
    finite, the function raises `ValueError`.
    """
    metric = objective.validation_metric
    steps_per_epoch = ceil(len(task.features) / task.batch_size)
    epochs_per_check = ceil(min_steps_per_check / steps_per_epoch)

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
        fts.augment(_finite_snapshots(metric)),
    )
    best_score, best_check, checks = _restore_best(model, events, metric)
    epochs = checks * epochs_per_check
    return {
        metric: best_score,
        "best_epoch": best_check * epochs_per_check,
        "epochs_trained": epochs,
        "steps_trained": epochs * steps_per_epoch,
        "reached_cap": checks == max_checks,
    }


def epoch_checkpoints(
    task: TensorTask | ResampledTask,
    model: nn.Module,
    *,
    lr: float,
    objective: Objective,
    epochs_per_check: int,
    max_checks: int,
):
    """Return one event per block of `epochs_per_check` complete epochs.

    For fixed tensors we take the final `fts.epoch_stream` event in each
    block. The rainfall task draws new thresholds on each pass, so we
    use `train_events` with the equivalent cumulative example counts.
    Both methods include the last batch of each epoch even when it is
    shorter than the others.
    """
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


def _finite_snapshots(metric: str):
    """Pass only finite validation scores to `fts.best_model`.

    After a finite reference score, `NaN` and positive infinity still
    count toward the early stopping limit. Neither can replace the
    previously saved state.
    """
    best_model = fts.best_model(metric)

    def snapshot(event):
        return best_model(event) if isfinite(event[metric]) else {"best_state": None}

    return snapshot


def _restore_best(model: nn.Module, events, metric: str) -> tuple[float, int, int]:
    """Restore the earliest model with the lowest finite validation score.

    Return that score, its one-based check number and the total number
    of checks. We retain the score history and only one model state.
    """
    history, best = fts.collect(events, include=[metric], reducers={"best_state": _last_valid})
    if best["best_state"] is None:
        raise ValueError("No finite validation score during training")
    model.load_state_dict(best["best_state"])

    # Ties go to the earliest check, matching best_model's strict improvement rule.
    score, check = min(
        (row[metric], index) for index, row in enumerate(history, 1) if isfinite(row[metric])
    )
    return score, check, len(history)


def _last_valid(previous, current):
    return previous if current is None else current
