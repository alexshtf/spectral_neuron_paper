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

from dataclasses import dataclass
from itertools import islice
from math import ceil, inf, isfinite

import fitstream as fts
import torch
from torch import nn

from .batches import BatchFactory, ResampledTask, TensorTask
from .events import evaluate_on, train_blocks
from .metrics import Loss, Objective


@dataclass(frozen=True, kw_only=True)
class EarlyStopping:
    """Validation schedule and stopping rule for a fixed training sample.

    Between checks we train for the fewest whole epochs that give at
    least `min_steps_per_check` updates. We stop after `patience` checks
    without an improvement exceeding `min_delta`, or after `max_checks`
    checks in total. The best model can precede the stopping epoch.
    """

    min_delta: float
    min_steps_per_check: int = 128
    patience: int = 6
    max_checks: int = 60

    def fit(
        self,
        model: nn.Module,
        task: TensorTask | ResampledTask,
        validation: BatchFactory,
        *,
        objective: Objective,
        lr: float,
    ) -> dict:
        """Train `model` and restore the earliest checkpoint with the lowest finite score.

        The result includes the score and its epoch, the total numbers
        of epochs and updates, and whether training reached the limit
        of `max_checks`. If no score is finite, we raise `ValueError`.
        """
        metric = objective.validation_metric
        steps_per_epoch = ceil(len(task.features) / task.batch_size)
        interval = ceil(self.min_steps_per_check / steps_per_epoch)
        epochs = _train_epochs(task, model, lr=lr, loss=objective.loss)
        checks = fts.pipe(
            islice(epochs, interval - 1, None, interval),
            fts.take(self.max_checks),
            fts.augment(evaluate_on("val", validation, objective.validation)),
            fts.augment(_finite_snapshots(metric)),
            fts.early_stop(metric, patience=self.patience, min_delta=self.min_delta),
        )
        score, best_epoch, last_epoch = _restore_best(model, checks, metric)
        return {
            metric: score,
            "best_epoch": best_epoch,
            "epochs_trained": last_epoch,
            "steps_trained": last_epoch * steps_per_epoch,
            "reached_cap": last_epoch == self.max_checks * interval,
        }


def _train_epochs(task: TensorTask | ResampledTask, model: nn.Module, *, lr: float, loss: Loss):
    """Shuffle fixed observations with FitStream or take each new sample in draw order."""
    if isinstance(task, TensorTask):
        return fts.epoch_stream(
            (task.features, task.targets),
            model,
            torch.optim.Adam(model.parameters(), lr=lr),
            loss,
            batch_size=task.batch_size,
            generator=torch.Generator().manual_seed(task.seed),
        )
    return train_blocks(task.epochs(), model, lr=lr, batch_size=task.batch_size, loss=loss)


def _finite_snapshots(metric: str):
    """Pass only finite validation scores to `fts.best_model`.

    We use positive infinity for a failed check. If the first score
    is NaN, a direct comparison with it would prevent any later score
    from resetting the patience counter.
    """
    best_model = fts.best_model(metric)

    def snapshot(event):
        if isfinite(event[metric]):
            return best_model(event)
        return {metric: inf, "best_state": None}

    return snapshot


def _restore_best(model: nn.Module, events, metric: str) -> tuple[float, int, int]:
    """Restore the earliest model with the lowest finite validation score.

    The return values are the minimum score, its epoch and the final
    training epoch. We keep the score history and only one model state.
    """
    history, best = fts.collect(
        events, include=["step", metric], reducers={"best_state": _last_valid}
    )
    if best["best_state"] is None:
        raise ValueError("No finite validation score during training")
    model.load_state_dict(best["best_state"])

    # Ties go to the earliest check, matching best_model's strict improvement rule.
    score, epoch = min((row[metric], row["step"]) for row in history)
    return score, epoch, history[-1]["step"]


def _last_valid(previous, current):
    return previous if current is None else current
