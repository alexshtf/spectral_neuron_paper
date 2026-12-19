"""Fit scalar predictors with FitStream using one of two training budgets.

For an exact number of examples, train_events yields the live model at
each requested budget. Compose it with fts.augment(evaluate_on(...)) to
score a fresh pass over a split before the next update.

For a fixed set of observations, fit_until_plateau checks validation
scores after blocks of whole epochs and restores the best model. Both
paths use the same batch convention and objectives. The experiment
decides when it is appropriate to evaluate the test set.
"""

from .batches import Batch, BatchFactory, ResampledTask, SplitTask, TensorTask, TrainingTask
from .events import evaluate_on, train_events, validate_checkpoints
from .metrics import (
    BINARY_OBJECTIVE,
    REGRESSION_OBJECTIVE,
    Objective,
    evaluate_binary,
    evaluate_regression,
    evaluating,
    rmse,
)
from .stopping import epoch_checkpoints, fit_until_plateau

__all__ = [
    "BINARY_OBJECTIVE",
    "REGRESSION_OBJECTIVE",
    "Batch",
    "BatchFactory",
    "Objective",
    "ResampledTask",
    "SplitTask",
    "TensorTask",
    "TrainingTask",
    "epoch_checkpoints",
    "evaluate_binary",
    "evaluate_on",
    "evaluate_regression",
    "evaluating",
    "fit_until_plateau",
    "rmse",
    "train_events",
    "validate_checkpoints",
]
