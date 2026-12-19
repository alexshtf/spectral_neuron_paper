"""Training and evaluation with FitStream.

Synthetic regression, HIGGS and Criteo use checkpoints defined by the
number of examples processed. At each checkpoint `train_events` yields
a FitStream event containing the model, update count and training time.
The experiment can evaluate the model before training resumes.

For solar power and rainfall we fix the training sample and choose the
number of epochs by validation. The function `fit_until_plateau` checks
the score after blocks of complete epochs and restores the model with
the lowest finite validation score.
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
