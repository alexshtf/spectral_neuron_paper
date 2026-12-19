"""Training and evaluation with FitStream.

For in-memory experiments, `fts.epoch_stream` performs the optimizer
updates. Solar power uses the same training set every epoch. Rainfall
resamples thresholds each epoch, and synthetic regression draws new
observations between checkpoints. For these last two studies,
`train_blocks` makes one pass over each new set of tensors.

HIGGS and Criteo read batches from memory-mapped arrays. Their event
source, `train_events`, supports both dense and sparse gradients and
pauses at specified numbers of examples.

The experiments augment these events with validation or test metrics.
For solar power and rainfall, `EarlyStopping.fit` uses validation scores
to decide when to stop and which model to restore.
"""

from .batches import Batch, BatchFactory, ResampledTask, TensorTask
from .events import evaluate_on, train_blocks, train_events, validate_checkpoints
from .metrics import (
    BINARY_OBJECTIVE,
    REGRESSION_OBJECTIVE,
    Objective,
    evaluate_binary,
    evaluate_regression,
    evaluating,
    rmse,
)
from .stopping import EarlyStopping

__all__ = [
    "BINARY_OBJECTIVE",
    "REGRESSION_OBJECTIVE",
    "Batch",
    "BatchFactory",
    "EarlyStopping",
    "Objective",
    "ResampledTask",
    "TensorTask",
    "evaluate_binary",
    "evaluate_on",
    "evaluate_regression",
    "evaluating",
    "rmse",
    "train_blocks",
    "train_events",
    "validate_checkpoints",
]
