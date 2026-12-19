"""Minibatches follow FitStream's convention of placing the labels last.

For example, a dense model receives `x` from a batch `(x, labels)`.
Criteo supplies `(ids, labels)` or `(ids, weights, labels)`, depending
on the encoding. In each case we pass all tensors preceding the labels
to the model in order.

A `BatchFactory` returns a fresh iterable on each call so we can evaluate
the same observations at successive checkpoints.
"""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import nn

type Batch = tuple[torch.Tensor, ...]
type BatchFactory = Callable[[], Iterable[Batch]]


class TrainingTask(Protocol):
    """A source of minibatches for a single training run.

    `train_batches(max_examples)` must yield exactly `max_examples`
    observations in total, allowing a shorter final batch.
    """

    def train_batches(self, max_examples: int) -> Iterator[Batch]: ...


class SplitTask(TrainingTask, Protocol):
    """A training task that also supplies separate iterators for validation and testing."""

    def val_batches(self) -> Iterator[Batch]: ...

    def test_batches(self) -> Iterator[Batch]: ...


class ResampledTask(TrainingTask, Protocol):
    """A task that can generate a new training example on each visit to a row.

    For example, the rainfall task pairs the same observed depth with a
    new threshold on each pass. An epoch still consists of one visit to
    each row of `features`.
    """

    features: torch.Tensor
    batch_size: int


@dataclass(frozen=True)
class TensorTask:
    """A fixed set of inputs and targets that FitStream shuffles at the start of each epoch."""

    features: torch.Tensor
    targets: torch.Tensor
    seed: int
    batch_size: int


def predict_batch(model: nn.Module, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Return predictions and labels, checking that their shapes agree.

    This prevents accidental broadcasting of `(n, 1)` predictions against
    `(n,)` labels into an `(n, n)` array of pairwise errors.
    """
    *inputs, labels = batch
    predictions = model(*inputs)
    if predictions.shape != labels.shape:
        raise ValueError(f"prediction and label shapes differ: {predictions.shape}, {labels.shape}")
    return predictions, labels
