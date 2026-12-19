"""A batch is a pair (inputs, labels), with inputs passed as model(*inputs).

Dense tasks supply (x,). Sparse tasks supply (ids,) or (ids, weights).
Both produce one prediction per label. A BatchFactory starts a new
iteration over a split each time a checkpoint needs evaluation.
"""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import nn

type ModelInputs = tuple[torch.Tensor, ...]
type Batch = tuple[ModelInputs, torch.Tensor]
type BatchFactory = Callable[[], Iterable[Batch]]


class TrainingTask(Protocol):
    """Yield exactly the requested number of training examples in minibatches."""

    def train_batches(self, max_examples: int) -> Iterator[Batch]: ...


class SplitTask(TrainingTask, Protocol):
    """Provide fresh validation and test iterators alongside the training stream."""

    def val_batches(self) -> Iterator[Batch]: ...

    def test_batches(self) -> Iterator[Batch]: ...


class ResampledTask(TrainingTask, Protocol):
    """Each epoch generates new examples from the same rows of features."""

    features: torch.Tensor
    batch_size: int


@dataclass(frozen=True)
class TensorTask:
    """Fixed in-memory examples, shuffled once per epoch."""

    features: torch.Tensor
    targets: torch.Tensor
    seed: int
    batch_size: int


def predict_batch(model: nn.Module, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Check shapes before a loss can broadcast one prediction across multiple labels."""
    inputs, labels = batch
    predictions = model(*inputs)
    if predictions.shape != labels.shape:
        raise ValueError(f"prediction and label shapes differ: {predictions.shape}, {labels.shape}")
    return predictions, labels
