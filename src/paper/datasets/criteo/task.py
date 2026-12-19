"""Gather sparse minibatches and restore global feature IDs."""

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch

from paper.datasets import ShuffledEpochs
from paper.datasets.shuffling import batch_slices
from paper.training import Batch

from .encoding import EncodedData, EncodedSplit, load_encoded


@dataclass(frozen=True)
class CriteoTask:
    """Gather shuffled training rows and two sequential slices of the holdout.

    The training iterator opens its own memory maps. Validation and test
    reuse one mapping across all checkpoints of a fit.
    """

    data: EncodedData
    order: ShuffledEpochs
    batch_size: int

    def train_batches(self, max_examples: int) -> Iterator[Batch]:
        train = load_encoded(self.data.train_path)
        for rows in self.order.batches(max_examples, self.batch_size):
            yield self._batch(train, rows)

    def val_batches(self) -> Iterator[Batch]:
        for rows in batch_slices(0, self.data.validation_rows, self.batch_size):
            yield self._batch(self.holdout, rows)

    def test_batches(self) -> Iterator[Batch]:
        for rows in batch_slices(
            self.data.validation_rows, len(self.holdout.labels), self.batch_size
        ):
            yield self._batch(self.holdout, rows)

    def _batch(
        self,
        split: EncodedSplit,
        rows: slice | np.ndarray,
    ) -> Batch:
        """Widen IDs before adding offsets so the global index fits in int32."""
        ids = np.asarray(split.feature_ids[rows], dtype=np.int32)
        ids += self.offsets
        inputs = (torch.from_numpy(ids),)
        if split.feature_values is not None:
            inputs += (torch.from_numpy(split.feature_values[rows]),)
        return inputs, torch.from_numpy(split.labels[rows].astype(np.float32))

    @cached_property
    def holdout(self) -> EncodedSplit:
        return load_encoded(self.data.holdout_path)

    @cached_property
    def offsets(self) -> np.ndarray:
        return np.asarray(self.data.field_offsets, dtype=np.int32)
