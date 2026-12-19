"""Minibatches of Criteo impressions for sparse classifiers.

Both encodings supply an integer tensor of feature IDs with shape
`(n, 39)` and a vector of `n` click labels. The hybrid encoding adds
a weight tensor of shape `(n, 39)`. The bucket encoding has implicit
unit weights.
"""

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
    """The encoded impressions, training order and batch size for one fit.

    Validation and test rows occupy consecutive ranges of the same
    arrays, which remain open across checkpoints.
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
        """Convert each field's IDs to 32-bit indices into the shared embedding table."""
        ids = np.asarray(split.feature_ids[rows], dtype=np.int32)
        ids += self.offsets
        labels = torch.from_numpy(split.labels[rows].astype(np.float32))
        if split.feature_values is None:
            return torch.from_numpy(ids), labels
        return torch.from_numpy(ids), torch.from_numpy(split.feature_values[rows]), labels

    @cached_property
    def holdout(self) -> EncodedSplit:
        return load_encoded(self.data.holdout_path)

    @cached_property
    def offsets(self) -> np.ndarray:
        return np.asarray(self.data.field_offsets, dtype=np.int32)
