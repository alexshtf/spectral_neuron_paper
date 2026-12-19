"""Standardized dense minibatches from the HIGGS corpus."""

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch

from paper.datasets.shuffling import batch_slices
from paper.training import Batch

from .corpus import HiggsCorpus


@dataclass(frozen=True)
class HiggsTask:
    """Stream normalized training batches and make repeatable passes over both holdouts."""

    corpus: HiggsCorpus
    data_seed: int
    batch_size: int

    def train_batches(self, max_examples: int) -> Iterator[Batch]:
        order = self.corpus.shuffled_epochs(self.data_seed)
        return self._batches(order.batches(max_examples, self.batch_size))

    def val_batches(self) -> Iterator[Batch]:
        return self._batches(
            batch_slices(self.corpus.train_stop, self.corpus.val_stop, self.batch_size)
        )

    def test_batches(self) -> Iterator[Batch]:
        return self._batches(batch_slices(self.corpus.val_stop, self.corpus.rows, self.batch_size))

    def _batches(self, indices) -> Iterator[Batch]:
        """Normalize a private copy because sequential slices share the raw memory map."""
        features, labels = self.arrays
        mean, scale = self.normalization
        for rows in indices:
            x = np.array(features[rows], copy=True)
            x -= mean
            x /= scale
            yield (torch.from_numpy(x),), torch.from_numpy(labels[rows].astype(np.float32))

    @cached_property
    def arrays(self):
        return self.corpus.features(), self.corpus.labels()

    @cached_property
    def normalization(self):
        return np.asarray((self.corpus.feature_mean, self.corpus.feature_scale), dtype=np.float32)

    def __reduce__(self):
        # Reopen memory maps in the receiving process.
        return type(self), (self.corpus, self.data_seed, self.batch_size)
