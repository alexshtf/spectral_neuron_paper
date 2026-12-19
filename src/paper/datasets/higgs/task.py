"""Minibatches of standardized HIGGS events.

Each batch contains features of shape `(n, 28)` and labels of shape `(n,)`.
We standardize one batch at a time to avoid duplicating the raw arrays.
"""

from functools import cached_property

import numpy as np
import torch

from paper.datasets import CorpusTask, Standardizer

from .corpus import HiggsCorpus


class HiggsTask(CorpusTask[HiggsCorpus]):
    """Standardize all three splits with the training means and standard deviations."""

    def _inputs(self, rows):
        features, scaler = self.arrays
        return (torch.from_numpy(scaler.transform(features[rows])),)

    @cached_property
    def arrays(self):
        mean = np.asarray(self.corpus.feature_mean, dtype=np.float32)
        scale = np.asarray(self.corpus.feature_scale, dtype=np.float32)
        return self.corpus.features(), Standardizer(mean, scale)
