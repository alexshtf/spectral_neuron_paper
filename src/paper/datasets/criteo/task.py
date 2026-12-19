"""Minibatches of Criteo impressions for sparse classifiers.

Each impression activates one feature per field. Both encodings supply
an integer tensor of embedding indices of shape `(n, 39)` and a vector
of `n` click labels. The hybrid encoding also supplies one weight per
index. All weights in the bucket encoding are implicitly one.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch

from paper.datasets.corpus import CorpusTask

from .corpus import NUM_NUMERIC_FIELDS, CriteoCorpus
from .encoding import EncodedData


@dataclass(frozen=True)
class CriteoTask(CorpusTask[CriteoCorpus]):
    """A sample of impressions represented with a fixed feature encoding."""

    encoding: EncodedData

    def _inputs(self, rows):
        ids, numeric_weights = self.arrays
        indices = torch.from_numpy(ids[rows] + self.encoding.field_offsets)
        if numeric_weights is None:
            return (indices,)

        weights = np.ones(indices.shape, dtype=np.float32)
        weights[:, :NUM_NUMERIC_FIELDS] = numeric_weights[rows]
        return indices, torch.from_numpy(weights)

    @cached_property
    def arrays(self):
        return self.encoding.arrays()
