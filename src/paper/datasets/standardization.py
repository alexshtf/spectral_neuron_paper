"""Feature standardization for HIGGS, solar power and rainfall.

The HIGGS training split is fixed, so all fits use the statistics saved
in the dataset cache. For solar power and rainfall we estimate them
separately for each sample of days or stations. In all three studies
we use the training statistics unchanged on the validation and test sets.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Standardizer:
    """Column means and population standard deviations estimated on the training set.

    For a constant feature we use a scale of one, so the transformation
    only centers that feature.
    """

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, features: np.ndarray) -> Standardizer:
        mean = features.mean(axis=0, dtype=np.float64)
        scale = features.std(axis=0, dtype=np.float64, mean=mean[None, :])
        # Center constant columns without dividing by zero.
        scale[scale == 0] = 1
        return cls(mean, scale)

    def transform(self, features: np.ndarray) -> np.ndarray:
        # Subtraction makes a copy even when features is a view of a memory map.
        centered = features - self.mean
        centered /= self.scale
        return centered
