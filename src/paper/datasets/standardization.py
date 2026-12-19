"""Feature standardization for solar power and rainfall.

Each subset of training days or stations has its own `Standardizer`.
We use it unchanged on the validation and test sets so that no held-out
observation contributes to the estimated means or standard deviations.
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
        scale = features.std(axis=0, dtype=np.float64)
        # Center constant columns without dividing by zero.
        scale[scale == 0] = 1
        return cls(mean, scale)

    def transform(self, features: np.ndarray) -> np.ndarray:
        return (features - self.mean) / self.scale
