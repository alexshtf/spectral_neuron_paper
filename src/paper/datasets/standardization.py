"""Scale NIST and rainfall inputs using only the current training subset."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Standardizer:
    """Column means and population standard deviations shared by all three splits.

    Each sample size and data seed selects a new training subset. Fit once
    on those observations and reuse the same transform for both holdouts.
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
