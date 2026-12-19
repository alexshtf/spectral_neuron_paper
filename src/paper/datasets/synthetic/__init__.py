"""Measure how closely a spectral neuron can fit a known function.

TargetSpec fixes the shape family, complexity, seed and interval. make_target
returns a NumPy function of one or two inputs. Complexity counts grid points
per axis, or spline coefficients per axis for the monotone-both family.

make_synthetic_task fixes the validation and test examples. Training and
validation inputs are uniform draws, with optional Gaussian label noise
only in training. The test set uses exact function values on an equally
spaced line or square grid, so a comparison covers the whole domain.

SyntheticTask converts inputs of shape (B, input_dim) and B labels to
tensors. Reusing the training seed pairs the samples across model fits.
"""

from .targets import ArrayTarget, TargetKind, TargetSpec, make_bivariate_target, make_target
from .task import SyntheticTask, make_bivariate_task, make_synthetic_task, make_univariate_task

__all__ = [
    "ArrayTarget",
    "SyntheticTask",
    "TargetKind",
    "TargetSpec",
    "make_bivariate_target",
    "make_bivariate_task",
    "make_synthetic_task",
    "make_target",
    "make_univariate_task",
]
