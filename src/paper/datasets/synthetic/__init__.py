"""Synthetic regression with known target functions.

We fit a model to observations of a random curve or surface. Knowing
the target function lets us measure approximation error throughout its
domain, even when the training observations are noisy.

In this example, `make_target` constructs a monotone piecewise cubic
interpolant through five increasing values at −4, −2, 0, 2 and 4.
We evaluate the resulting function `f` at 100 equally spaced points.

>>> import numpy as np
>>> from paper.datasets.synthetic import TargetSpec, make_target
>>> spec = TargetSpec("monotone", complexity=5, seed=42)
>>> f = make_target(spec)
>>> x = np.linspace(spec.lower, spec.upper, 100)[:, None]
>>> f(x).shape
(100,)

The seed in `TargetSpec` determines the curve. Given `f`, `make_synthetic_task`
uses separate seeds for the uniform training and validation samples.
It adds optional Gaussian noise only to the training responses. The test
set contains exact values of `f` on a regular grid.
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
