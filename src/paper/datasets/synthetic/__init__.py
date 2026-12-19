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

The seed in `TargetSpec` determines the curve. With `SyntheticTask.from_spec`
we can vary the training and validation samples independently while
keeping the curve fixed. The task adds optional Gaussian noise to training
responses and evaluates the exact target on a regular test grid.
"""

from .targets import ArrayTarget, TargetKind, TargetSpec, make_target
from .task import SyntheticTask

__all__ = [
    "ArrayTarget",
    "SyntheticTask",
    "TargetKind",
    "TargetSpec",
    "make_target",
]
