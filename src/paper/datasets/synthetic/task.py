"""Reproducible training samples for synthetic regression.

When we extend a run from ten to twenty minibatches, we want the first
ten to contain exactly the same inputs and label noise. Drawing all the
inputs first would change where the noise draws begin in the random
sequence, even with the same seed.

We therefore draw each batch of inputs and its noise before starting
the next batch. With a fixed seed and batch size, this preserves every
complete minibatch in the shorter run. We sample the noise even at zero
variance so that changing the noise level also leaves the inputs unchanged.
"""

from collections.abc import Iterator, Sequence
from itertools import pairwise
from math import isqrt
from typing import Self

import numpy as np
import torch

from paper.training import Batch

from .targets import ArrayTarget, TargetSpec, make_target


class SyntheticTask:
    """A regression problem with fresh training samples and fixed evaluation sets.

    The callable `target` maps an array of points to one value per row.
    Training and validation points are uniform on the interval from
    `lower` to `upper` in each coordinate. Only the training responses
    include Gaussian noise.

    The `validation` and `test` attributes are pairs of input and response
    tensors. Test points lie on a regular grid. For a surface, `test_size`
    must be a perfect square, so 100 points give a 10 × 10 grid.
    """

    @classmethod
    def from_spec(cls, spec: TargetSpec, **sampling) -> Self:
        """Sample a random curve or surface over the domain on which it was constructed."""
        return cls(
            make_target(spec),
            input_dim=spec.input_dim,
            lower=spec.lower,
            upper=spec.upper,
            **sampling,
        )

    def __init__(
        self,
        target: ArrayTarget,
        *,
        input_dim: int,
        lower: float,
        upper: float,
        batch_size: int,
        val_size: int,
        test_size: int,
        validation_seed: int,
        train_seed: int,
        noise_std: float = 0.0,
    ):
        self.target = target
        self.input_dim = input_dim
        self.lower = lower
        self.upper = upper
        self.batch_size = batch_size
        self.train_seed = train_seed
        self.noise_std = noise_std

        rng = np.random.default_rng(validation_seed)
        self.validation = self._examples(rng.uniform(lower, upper, size=(val_size, input_dim)))
        self.test = self._examples(self._test_grid(test_size))

    def _test_grid(self, size: int) -> np.ndarray:
        """Return equally spaced points on an interval or their Cartesian product on a square."""
        if self.input_dim == 1:
            return np.linspace(self.lower, self.upper, size)[:, None]
        side = isqrt(size)
        if not side or side**2 != size:
            raise ValueError("bivariate test_size must be a positive perfect square")
        grid = np.linspace(self.lower, self.upper, side)
        return np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1).reshape(-1, 2)

    def training_blocks(self, checkpoints: Sequence[int]) -> Iterator[Batch]:
        """Yield the new observations between successive checkpoints.

        With checkpoints at 32 and 128 examples the first block contains
        32 rows and the second contains the remaining 96. Each block is a
        view of the same training sample.
        """
        x, y = self._sample_training_data(checkpoints[-1])
        for start, stop in pairwise((0, *checkpoints)):
            yield x[start:stop], y[start:stop]

    def _sample_training_data(self, max_examples: int) -> Batch:
        """Generate the input and response tensors for one training run.

        Only the random draws depend on minibatch boundaries. We evaluate
        `target` in a single vectorized call over the full sample.
        """
        rng = np.random.default_rng(self.train_seed)
        points = np.empty((max_examples, self.input_dim))
        noise = np.empty(max_examples)
        # Preserve the interleaved input/noise draws of the minibatch stream.
        for batch_start in range(0, max_examples, self.batch_size):
            batch = slice(batch_start, batch_start + self.batch_size)
            points[batch] = rng.uniform(self.lower, self.upper, size=points[batch].shape)
            noise[batch] = rng.normal(0.0, self.noise_std, size=noise[batch].shape)
        return self._examples(points, noise)

    def _examples(self, points: np.ndarray, noise: np.ndarray | float = 0.0) -> Batch:
        """Evaluate the target before rounding the points and responses to the training dtype."""
        values = self.target(points).reshape(-1) + noise
        dtype = torch.get_default_dtype()
        return torch.as_tensor(points, dtype=dtype), torch.as_tensor(values, dtype=dtype)
