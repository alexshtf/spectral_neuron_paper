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
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from math import isqrt

import numpy as np
import torch

from paper.training import Batch

from .targets import ArrayTarget


def make_synthetic_task(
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
) -> SyntheticTask:
    """Generate a regression task for a univariate or bivariate function.

    We sample training and validation points uniformly between `lower`
    and `upper` in each coordinate. The callable `target` maps an array
    of points to one value per row. We add independent Gaussian noise
    with standard deviation `noise_std` only to the training values.

    The validation sample and the regular test grid remain fixed across
    checkpoints. For bivariate targets, `test_size` must be a positive
    perfect square. For example, `test_size=100` gives a 10 × 10 grid.
    """
    rng = np.random.default_rng(validation_seed)
    validation = rng.uniform(lower, upper, size=(val_size, input_dim))
    test = _test_grid(input_dim, lower, upper, test_size)

    tensor = partial(torch.as_tensor, dtype=torch.get_default_dtype())
    return SyntheticTask(
        target,
        input_dim,
        lower,
        upper,
        batch_size,
        train_seed,
        x_val=tensor(validation),
        y_val=tensor(target(validation)).reshape(-1),
        x_test=tensor(test),
        y_test=tensor(target(test)).reshape(-1),
        noise_std=noise_std,
    )


make_univariate_task = partial(make_synthetic_task, input_dim=1)
make_bivariate_task = partial(make_synthetic_task, input_dim=2)


def _test_grid(input_dim: int, lower: float, upper: float, test_size: int) -> np.ndarray:
    """Return the points of a regular grid, with one row per point."""
    if input_dim == 1:
        return np.linspace(lower, upper, test_size)[:, None]
    side = isqrt(test_size)
    if not side or side**2 != test_size:
        raise ValueError("bivariate test_size must be a positive perfect square")
    grid = np.linspace(lower, upper, side)
    return np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1).reshape(-1, 2)


@dataclass(frozen=True)
class SyntheticTask:
    """A target function and sampling parameters with fixed validation and test tensors."""

    target: ArrayTarget
    input_dim: int
    lower: float
    upper: float
    batch_size: int
    train_seed: int
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    noise_std: float = 0.0

    def training_blocks(self, checkpoints: Sequence[int]) -> Iterator[Batch]:
        """Yield the new observations between successive checkpoints.

        With checkpoints at 32 and 128 examples the first block contains
        32 rows and the second contains the remaining 96. Each block is a
        view of the same training sample.
        """
        x, y = self._sample_training_data(checkpoints[-1])
        for start, stop in pairwise((0, *checkpoints)):
            yield x[start:stop], y[start:stop]

    def _sample_training_data(self, max_examples: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate the input and response tensors for one training run.

        Only the random draws depend on minibatch boundaries. We evaluate
        `target` in a single vectorized call over the full sample.
        """
        rng = np.random.default_rng(self.train_seed)
        x_np = np.empty((max_examples, self.input_dim))
        noise = np.empty(max_examples)
        # Preserve the interleaved input/noise draws of the minibatch stream.
        for batch_start in range(0, max_examples, self.batch_size):
            size = min(self.batch_size, max_examples - batch_start)
            batch = slice(batch_start, batch_start + size)
            x_np[batch] = rng.uniform(
                self.lower,
                self.upper,
                size=(size, self.input_dim),
            )
            noise[batch] = rng.normal(0.0, self.noise_std, size=size)

        x = torch.as_tensor(x_np, dtype=torch.get_default_dtype())
        y = torch.as_tensor(self.target(x_np).reshape(-1) + noise, dtype=x.dtype)
        return x, y
