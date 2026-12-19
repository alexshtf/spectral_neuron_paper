"""Draw training examples in minibatch order and evaluate the target in bulk.

For a given seed and batch size, increasing the number of full batches
should preserve the earlier ones. We draw each batch of inputs and then
its label noise, even when the noise scale is zero. Drawing all inputs
first would move the start of the noise sequence whenever the training
budget changed.

Once the draws are complete, we evaluate the NumPy target once for the
whole budget. FitStream then yields the resulting tensors in draw order.
Validation and test tensors stay fixed across checkpoints.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from math import isqrt

import fitstream as fts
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
    """Fix a random validation set and an equally spaced test grid, both noiseless."""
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
    """Cover both endpoints in one dimension or take the Cartesian square in two."""
    if input_dim == 1:
        return np.linspace(lower, upper, test_size)[:, None]
    side = isqrt(test_size)
    if not side or side**2 != test_size:
        raise ValueError("bivariate test_size must be a positive perfect square")
    grid = np.linspace(lower, upper, side)
    return np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1).reshape(-1, 2)


@dataclass(frozen=True)
class SyntheticTask:
    """Pair a repeatable stream of training examples with fixed evaluation tensors."""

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

    def train_batches(self, max_examples: int) -> Iterator[Batch]:
        """Sample once for the full budget so the spline needs only one vectorized call."""
        x, y = self._sample_training_data(max_examples)
        for xb, yb in fts.iter_batches(x, y, batch_size=self.batch_size, shuffle=False):
            yield (xb,), yb

    def _sample_training_data(self, max_examples: int) -> tuple[torch.Tensor, torch.Tensor]:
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
