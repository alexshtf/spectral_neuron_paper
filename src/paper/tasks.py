from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from math import isqrt
from typing import Protocol

import fitstream as fts
import numpy as np
import torch

from paper.targets import ArrayTarget

type ModelInputs = tuple[torch.Tensor, ...]
type Batch = tuple[ModelInputs, torch.Tensor]


class TrainTask(Protocol):
    def train_batches(self, max_examples: int) -> Iterator[Batch]: ...


class Task(TrainTask, Protocol):
    def val_batches(self) -> Iterator[Batch]: ...

    def test_batches(self) -> Iterator[Batch]: ...


@dataclass(frozen=True)
class TensorTask:
    """Fixed in-memory examples, shuffled once per epoch."""

    features: torch.Tensor
    targets: torch.Tensor
    seed: int
    batch_size: int


@dataclass(frozen=True)
class SyntheticTask:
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
        for xb, yb in fts.iter_batches(x, y, batch_size=self.batch_size, shuffle=False):
            yield (xb,), yb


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
    """Random validation points and a noiseless, equally spaced test grid."""
    rng = np.random.default_rng(validation_seed)
    validation = rng.uniform(lower, upper, size=(val_size, input_dim))
    if input_dim == 1:
        test = np.linspace(lower, upper, test_size)[:, None]
    else:
        side = isqrt(test_size)
        if not side or side**2 != test_size:
            raise ValueError("bivariate test_size must be a positive perfect square")
        grid = np.linspace(lower, upper, side)
        test = np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1).reshape(-1, 2)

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
