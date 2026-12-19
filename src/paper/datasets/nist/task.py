"""Chronological evaluation of solar power predictions.

Measurements a minute apart often describe nearly identical conditions.
We therefore keep whole operating days together, drawing nested training
samples from the earliest 80% of days. All models use the same later
dates for validation and testing.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import fitstream as fts
import numpy as np
import pandas as pd
import torch
from torch import nn

from paper.datasets import Standardizer
from paper.training import Batch, TensorTask, evaluate_regression

FEATURES = ["ambient_c", "wind_m_s", "irradiance_w_m2", "module_c"]
RATED_DC_KW = 271.0


def prepare_split(path: Path, directory: Path) -> DaySplit:
    """Index the operating days and write the time-ordered measurements to `minutes.npy`.

    We negate module temperature and normalize DC power once for all
    workers. Feature standardization depends on the training sample, so
    `prepare_task` performs it separately for each fit.
    """
    data = pd.read_parquet(path).sort_values("timestamp")
    days = data.timestamp.dt.normalize()
    dates = days.unique()
    val_start, test_start = 8 * len(dates) // 10, 9 * len(dates) // 10
    if not 0 < val_start < test_start < len(dates):
        raise ValueError("Need enough distinct days for an 80/10/10 split")

    # Share one sorted array between workers. The last two inputs must both
    # have increasing effects, so use negative module temperature.
    minutes = data[[*FEATURES, "dc_kw"]].to_numpy(dtype=np.float32, copy=True)
    minutes[:, FEATURES.index("module_c")] *= -1
    minutes[:, -1] /= RATED_DC_KW
    file = directory / "minutes.npy"
    np.save(file, np.ascontiguousarray(minutes))
    offsets = days.searchsorted(dates)
    return DaySplit(
        file,
        offsets[: val_start + 1],
        int(offsets[test_start]),
        dates[val_start].date(),
        dates[test_start].date(),
    )


def prepare_task(
    split: DaySplit,
    days: int,
    *,
    seed: int,
    batch_size: int,
    evaluation: bool,
) -> tuple[TensorTask, PowerHoldout, PowerHoldout | None]:
    """Prepare the training task, validation set and optional test set for one fit.

    The training sample includes every usable minute on the selected
    days. We use its feature means and standard deviations to standardize
    all three sets. During tuning (`evaluation=False`) the third result
    is `None`.
    """
    minutes = np.load(split.path, mmap_mode="r")
    offsets = split.train_offsets
    train = np.concatenate(
        [minutes[offsets[i] : offsets[i + 1]] for i in split.training_days(days, seed)]
    )
    scaler = Standardizer.fit(train[:, :-1])
    task = TensorTask(*_tensors(train, scaler), seed, batch_size)
    validation = PowerHoldout(*_tensors(minutes[offsets[-1] : split.test_start], scaler))
    test = PowerHoldout(*_tensors(minutes[split.test_start :], scaler)) if evaluation else None
    return task, validation, test


def _tensors(rows: np.ndarray, scaler: Standardizer) -> tuple[torch.Tensor, torch.Tensor]:
    """Standardize the four inputs and preserve the power values in the last column."""
    features = scaler.transform(rows[:, :-1])
    return torch.tensor(features, dtype=torch.float32), torch.tensor(rows[:, -1])


@dataclass(frozen=True)
class DaySplit:
    """Row offsets for variable-length operating days and the two evaluation periods.

    Training day `i` occupies the slice `train_offsets[i]:train_offsets[i + 1]`
    of the minute array. The last offset marks the start of validation.
    """

    path: Path
    train_offsets: np.ndarray
    test_start: int
    first_validation_date: date
    first_test_date: date

    def training_days(self, count: int, seed: int) -> np.ndarray:
        """Return the first `count` training days in the permutation determined by `seed`."""
        if not 1 <= count <= self.pool_size:
            raise ValueError(f"Requested {count} days from {self.pool_size}")
        return np.random.default_rng(seed).permutation(self.pool_size)[:count]

    @property
    def pool_size(self) -> int:
        return len(self.train_offsets) - 1


@dataclass
class PowerHoldout:
    """A validation or test period in which every operating minute has equal weight."""

    features: torch.Tensor
    targets: torch.Tensor

    def evaluate(self, model: nn.Module) -> dict[str, float]:
        """Return the RMSE as a fraction of the array's rated DC power."""
        return {"test_rmse": evaluate_regression(model, self.batches())["rmse"]}

    def batches(self) -> Iterator[Batch]:
        for x, y in fts.iter_batches(self.features, self.targets, batch_size=8192, shuffle=False):
            yield (x,), y
