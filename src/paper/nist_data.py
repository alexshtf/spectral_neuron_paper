"""Nested training days and chronological holdouts for the NIST ground array."""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import fitstream as fts
import numpy as np
import pandas as pd
import torch
from torch import nn

from paper.tasks import Batch
from paper.training import evaluate_regression


FEATURES = ["ambient_c", "wind_m_s", "irradiance_w_m2", "module_c"]
RATED_DC_KW = 271.0


@dataclass(frozen=True)
class DaySplit:
    path: Path
    train_offsets: np.ndarray
    test_start: int
    first_validation_date: date
    first_test_date: date

    @property
    def pool_size(self) -> int:
        return len(self.train_offsets) - 1

    def training_days(self, count: int, seed: int) -> np.ndarray:
        if not 1 <= count <= self.pool_size:
            raise ValueError(f"Requested {count} days from {self.pool_size}")
        return np.random.default_rng(seed).permutation(self.pool_size)[:count]


def prepare_split(path: Path, directory: Path) -> DaySplit:
    data = pd.read_parquet(path).sort_values("timestamp")
    days = data.timestamp.dt.normalize()
    dates = days.unique()
    val, test = 8 * len(dates) // 10, 9 * len(dates) // 10
    if not 0 < val < test < len(dates):
        raise ValueError("Need enough distinct days for an 80/10/10 split")

    # Share one sorted array between workers. The last two inputs must both
    # have increasing effects, so use negative module temperature.
    minutes = data[[*FEATURES, "dc_kw"]].to_numpy(dtype=np.float32, copy=True)
    minutes[:, -2] *= -1
    minutes[:, -1] /= RATED_DC_KW
    file = directory / "minutes.npy"
    np.save(file, np.ascontiguousarray(minutes))
    offsets = days.searchsorted(dates)
    return DaySplit(
        file,
        offsets[: val + 1],
        int(offsets[test]),
        dates[val].date(),
        dates[test].date(),
    )


@dataclass
class PowerTask:
    features: torch.Tensor
    targets: torch.Tensor
    seed: int
    batch_size: int

    def train_batches(self, max_examples: int) -> Iterator[Batch]:
        rng = torch.Generator().manual_seed(self.seed)
        while max_examples:
            for x, y in fts.iter_batches(
                self.features, self.targets, batch_size=self.batch_size, generator=rng
            ):
                size = min(len(y), max_examples)
                yield (x[:size],), y[:size]
                max_examples -= size
                if not max_examples:
                    return


@dataclass
class PowerHoldout:
    features: torch.Tensor
    targets: torch.Tensor

    def batches(self) -> Iterator[Batch]:
        for x, y in fts.iter_batches(
            self.features, self.targets, batch_size=8192, shuffle=False
        ):
            yield (x,), y

    def evaluate(self, model: nn.Module) -> dict[str, float]:
        return {"test_rmse": evaluate_regression(model, self.batches())["rmse"]}


def prepare_task(
    split: DaySplit,
    days: int,
    *,
    seed: int,
    batch_size: int,
    evaluation: bool,
) -> tuple[PowerTask, PowerHoldout, PowerHoldout | None]:
    minutes = np.load(split.path, mmap_mode="r")
    offsets = split.train_offsets
    train = np.concatenate([
        minutes[offsets[i] : offsets[i + 1]] for i in split.training_days(days, seed)
    ])
    mean = train[:, :-1].mean(axis=0, dtype=np.float64)
    scale = train[:, :-1].std(axis=0, dtype=np.float64)
    scale[scale == 0] = 1

    def tensors(rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        x = (rows[:, :-1] - mean) / scale
        return torch.tensor(x, dtype=torch.float32), torch.tensor(rows[:, -1])

    task = PowerTask(*tensors(train), seed, batch_size)
    validation = PowerHoldout(*tensors(minutes[offsets[-1] : split.test_start]))
    test = PowerHoldout(*tensors(minutes[split.test_start :])) if evaluation else None
    return task, validation, test
