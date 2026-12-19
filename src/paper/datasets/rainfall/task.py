"""Station holdouts and exceedance queries for annual rainfall maxima."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import log, sqrt
from pathlib import Path

import fitstream as fts
import numpy as np
import pandas as pd
import torch
from torch import nn

from paper.datasets import Standardizer
from paper.training import Batch, evaluating

FEATURES = ["geo_x", "geo_y", "geo_z", "elevation_m", "year", "log_duration"]
NUM_FEATURES = len(FEATURES) + 1
# Fixed physical range, independent of rainfall at held-out stations.
# Powers of two keep exact ties (e.g. 32 mm) in the positive class.
GRID_MM = np.exp2(np.arange(0, 8.5, 0.5))
LOG_MIN, LOG_MAX = log(GRID_MM[0]), log(GRID_MM[-1])


def prepare_task(
    path: Path,
    split: StationSplit,
    stations: int,
    *,
    seed: int,
    batch_size: int,
    evaluation: bool,
) -> tuple[RainfallTask, QueryGrid, QueryGrid | None]:
    """Select stations first, then standardize all splits using the selected training rows.

    Tuning reads only the requested training stations and the validation
    stations. Test observations first enter the evaluation fits.
    """
    train_ids = split.training_ids(stations, seed)
    ids = [*train_ids, *split.validation]
    if evaluation:
        ids.extend(split.test)
    frame = _read_stations(path, ids)
    train = frame.loc[frame.station_id.isin(train_ids)]
    scaler = Standardizer.fit(train[FEATURES].to_numpy(dtype=np.float64))

    task = RainfallTask(
        _features(train, scaler),
        torch.tensor(train.rainfall_mm.to_numpy(), dtype=torch.float32),
        seed,
        batch_size,
    )
    validation = _query_grid(frame, split.validation, scaler)
    test = _query_grid(frame, split.test, scaler) if evaluation else None
    return task, validation, test


def _read_stations(path: Path, ids: list[str]) -> pd.DataFrame:
    """Keep adjacent durations together for the within-station monotonicity check."""
    return pd.read_parquet(
        path,
        columns=["station_id", *FEATURES, "rainfall_mm"],
        filters=[("station_id", "in", ids)],
        use_threads=False,
    ).sort_values(["station_id", "year", "log_duration"])


def _query_grid(
    frame: pd.DataFrame, station_ids: tuple[str, ...], scaler: Standardizer
) -> QueryGrid:
    rows = frame.loc[frame.station_id.isin(station_ids)]
    return QueryGrid.from_frame(rows, _features(rows, scaler))


def _features(rows: pd.DataFrame, scaler: Standardizer) -> torch.Tensor:
    values = scaler.transform(rows[FEATURES].to_numpy(dtype=np.float64))
    return torch.tensor(values, dtype=torch.float32)


@dataclass(frozen=True)
class StationSplit:
    """Keep all durations and years from a station in the same split."""

    pool: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    @classmethod
    def from_ids(cls, ids: list[str], seed: int) -> StationSplit:
        """Set aside validation and test stations before varying the training budget."""
        stations = np.random.default_rng(seed).permutation(sorted(set(ids))).tolist()
        holdout = round(0.15 * len(stations))
        if not holdout:
            raise ValueError("Too few stations for validation and test holdouts")
        return cls(
            tuple(stations[2 * holdout :]),
            tuple(stations[:holdout]),
            tuple(stations[holdout : 2 * holdout]),
        )

    def training_ids(self, count: int, seed: int) -> list[str]:
        """Reuse a prefix of the same permutation for every budget at a given seed."""
        if not 1 <= count <= len(self.pool):
            raise ValueError(f"Requested {count} training stations from {len(self.pool)}")
        return np.random.default_rng(seed).permutation(self.pool)[:count].tolist()


@dataclass
class RainfallTask:
    """Pair an observed depth with a new random threshold on each pass through the data."""

    features: torch.Tensor
    depth: torch.Tensor
    seed: int
    batch_size: int

    def train_batches(self, max_examples: int) -> Iterator[Batch]:
        """Shuffle observations and label each threshold query by depth >= threshold."""
        rng = torch.Generator().manual_seed(self.seed)
        remaining = max_examples
        while remaining:
            for x, depth in fts.iter_batches(
                self.features, self.depth, batch_size=self.batch_size, generator=rng
            ):
                size = min(len(x), remaining)
                log_mm = torch.empty(size).uniform_(LOG_MIN, LOG_MAX, generator=rng)
                threshold = threshold_feature(log_mm)
                inputs = torch.cat((x[:size], threshold[:, None]), dim=1)
                yield (inputs,), (depth[:size] >= log_mm.exp()).float()
                remaining -= size
                if not remaining:
                    return


@dataclass
class QueryGrid:
    """Evaluate all thresholds for each observation in a fixed order.

    Features have axes (observation, threshold, input). Only adjacent rows
    from the same station and year can be compared along the duration axis.
    """

    features: torch.Tensor
    labels: torch.Tensor
    same_station_year: torch.Tensor

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, x: torch.Tensor) -> QueryGrid:
        """Expand each standardized row over the common physical threshold grid."""
        depth = torch.tensor(frame.rainfall_mm.to_numpy(), dtype=torch.float64)
        thresholds = torch.from_numpy(GRID_MM)
        labels = (depth[:, None] >= thresholds).float()
        grid = x[:, None, :].expand(-1, len(thresholds), -1)
        log_thresholds = thresholds.log()
        thresholds_scaled = threshold_feature(log_thresholds).float().expand(len(x), -1)
        inputs = torch.cat((grid, thresholds_scaled[:, :, None]), dim=-1)
        same = frame.duplicated(["station_id", "year"]).to_numpy()[1:]
        return cls(inputs, labels, torch.tensor(same))

    def evaluate(self, model: nn.Module) -> dict[str, float]:
        """Restore the grid after inference to measure test losses and monotonicity."""
        with evaluating(model):
            logits = torch.cat([model(x) for (x,), _ in self.batches()]).view_as(self.labels)
        probabilities = logits.sigmoid()
        metrics = {
            "test_logloss": nn.functional.binary_cross_entropy_with_logits(
                logits, self.labels
            ).item(),
            "test_brier": (probabilities - self.labels).square().mean().item(),
        }
        return metrics | self._violation_metrics(probabilities)

    def _violation_metrics(self, probabilities: torch.Tensor) -> dict[str, float]:
        """Orient both differences so a positive change violates the constraint."""
        metrics = {}
        wrong_way = {
            "duration": -probabilities.diff(dim=0)[self.same_station_year],
            "threshold": probabilities.diff(dim=1),
        }
        for name, change in wrong_way.items():
            # Ignore sub-micro probability differences from the float32 eigensolve.
            violations = change[change > 1e-6]
            metrics[f"{name}_violation_rate"] = (
                violations.numel() / change.numel() if change.numel() else float("nan")
            )
            metrics[f"{name}_mean_violation"] = (
                violations.mean().item() if violations.numel() else 0.0
            )
        return metrics

    def batches(self) -> Iterator[Batch]:
        """Flatten observations and thresholds in row order for inference."""
        for x, y in fts.iter_batches(
            self.features.flatten(0, 1),
            self.labels.flatten(),
            batch_size=8192,
            shuffle=False,
        ):
            yield (x,), y


def threshold_feature(log_mm: torch.Tensor) -> torch.Tensor:
    """Standardize -log(h) using the exact moments of the sampling distribution."""
    return ((LOG_MIN + LOG_MAX) / 2 - log_mm) * (sqrt(12) / (LOG_MAX - LOG_MIN))
