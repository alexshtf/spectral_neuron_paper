"""Sampling training stations and rainfall thresholds.

We reserve entire stations for validation and testing to measure how
well the model generalizes to new locations. All years and durations
from a given station belong to the same set.

Each annual maximum provides a binary label for any threshold. Training
resamples the threshold on every visit to an observation. Validation and
testing use the same 17 thresholds at every observation so that we can
compare models and check monotonicity at fixed inputs.
"""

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
    """Return the training task, validation grid and optional test grid for one fit.

    We standardize the three location coordinates, elevation, year and
    log duration using the selected training observations. The threshold
    uses the moments of its sampling distribution. With `evaluation=False`
    we skip the test observations and return `None` as the third element.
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
    """Sort observations by station, year and duration so we can compare successive durations."""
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
    """A partition of station IDs into the training pool, validation set and test set."""

    pool: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    @classmethod
    def from_ids(cls, ids: list[str], seed: int) -> StationSplit:
        """Reserve about 15% of stations for validation and another 15% for testing."""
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
        """Sample `count` stations without replacement from the training pool.

        For a fixed `seed`, the samples are nested as `count` increases.
        """
        if not 1 <= count <= len(self.pool):
            raise ValueError(f"Requested {count} training stations from {len(self.pool)}")
        return np.random.default_rng(seed).permutation(self.pool)[:count].tolist()


@dataclass
class RainfallTask:
    """Annual maxima with thresholds sampled log-uniformly from 1 to 256 mm."""

    features: torch.Tensor
    depth: torch.Tensor
    seed: int
    batch_size: int

    def train_batches(self, max_examples: int) -> Iterator[Batch]:
        """Yield shuffled observations with a freshly sampled threshold for each one.

        We compare the depth and threshold in millimeters to form the label
        `depth >= threshold`. Only the model input uses the standardized
        negative log threshold.
        """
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
    """A common grid of rainfall thresholds for validation or testing.

    The axes of `features` index observations, thresholds and model inputs.
    For each observation we compare probabilities at adjacent thresholds.
    For each threshold we compare successive available durations, using
    `same_station_year` to restrict comparisons to the same station and year.
    """

    features: torch.Tensor
    labels: torch.Tensor
    same_station_year: torch.Tensor

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, x: torch.Tensor) -> QueryGrid:
        """Pair each row of `x` with every threshold in `GRID_MM`.

        The rows of `x` must align with `frame`, sorted by station, year and
        increasing duration.
        """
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
        """Return log loss, the Brier score and measures of departures from monotonicity."""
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
        """Measure how often and by how much adjacent probabilities violate monotonicity.

        We count decreases with duration and increases with threshold that
        exceed `1e-6`. For each direction we report the fraction of violating
        pairs and the mean absolute change among those pairs. The mean is
        zero if there are no violations. The fraction is `NaN` if there are
        no eligible pairs.
        """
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
        """Yield the grid in row order, varying the threshold fastest."""
        for x, y in fts.iter_batches(
            self.features.flatten(0, 1),
            self.labels.flatten(),
            batch_size=8192,
            shuffle=False,
        ):
            yield (x,), y


def threshold_feature(log_mm: torch.Tensor) -> torch.Tensor:
    """Standardize the negative log threshold using the sampling distribution.

    `log_mm` is the natural logarithm of the threshold in millimeters.
    Its uniform distribution during training gives the exact mean and
    variance used for all three sets.
    """
    return ((LOG_MIN + LOG_MAX) / 2 - log_mm) * (sqrt(12) / (LOG_MAX - LOG_MIN))
