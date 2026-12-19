"""Fit training-only vocabularies and the bucket or hybrid numeric transform."""

import pickle
from abc import ABC, abstractmethod
from collections.abc import Iterable
from compression import zstd
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal, TextIO

import numpy as np

from paper.datasets.corpus import Progress
from paper.io import atomic_path

from .corpus import (
    MISSING_NUMERIC,
    NUM_CATEGORICAL_FIELDS,
    NUM_FIELDS,
    NUM_NUMERIC_FIELDS,
    CriteoCorpus,
    exclusive_lock,
)

type PreprocessingKind = Literal["bucket", "hybrid"]
type FeatureArrays = tuple[np.ndarray, np.ndarray | None]


def _bucket_numeric(values: np.ndarray) -> np.ndarray:
    """Winner-style categorical buckets for Criteo's integer fields."""
    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.integer):
        present = values != MISSING_NUMERIC
    else:
        present = ~np.isnan(values)
    numeric = values.astype(np.float64)
    small = present & (numeric <= 2)
    large = present & ~small

    buckets = np.zeros(values.shape, dtype=np.int32)
    buckets[small] = numeric[small].astype(np.int32)
    buckets[large] = np.floor(np.square(np.log(numeric[large]))).astype(np.int32) + 2
    return buckets


def _lookup_vocabulary(
    values: np.ndarray,
    vocabulary: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    positions = np.searchsorted(vocabulary, values)
    in_bounds = positions < len(vocabulary)
    known = np.zeros(values.shape, dtype=bool)
    known[in_bounds] = vocabulary[positions[in_bounds]] == values[in_bounds]
    return positions, known


class Preprocessor(ABC):
    """The two encodings share categorical vocabularies and disjoint field offsets."""

    kind: ClassVar[PreprocessingKind]
    categorical_vocabularies: tuple[np.ndarray, ...]

    @property
    @abstractmethod
    def numeric_sizes(self) -> np.ndarray: ...

    @abstractmethod
    def encode_numeric(self, values, ids, offsets) -> np.ndarray | None:
        """Write numeric IDs in place and return any per-field weights."""

    @property
    def field_sizes(self) -> np.ndarray:
        # Category IDs 0 and 1 are reserved for missing and unknown values.
        categorical_sizes = [len(v) + 2 for v in self.categorical_vocabularies]
        return np.concatenate((self.numeric_sizes, categorical_sizes))

    @property
    def field_offsets(self) -> np.ndarray:
        return np.cumulative_sum(self.field_sizes[:-1], include_initial=True, dtype=np.int32)

    @property
    def num_features(self) -> int:
        return int(self.field_sizes.sum())

    def encode(self, numerics: np.ndarray, categoricals: np.ndarray) -> FeatureArrays:
        ids = np.empty((*numerics.shape[:-1], NUM_FIELDS), dtype=np.int32)
        offsets = self.field_offsets
        weights = self.encode_numeric(
            numerics, ids[..., :NUM_NUMERIC_FIELDS], offsets[:NUM_NUMERIC_FIELDS]
        )
        for i, vocabulary in enumerate(self.categorical_vocabularies):
            field = i + NUM_NUMERIC_FIELDS
            values = categoricals[..., i]
            positions, known = _lookup_vocabulary(values, vocabulary)
            local = np.where(known, positions + 2, 1)
            ids[..., field] = offsets[field] + np.where(values == 0, 0, local)
        return ids, weights


@dataclass(frozen=True)
class BucketPreprocessor(Preprocessor):
    numeric_minimums: np.ndarray
    numeric_maximums: np.ndarray
    categorical_vocabularies: tuple[np.ndarray, ...]
    kind: ClassVar[PreprocessingKind] = "bucket"

    @property
    def numeric_sizes(self):
        return self.numeric_maximums.astype(np.int64) - self.numeric_minimums + 3

    def encode_numeric(self, values, ids, offsets):
        buckets = _bucket_numeric(values)
        known = (self.numeric_minimums <= buckets) & (buckets <= self.numeric_maximums)
        local = np.where(known, buckets - self.numeric_minimums + 2, 1)
        ids[:] = offsets + np.where(values == MISSING_NUMERIC, 0, local)
        return None


@dataclass(frozen=True)
class HybridPreprocessor(Preprocessor):
    categorical_vocabularies: tuple[np.ndarray, ...]
    negative_values: tuple[np.ndarray, ...]
    positive_mean: np.ndarray
    positive_scale: np.ndarray
    kind: ClassVar[PreprocessingKind] = "hybrid"

    @property
    def numeric_sizes(self):
        return np.array([len(values) + 4 for values in self.negative_values])

    def encode_numeric(self, values, ids, offsets):
        weights = np.ones((*values.shape[:-1], NUM_FIELDS), dtype=np.float32)
        for i, vocabulary in enumerate(self.negative_values):
            x = values[..., i]
            # Missing, zero, unseen negative, known negatives, then one weighted positive ID.
            positions, known = _lookup_vocabulary(x, vocabulary)
            local = np.where(known, 3 + positions, 2)
            local[x == MISSING_NUMERIC] = 0
            local[x == 0] = 1
            positive = x > 0
            local[positive] = 3 + len(vocabulary)
            ids[..., i] = offsets[i] + local
            weights[..., i][positive] = (
                np.log1p(x[positive]) - self.positive_mean[i]
            ) / self.positive_scale[i]
        return weights


def _save_preprocessor(preprocessor: Preprocessor, path: Path) -> None:
    path.parent.mkdir(exist_ok=True)
    with exclusive_lock(path.with_name(f".{path.name}.lock")):
        if path.exists():
            return
        with atomic_path(path) as partial, zstd.open(partial, "wb", level=3) as file:
            # Save fitted arrays without recording Python module paths for our classes.
            pickle.dump(
                (preprocessor.kind, vars(preprocessor)), file, protocol=pickle.HIGHEST_PROTOCOL
            )


def load_preprocessor(path: Path) -> Preprocessor:
    with zstd.open(path, "rb") as file:
        kind, parameters = pickle.load(file)
    cls = {"bucket": BucketPreprocessor, "hybrid": HybridPreprocessor}[kind]
    return cls(**parameters)


def _fit_categorical_vocabularies(
    categoricals: np.ndarray,
    rows: np.ndarray,
    *,
    min_count: int,
    report: Progress,
) -> tuple[np.ndarray, ...]:
    field_indices = report.fields(
        f"Fitting categorical vocabulary on {len(rows):,} rows", NUM_CATEGORICAL_FIELDS
    )
    vocabularies = []
    for field_index in field_indices:
        values, counts = np.unique(categoricals[rows, field_index], return_counts=True)
        vocabularies.append(values[(values != 0) & (counts >= min_count)])
    return tuple(vocabularies)


def _bucket_statistics(values: np.ndarray) -> tuple[int, int]:
    present = values != MISSING_NUMERIC
    buckets = _bucket_numeric(values[present])
    return int(buckets.min()), int(buckets.max())


def _hybrid_statistics(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    negative_values = np.unique(values[(values < 0) & (values != MISSING_NUMERIC)])
    logged = np.log1p(values[values > 0].astype(np.float64))
    positive_mean = float(logged.mean()) if len(logged) else 0.0
    scale = float(logged.std()) if len(logged) else 1.0
    return negative_values, positive_mean, scale if scale > 0 else 1.0


def _fit_numeric_preprocessors(
    numerics: np.ndarray,
    rows: np.ndarray,
    kinds: Iterable[PreprocessingKind],
    categorical_vocabularies: tuple[np.ndarray, ...],
    *,
    report: Progress,
) -> dict[PreprocessingKind, Preprocessor]:
    bucket_fields, hybrid_fields = [], []
    field_indices = report.fields(
        f"Fitting numeric preprocessing on {len(rows):,} rows", NUM_NUMERIC_FIELDS
    )
    for field_index in field_indices:
        values = numerics[rows, field_index]
        if "bucket" in kinds:
            bucket_fields.append(_bucket_statistics(values))
        if "hybrid" in kinds:
            hybrid_fields.append(_hybrid_statistics(values))

    preprocessors: dict[PreprocessingKind, Preprocessor] = {}
    if "bucket" in kinds:
        minimums, maximums = zip(*bucket_fields, strict=True)
        preprocessors["bucket"] = BucketPreprocessor(
            np.asarray(minimums, dtype=np.int32),
            np.asarray(maximums, dtype=np.int32),
            categorical_vocabularies,
        )
    if "hybrid" in kinds:
        negative_values, positive_mean, positive_scale = zip(*hybrid_fields, strict=True)
        preprocessors["hybrid"] = HybridPreprocessor(
            categorical_vocabularies,
            negative_values,
            np.asarray(positive_mean),
            np.asarray(positive_scale),
        )
    return preprocessors


def fit_preprocessors(
    corpus: CriteoCorpus,
    kinds: Iterable[PreprocessingKind],
    *,
    sample_size: int,
    sample_seed: int,
    min_count: int,
    progress: bool = False,
    progress_file: TextIO | None = None,
) -> dict[PreprocessingKind, Path]:
    # Each training sample and encoding has its own vocabulary and encoded splits.
    sample = f"sample{sample_size}_seed{sample_seed}_min{min_count}"
    paths: dict[PreprocessingKind, Path] = {
        kind: corpus.cache_dir / f"{kind}_{sample}" / "parameters.pkl.zstd" for kind in kinds
    }
    report = Progress(progress, progress_file)
    missing_kinds = []
    for kind, path in paths.items():
        if path.exists():
            report.cached(f"{kind.title()} preprocessor", sample_size)
        else:
            missing_kinds.append(kind)
    if not missing_kinds:
        return paths

    rows = np.random.default_rng(sample_seed).choice(
        corpus.train_stop,
        size=sample_size,
        replace=False,
        shuffle=False,
    )
    rows.sort()
    vocabularies = _fit_categorical_vocabularies(
        corpus.categoricals(),
        rows,
        min_count=min_count,
        report=report,
    )
    preprocessors = _fit_numeric_preprocessors(
        corpus.numerics(),
        rows,
        missing_kinds,
        vocabularies,
        report=report,
    )
    for kind, preprocessor in preprocessors.items():
        _save_preprocessor(preprocessor, paths[kind])

    return paths
