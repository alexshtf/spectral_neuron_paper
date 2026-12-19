"""Bucket and hybrid encodings of Criteo features.

Consider two impressions that differ only in the value of one integer
field, 100 versus 101. Both values fall in logarithmic bucket 23, so a
model using the bucket encoding gives the same prediction for both.
The hybrid encoding assigns them the same feature ID but different
weights, allowing the model to distinguish them.

Both encodings use the same categorical vocabularies, one per field.
We estimate the vocabularies and numeric transformations from the same
sample of training impressions.
"""

import pickle
from abc import ABC, abstractmethod
from collections.abc import Collection, Iterable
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
    """Fit the requested encodings and return the path to each set of parameters.

    We sample `sample_size` training impressions without replacement.
    A category must occur at least `min_count` times in that sample to
    receive its own ID. The cache key includes the encoding, sample size,
    `sample_seed` and frequency cutoff, so later runs can reuse either
    encoding independently.
    """
    sample = f"sample{sample_size}_seed{sample_seed}_min{min_count}"
    paths: dict[PreprocessingKind, Path] = {
        kind: corpus.cache_dir / f"{kind}_{sample}" / "parameters.pkl.zstd" for kind in kinds
    }
    report = Progress(progress, progress_file)
    missing_kinds: list[PreprocessingKind] = []
    for kind, path in paths.items():
        if path.exists():
            report.cached(f"{kind.title()} preprocessor", sample_size)
        else:
            missing_kinds.append(kind)
    if not missing_kinds:
        return paths

    rows = _sample_training_rows(corpus.train_stop, sample_size, sample_seed)
    vocabularies = _fit_categorical_vocabularies(
        corpus.categoricals(), rows, min_count=min_count, report=report
    )
    preprocessors = _fit_numeric_preprocessors(
        corpus.numerics(), rows, missing_kinds, vocabularies, report=report
    )
    for kind, preprocessor in preprocessors.items():
        _save_preprocessor(preprocessor, paths[kind])

    return paths


def _sample_training_rows(pool_size: int, sample_size: int, seed: int) -> np.ndarray:
    """Draw a random sample and sort its indices so we can read the rows in file order."""
    rng = np.random.default_rng(seed)
    rows = rng.choice(pool_size, size=sample_size, replace=False, shuffle=False)
    rows.sort()
    return rows


def _fit_categorical_vocabularies(
    categoricals: np.ndarray,
    rows: np.ndarray,
    *,
    min_count: int,
    report: Progress,
) -> tuple[np.ndarray, ...]:
    """Return the sorted hashes that meet the frequency cutoff in each field."""
    field_indices = report.fields(
        f"Fitting categorical vocabulary on {len(rows):,} rows", NUM_CATEGORICAL_FIELDS
    )
    vocabularies = []
    for field_index in field_indices:
        values, counts = np.unique(categoricals[rows, field_index], return_counts=True)
        vocabularies.append(values[(values != 0) & (counts >= min_count)])
    return tuple(vocabularies)


def _fit_numeric_preprocessors(
    numerics: np.ndarray,
    rows: np.ndarray,
    kinds: Collection[PreprocessingKind],
    categorical_vocabularies: tuple[np.ndarray, ...],
    *,
    report: Progress,
) -> dict[PreprocessingKind, Preprocessor]:
    """Read each sampled column once and fit all requested transformations to it."""
    bucket_fields, hybrid_fields = [], []
    field_indices = report.fields(
        f"Fitting numeric preprocessing on {len(rows):,} rows", NUM_NUMERIC_FIELDS
    )
    # Fetch each column once even when both models need its statistics.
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


def _bucket_statistics(values: np.ndarray) -> tuple[int, int]:
    """Record the inclusive range of buckets occupied by nonmissing training values."""
    present = values != MISSING_NUMERIC
    buckets = _bucket_numeric(values[present])
    return int(buckets.min()), int(buckets.max())


def _hybrid_statistics(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return the distinct negative integers and the statistics of the positive values.

    We estimate the mean and standard deviation of `log(1 + x)` over the
    positive observations. We use a scale of one for zero variance and
    a mean of zero and scale of one if there are no positive observations.
    """
    negative_values = np.unique(values[(values < 0) & (values != MISSING_NUMERIC)])
    logged = np.log1p(values[values > 0].astype(np.float64))
    positive_mean = float(logged.mean()) if len(logged) else 0.0
    scale = float(logged.std()) if len(logged) else 1.0
    return negative_values, positive_mean, scale if scale > 0 else 1.0


def load_preprocessor(path: Path) -> Preprocessor:
    """Reconstruct a fitted preprocessor from the file written by `fit_preprocessors`."""
    with zstd.open(path, "rb") as file:
        kind, parameters = pickle.load(file)
    cls = {"bucket": BucketPreprocessor, "hybrid": HybridPreprocessor}[kind]
    return cls(**parameters)


def _save_preprocessor(preprocessor: Preprocessor, path: Path) -> None:
    """Save the encoding name and fitted parameters without storing a reference to the class."""
    path.parent.mkdir(exist_ok=True)
    with exclusive_lock(path.with_name(f".{path.name}.lock")):
        if path.exists():
            return
        with atomic_path(path) as partial, zstd.open(partial, "wb", level=3) as file:
            pickle.dump(
                (preprocessor.kind, vars(preprocessor)), file, protocol=pickle.HIGHEST_PROTOCOL
            )


class Preprocessor(ABC):
    """A mapping from raw field values to indices in a shared embedding table.

    Each field occupies a distinct range of rows. Within a categorical
    field, ID 0 represents a missing value and ID 1 represents a rare or
    unseen category. The sorted vocabulary starts at ID 2. Adding the
    field's offset converts these IDs to embedding indices.
    """

    kind: ClassVar[PreprocessingKind]
    categorical_vocabularies: tuple[np.ndarray, ...]

    def encode(self, numerics: np.ndarray, categoricals: np.ndarray) -> FeatureArrays:
        """Return embedding indices and optional weights for a batch of impressions.

        For inputs of shapes `(..., 13)` and `(..., 26)`, the indices have
        shape `(..., 39)`, with the numeric fields first. The second result is
        an array of weights of the same shape for the hybrid encoding and
        `None` for the bucket encoding.
        """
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

    @abstractmethod
    def encode_numeric(self, values, ids, offsets) -> np.ndarray | None:
        """Fill `ids` and return the weights for all fields, or `None` for unit weights."""

    @property
    def num_features(self) -> int:
        return int(self.field_sizes.sum())

    @property
    def field_offsets(self) -> np.ndarray:
        return np.cumulative_sum(self.field_sizes[:-1], include_initial=True, dtype=np.int32)

    @property
    def field_sizes(self) -> np.ndarray:
        # Two extra IDs per categorical field cover missing and unknown values.
        categorical_sizes = [len(v) + 2 for v in self.categorical_vocabularies]
        return np.concatenate((self.numeric_sizes, categorical_sizes))

    @property
    @abstractmethod
    def numeric_sizes(self) -> np.ndarray: ...


@dataclass(frozen=True)
class BucketPreprocessor(Preprocessor):
    """A categorical representation of numeric fields.

    Within each field we allocate one ID per integer bucket between the
    smallest and largest buckets observed in the training sample. IDs
    start at 2, with 0 reserved for missing values and 1 for buckets
    outside that range. All weights are one.
    """

    numeric_minimums: np.ndarray
    numeric_maximums: np.ndarray
    categorical_vocabularies: tuple[np.ndarray, ...]
    kind: ClassVar[PreprocessingKind] = "bucket"

    def encode_numeric(self, values, ids, offsets):
        buckets = _bucket_numeric(values)
        known = (self.numeric_minimums <= buckets) & (buckets <= self.numeric_maximums)
        local = np.where(known, buckets - self.numeric_minimums + 2, 1)
        ids[:] = offsets + np.where(values == MISSING_NUMERIC, 0, local)
        return None

    @property
    def numeric_sizes(self):
        # Inclusive bucket range, plus missing and unknown.
        return self.numeric_maximums.astype(np.int64) - self.numeric_minimums + 3


def _bucket_numeric(values: np.ndarray) -> np.ndarray:
    """Keep integers up to 2 and map larger values to `floor(log(x)²) + 2`.

    The logarithm is natural. The caller uses the raw values to distinguish
    missing entries from zeros.
    """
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


@dataclass(frozen=True)
class HybridPreprocessor(Preprocessor):
    """A continuous representation of positive values and a discrete one for all others.

    Within each numeric field, all positive values share a feature ID.
    The weight is `log(1 + x)` standardized over the positive values of
    that field in the training sample. All other weights are one.

    The first three IDs represent missing values, zero and unseen negative
    values. Each negative integer in the training sample has its own ID.
    The last ID is shared by the positive values.
    """

    categorical_vocabularies: tuple[np.ndarray, ...]
    negative_values: tuple[np.ndarray, ...]
    positive_mean: np.ndarray
    positive_scale: np.ndarray
    kind: ClassVar[PreprocessingKind] = "hybrid"

    def encode_numeric(self, values, ids, offsets):
        weights = np.ones((*values.shape[:-1], NUM_FIELDS), dtype=np.float32)
        for i, vocabulary in enumerate(self.negative_values):
            x = values[..., i]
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

    @property
    def numeric_sizes(self):
        # Add missing, zero, unseen negative and the shared positive ID.
        return np.array([len(values) + 4 for values in self.negative_values])


def _lookup_vocabulary(
    values: np.ndarray,
    vocabulary: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return insertion indices and a mask that marks exact matches in the vocabulary."""
    positions = np.searchsorted(vocabulary, values)
    in_bounds = positions < len(vocabulary)
    known = np.zeros(values.shape, dtype=bool)
    known[in_bounds] = vocabulary[positions[in_bounds]] == values[in_bounds]
    return positions, known
