import fcntl
import pickle
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from compression import zstd
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import ClassVar, Literal, NamedTuple, TextIO

import numpy as np
import pandas as pd
import torch

from paper.corpus import (
    LABELS_FILE,
    METADATA_FILE,
    Corpus,
    Progress,
    open_dataset_file,
    read_metadata,
    write_corpus,
)
from paper.io import atomic_path
from paper.shuffling import ShuffledEpochs, batch_slices
from paper.tasks import Batch

NUM_NUMERIC_FIELDS = 13
NUM_CATEGORICAL_FIELDS = 26
NUM_FIELDS = NUM_NUMERIC_FIELDS + NUM_CATEGORICAL_FIELDS

LABEL = "label"
NUMERIC_COLUMNS = tuple(f"I{i}" for i in range(1, NUM_NUMERIC_FIELDS + 1))
CATEGORICAL_COLUMNS = tuple(f"C{i}" for i in range(1, NUM_CATEGORICAL_FIELDS + 1))
COLUMNS = (LABEL, *NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS)

ENCODED_CHUNK_SIZE = 2**18
FEATURE_ID_DTYPE = np.dtype(np.uint16)
NUMERICS_FILE = "numerics.dat"
CATEGORICALS_FILE = "categoricals.dat"
MISSING_NUMERIC = np.iinfo(np.int32).min

type PreprocessingKind = Literal["bucket", "hybrid"]
type FeatureArrays = tuple[np.ndarray, np.ndarray | None]


@contextmanager
def _exclusive_lock(path: Path) -> Iterator[None]:
    with path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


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


_HEX_VALUE = np.zeros(256, dtype=np.uint8)
_HEX_VALUE[ord("0") : ord("9") + 1] = np.arange(10)
_HEX_VALUE[ord("a") : ord("f") + 1] = np.arange(10, 16)
_HEX_VALUE[ord("A") : ord("F") + 1] = np.arange(10, 16)


def _parse_hex(values: pd.Series) -> np.ndarray:
    encoded = values.fillna("").to_numpy(dtype="S8").view(np.uint8).reshape(-1, 8)
    present = encoded[:, 0] != 0
    parsed = np.zeros(len(encoded), dtype=np.uint32)
    for column in encoded.T:
        parsed = (parsed << 4) | _HEX_VALUE[column]
    parsed[present & (parsed == 0)] = 1
    parsed[~present] = 0
    return parsed


def _parse_numerics(chunk: pd.DataFrame) -> np.ndarray:
    raw = chunk.loc[:, NUMERIC_COLUMNS].to_numpy(dtype=np.float64)
    present = ~np.isnan(raw)
    values = np.full(raw.shape, MISSING_NUMERIC, dtype=np.int32)
    values[present] = raw[present].astype(np.int32)
    return values


def prepare_corpus(
    raw_path: Path,
    cache_dir: Path,
    *,
    chunk_size: int = 1_000_000,
    progress: bool = False,
    progress_file: TextIO | None = None,
) -> "CriteoCorpus":
    """Convert the TSV to memory-mapped arrays, trusting an existing cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    report = Progress(progress, progress_file)
    with _exclusive_lock(cache_dir / ".corpus.lock"):
        if (cache_dir / METADATA_FILE).exists():
            corpus = CriteoCorpus.open(cache_dir)
            report.cached("Criteo corpus", corpus.rows)
            return corpus

        rows = 0
        with (
            write_corpus(cache_dir, NUMERICS_FILE, CATEGORICALS_FILE, LABELS_FILE) as files,
            open_dataset_file(raw_path) as source,
            report.rows("Preparing Criteo corpus") as bar,
        ):
            numerics, categoricals, labels, metadata = files
            chunks = pd.read_csv(
                source,
                sep="\t",
                header=None,
                names=COLUMNS,
                dtype={LABEL: "uint8", **dict.fromkeys(CATEGORICAL_COLUMNS, "string")},
                chunksize=chunk_size,
            )
            for chunk in chunks:
                ids = np.empty((len(chunk), NUM_CATEGORICAL_FIELDS), dtype=np.uint32)
                for i, column in enumerate(CATEGORICAL_COLUMNS):
                    ids[:, i] = _parse_hex(chunk[column])
                _parse_numerics(chunk).tofile(numerics)
                ids.tofile(categoricals)
                chunk[LABEL].to_numpy().tofile(labels)
                rows += len(chunk)
                bar.update(len(chunk))
            metadata["rows"] = rows
        return CriteoCorpus.open(cache_dir)


@dataclass(frozen=True)
class CriteoCorpus(Corpus):
    cache_dir: Path
    rows: int

    @classmethod
    def open(cls, cache_dir: Path) -> "CriteoCorpus":
        metadata = read_metadata(cache_dir)
        return cls(cache_dir=cache_dir, rows=metadata["rows"])

    @property
    def train_stop(self) -> int:
        return self.rows * 8 // 10

    @property
    def val_stop(self) -> int:
        return self.rows * 9 // 10

    def numerics(self) -> np.memmap:
        return self._memmap(NUMERICS_FILE, np.int32, NUM_NUMERIC_FIELDS)

    def categoricals(self) -> np.memmap:
        return self._memmap(CATEGORICALS_FILE, np.uint32, NUM_CATEGORICAL_FIELDS)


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
    with _exclusive_lock(path.with_name(f".{path.name}.lock")):
        if path.exists():
            return
        with atomic_path(path) as partial, zstd.open(partial, "wb", level=3) as file:
            pickle.dump(preprocessor, file, protocol=pickle.HIGHEST_PROTOCOL)


def load_preprocessor(path: Path) -> Preprocessor:
    with zstd.open(path, "rb") as file:
        return pickle.load(file)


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
        kind: corpus.cache_dir / f"{kind}_{sample}" / "preprocessor.pkl.zstd" for kind in kinds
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


class EncodedSplit(NamedTuple):
    feature_ids: np.ndarray
    feature_values: np.ndarray | None
    labels: np.ndarray


def load_encoded(path: Path) -> EncodedSplit:
    values_path = path / "feature_values.npy"
    return EncodedSplit(
        feature_ids=np.load(path / "feature_ids.npy", mmap_mode="c", allow_pickle=False),
        feature_values=(
            np.load(values_path, mmap_mode="c", allow_pickle=False)
            if values_path.exists()
            else None
        ),
        labels=np.load(path / "labels.npy", mmap_mode="c", allow_pickle=False),
    )


@dataclass(frozen=True)
class EncodedData:
    num_features: int
    field_offsets: tuple[int, ...]
    train_path: Path
    holdout_path: Path
    validation_rows: int


def _write_encoded_split(
    corpus: CriteoCorpus,
    preprocessor: Preprocessor,
    rows: range,
    path: Path,
    *,
    description: str,
    chunk_size: int,
    report: Progress,
) -> None:
    row_count = len(rows)
    shape = (row_count, NUM_FIELDS)
    feature_ids = np.lib.format.open_memmap(
        path / "feature_ids.npy", mode="w+", dtype=FEATURE_ID_DTYPE, shape=shape
    )
    feature_values = (
        np.lib.format.open_memmap(
            path / "feature_values.npy",
            mode="w+",
            dtype=np.float32,
            shape=shape,
        )
        if preprocessor.kind == "hybrid"
        else None
    )
    encoded_labels = np.lib.format.open_memmap(
        path / "labels.npy", mode="w+", dtype=np.uint8, shape=(row_count,)
    )
    numerics = corpus.numerics()
    categoricals = corpus.categoricals()
    labels = corpus.labels()
    offsets = preprocessor.field_offsets
    with report.rows(description, row_count) as bar:
        for batch in batch_slices(0, row_count, chunk_size):
            source = slice(rows.start + batch.start, rows.start + batch.stop)
            ids, weights = preprocessor.encode(numerics[source], categoricals[source])
            feature_ids[batch] = ids - offsets
            if feature_values is not None:
                feature_values[batch] = weights
            encoded_labels[batch] = labels[source]
            bar.update(batch.stop - batch.start)

    for output in (feature_ids, feature_values, encoded_labels):
        if output is not None:
            output.flush()


def prepare_encoded_data(
    corpus: CriteoCorpus,
    preprocessor_path: Path,
    *,
    chunk_size: int = ENCODED_CHUNK_SIZE,
    progress: bool = False,
    progress_file: TextIO | None = None,
) -> EncodedData:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive; got {chunk_size}")

    preprocessor = load_preprocessor(preprocessor_path)
    if preprocessor.num_features > np.iinfo(np.int32).max:
        raise ValueError("encoded feature ids do not fit in int32")
    field_offsets = preprocessor.field_offsets
    if np.any(preprocessor.field_sizes > np.iinfo(FEATURE_ID_DTYPE).max + 1):
        raise ValueError("per-field feature ids do not fit in uint16")

    root = preprocessor_path.parent
    report = Progress(progress, progress_file)

    def prepare(name: str, rows: range) -> Path:
        path = root / name
        description = f"Encoding {preprocessor.kind} {name}"
        with _exclusive_lock(root / f".{path.name}.lock"):
            if path.exists():
                report.cached(description, len(rows))
                return path
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                _write_encoded_split(
                    corpus,
                    preprocessor,
                    rows,
                    Path(tmp),
                    description=description,
                    chunk_size=chunk_size,
                    report=report,
                )
                Path(tmp).replace(path)
        return path

    train_path = prepare("train", range(corpus.train_stop))
    holdout_path = prepare("holdout", range(corpus.train_stop, corpus.rows))

    return EncodedData(
        num_features=preprocessor.num_features,
        field_offsets=tuple(map(int, field_offsets)),
        train_path=train_path,
        holdout_path=holdout_path,
        validation_rows=corpus.val_stop - corpus.train_stop,
    )


@dataclass(frozen=True)
class CriteoTask:
    data: EncodedData
    order: ShuffledEpochs
    batch_size: int

    @cached_property
    def holdout(self) -> EncodedSplit:
        return load_encoded(self.data.holdout_path)

    @cached_property
    def offsets(self) -> np.ndarray:
        return np.asarray(self.data.field_offsets, dtype=np.int32)

    def train_batches(self, max_examples: int) -> Iterator[Batch]:
        train = load_encoded(self.data.train_path)
        for rows in self.order.batches(max_examples, self.batch_size):
            yield self._batch(train, rows)

    def val_batches(self) -> Iterator[Batch]:
        for rows in batch_slices(0, self.data.validation_rows, self.batch_size):
            yield self._batch(self.holdout, rows)

    def test_batches(self) -> Iterator[Batch]:
        for rows in batch_slices(
            self.data.validation_rows, len(self.holdout.labels), self.batch_size
        ):
            yield self._batch(self.holdout, rows)

    def _batch(
        self,
        split: EncodedSplit,
        rows: slice | np.ndarray,
    ) -> Batch:
        ids = np.asarray(split.feature_ids[rows], dtype=np.int32)
        ids += self.offsets
        inputs = (torch.from_numpy(ids),)
        if split.feature_values is not None:
            inputs += (torch.from_numpy(split.feature_values[rows]),)
        return inputs, torch.from_numpy(split.labels[rows].astype(np.float32))
