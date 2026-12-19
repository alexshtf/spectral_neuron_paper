"""Parse the Criteo TSV once for all feature encodings.

The raw cache has three arrays sharing a row index. Labels are bytes,
integer fields use int32 and eight-digit hexadecimal hashes use uint32.
Only the row count is needed to recover the split boundaries.
"""

import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
import pandas as pd

from paper.datasets.corpus import (
    LABELS_FILE,
    METADATA_FILE,
    Corpus,
    Progress,
    open_dataset_file,
    read_metadata,
    write_corpus,
)

NUM_NUMERIC_FIELDS = 13
NUM_CATEGORICAL_FIELDS = 26
NUM_FIELDS = NUM_NUMERIC_FIELDS + NUM_CATEGORICAL_FIELDS

LABEL = "label"
NUMERIC_COLUMNS = tuple(f"I{i}" for i in range(1, NUM_NUMERIC_FIELDS + 1))
CATEGORICAL_COLUMNS = tuple(f"C{i}" for i in range(1, NUM_CATEGORICAL_FIELDS + 1))
COLUMNS = (LABEL, *NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS)
NUMERICS_FILE = "numerics.dat"
CATEGORICALS_FILE = "categoricals.dat"
MISSING_NUMERIC = np.iinfo(np.int32).min


def prepare_corpus(
    raw_path: Path,
    cache_dir: Path,
    *,
    chunk_size: int = 1_000_000,
    progress: bool = False,
    progress_file: TextIO | None = None,
) -> CriteoCorpus:
    """Open a cached corpus or stream the source into it under a single writer lock."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    report = Progress(progress, progress_file)
    with exclusive_lock(cache_dir / ".corpus.lock"):
        if (cache_dir / METADATA_FILE).exists():
            corpus = CriteoCorpus.open(cache_dir)
            report.cached("Criteo corpus", corpus.rows)
            return corpus

        _write_arrays(raw_path, cache_dir, chunk_size, report)
        return CriteoCorpus.open(cache_dir)


def _write_arrays(raw_path: Path, cache_dir: Path, chunk_size: int, report: Progress) -> None:
    """Write one array per field type, keeping every row in source order."""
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
        rows = 0
        for chunk in chunks:
            _parse_numerics(chunk).tofile(numerics)
            _parse_categories(chunk).tofile(categoricals)
            chunk[LABEL].to_numpy().tofile(labels)
            rows += len(chunk)
            bar.update(len(chunk))
        metadata["rows"] = rows


def _parse_numerics(chunk: pd.DataFrame) -> np.ndarray:
    """Use the smallest int32 for blanks so zero remains a valid measurement."""
    raw = chunk.loc[:, NUMERIC_COLUMNS].to_numpy(dtype=np.float64)
    present = ~np.isnan(raw)
    values = np.full(raw.shape, MISSING_NUMERIC, dtype=np.int32)
    values[present] = raw[present].astype(np.int32)
    return values


def _parse_categories(chunk: pd.DataFrame) -> np.ndarray:
    """Decode one categorical field at a time to bound the temporary string storage."""
    ids = np.empty((len(chunk), NUM_CATEGORICAL_FIELDS), dtype=np.uint32)
    for i, column in enumerate(CATEGORICAL_COLUMNS):
        hashes = chunk[column].fillna("").to_numpy(dtype="S8")
        ids[:, i] = _parse_hex(hashes)
    return ids


_HEX_VALUE = np.zeros(256, dtype=np.uint8)
_HEX_VALUE[ord("0") : ord("9") + 1] = np.arange(10)
_HEX_VALUE[ord("a") : ord("f") + 1] = np.arange(10, 16)
_HEX_VALUE[ord("A") : ord("F") + 1] = np.arange(10, 16)


def _parse_hex(hashes: np.ndarray) -> np.ndarray:
    """Decode one field a digit at a time across all rows in the chunk.

    Zero denotes a blank. A present all-zero hash shares code 1 with
    00000001, keeping both distinct from a missing observation.
    """
    encoded = hashes.view(np.uint8).reshape(-1, 8)
    present = encoded[:, 0] != 0
    parsed = np.zeros(len(encoded), dtype=np.uint32)
    for column in encoded.T:
        parsed = (parsed << 4) | _HEX_VALUE[column]
    parsed[present & (parsed == 0)] = 1
    parsed[~present] = 0
    return parsed


@dataclass(frozen=True)
class CriteoCorpus(Corpus):
    """Paths and split boundaries that workers can share without copying rows."""

    cache_dir: Path
    rows: int

    @classmethod
    def open(cls, cache_dir: Path) -> CriteoCorpus:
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


@contextmanager
def exclusive_lock(path: Path) -> Iterator[None]:
    """Let concurrent model runs share one writer per cache entry."""
    with path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
