"""Shared storage for HIGGS and Criteo.

We parse the source file once and save the labels and features in binary
arrays in the original row order. Training processes can then use memory
mapping to share the data while reading different minibatches.
"""

import json
import sys
from abc import ABC, abstractmethod
from collections.abc import Iterator
from compression import zstd
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from tqdm import tqdm

from paper.training import Batch

from .shuffling import ShuffledEpochs, batch_slices

METADATA_FILE = "metadata.json"
LABELS_FILE = "labels.dat"


@dataclass(frozen=True)
class Corpus:
    """A dataset with consecutive rows for training, validation and testing.

    The slices `[:train_stop]`, `[train_stop:val_stop]` and `[val_stop:]`
    select the three sets in that order. The same boundaries apply to
    the labels and to every array of features.
    """

    cache_dir: Path
    rows: int
    train_stop: int
    val_stop: int

    def labels(self) -> np.memmap:
        return self._memmap(LABELS_FILE, np.uint8)

    def _memmap(self, filename: str, dtype, *shape: int) -> np.memmap:
        return np.memmap(
            self.cache_dir / filename, mode="r", dtype=dtype, shape=(self.rows, *shape)
        )

    def shuffled_epochs(self, seed: int) -> ShuffledEpochs:
        """Return the sequence of training row permutations determined by `seed`."""
        return ShuffledEpochs(self.cache_dir, self.train_stop, seed)


@dataclass(frozen=True)
class CorpusTask[T: Corpus](ABC):
    """Read shuffled training rows and sequential validation and test rows.

    All three splits use the same labels and row numbering as the source
    file. Subclasses supply the model inputs for a slice or a batch of
    shuffled row indices.
    """

    corpus: T
    data_seed: int
    batch_size: int

    def train_batches(self, max_examples: int) -> Iterator[Batch]:
        order = self.corpus.shuffled_epochs(self.data_seed)
        return self._batches(order.batches(max_examples, self.batch_size))

    def val_batches(self) -> Iterator[Batch]:
        return self._batches(
            batch_slices(self.corpus.train_stop, self.corpus.val_stop, self.batch_size)
        )

    def test_batches(self) -> Iterator[Batch]:
        return self._batches(batch_slices(self.corpus.val_stop, self.corpus.rows, self.batch_size))

    def _batches(self, indices) -> Iterator[Batch]:
        labels = self.corpus.labels()
        for rows in indices:
            yield *self._inputs(rows), torch.from_numpy(labels[rows].astype(np.float32))

    @abstractmethod
    def _inputs(self, rows: slice | np.ndarray) -> tuple[torch.Tensor, ...]: ...

    def __getstate__(self):
        # Workers reopen the arrays locally. Pickling a memory map would copy its contents.
        return {field.name: getattr(self, field.name) for field in fields(self)}


def default_cache_dir(raw_path: Path) -> Path:
    """Return the directory next to the source file where we cache its arrays."""
    return raw_path.with_name(f".{raw_path.name}.cache")


def open_dataset_file(path: Path):
    """Open a plain or Zstandard-compressed data file for sequential reading."""
    return zstd.open(path, "rb") if path.suffix == ".zstd" else path.open("rb")


@contextmanager
def write_corpus(directory: Path, *names: str):
    """Open one binary file per array and collect the dataset metadata.

    The context manager yields the files in the order given by `names`,
    followed by a dictionary for the caller to populate. On successful
    exit it moves `metadata.json` into `directory` last, so its presence
    signals that all the arrays are available.
    """
    with TemporaryDirectory(prefix=".corpus-", dir=directory) as tmp:
        paths = [Path(tmp) / name for name in names]
        metadata = {}
        with ExitStack() as stack:
            files = [stack.enter_context(path.open("wb")) for path in paths]
            yield *files, metadata
        index = Path(tmp) / METADATA_FILE
        index.write_text(json.dumps(metadata, sort_keys=True))
        for path in [*paths, index]:
            path.replace(directory / path.name)


def read_metadata(directory: Path) -> dict:
    """Read the row count and any dataset-specific split or normalization data."""
    return json.loads((directory / METADATA_FILE).read_text())


@dataclass(frozen=True)
class Progress:
    """Optional progress reports for reading, preprocessing and reusing cached data."""

    enabled: bool

    def cached(self, name: str, rows: int) -> None:
        if self.enabled:
            tqdm.write(f"{name}: {rows:,} rows (cached)", file=sys.stderr)

    def rows(self, name: str, total: int | None = None):
        return tqdm(
            desc=name,
            total=total,
            unit="rows",
            unit_scale=True,
            disable=not self.enabled,
            dynamic_ncols=True,
        )

    def fields(self, name: str, count: int):
        return tqdm(
            range(count),
            desc=name,
            unit="field",
            disable=not self.enabled,
            dynamic_ncols=True,
        )
