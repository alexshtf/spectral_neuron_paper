"""Share HIGGS and Criteo data between experiment workers.

A corpus directory holds one flat binary file per array and a metadata
file. Dataset-specific readers supply the dtype and field count. A
worker needs only the directory and split boundaries to open the rows
it will use.
"""

import json
import sys
from compression import zstd
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

import numpy as np
from tqdm import tqdm

from .shuffling import ShuffledEpochs

METADATA_FILE = "metadata.json"
LABELS_FILE = "labels.dat"


class Corpus:
    """A fixed row order with exclusive boundaries train_stop and val_stop."""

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
        """Reuse the same training order for all models with this data seed."""
        return ShuffledEpochs(self.cache_dir, self.train_stop, seed)


def default_cache_dir(raw_path: Path) -> Path:
    """Keep the disposable arrays in a directory beside the source."""
    return raw_path.with_name(f".{raw_path.name}.cache")


def open_dataset_file(path: Path):
    """Stream a headerless source, decompressing Zstandard files as needed."""
    return zstd.open(path, "rb") if path.suffix == ".zstd" else path.open("rb")


@contextmanager
def write_corpus(directory: Path, *names: str):
    """Publish the metadata last so a failed parse never looks like a complete cache."""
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
    """Route cache hits, row counts and per-field progress to the same stream."""

    enabled: bool
    file: TextIO | None = None

    def cached(self, name: str, rows: int) -> None:
        if self.enabled:
            tqdm.write(f"{name}: {rows:,} rows (cached)", file=self.file or sys.stderr)

    def rows(self, name: str, total: int | None = None):
        return tqdm(
            desc=name,
            total=total,
            unit="rows",
            unit_scale=True,
            disable=not self.enabled,
            file=self.file,
            dynamic_ncols=True,
        )

    def fields(self, name: str, count: int):
        return tqdm(
            range(count),
            desc=name,
            unit="field",
            disable=not self.enabled,
            file=self.file,
            dynamic_ncols=True,
        )
