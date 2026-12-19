"""Chunked I/O shared by HIGGS and Criteo."""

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

from paper.shuffling import ShuffledEpochs

METADATA_FILE = "metadata.json"
LABELS_FILE = "labels.dat"


@dataclass(frozen=True)
class Progress:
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


class Corpus:
    """Read-only arrays indexed by a fixed train/validation/test split."""

    cache_dir: Path
    rows: int
    train_stop: int
    val_stop: int

    def _memmap(self, filename: str, dtype, *shape: int) -> np.memmap:
        return np.memmap(
            self.cache_dir / filename, mode="r", dtype=dtype, shape=(self.rows, *shape)
        )

    def labels(self) -> np.memmap:
        return self._memmap(LABELS_FILE, np.uint8)

    def shuffled_epochs(self, seed: int) -> ShuffledEpochs:
        return ShuffledEpochs(self.cache_dir, self.train_stop, seed)


def default_cache_dir(raw_path: Path) -> Path:
    return raw_path.with_name(f".{raw_path.name}.cache")


def read_metadata(directory: Path) -> dict:
    return json.loads((directory / METADATA_FILE).read_text())


def open_dataset_file(path: Path):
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
