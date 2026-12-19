"""Storage of encoded Criteo impressions.

We number feature IDs separately within each field so they fit in 16 bits.
For example, two categorical fields can each use ID 2 for their first
known category. When reading a batch, `CriteoTask` adds the offset of
each field to recover the distinct indices into the shared embedding
table.
"""

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, TextIO

import numpy as np

from paper.datasets.corpus import Progress
from paper.datasets.shuffling import batch_slices

from .corpus import NUM_FIELDS, CriteoCorpus, exclusive_lock
from .preprocessing import Preprocessor, load_preprocessor

ENCODED_CHUNK_SIZE = 2**18
FEATURE_ID_DTYPE = np.dtype(np.uint16)


def prepare_encoded_data(
    corpus: CriteoCorpus,
    preprocessor_path: Path,
    *,
    chunk_size: int = ENCODED_CHUNK_SIZE,
    progress: bool = False,
    progress_file: TextIO | None = None,
) -> EncodedData:
    """Encode the corpus in chunks and return the locations of the saved arrays.

    Validation and test rows are consecutive in the source file. We store
    them together and record the number of validation rows so that the
    task can read either set independently.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive; got {chunk_size}")

    preprocessor = load_preprocessor(preprocessor_path)
    if preprocessor.num_features > np.iinfo(np.int32).max:
        raise ValueError("encoded feature ids do not fit in int32")
    if np.any(preprocessor.field_sizes > np.iinfo(FEATURE_ID_DTYPE).max + 1):
        raise ValueError("per-field feature ids do not fit in uint16")

    root = preprocessor_path.parent
    encoder = _SplitEncoder(corpus, preprocessor, chunk_size, Progress(progress, progress_file))
    return EncodedData(
        num_features=preprocessor.num_features,
        field_offsets=tuple(map(int, preprocessor.field_offsets)),
        train_path=encoder.prepare(root / "train", range(corpus.train_stop)),
        holdout_path=encoder.prepare(root / "holdout", range(corpus.train_stop, corpus.rows)),
        validation_rows=corpus.val_stop - corpus.train_stop,
    )


@dataclass(frozen=True)
class EncodedData:
    """The encoded files and their layout for one choice of preprocessing.

    `num_features` is the total number of rows in the embedding table.
    For field `i`, `field_offsets[i]` gives the first row assigned to it.
    """

    num_features: int
    field_offsets: tuple[int, ...]
    train_path: Path
    holdout_path: Path
    validation_rows: int


@dataclass(frozen=True)
class _SplitEncoder:
    """An encoder that applies a fitted preprocessor to a contiguous range of impressions."""

    corpus: CriteoCorpus
    preprocessor: Preprocessor
    chunk_size: int
    report: Progress

    def prepare(self, path: Path, rows: range) -> Path:
        """Return the directory containing the encoded rows, reusing it if it already exists."""
        description = f"Encoding {self.preprocessor.kind} {path.name}"
        with exclusive_lock(path.with_name(f".{path.name}.lock")):
            if path.exists():
                self.report.cached(description, len(rows))
            else:
                with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                    self._write(Path(tmp), rows, description)
                    Path(tmp).replace(path)
        return path

    def _write(self, path: Path, rows: range, description: str) -> None:
        numerics = self.corpus.numerics()
        categoricals = self.corpus.categoricals()
        labels = self.corpus.labels()
        offsets = self.preprocessor.field_offsets
        feature_ids, feature_values, encoded_labels = self._allocate(path, len(rows))

        with self.report.rows(description, len(rows)) as bar:
            for dest in batch_slices(0, len(rows), self.chunk_size):
                source = slice(rows.start + dest.start, rows.start + dest.stop)
                ids, weights = self.preprocessor.encode(numerics[source], categoricals[source])
                # The cache uses a separate zero-based ID space for each field.
                feature_ids[dest] = ids - offsets
                if feature_values is not None:
                    feature_values[dest] = weights
                encoded_labels[dest] = labels[source]
                bar.update(dest.stop - dest.start)

        for output in (feature_ids, feature_values, encoded_labels):
            if output is not None:
                output.flush()

    def _allocate(self, path: Path, row_count: int):
        """Allocate the arrays for one set of impressions.

        Only the hybrid encoding needs a file for feature weights. In the
        bucket encoding all weights are one.
        """
        shape = (row_count, NUM_FIELDS)
        ids = np.lib.format.open_memmap(
            path / "feature_ids.npy", mode="w+", dtype=FEATURE_ID_DTYPE, shape=shape
        )
        weights = None
        if self.preprocessor.kind == "hybrid":
            weights = np.lib.format.open_memmap(
                path / "feature_values.npy", mode="w+", dtype=np.float32, shape=shape
            )
        labels = np.lib.format.open_memmap(
            path / "labels.npy", mode="w+", dtype=np.uint8, shape=(row_count,)
        )
        return ids, weights, labels


def load_encoded(path: Path) -> EncodedSplit:
    """Open the arrays in copy-on-write mode so tensor operations leave the files intact."""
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


class EncodedSplit(NamedTuple):
    """An array of IDs, optional feature weights and a click label for each impression."""

    feature_ids: np.ndarray
    feature_values: np.ndarray | None
    labels: np.ndarray
