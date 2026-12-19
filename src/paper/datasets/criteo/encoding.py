"""Encode and cache field-local IDs with optional feature values."""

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
        with exclusive_lock(root / f".{path.name}.lock"):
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
