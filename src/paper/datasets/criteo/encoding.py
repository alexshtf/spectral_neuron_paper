"""Memory-mapped Criteo features in the same row order as the raw impressions.

Each field has its own vocabulary. For instance, ID 2 in two different
fields refers to two different features. These local IDs fit in 16 bits.
When preparing a minibatch, `CriteoTask` adds each field's offset to
obtain distinct indices into a single embedding table.

The hybrid encoding requires a weight only for the 13 numeric fields.
Categorical features always have unit weight. Both encodings share the
original label array and the same split boundaries.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from paper.datasets.corpus import Progress
from paper.datasets.shuffling import batch_slices
from paper.io import atomic_path

from .corpus import NUM_FIELDS, NUM_NUMERIC_FIELDS, CriteoCorpus, exclusive_lock
from .preprocessing import Preprocessor, load_preprocessor


def prepare_encoded_data(
    corpus: CriteoCorpus,
    preprocessor_path: Path,
    *,
    chunk_size: int = 2**18,
    progress: bool = False,
) -> EncodedData:
    """Apply a fitted encoding in chunks and reuse the arrays on subsequent runs."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    preprocessor = load_preprocessor(preprocessor_path)
    path = preprocessor_path.parent / "encoded"
    report = Progress(progress)
    description = f"Encoding {preprocessor.kind}"
    with exclusive_lock(path.parent / ".encoded.lock"):
        if path.exists():
            report.cached(description, corpus.rows)
        else:
            with atomic_path(path) as tmp, report.rows(description, corpus.rows) as bar:
                tmp.mkdir()
                _encode(corpus, preprocessor, tmp, chunk_size, bar)
    return EncodedData(path, preprocessor.num_features, preprocessor.field_offsets)


def _encode(corpus: CriteoCorpus, preprocessor: Preprocessor, path: Path, chunk_size: int, bar):
    """Write local IDs and, for the hybrid encoding, numeric weights in source order."""
    if np.any(preprocessor.field_sizes > np.iinfo(np.uint16).max + 1):
        raise ValueError("per-field feature IDs do not fit in uint16")

    numerics, categories = corpus.numerics(), corpus.categoricals()
    ids = np.lib.format.open_memmap(
        path / "ids.npy", mode="w+", dtype=np.uint16, shape=(corpus.rows, NUM_FIELDS)
    )
    weights = None
    if preprocessor.kind == "hybrid":
        weights = np.lib.format.open_memmap(
            path / "weights.npy",
            mode="w+",
            dtype=np.float32,
            shape=(corpus.rows, NUM_NUMERIC_FIELDS),
        )
    for rows in batch_slices(0, corpus.rows, chunk_size):
        ids[rows], values = preprocessor.encode(numerics[rows], categories[rows])
        if weights is not None:
            weights[rows] = values
        bar.update(rows.stop - rows.start)


@dataclass(frozen=True)
class EncodedData:
    """The location of one encoding and the layout of its embedding table."""

    path: Path
    num_features: int
    field_offsets: np.ndarray

    def arrays(self) -> tuple[np.memmap, np.memmap | None]:
        """Open the local IDs and optional numeric weights in the process that reads them."""
        ids = np.load(self.path / "ids.npy", mmap_mode="r")
        weights = self.path / "weights.npy"
        return ids, np.load(weights, mmap_mode="r") if weights.exists() else None
