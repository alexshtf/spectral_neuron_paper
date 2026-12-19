"""Preparing HIGGS in a single pass through the CSV file.

We write the raw measurements and labels to separate binary arrays and
accumulate the training statistics in chunks. This keeps memory usage
independent of the number of events in the file.
"""

from dataclasses import asdict, dataclass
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

NUM_FEATURES = 28
FEATURES_FILE = "features.dat"

FEATURE_NAMES = (
    "lepton pT",
    "lepton eta",
    "lepton phi",
    "missing energy magnitude",
    "missing energy phi",
    "jet 1 pT",
    "jet 1 eta",
    "jet 1 phi",
    "jet 1 b-tag",
    "jet 2 pT",
    "jet 2 eta",
    "jet 2 phi",
    "jet 2 b-tag",
    "jet 3 pT",
    "jet 3 eta",
    "jet 3 phi",
    "jet 3 b-tag",
    "jet 4 pT",
    "jet 4 eta",
    "jet 4 phi",
    "jet 4 b-tag",
    "m(jj)",
    "m(jjj)",
    "m(lv)",
    "m(jlv)",
    "m(bb)",
    "m(wbb)",
    "m(wwbb)",
)


@dataclass(frozen=True)
class HiggsLayout:
    """The number of events in the file and the rows where validation and testing begin."""

    rows: int
    train_stop: int
    val_stop: int

    def __post_init__(self) -> None:
        if not 0 < self.train_stop < self.val_stop < self.rows:
            raise ValueError(
                "expected 0 < train_stop < val_stop < rows; "
                f"got {self.train_stop}, {self.val_stop}, {self.rows}"
            )
        if self.train_stop > 2**32:
            raise ValueError("training row indices must fit in uint32")


OFFICIAL_LAYOUT = HiggsLayout(11_000_000, 10_000_000, 10_500_000)


def prepare_corpus(
    raw_path: Path,
    cache_dir: Path,
    *,
    layout: HiggsLayout = OFFICIAL_LAYOUT,
    chunk_size: int = 250_000,
    progress: bool = False,
    progress_file: TextIO | None = None,
) -> HiggsCorpus:
    """Open the cached HIGGS dataset or build it from `raw_path` on the first call.

    The stored feature statistics depend on the training set. A mismatch
    between `layout` and the cached row count or split boundaries raises
    `ValueError`.
    """
    report = Progress(progress, progress_file)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if (cache_dir / METADATA_FILE).exists():
        corpus = HiggsCorpus.open(cache_dir, layout=layout)
        report.cached("HIGGS corpus", corpus.rows)
        return corpus

    _write_arrays(raw_path, cache_dir, layout, chunk_size, report)
    return HiggsCorpus.open(cache_dir, layout=layout)


def _write_arrays(
    raw_path: Path,
    cache_dir: Path,
    layout: HiggsLayout,
    chunk_size: int,
    report: Progress,
) -> None:
    """Write the raw arrays and estimate the training statistics.

    If a chunk straddles the training and validation sets, only its
    training rows contribute to the estimates.
    """
    rows = 0
    moments = _TrainingMoments()
    with (
        write_corpus(cache_dir, FEATURES_FILE, LABELS_FILE) as (features, labels, metadata),
        open_dataset_file(raw_path) as source,
        report.rows("Preparing HIGGS corpus", layout.rows) as bar,
    ):
        for chunk in pd.read_csv(source, header=None, dtype=np.float32, chunksize=chunk_size):
            x, y = _split_chunk(chunk, rows, layout)
            x.tofile(features)
            y.astype(np.uint8).tofile(labels)

            # A chunk may straddle the training/validation boundary.
            if rows < layout.train_stop:
                moments.update(x[: layout.train_stop - rows])
            rows += len(chunk)
            bar.update(len(chunk))

        if rows != layout.rows:
            raise ValueError(f"expected {layout.rows:,} rows; got {rows:,}")
        metadata.update(
            layout=asdict(layout),
            feature_mean=moments.mean.tolist(),
            feature_scale=moments.scale.tolist(),
        )


def _split_chunk(
    chunk: pd.DataFrame, rows_read: int, layout: HiggsLayout
) -> tuple[np.ndarray, np.ndarray]:
    """Check the column count and values, then return the features and labels separately."""
    if chunk.shape[1] != NUM_FEATURES + 1:
        raise ValueError(f"expected {NUM_FEATURES + 1} columns; got {chunk.shape[1]}")
    if rows_read + len(chunk) > layout.rows:
        raise ValueError(f"expected {layout.rows:,} rows; input has more")
    values = chunk.to_numpy()
    x, y = values[:, 1:], values[:, 0]
    if not np.isfinite(x).all():
        raise ValueError("HIGGS features must all be finite")
    if not ((y == 0) | (y == 1)).all():
        raise ValueError("HIGGS labels must be binary")
    return x, y


class _TrainingMoments:
    """Running means and sums of squared deviations for the 28 features.

    Each chunk is centered at its own mean. When combining chunks we
    add the between-group sum of squares to the within-group sums, using
    double precision throughout.
    """

    def __init__(self):
        self.count = 0
        self.mean = np.zeros(NUM_FEATURES)
        self.squared_deviations = np.zeros(NUM_FEATURES)

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64)
        batch_count = len(values)
        batch_mean = values.mean(axis=0)
        centered = values - batch_mean
        total = self.count + batch_count
        delta = batch_mean - self.mean

        # The final term accounts for the difference between the two means.
        self.mean += delta * (batch_count / total)
        self.squared_deviations += np.square(centered).sum(axis=0)
        self.squared_deviations += np.square(delta) * (self.count * batch_count / total)
        self.count = total

    @property
    def scale(self) -> np.ndarray:
        scale = np.sqrt(self.squared_deviations / self.count)
        scale[scale == 0] = 1
        return scale


@dataclass(frozen=True)
class HiggsCorpus(Corpus):
    """A reference to the cached arrays and the statistics needed to standardize them."""

    cache_dir: Path
    layout: HiggsLayout
    feature_mean: tuple[float, ...]
    feature_scale: tuple[float, ...]

    @classmethod
    def open(
        cls,
        cache_dir: Path,
        *,
        layout: HiggsLayout | None = None,
    ) -> HiggsCorpus:
        """Read the metadata without opening the feature and label arrays."""
        cache_dir = Path(cache_dir)
        metadata = read_metadata(cache_dir)
        cached_layout = HiggsLayout(**metadata["layout"])
        if layout is not None and cached_layout != layout:
            raise ValueError(f"cached HIGGS layout {cached_layout} does not match {layout}")

        return cls(
            cache_dir=cache_dir,
            layout=cached_layout,
            feature_mean=tuple(metadata["feature_mean"]),
            feature_scale=tuple(metadata["feature_scale"]),
        )

    @property
    def rows(self) -> int:
        return self.layout.rows

    @property
    def train_stop(self) -> int:
        return self.layout.train_stop

    @property
    def val_stop(self) -> int:
        return self.layout.val_stop

    def features(self) -> np.memmap:
        return self._memmap(FEATURES_FILE, np.float32, NUM_FEATURES)
