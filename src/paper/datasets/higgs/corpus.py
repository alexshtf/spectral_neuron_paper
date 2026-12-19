"""Parse HIGGS and compute feature statistics on the training pool."""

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
    """Exclusive row boundaries for the training and validation prefixes."""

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
    """Open the cache or build it from the CSV, checking the requested split."""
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
    """Keep every row on disk but fit the normalization on just the training prefix."""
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
    """Check the source schema before separating dense features and binary labels."""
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
    """Merge per-chunk means and sums of squared deviations in float64."""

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
    """Share the cache path and training statistics across worker processes."""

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
        """Read only metadata here. The task opens the large arrays on first use."""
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
