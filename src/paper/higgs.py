from collections.abc import Iterator
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import TextIO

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
from paper.shuffling import batch_slices
from paper.tasks import Batch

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


def _combine_moments(
    count: int,
    mean: np.ndarray,
    squared_deviations: np.ndarray,
    values: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    batch_count = len(values)
    batch_mean = values.mean(axis=0)
    centered = values - batch_mean
    total = count + batch_count
    delta = batch_mean - mean
    mean = mean + delta * (batch_count / total)
    squared_deviations = (
        squared_deviations
        + np.square(centered).sum(axis=0)
        + np.square(delta) * (count * batch_count / total)
    )
    return total, mean, squared_deviations


def prepare_corpus(
    raw_path: Path,
    cache_dir: Path,
    *,
    layout: HiggsLayout = OFFICIAL_LAYOUT,
    chunk_size: int = 250_000,
    progress: bool = False,
    progress_file: TextIO | None = None,
) -> "HiggsCorpus":
    """Convert the CSV to memory-mapped arrays, trusting an existing cache."""
    report = Progress(progress, progress_file)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if (cache_dir / METADATA_FILE).exists():
        corpus = HiggsCorpus.open(cache_dir, layout=layout)
        report.cached("HIGGS corpus", corpus.rows)
        return corpus

    rows = count = 0
    mean = np.zeros(NUM_FEATURES)
    squared_deviations = np.zeros(NUM_FEATURES)
    with (
        write_corpus(cache_dir, FEATURES_FILE, LABELS_FILE) as (features, labels, metadata),
        open_dataset_file(raw_path) as source,
        report.rows("Preparing HIGGS corpus", layout.rows) as bar,
    ):
        for chunk in pd.read_csv(source, header=None, dtype=np.float32, chunksize=chunk_size):
            if chunk.shape[1] != NUM_FEATURES + 1:
                raise ValueError(f"expected {NUM_FEATURES + 1} columns; got {chunk.shape[1]}")
            if rows + len(chunk) > layout.rows:
                raise ValueError(f"expected {layout.rows:,} rows; input has more")
            values = chunk.to_numpy()
            x, y = values[:, 1:], values[:, 0]
            if not np.isfinite(x).all():
                raise ValueError("HIGGS features must all be finite")
            if not ((y == 0) | (y == 1)).all():
                raise ValueError("HIGGS labels must be binary")

            x.tofile(features)
            y.astype(np.uint8).tofile(labels)
            if rows < layout.train_stop:
                count, mean, squared_deviations = _combine_moments(
                    count,
                    mean,
                    squared_deviations,
                    x[: layout.train_stop - rows],
                )
            rows += len(chunk)
            bar.update(len(chunk))

        if rows != layout.rows:
            raise ValueError(f"expected {layout.rows:,} rows; got {rows:,}")
        scale = np.sqrt(squared_deviations / count)
        scale[scale == 0] = 1
        metadata.update(
            layout=asdict(layout),
            feature_mean=mean.tolist(),
            feature_scale=scale.tolist(),
        )

    return HiggsCorpus.open(cache_dir, layout=layout)


@dataclass(frozen=True)
class HiggsCorpus(Corpus):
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
    ) -> "HiggsCorpus":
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


@dataclass(frozen=True)
class HiggsTask:
    corpus: HiggsCorpus
    data_seed: int
    batch_size: int

    def __reduce__(self):
        # Reopen memory maps in the receiving process.
        return type(self), (self.corpus, self.data_seed, self.batch_size)

    @cached_property
    def arrays(self):
        return self.corpus.features(), self.corpus.labels()

    @cached_property
    def normalization(self):
        return np.asarray((self.corpus.feature_mean, self.corpus.feature_scale), dtype=np.float32)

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
        features, labels = self.arrays
        mean, scale = self.normalization
        for rows in indices:
            x = np.array(features[rows], copy=True)
            x -= mean
            x /= scale
            yield (torch.from_numpy(x),), torch.from_numpy(labels[rows].astype(np.float32))
