"""Minibatches across epoch boundaries in HIGGS and Criteo.

We treat successive random permutations of the training set as one
continuous sequence. If the last few observations of an epoch fall
short of a full batch, the next permutation supplies the remaining
observations.

Sorting the indices within a batch improves locality when reading the
memory-mapped arrays without changing which observations contribute
to an update.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np

from paper.io import atomic_path

_ORDER_DTYPE = np.dtype(np.uint32)


@dataclass(frozen=True)
class ShuffledEpochs:
    """A sequence of training set permutations shared by all fits with the same data seed."""

    cache_dir: Path
    size: int
    seed: int

    def __post_init__(self) -> None:
        if self.size > np.iinfo(_ORDER_DTYPE).max + 1:
            raise ValueError("shuffle size does not fit in uint32 row ids")

    def batches(self, stop: int, batch_size: int) -> Iterator[np.ndarray]:
        """Yield row indices for the first `stop` examples, one array per minibatch.

        The indices are sorted within each batch. Only the last batch can
        contain fewer than `batch_size` examples.
        """
        paths = self.prepare(ceil(stop / self.size))
        orders = [np.load(path, mmap_mode="r") for path in paths]
        for batch in batch_slices(0, stop, batch_size):
            epoch, offset = divmod(batch.start, self.size)
            remaining = batch.stop - batch.start
            parts = []
            while remaining:
                part = orders[epoch][offset : offset + remaining]
                parts.append(part)
                remaining -= len(part)
                epoch, offset = epoch + 1, 0
            # Sort a copy for locality without mutating the cached permutation.
            yield np.sort(parts[0] if len(parts) == 1 else np.concatenate(parts))

    def prepare(self, passes: int) -> tuple[Path, ...]:
        """Return the paths to the permutations for the first `passes` epochs.

        Each shuffle starts from the previous permutation. When extending
        the cache we replay the earlier shuffles to reproduce the same
        sequence as a single longer run, writing only the missing files.
        """
        paths = tuple(self._path(pass_index) for pass_index in range(passes))
        self._root.mkdir(parents=True, exist_ok=True)
        if all(path.exists() for path in paths):
            return paths

        rng = np.random.default_rng(self.seed)
        order = np.arange(self.size, dtype=_ORDER_DTYPE)
        for path in paths:
            rng.shuffle(order)
            if not path.exists():
                with atomic_path(path) as partial:
                    np.save(partial, order, allow_pickle=False)
        return paths

    def _path(self, pass_index: int) -> Path:
        return self._root / f"n{self.size}_seed{self.seed}_pass{pass_index}.npy"

    @property
    def _root(self) -> Path:
        return self.cache_dir / "shuffle"


def batch_slices(start: int, stop: int, batch_size: int) -> Iterator[slice]:
    """Yield consecutive slices of `[start, stop)`, shortening the last slice if necessary."""
    for i in range(start, stop, batch_size):
        yield slice(i, min(i + batch_size, stop))
