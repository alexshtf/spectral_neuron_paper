"""Read HIGGS and Criteo minibatches from a continuous stream of permutations.

An epoch boundary can fall inside a batch. We take the remaining rows
from that epoch and continue into the next one before sorting the batch
by row ID. Sorting improves locality in the memory maps while preserving
which examples contribute to each optimizer update.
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
    """Share one continuous sequence of training row IDs across fits.

    A seed defines the order for every pass through the training pool.
    Caching permutations lets runs with different budgets consume prefixes
    of that same sequence without keeping a full copy in each worker.
    """

    cache_dir: Path
    size: int
    seed: int

    def __post_init__(self) -> None:
        if self.size > np.iinfo(_ORDER_DTYPE).max + 1:
            raise ValueError("shuffle size does not fit in uint32 row ids")

    def batches(self, stop: int, batch_size: int) -> Iterator[np.ndarray]:
        """Form continuous minibatches, including ones that span several epochs."""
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
        """Create missing permutations by replaying the RNG from the first pass.

        Each pass shuffles the previous order in place. Skipping a cached
        shuffle would change all subsequent permutations.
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
    """Partition [start, stop) into minibatches, retaining a short final slice."""
    for i in range(start, stop, batch_size):
        yield slice(i, min(i + batch_size, stop))
