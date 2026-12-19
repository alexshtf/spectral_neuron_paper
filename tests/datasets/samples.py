"""Small Criteo and HIGGS files for the preprocessing and experiment tests."""

from compression import zstd
from pathlib import Path

import numpy as np

from paper.datasets.criteo import NUM_CATEGORICAL_FIELDS, NUM_NUMERIC_FIELDS
from paper.datasets.higgs import NUM_FEATURES


def higgs_sample(rows: int = 12) -> np.ndarray:
    """Return binary labels and 28 features with a different pattern in each column."""
    row = np.arange(rows, dtype=np.float32)[:, None]
    field = np.arange(NUM_FEATURES, dtype=np.float32)[None, :]
    features = ((row * (field + 1)) % 31 - 15) / 4
    return np.column_stack((row % 2, features))


def write_tiny_criteo(path: Path, rows: int = 100) -> None:
    """Write impressions that exercise both encodings of the numeric fields.

    The examples include negative integers and missing values. Categories
    repeat at different rates so that a frequency cutoff can retain some
    values and exclude others.
    """
    lines = []
    for row in range(rows):
        label = int(row % 4 == 0)
        numerics = [str((row + field_index) % 20) for field_index in range(NUM_NUMERIC_FIELDS)]
        if row % 11 == 0:
            numerics[0] = "-1"
        if row % 17 == 0:
            numerics[1] = "-2"
        if row % 23 == 0:
            numerics[2] = ""
        categoricals = [
            f"{(row + field_index) % (field_index + 3):08x}"
            for field_index in range(NUM_CATEGORICAL_FIELDS)
        ]
        lines.append("\t".join((str(label), *numerics, *categoricals)))
    path.write_text("\n".join(lines) + "\n")


def compress_zstd(path: Path) -> Path:
    """Replace a test input with its compressed equivalent so only that file can be read."""
    compressed = path.with_name(f"{path.name}.zstd")
    compressed.write_bytes(zstd.compress(path.read_bytes(), level=3))
    path.unlink()
    return compressed
