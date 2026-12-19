"""File operations shared by datasets and experiment results."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """Publish a file only after its writer has finished successfully."""
    with TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / path.name
        yield partial
        partial.replace(path)
