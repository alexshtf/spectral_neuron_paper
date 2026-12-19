"""Writing dataset caches and experiment results without exposing incomplete files."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """Yield a temporary path and replace `path` atomically on successful exit.

    The temporary file resides on the destination filesystem. If the
    writer raises an exception, the previous file remains in place.
    """
    with TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / path.name
        yield partial
        partial.replace(path)
