"""Files shared by dataset preparation and experiment workers."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
from tqdm import tqdm


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """Publish a file only after its writer has finished successfully."""
    with TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / path.name
        yield partial
        partial.replace(path)


def download_zip(path: Path, url: Callable[[], str]) -> Path:
    """Resolve temporary download URLs only on a cache miss."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as partial:
        with (
            urlopen(url(), timeout=120) as response,
            partial.open("wb") as stream,
            tqdm(total=response.length, unit="B", unit_scale=True, desc=path.name) as progress,
        ):
            while chunk := response.read(1024**2):
                stream.write(chunk)
                progress.update(len(chunk))
        with ZipFile(partial) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"Corrupt archive {path.name}")
    return path


def write_dataset(data: pd.DataFrame, path: Path, citation: str) -> None:
    with atomic_path(path) as partial:
        data.to_parquet(partial, compression="zstd", index=False)
    (path.parent / "citation.bib").write_text(citation)
