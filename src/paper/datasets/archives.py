"""Download ZIP archives and publish prepared datasets with their citations."""

from collections.abc import Callable
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
from tqdm import tqdm

from paper.io import atomic_path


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
    """Publish the cleaned rows beside the citation for the source archive."""
    with atomic_path(path) as partial:
        data.to_parquet(partial, compression="zstd", index=False)
    (path.parent / "citation.bib").write_text(citation)
