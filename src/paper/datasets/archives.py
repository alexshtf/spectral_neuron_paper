"""Local copies of the NIST and Canadian rainfall datasets.

Both sources distribute ZIP archives. We keep the original downloads so
we can repeat the preprocessing locally, and save the cleaned observations
as Parquet files alongside a citation for each dataset.
"""

from collections.abc import Callable
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
from tqdm import tqdm

from paper.io import atomic_path


def download_zip(path: Path, url: Callable[[], str]) -> Path:
    """Return the path to a local copy of a ZIP archive.

    Some download links expire. We call `url()` only if the file is missing
    and check the downloaded archive before saving it at `path`.
    """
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
    """Write the observations to `path` and the citation to `citation.bib` in the same directory."""
    with atomic_path(path) as partial:
        data.to_parquet(partial, compression="zstd", index=False)
    (path.parent / "citation.bib").write_text(citation)
