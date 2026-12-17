"""Prepare Canadian annual maximum rainfall depths from ECCC's IDF archive."""

import argparse
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from tqdm import tqdm


DEFAULT_DIR = Path.home() / "datasets/rainfall"
SOURCE = "https://collaboration.cmc.ec.gc.ca/cmc/climate/Engineer_Climate/IDF"
ARCHIVE = "idf_v3-40_2025-12-5.zip"
DURATIONS = (5, 10, 15, 30, 60, 120, 360, 720, 1440)
CITATION = """@misc{eccc2025idf,
  author = {{Environment and Climate Change Canada}},
  title = {Short Duration Rainfall Intensity-Duration-Frequency Data},
  year = {2025},
  note = {Version 3.40, Table 1, Annual Maximum (mm)},
  url = {https://collaboration.cmc.ec.gc.ca/cmc/climate/Engineer_Climate/IDF/}
}
"""


def download(directory: Path) -> Path:
    path = directory / "raw" / ARCHIVE
    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / ARCHIVE
        with urlopen(f"{SOURCE}/{ARCHIVE}", timeout=120) as response:
            with partial.open("wb") as stream, tqdm(
                total=response.length, unit="B", unit_scale=True, desc="ECCC IDF"
            ) as progress:
                while chunk := response.read(1024**2):
                    stream.write(chunk)
                    progress.update(len(chunk))
        with ZipFile(partial) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"Corrupt archive: {ARCHIVE}")
        partial.replace(path)
    return path


def station_locations(archive: ZipFile) -> pd.DataFrame:
    log = next(name for name in archive.namelist() if name.endswith("_log_included.txt"))
    # The station index repeats one location with two different record lengths.
    stations = pd.read_csv(
        archive.open(log),
        encoding="latin1",
        skipinitialspace=True,
        usecols=["ID", "Lat", "Lon", "Elv-Alt"],
        dtype={"ID": str},
    ).drop_duplicates()
    stations.columns = ["station_id", "latitude", "longitude", "elevation_m"]
    latitude = np.deg2rad(stations.latitude)
    longitude = np.deg2rad(stations.longitude)
    return stations.assign(
        geo_x=np.cos(latitude) * np.cos(longitude),
        geo_y=np.cos(latitude) * np.sin(longitude),
        geo_z=np.sin(latitude),
    ).set_index("station_id")


def annual_maxima(archive: ZipFile) -> pd.DataFrame:
    rows = []
    for name in archive.namelist():
        if not name.endswith(".txt"):
            continue
        # ECCC names each file idf_version_yyyy_mm_dd_region_province_ID_name.txt.
        station_id = Path(name).stem.split("_", 8)[7]
        text = archive.read(name).decode("latin1")
        # Stop before the summary and the list of exceptional storms.
        table = text.split("Table 1 :", 1)[1].split("# Yrs.", 1)[0]
        for line in table.splitlines():
            fields = line.split()
            if fields and fields[0].isdigit():
                if len(fields) != 1 + len(DURATIONS):
                    raise ValueError(f"Unexpected annual rainfall row in {name}: {line}")
                rows.append((station_id, int(fields[0]), *map(float, fields[1:])))
    return pd.DataFrame(rows, columns=["station_id", "year", *DURATIONS])


def read_rainfall(path: Path) -> pd.DataFrame:
    stations = None
    regions = []
    with ZipFile(path) as bundle:
        names = [name for name in bundle.namelist() if name.endswith(".zip")]
        for name in tqdm(names, desc="Reading IDF tables", unit="archive"):
            with ZipFile(BytesIO(bundle.read(name))) as archive:
                if Path(name).name.startswith("IDF_Additional_"):
                    stations = station_locations(archive)
                else:
                    regions.append(annual_maxima(archive))

    wide = pd.concat(regions, ignore_index=True)
    if stations is None or set(wide.station_id) != set(stations.index):
        raise ValueError("Station IDs in the annual tables and station index differ")
    if wide.duplicated(["station_id", "year"]).any():
        raise ValueError("Duplicate station-year in annual maxima")

    data = wide.melt(
        id_vars=["station_id", "year"], var_name="duration_min", value_name="rainfall_mm"
    )
    # Missing readings are coded as -99.9 or -99.0, sometimes for only one duration.
    data = data.loc[data.rainfall_mm >= 0].copy()
    data["duration_min"] = data.duration_min.astype(int)
    data["log_duration"] = np.log(data.duration_min)
    data = data.join(stations, on="station_id", validate="many_to_one")
    return data.sort_values(["station_id", "year", "duration_min"])


def prepare(directory: Path) -> None:
    data = read_rainfall(download(directory))
    output = directory / "annual_maxima.parquet"
    with TemporaryDirectory(dir=directory) as tmp:
        partial = Path(tmp) / output.name
        data.to_parquet(partial, compression="zstd", index=False)
        partial.replace(output)
    (directory / "citation.bib").write_text(CITATION)
    n_stations = data.station_id.nunique()
    print(f"{len(data):,} annual maxima from {n_stations} stations saved to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DEFAULT_DIR)
    prepare(parser.parse_args().directory.expanduser())
