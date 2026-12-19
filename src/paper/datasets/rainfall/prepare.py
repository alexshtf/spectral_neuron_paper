"""Extract annual rainfall maxima from Environment and Climate Change Canada's station records."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from tqdm import tqdm

from paper.datasets.archives import download_zip, write_dataset
from paper.datasets.rainfall import DEFAULT_DATA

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


def prepare(directory: Path) -> None:
    """Save the original archive, the cleaned measurements and their citation in `directory`."""
    archive = download_zip(directory / "raw" / ARCHIVE, lambda: f"{SOURCE}/{ARCHIVE}")
    data = read_rainfall(archive)
    output = directory / DEFAULT_DATA.name
    write_dataset(data, output, CITATION)
    n_stations = data.station_id.nunique()
    print(f"{len(data):,} annual maxima from {n_stations} stations saved to {output}")


def read_rainfall(path: Path) -> pd.DataFrame:
    """Join the annual maxima to the station index and return one row per observed duration.

    A station can report an hourly maximum but lack a five-minute maximum
    for the same year. We therefore reshape the table to long format before
    dropping missing observations.
    """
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


def station_locations(archive: ZipFile) -> pd.DataFrame:
    """Return station coordinates and elevations indexed by station ID.

    We use Cartesian coordinates on the unit sphere so that distances
    between nearby stations reflect their geographic separation even
    at high latitudes.
    """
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
    """Extract Table 1 from each station report in a regional archive.

    The nine duration columns contain annual maximum depths in millimeters.
    The summary statistics and list of exceptional storms are excluded.
    """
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DEFAULT_DATA.parent)
    prepare(parser.parse_args().directory.expanduser())
