"""Download and prepare one-minute observations from the NIST ground PV array."""

import argparse
import json
from contextlib import closing
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
import websocket
from tqdm import tqdm


DEFAULT_DIR = Path.home() / "datasets/nist_ground"
# Public Box file IDs returned by the NIST portal's Ground / 1-min avg. selector.
ARCHIVES = {
    2015: 500736558308,
    2016: 500741050416,
    2017: 500737992340,
    2018: 501051140107,
    2019: 601834797168,
    2020: 765742546895,
}
CITATION = """@misc{boyd2017nist,
  author = {Boyd, Matthew and Chen, T. and Dougherty, Brian},
  title = {{NIST} Campus Photovoltaic ({PV}) Arrays and Weather Station Data Sets},
  year = {2017},
  publisher = {National Institute of Standards and Technology},
  doi = {10.18434/M3S67G},
  url = {https://pvdata.nist.gov/}
}
"""


def download_url(file_id: int) -> str:
    # The portal supplies a temporary Box token over Socket.IO for bulk downloads.
    endpoint = "wss://pvdata.nist.gov/socket.io/?EIO=4&transport=websocket"
    with closing(websocket.create_connection(endpoint, timeout=60)) as socket:
        socket.recv()  # Engine.IO open
        socket.send("40")  # Connect to the default Socket.IO namespace.
        socket.recv()
        socket.send('42["get box token",{}]')
        event, data = json.loads(socket.recv()[2:])
        if event != "box token":
            raise ValueError("Unexpected response from NIST data portal")
    request = Request(
        f"https://api.box.com/2.0/files/{file_id}?fields=download_url",
        headers={"Authorization": f"Bearer {data['access_token']}"},
    )
    with urlopen(request, timeout=60) as response:
        return json.load(response)["download_url"]


def download(directory: Path, year: int) -> Path:
    path = directory / "raw" / f"onemin-Ground-{year}.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            partial = Path(tmp) / path.name
            with urlopen(download_url(ARCHIVES[year]), timeout=120) as response:
                with partial.open("wb") as stream:
                    copyfileobj(response, stream)
            with ZipFile(partial) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f"Corrupt archive for {year}")
            partial.replace(path)
    return path


# RTD 10 measures the inside of the inverter, not a module backsheet.
BACKSHEET = [f"RTD_C_Avg_{i}" for i in range(1, 10)]
COLUMNS = [
    "TIMESTAMP", "AmbTemp_C_Avg", "WindSpeedAve_ms", "WindValid_Avg",
    "RefCell1_Wm2_Avg", "InvPDC_kW_Avg", "InvOpStatus_Avg", "InvMainFault_Max",
    *BACKSHEET,
]


def clean_minutes(raw: pd.DataFrame) -> pd.DataFrame:
    operating = (
        (raw["InvOpStatus_Avg"] == 5)
        & (raw["InvMainFault_Max"] == 0)
        & (raw["InvPDC_kW_Avg"] > 0)
        & (raw["RefCell1_Wm2_Avg"] >= 20)
        & (raw["WindValid_Avg"] == -1)
        & (raw["WindSpeedAve_ms"] >= 0)
    )
    data = raw.loc[operating]
    probes = data[BACKSHEET]
    probes = probes.where((probes >= -40) & (probes <= 100))
    temperature = probes.median(axis=1).where(probes.count(axis=1) >= 5)
    return pd.DataFrame({
        "timestamp": pd.to_datetime(data["TIMESTAMP"]),
        "ambient_c": data["AmbTemp_C_Avg"],
        "wind_m_s": data["WindSpeedAve_ms"],
        "irradiance_w_m2": data["RefCell1_Wm2_Avg"],
        "module_c": temperature,
        "dc_kw": data["InvPDC_kW_Avg"],
    }).replace([np.inf, -np.inf], np.nan).dropna()


def prepare_year(path: Path) -> pd.DataFrame:
    with ZipFile(path) as archive:
        days = (
            pd.read_csv(archive.open(name), usecols=COLUMNS)
            for name in archive.namelist()
            if name.endswith(".csv")
        )
        minutes = pd.concat(days, ignore_index=True)
    return clean_minutes(minutes)


def prepare(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "ground.parquet"
    data = pd.concat(
        [prepare_year(download(directory, year)) for year in tqdm(ARCHIVES, unit="year")],
        ignore_index=True,
    )
    if data.empty or not data["timestamp"].is_unique:
        raise ValueError("Expected distinct minutes of ground-array data")
    with TemporaryDirectory(dir=directory) as tmp:
        partial = Path(tmp) / output.name
        data.sort_values("timestamp").to_parquet(partial, compression="zstd", index=False)
        partial.replace(output)
    (directory / "citation.bib").write_text(CITATION)
    print(f"{len(data):,} ground-array minutes saved to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DEFAULT_DIR)
    prepare(parser.parse_args().directory.expanduser())
