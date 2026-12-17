from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from paper import rainfall


def test_prepare_rainfall(tmp_path):
    index = BytesIO()
    with ZipFile(index, "w") as archive:
        archive.writestr(
            "metadata/idf_log_included.txt",
            " Index, ID, Lat, Lon, Elv-Alt, Yrs-Ans\n"
            "1, 2100LRP, 60, -90, 175, 36\n"
            "2, 2100LRP, 60, -90, 175, 38\n",
        )
    region = BytesIO()
    with ZipFile(region, "w") as archive:
        archive.writestr(
            "YT/idf_v3-40_2025_12_5_210_YT_2100LRP_DAWSON.txt",
            """Table 1 : Annual Maximum (mm)
            Year  5 min 10 min 15 min 30 min 1 h 2 h 6 h 12 h 24 h
            1990  1 2 3 4 -99.9 6 7 -99.0 9
            1991  1 2 3 4 5 6 7 8 9
            # Yrs. 2 2 2 2 1 2 2 1 2
            Warning: annual maximum amount greater than 100-yr return period amount
            1991 24 h 9 8
            """,
        )

    (tmp_path / "raw").mkdir()
    with ZipFile(tmp_path / "raw" / rainfall.ARCHIVE, "w") as archive:
        archive.writestr("IDF_Additional_Additionnel_v3-40.zip", index.getvalue())
        archive.writestr("YT.zip", region.getvalue())

    rainfall.prepare(tmp_path)
    path = tmp_path / "annual_maxima.parquet"
    assert pq.read_metadata(path).row_group(0).column(0).compression == "ZSTD"
    data = pd.read_parquet(path)
    assert len(data) == 16
    assert data.station_id.unique().tolist() == ["2100LRP"]
    first = data[data.year == 1990]
    assert first.duration_min.tolist() == [5, 10, 15, 30, 120, 360, 1440]
    assert first.rainfall_mm.tolist() == [1, 2, 3, 4, 6, 7, 9]
    np.testing.assert_allclose(data.log_duration, np.log(data.duration_min))
    np.testing.assert_allclose(data.geo_x, 0, atol=1e-12)
    np.testing.assert_allclose(data.geo_y, -0.5)
    np.testing.assert_allclose(data.geo_z, np.sqrt(3) / 2)
