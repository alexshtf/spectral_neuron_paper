import numpy as np
import pandas as pd
import pytest

from paper.experiments.results import write_results


def test_result_shards_round_trip_learning_rates_exactly(tmp_path):
    path = tmp_path / "results.parquet"
    rows = pd.DataFrame({"lr": np.geomspace(1e-4, 1e-1, 8)})
    write_results(rows.iloc[:4], path)
    write_results(rows.iloc[4:], path, write_mode="append")
    pd.testing.assert_frame_equal(pd.read_parquet(path), rows, check_exact=True)

    write_results(rows.iloc[:2], path)
    pd.testing.assert_frame_equal(pd.read_parquet(path), rows.iloc[:2], check_exact=True)


def test_incompatible_shard_leaves_existing_results_intact(tmp_path):
    path = tmp_path / "results.parquet"
    first = pd.DataFrame({"model": ["linear"], "test_logloss": [0.5]})
    write_results(first, path)
    with pytest.raises(ValueError, match="different columns"):
        write_results(first.drop(columns="model"), path, write_mode="append")
    pd.testing.assert_frame_equal(pd.read_parquet(path), first)
