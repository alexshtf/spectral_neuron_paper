"""A Criteo classifier can run alone or as part of the full comparison.

Its summary should be the same in either case. Running one classifier
should require only the encoding it uses.
"""

from dataclasses import replace
from functools import partial

import pandas as pd
import pytest
import torch

from paper.datasets.criteo import NUM_FIELDS, load_preprocessor
from paper.experiments import SeedGrid
from paper.experiments.criteo_scaling import (
    CriteoModelSpec,
    Profile,
    main,
    run_profile,
    summarize_results,
)
from paper.models import SparseSpectralNeuron
from tests.datasets.samples import write_tiny_criteo

PROFILE = Profile(
    train_sizes=(16, 32),
    dims=(3,),
    lrs=(1e-3, 1e-2),
    tuning_seeds=SeedGrid(),
    evaluation_seeds=SeedGrid(),
    batch_size=16,
    min_count=2,
)


# Sparse model gradients


@pytest.mark.parametrize("variant", ["spectral-bucketed", "spectral-continuous"])
def test_spectral_variants_have_sparse_gradients(variant):
    model = CriteoModelSpec(variant, 3).make_model(num_features=80)
    assert isinstance(model, SparseSpectralNeuron)
    ids = torch.arange(NUM_FIELDS).expand(2, -1)
    values = torch.linspace(-1, 1, NUM_FIELDS).expand(2, -1)
    model(ids, values).sum().backward()
    assert model.feature_tril.weight.grad.is_sparse


# Individual variants and their output files


def test_profile_evaluates_only_the_requested_train_sizes(run_criteo):
    profile = replace(PROFILE, train_sizes=(16, 161), lrs=(1e-3,))
    raw = run_criteo(profile, variant="linear-bucketed")

    assert raw.train_pool_size.unique().item() == 80
    assert set(raw.train_size) == {16, 161}
    assert raw.groupby("phase").train_size.nunique().eq(2).all()


def test_cli_prepares_only_the_requested_encoding_and_appends_the_next_variant(
    criteo_path, tmp_path
):
    cache = tmp_path / "cache"
    output = tmp_path / "results.parquet"
    args = ["--data", str(criteo_path), "--cache-dir", str(cache), "--out", str(output), "--quiet"]

    main([*args, "--variant", "linear-continuous"])
    first = pd.read_parquet(output)
    assert set(first.model) == {"linear-continuous"}
    [preprocessor] = cache.glob("*/*.pkl.zstd")
    assert load_preprocessor(preprocessor).kind == "hybrid"
    assert (preprocessor.parent / "encoded").is_dir()

    main([*args, "--variant", "linear-bucketed", "--write-mode", "append"])
    combined = pd.read_parquet(output)
    pd.testing.assert_frame_equal(combined.iloc[: len(first)], first, check_exact=True)
    assert set(combined.iloc[len(first) :].model) == {"linear-bucketed"}


# Complete comparisons


def test_tiny_profile_runs_end_to_end(run_criteo, capsys):
    raw = run_criteo(PROFILE, progress=True)

    assert set(raw["model"]) == {
        "linear-bucketed",
        "linear-continuous",
        "fm",
        "spectral-bucketed",
        "spectral-continuous",
    }
    assert set(raw["phase"]) == {"tuning", "evaluation"}
    assert set(raw["train_pool_size"]) == {80}
    printed = capsys.readouterr().err
    assert "Encoding bucket" in printed
    assert "Encoding hybrid" in printed
    assert "Tuning aggregate trajectory time: training=" in printed
    assert "validation=" in printed
    assert "Evaluation aggregate trajectory time: training=" in printed
    assert "test=" in printed


def test_variant_summary_matches_the_complete_experiment(run_criteo):
    complete_raw = run_criteo(PROFILE)
    summary = summarize_results(complete_raw, PROFILE)
    linear = complete_raw.loc[complete_raw.model == "linear-bucketed"]
    shard = summarize_results(linear, PROFILE, variant="linear-bucketed")
    expected = summary.loc[summary.model == "linear-bucketed"].reset_index(drop=True)
    pd.testing.assert_frame_equal(shard, expected)


def test_parallel_profile_matches_serial_results(run_criteo):
    serial = run_criteo(PROFILE, workers=1)
    parallel = run_criteo(PROFILE, workers=2)
    pd.testing.assert_frame_equal(serial, parallel)


@pytest.fixture
def run_criteo(criteo_path, tmp_path):
    return partial(run_profile, raw_path=criteo_path, cache_dir=tmp_path / "cache", chunk_size=23)


@pytest.fixture
def criteo_path(tmp_path):
    path = tmp_path / "train.txt"
    write_tiny_criteo(path)
    return path
