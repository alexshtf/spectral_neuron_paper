"""A Criteo classifier can run alone or as part of the full comparison.

Its summary should be the same in either case. Running one classifier
should require only the encoding it uses.
"""

from io import StringIO

import pandas as pd
import pytest
import torch

from paper.datasets.criteo import NUM_FIELDS, load_preprocessor
from paper.experiments import SeedGrid
from paper.experiments.criteo_scaling import (
    CriteoModelSpec,
    Profile,
    build_arg_parser,
    run_profile,
    summarize_results,
)
from paper.models import SparseSpectralNeuron
from tests.datasets.criteo_sample import write_tiny_criteo

# Command-line and model choices


def test_cli_accepts_append_mode():
    args = build_arg_parser().parse_args(["--data", "train.txt", "--write-mode", "append"])

    assert args.write_mode == "append"


@pytest.mark.parametrize("variant", ["spectral-bucketed", "spectral-continuous"])
def test_spectral_variants_have_sparse_gradients(variant):
    model = CriteoModelSpec(variant, 3).make_model(num_features=80)
    assert isinstance(model, SparseSpectralNeuron)
    ids = torch.arange(NUM_FIELDS).expand(2, -1)
    values = torch.linspace(-1, 1, NUM_FIELDS).expand(2, -1)
    model(ids, values).sum().backward()
    assert model.feature_tril.weight.grad.is_sparse


# Single-family training


def test_variant_run_uses_only_its_preprocessor(tmp_path):
    raw_path = tmp_path / "train.txt"
    cache_dir = tmp_path / "cache"
    write_tiny_criteo(raw_path)

    raw = run_profile(
        _tiny_profile(),
        raw_path=raw_path,
        cache_dir=cache_dir,
        variant="linear-continuous",
    )

    assert set(raw["model"]) == {"linear-continuous"}
    [preprocessor] = cache_dir.glob("*/*.pkl.zstd")
    assert load_preprocessor(preprocessor).kind == "hybrid"
    assert (preprocessor.parent / "train").is_dir()


def test_profile_evaluates_only_its_requested_train_sizes(tmp_path):
    raw_path = tmp_path / "train.txt"
    cache_dir = tmp_path / "cache"
    write_tiny_criteo(raw_path)
    profile = Profile(
        train_sizes=(16, 161),
        dims=(3,),
        lrs=(1e-3,),
        tuning_seeds=SeedGrid(),
        evaluation_seeds=SeedGrid(),
        batch_size=16,
        min_count=2,
    )

    raw = run_profile(
        profile,
        raw_path=raw_path,
        cache_dir=cache_dir,
        variant="linear-bucketed",
    )

    assert raw["train_pool_size"].unique().item() == 80
    assert set(raw["train_size"]) == {16, 161}
    assert raw.groupby("phase")["train_size"].nunique().eq(2).all()


# All families and agreement across execution modes


def test_tiny_profile_runs_end_to_end(tmp_path):
    raw_path = tmp_path / "train.txt"
    cache_dir = tmp_path / "cache"
    write_tiny_criteo(raw_path)

    output = StringIO()
    raw = run_profile(
        _tiny_profile(),
        raw_path=raw_path,
        cache_dir=cache_dir,
        chunk_size=23,
        progress=True,
        progress_file=output,
    )

    assert set(raw["model"]) == {
        "linear-bucketed",
        "linear-continuous",
        "fm",
        "spectral-bucketed",
        "spectral-continuous",
    }
    assert set(raw["phase"]) == {"tuning", "evaluation"}
    assert set(raw["train_pool_size"]) == {80}
    printed = output.getvalue()
    assert "Encoding bucket train" in printed
    assert "Encoding bucket holdout" in printed
    assert "Encoding hybrid holdout" in printed
    assert "Tuning aggregate trajectory time: training=" in printed
    assert "validation=" in printed
    assert "Evaluation aggregate trajectory time: training=" in printed
    assert "test=" in printed


def test_variant_summary_matches_the_complete_experiment(complete_raw):
    summary = summarize_results(complete_raw, _tiny_profile())
    linear = complete_raw.loc[complete_raw.model == "linear-bucketed"]
    shard = summarize_results(linear, _tiny_profile(), variant="linear-bucketed")
    expected = summary.loc[summary.model == "linear-bucketed"].reset_index(drop=True)
    pd.testing.assert_frame_equal(shard, expected)


def test_parallel_profile_matches_serial_results(tmp_path):
    raw_path = tmp_path / "train.txt"
    cache_dir = tmp_path / "cache"
    write_tiny_criteo(raw_path)

    serial = run_profile(_tiny_profile(), raw_path=raw_path, cache_dir=cache_dir, workers=1)
    parallel = run_profile(_tiny_profile(), raw_path=raw_path, cache_dir=cache_dir, workers=2)

    pd.testing.assert_frame_equal(serial, parallel)


# Small Criteo experiment


@pytest.fixture(scope="module")
def complete_raw(tmp_path_factory):
    directory = tmp_path_factory.mktemp("complete-criteo-run")
    raw_path = directory / "train.txt"
    write_tiny_criteo(raw_path)
    return run_profile(
        _tiny_profile(),
        raw_path=raw_path,
        cache_dir=directory / "cache",
    )


def _tiny_profile() -> Profile:
    return Profile(
        train_sizes=(16, 32),
        dims=(3,),
        lrs=(1e-3, 1e-2),
        tuning_seeds=SeedGrid(),
        evaluation_seeds=SeedGrid(),
        batch_size=16,
        min_count=2,
    )
