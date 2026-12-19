"""The HIGGS comparison matches each network to a spectral neuron by parameter count.

We check the match against the instantiated models and compare summaries
from individual runs with those from the complete experiment.
"""

from functools import partial

import numpy as np
import pandas as pd
import pytest
import torch

from paper.datasets.higgs import NUM_FEATURES, HiggsLayout
from paper.experiments import SeedGrid
from paper.experiments.higgs_scaling import (
    VARIANTS,
    HiggsModelSpec,
    run_profile,
    summarize_results,
)
from paper.experiments.scaling import Profile
from paper.models import (
    SpectralNeuron,
    count_parameters,
    make_mlp,
    matched_mlp_width,
    mlp_parameter_count,
    spectral_parameter_count,
)
from tests.datasets.samples import higgs_sample

PROFILE = Profile(
    train_sizes=(8, 16),
    dims=(3,),
    lrs=(1e-2, 1e-1),
    tuning_seeds=SeedGrid(),
    evaluation_seeds=SeedGrid(data_seeds=range(1, 2), init_seeds=range(1, 2)),
    batch_size=8,
)


# Model widths, parameters and predictions


@pytest.mark.parametrize(
    ("dim", "expected"),
    [
        (3, (6, 5, 4)),
        (5, (14, 10, 9)),
        (9, (43, 24, 19)),
        (15, (116, 45, 34)),
    ],
)
def test_higgs_widths_are_computed_from_parameter_budget(dim, expected):
    widths = tuple(HiggsModelSpec(f"mlp-{depth}", dim).width(NUM_FEATURES) for depth in (1, 2, 3))
    assert widths == expected


def test_make_model_uses_the_dynamically_matched_width():
    spec = HiggsModelSpec("mlp-3", 9)

    model = spec.make_model()
    width = matched_mlp_width(
        NUM_FEATURES,
        3,
        spectral_parameter_count(NUM_FEATURES, 9),
    )
    assert isinstance(model, torch.nn.Sequential)
    linear_layers = [layer for layer in model if isinstance(layer, torch.nn.Linear)]

    assert [(layer.in_features, layer.out_features) for layer in linear_layers] == [
        (NUM_FEATURES, width),
        (width, width),
        (width, width),
        (width, 1),
    ]
    assert count_parameters(model) == mlp_parameter_count(NUM_FEATURES, width, 3)


def test_parameter_formulas_match_constructed_models():
    for input_dim in (1, 7, NUM_FEATURES):
        for dim in (2, 3, 5):
            spectral = HiggsModelSpec("spectral", dim).make_model(input_dim)
            assert isinstance(spectral, SpectralNeuron)
            assert spectral.n_monotone == 0
            assert count_parameters(spectral) == spectral_parameter_count(input_dim, dim)
        for depth in (1, 2, 3):
            for width in (1, 4, 11):
                mlp = make_mlp(input_dim, width, depth)
                assert count_parameters(mlp) == mlp_parameter_count(input_dim, width, depth)


@pytest.mark.parametrize(
    "spec",
    [
        HiggsModelSpec("linear"),
        HiggsModelSpec("mlp-2", 3),
        HiggsModelSpec("spectral", 3),
    ],
)
def test_dense_higgs_models_preserve_batch_dimensions(spec):
    model = spec.make_model()

    assert model(torch.zeros(NUM_FEATURES)).shape == ()
    assert model(torch.zeros(7, NUM_FEATURES)).shape == (7,)
    assert model(torch.zeros(2, 7, NUM_FEATURES)).shape == (2, 7)


# Complete profiles, single-family summaries and parallel execution


def test_tiny_profile_runs_all_model_families(complete_raw):
    assert set(complete_raw.model) == set(VARIANTS)
    assert set(complete_raw.train_pool_size) == {16}


def test_variant_summary_matches_the_complete_experiment(complete_raw):
    summary = summarize_results(complete_raw, PROFILE)
    linear = complete_raw.loc[complete_raw.model == "linear"]
    shard = summarize_results(linear, PROFILE, variant="linear")
    expected = summary.loc[summary.model == "linear"].reset_index(drop=True)
    pd.testing.assert_frame_equal(shard, expected)


def test_parallel_profile_matches_serial_results(run_higgs, complete_raw):
    parallel = run_higgs(workers=2)
    pd.testing.assert_frame_equal(complete_raw, parallel, check_exact=False, rtol=1e-6)


# Small HIGGS experiment


@pytest.fixture(scope="module")
def complete_raw(run_higgs):
    return run_higgs()


@pytest.fixture(scope="module")
def run_higgs(tmp_path_factory):
    directory = tmp_path_factory.mktemp("higgs")
    path = directory / "HIGGS.csv"
    layout = HiggsLayout(rows=32, train_stop=16, val_stop=24)
    np.savetxt(path, higgs_sample(layout.rows), delimiter=",")
    return partial(
        run_profile,
        PROFILE,
        raw_path=path,
        cache_dir=directory / "cache",
        layout=layout,
        chunk_size=7,
    )
