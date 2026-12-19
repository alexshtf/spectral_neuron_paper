"""Sensitivity of HIGGS logits to perturbations of individual features.

Changing standardized feature i by δ adds δ Aᵢ to the spectral neuron's
matrix. Its logit f(x) is an ordered eigenvalue of that matrix. With eᵢ
denoting the corresponding coordinate vector, Weyl's inequality gives

    |f(x + δ eᵢ) − f(x)| ≤ |δ| ‖Aᵢ‖₂.

For example, if the coefficient matrix Aᵢ has spectral norm 2, changing
the feature by half a standard deviation can change the logit by at most 1.

To measure how tight the bound is, we divide the observed absolute change
by the bound whenever it is positive. For each model and feature we
record the distribution of this ratio over test events, grouped by
perturbation magnitude. We count zero bounds separately.
"""

import argparse
from collections.abc import Iterable
from functools import partial
from pathlib import Path
from typing import TextIO, cast

import numpy as np
import pandas as pd
import torch

from paper.datasets import default_cache_dir
from paper.datasets.higgs import (
    FEATURE_NAMES,
    NUM_FEATURES,
    OFFICIAL_LAYOUT,
    HiggsCorpus,
    HiggsLayout,
    prepare_corpus,
)
from paper.experiments import (
    DEFAULT_RUNS_DIR,
    experiment_parser,
    result_path,
    run_many,
    write_results,
)
from paper.experiments.higgs_scaling import (
    PROFILES,
    HiggsModelSpec,
    prepare_run,
)
from paper.experiments.scaling import (
    Profile,
    Run,
    select_evaluations,
)
from paper.experiments.tuning import check_grid
from paper.models import SpectralNeuron
from paper.training import (
    BINARY_OBJECTIVE,
    Batch,
    evaluating,
    train_events,
)

NOISE_LEVEL = 0.5
MAGNITUDE_BINS = 16
RATIO_BINS = 100
PERTURBATION_SEED = 0

_FEATURE_COLUMNS = ["dim", "data_seed", "init_seed", "feature_index"]


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    profile = PROFILES[args.profile]
    scaling_path = args.scaling_results or result_path(
        "higgs_scaling", args.profile, directory=args.out_dir
    )
    results = run_profile(
        profile,
        pd.read_parquet(scaling_path),
        raw_path=args.data,
        cache_dir=args.cache_dir or default_cache_dir(args.data),
        chunk_size=args.chunk_size,
        workers=args.workers,
        noise_level=args.noise_level,
        progress=not args.quiet,
    )
    validate_results(results, profile, noise_level=args.noise_level)
    write_results(
        results,
        args.out or default_result_path(args.profile, args.noise_level, directory=args.out_dir),
    )


def run_profile(
    profile: Profile,
    scaling_results: pd.DataFrame,
    *,
    raw_path: Path,
    cache_dir: Path,
    layout: HiggsLayout = OFFICIAL_LAYOUT,
    chunk_size: int = 250_000,
    workers: int = 1,
    noise_level: float = NOISE_LEVEL,
    magnitude_bins: int = MAGNITUDE_BINS,
    ratio_bins: int = RATIO_BINS,
    perturbation_seed: int = PERTURBATION_SEED,
    progress: bool = False,
    progress_file: TextIO | None = None,
) -> pd.DataFrame:
    """Reproduce the selected HIGGS fits and apply the same perturbations to each model.

    The scaling results supply the learning rates and the seeds for the
    training order and initialization. We retrain each spectral neuron
    to the largest checkpoint before measuring its sensitivity.
    """
    noise_level = _noise_level(noise_level)
    runs = selected_runs(scaling_results, profile)
    corpus = prepare_corpus(
        raw_path,
        cache_dir,
        layout=layout,
        chunk_size=chunk_size,
        progress=progress,
        progress_file=progress_file,
    )
    spectral_pool_sizes = set(
        scaling_results.loc[scaling_results["model"] == "spectral", "train_pool_size"]
    )
    if spectral_pool_sizes != {corpus.train_stop}:
        raise ValueError("scaling results and HIGGS corpus use different training pools")

    profile.prepare_orders(corpus, evaluation_only=True)
    run = partial(
        run_selected,
        corpus=corpus,
        batch_size=profile.batch_size,
        noise_level=noise_level,
        magnitude_bins=magnitude_bins,
        ratio_bins=ratio_bins,
        perturbation_seed=perturbation_seed,
    )
    results = run_many(
        run,
        runs,
        workers=workers,
        desc="Train + perturb",
        unit="model",
        progress=progress,
        progress_file=progress_file,
    )
    return pd.concat(results, ignore_index=True)


def selected_runs(
    scaling_results: pd.DataFrame,
    profile: Profile,
) -> tuple[Run[HiggsModelSpec], ...]:
    """Return the spectral evaluation runs at the largest training size in `profile`."""
    spectral = scaling_results.loc[scaling_results.model == "spectral"]
    fits = select_evaluations(spectral, profile, HiggsModelSpec.grid(profile, "spectral"))
    budget = profile.train_sizes[-1]
    final = fits.loc[fits.train_size == budget].sort_values(["dim", "data_seed", "init_seed"])
    return tuple(
        Run(
            row.data_seed,
            HiggsModelSpec("spectral", row.dim),
            row.selected_lr,
            row.init_seed,
            (budget,),
        )
        for row in final.itertuples()
    )


def run_selected(
    run: Run[HiggsModelSpec],
    *,
    corpus: HiggsCorpus,
    batch_size: int,
    noise_level: float = NOISE_LEVEL,
    magnitude_bins: int = MAGNITUDE_BINS,
    ratio_bins: int = RATIO_BINS,
    perturbation_seed: int = PERTURBATION_SEED,
) -> pd.DataFrame:
    """Retrain one spectral neuron and measure its sensitivity to each feature on the test set."""
    task, model = prepare_run(run, corpus=corpus, batch_size=batch_size)
    (event,) = train_events(
        task,
        model,
        lr=run.lr,
        checkpoints=run.checkpoints,
        loss=BINARY_OBJECTIVE.loss,
    )
    return deviation_histograms(
        cast(SpectralNeuron, event["model"]),
        task.test_batches(),
        noise_level=noise_level,
        magnitude_bins=magnitude_bins,
        ratio_bins=ratio_bins,
        perturbation_seed=perturbation_seed,
    ).assign(
        train_pool_size=corpus.train_stop,
        train_size=event["train_size"],
        dim=run.model_spec.dim,
        lr=run.lr,
        data_seed=run.data_seed,
        init_seed=run.init_seed,
        perturbation_seed=perturbation_seed,
    )


def deviation_histograms(
    model: SpectralNeuron,
    batches: Iterable[Batch],
    *,
    noise_level: float = NOISE_LEVEL,
    magnitude_bins: int = MAGNITUDE_BINS,
    ratio_bins: int = RATIO_BINS,
    perturbation_seed: int = PERTURBATION_SEED,
) -> pd.DataFrame:
    """Measure the effect of perturbing one feature at a time on each test event.

    For every feature and event we draw an independent perturbation,
    uniform on `[-noise_level, noise_level]` in standardized units. All
    perturbations of an event start from its unmodified feature vector.

    We evaluate the original matrix and logit once per event and reuse
    them for all features. We compute the logit differences and their
    bounds in double precision to reduce roundoff error.
    """
    rng = np.random.default_rng(perturbation_seed)
    with evaluating(model):
        base, matrices = model.coefficient_matrices(dtype=torch.float64)
        norms = torch.linalg.matrix_norm(matrices, ord=2)
        histogram = DeviationHistogram(
            len(matrices), magnitude_bins, ratio_bins, noise_level=noise_level, device=base.device
        )
        for (features,), _ in batches:
            features = features.to(base)
            pencils = base + torch.einsum("...i,ijk->...jk", features, matrices)
            logits = torch.linalg.eigvalsh(pencils)[..., model.eig_idx]
            noise = torch.as_tensor(
                rng.uniform(-noise_level, noise_level, size=features.shape), device=base.device
            )
            # Avoid materializing a batch of pencils for every feature at once.
            for i, matrix in enumerate(matrices):
                delta = noise[:, i]
                perturbed = pencils + delta[:, None, None] * matrix
                change = torch.linalg.eigvalsh(perturbed)[..., model.eig_idx] - logits
                magnitude = delta.abs()
                histogram.update(i, change.abs(), magnitude * norms[i], magnitude)
    return histogram.to_frame(norms)


class DeviationHistogram:
    """A joint histogram of perturbation magnitude and deviation ratio for each feature.

    The magnitude and ratio bins are equally spaced over `[0, noise_level]`
    and `[0, 1]`, respectively. Each bin includes its left endpoint, and
    the last bin includes both endpoints. Separate counts record cases
    with a zero bound and cases with a ratio above one.
    """

    def __init__(
        self,
        features: int,
        magnitude_bins: int,
        ratio_bins: int,
        *,
        noise_level: float,
        device=None,
    ):
        self.noise_level = noise_level
        # Two extra columns count zero bounds and ratios above one.
        self.counts = torch.zeros(
            features, magnitude_bins, ratio_bins + 2, dtype=torch.long, device=device
        )
        self.max_ratios = torch.full(
            (features, magnitude_bins), -torch.inf, dtype=torch.float64, device=device
        )

    def update(self, feature, actual, bound, magnitude):
        """Add one batch of perturbations for a single feature.

        Flattening the two bin indices lets us count all pairs with one
        call to `torch.bincount`.
        """
        counts = self.counts[feature]
        bins, columns = counts.shape
        ratio_bins = columns - 2
        row = (magnitude * bins / self.noise_level).long().clamp_max(bins - 1)
        ratio = torch.where(bound > 0, actual / bound, -torch.inf)
        # Endpoints belong to the last closed bin. Keep exceptions out of the density.
        col = (ratio * ratio_bins).clamp(0, ratio_bins - 1).long()
        col[bound == 0] = ratio_bins
        col[ratio > 1] = ratio_bins + 1
        joint = torch.bincount(row * columns + col, minlength=counts.numel())
        counts += joint.view_as(counts)
        self.max_ratios[feature].scatter_reduce_(0, row, ratio, reduce="amax")

    def to_frame(self, matrix_norms):
        """Return one row per feature and perturbation magnitude bin.

        `ratio_counts` contains the histogram on `[0, 1]`. The maximum
        `max_ratio` includes ratios above one and is `NaN` if the bin
        contains no defined ratio.
        """
        features, bins, columns = self.counts.shape
        feature, index = np.indices((features, bins)).reshape(2, -1)
        counts = self.counts.cpu().numpy().reshape(-1, columns)
        maxima = self.max_ratios.cpu().numpy().ravel()
        return pd.DataFrame(
            {
                "noise_level": self.noise_level,
                "feature_index": feature,
                "feature_name": np.asarray(FEATURE_NAMES)[feature],
                "feature_matrix_norm": matrix_norms.cpu().numpy()[feature],
                "magnitude_bin_index": index,
                "ratio_counts": list(counts[:, :-2]),
                "total_count": counts.sum(axis=1),
                "zero_bound_count": counts[:, -2],
                "above_bound_count": counts[:, -1],
                "max_ratio": np.where(np.isneginf(maxima), np.nan, maxima),
            }
        )


def validate_results(
    results: pd.DataFrame,
    profile: Profile,
    *,
    noise_level: float = NOISE_LEVEL,
    magnitude_bins: int = MAGNITUDE_BINS,
    ratio_bins: int = RATIO_BINS,
    perturbation_seed: int = PERTURBATION_SEED,
) -> None:
    """Check the requested fits, perturbation settings and histogram counts.

    The counts must account for the same number of test events for every
    feature and model, including undefined ratios and ratios above one.
    """
    expected = dict(
        perturbation_seed=perturbation_seed,
        noise_level=noise_level,
        train_size=profile.train_sizes[-1],
    )
    for column, value in expected.items():
        if not results[column].eq(value).to_numpy().all():
            raise ValueError(f"unexpected {column}")
    if results.drop(columns="max_ratio").isna().any().any():
        raise ValueError("missing histogram data")
    if results.groupby("dim").lr.nunique().ne(1).any():
        raise ValueError("each matrix dimension must use one learning rate")

    seeds = profile.evaluation_seeds
    check_grid(
        results,
        "robustness histogram bins",
        dim=profile.dims,
        data_seed=seeds.data_seeds,
        init_seed=seeds.init_seeds,
        feature_index=range(NUM_FEATURES),
        magnitude_bin_index=range(magnitude_bins),
    )
    if not results.feature_name.eq(results.feature_index.map(dict(enumerate(FEATURE_NAMES)))).all():
        raise ValueError("inconsistent HIGGS feature names")

    _check_bin_counts(results, ratio_bins)
    _check_feature_totals(results)


def _check_bin_counts(results: pd.DataFrame, ratio_bins: int) -> None:
    """Check that the bins, zero bounds and ratios above one account for every perturbation."""
    ratios = np.stack(results.ratio_counts.to_numpy())
    if ratios.shape != (len(results), ratio_bins):
        raise ValueError("unexpected number of ratio bins")
    counts = np.column_stack((ratios, results.zero_bound_count, results.above_bound_count))
    if not (np.isfinite(counts) & (counts >= 0) & (counts == np.floor(counts))).all():
        raise ValueError("invalid robustness histogram counts")
    if not results.total_count.eq(counts.sum(axis=1)).all():
        raise ValueError("invalid robustness histogram count accounting")

    defined = results.total_count > results.zero_bound_count
    maxima = results.max_ratio
    if (
        not (np.isfinite(maxima[defined]) & (maxima[defined] >= 0)).all()
        or maxima[~defined].notna().any()
    ):
        raise ValueError("invalid maximum deviation ratios")


def _check_feature_totals(results: pd.DataFrame) -> None:
    """Check the matrix norms and the number of test events across all magnitude bins."""
    features = results.groupby(_FEATURE_COLUMNS, sort=False)
    norms = results.feature_matrix_norm
    if (
        features.feature_matrix_norm.nunique().ne(1).any()
        or not (np.isfinite(norms) & (norms >= 0)).all()
    ):
        raise ValueError("invalid feature matrix norms")
    totals = features.total_count.sum()
    if totals.nunique() != 1 or totals.min() <= 0:
        raise ValueError("inconsistent test-set counts")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = experiment_parser(PROFILES)
    parser.add_argument("--data", type=Path, required=True, help="Headerless HIGGS CSV.")
    parser.add_argument("--scaling-results", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument(
        "--noise-level",
        type=_noise_level,
        default=NOISE_LEVEL,
        help="Maximum absolute perturbation in standardized feature units.",
    )
    parser.add_argument("--chunk-size", type=int, default=250_000)
    return parser


def default_result_path(
    profile_name: str, noise_level: float = NOISE_LEVEL, *, directory: Path = DEFAULT_RUNS_DIR
) -> Path:
    level = f"{_noise_level(noise_level):g}".replace(".", "p")
    return result_path("higgs_robustness", profile_name, f"noise_{level}", directory=directory)


def _noise_level(value: str | float) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("noise level must be finite and positive")
    return value


if __name__ == "__main__":
    main()
