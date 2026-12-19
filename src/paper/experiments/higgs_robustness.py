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
from dataclasses import dataclass
from functools import partial
from pathlib import Path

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
    Run,
    experiment_parser,
    result_path,
    worker_pool,
    write_results,
)
from paper.experiments.higgs_scaling import PROFILES, HiggsModelSpec, prepare_run
from paper.experiments.scaling import Profile, select_evaluations, train_classifier
from paper.experiments.tuning import check_grid
from paper.models import SpectralNeuron
from paper.training import Batch, evaluating


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    profile = PROFILES[args.profile]
    scaling_path = args.scaling_results or result_path(
        "higgs_scaling", args.profile, directory=args.out_dir
    )
    perturbations = Perturbations(noise_level=args.noise_level)
    results = run_profile(
        profile,
        pd.read_parquet(scaling_path),
        raw_path=args.data,
        cache_dir=args.cache_dir or default_cache_dir(args.data),
        chunk_size=args.chunk_size,
        workers=args.workers,
        perturbations=perturbations,
        progress=not args.quiet,
    )
    validate_results(results, profile, perturbations)
    write_results(
        results,
        args.out or perturbations.result_path(args.profile, directory=args.out_dir),
    )


@dataclass(frozen=True)
class Perturbations:
    """Uniform perturbations and the resolution of the sensitivity histograms.

    The largest absolute change in any one feature is `noise_level` standard
    deviations. We use the same seed for every model so each comparison
    uses the same perturbations of the same test events.
    """

    noise_level: float = 0.5
    magnitude_bins: int = 16
    ratio_bins: int = 100
    seed: int = 0

    def __post_init__(self):
        if not np.isfinite(self.noise_level) or self.noise_level <= 0:
            raise ValueError("noise level must be finite and positive")

    def histograms(self, model: SpectralNeuron, batches: Iterable[Batch]) -> pd.DataFrame:
        """Measure the effect of perturbing one feature at a time on each test event.

        For every feature and event we draw an independent perturbation,
        uniform on `[-noise_level, noise_level]` in standardized units. All
        perturbations of an event start from its unmodified feature vector.

        We evaluate the original matrix and logit once per event and reuse
        them for all features. We compute the logit differences and their
        bounds in double precision to reduce roundoff error.
        """
        rng = np.random.default_rng(self.seed)
        with evaluating(model):
            base, matrices = model.coefficient_matrices(dtype=torch.float64)
            norms = torch.linalg.matrix_norm(matrices, ord=2)
            histogram = DeviationHistogram(norms, self)
            for features, _ in batches:
                features = features.to(base)
                pencils = base + torch.einsum("...i,ijk->...jk", features, matrices)
                logits = torch.linalg.eigvalsh(pencils)[..., model.eig_idx]
                noise = torch.as_tensor(
                    rng.uniform(-self.noise_level, self.noise_level, size=features.shape),
                    device=base.device,
                )
                # Avoid materializing a batch of pencils for every feature at once.
                for i, matrix in enumerate(matrices):
                    delta = noise[:, i]
                    perturbed = pencils + delta[:, None, None] * matrix
                    change = torch.linalg.eigvalsh(perturbed)[..., model.eig_idx] - logits
                    histogram.update(i, change.abs(), delta.abs())
        return histogram.to_frame()

    def result_path(self, profile_name: str, *, directory: Path = DEFAULT_RUNS_DIR) -> Path:
        level = f"{self.noise_level:g}".replace(".", "p")
        return result_path("higgs_robustness", profile_name, f"noise_{level}", directory=directory)


def run_profile(
    profile: Profile,
    scaling_results: pd.DataFrame,
    *,
    raw_path: Path,
    cache_dir: Path,
    layout: HiggsLayout = OFFICIAL_LAYOUT,
    chunk_size: int = 250_000,
    workers: int = 1,
    perturbations: Perturbations = Perturbations(),
    progress: bool = False,
) -> pd.DataFrame:
    """Reproduce the selected HIGGS fits and apply the same perturbations to each model.

    The scaling results supply the learning rates and the seeds for the
    training order and initialization. We retrain each spectral neuron
    to the largest checkpoint before measuring its sensitivity.
    """
    runs = selected_runs(scaling_results, profile)
    corpus = prepare_corpus(
        raw_path,
        cache_dir,
        layout=layout,
        chunk_size=chunk_size,
        progress=progress,
    )
    pool_sizes = scaling_results.loc[scaling_results.model == "spectral", "train_pool_size"]
    if not pool_sizes.eq(corpus.train_stop).all():
        raise ValueError("scaling results and HIGGS corpus use different training pools")

    profile.prepare_orders(corpus, evaluation_only=True)
    replay = partial(
        _replay, corpus=corpus, batch_size=profile.batch_size, perturbations=perturbations
    )
    with worker_pool(workers, progress=progress) as run_many:
        results = run_many(replay, runs, desc="Train + perturb")
    return pd.concat(results, ignore_index=True)


def selected_runs(scaling_results: pd.DataFrame, profile: Profile) -> list[Run]:
    """Return the spectral evaluation runs at the largest training size in `profile`."""
    spectral = scaling_results.loc[scaling_results.model == "spectral"]
    fits = select_evaluations(spectral, profile, HiggsModelSpec.grid(profile, "spectral"))
    final = fits.loc[fits.train_size == profile.train_sizes[-1]]
    rates = final[["model", "dim", "lr", "train_size"]].drop_duplicates().sort_values("dim")
    return profile.runs(rates, profile.evaluation_seeds)


def _replay(
    run: Run,
    *,
    corpus: HiggsCorpus,
    batch_size: int,
    perturbations: Perturbations,
) -> pd.DataFrame:
    """Retrain one spectral neuron and measure its sensitivity to each feature on the test set."""
    task, model = prepare_run(run, corpus=corpus, batch_size=batch_size)
    (event,) = train_classifier(run, task, model)
    return perturbations.histograms(event["model"], task.test_batches()).assign(
        train_pool_size=corpus.train_stop,
        train_size=event["train_size"],
        dim=run.dim,
        lr=run.lr,
        data_seed=run.data_seed,
        init_seed=run.init_seed,
        perturbation_seed=perturbations.seed,
    )


class DeviationHistogram:
    """A joint histogram of perturbation magnitude and deviation ratio for each feature.

    The magnitude and ratio bins are equally spaced over `[0, noise_level]`
    and `[0, 1]`, respectively. Each bin includes its left endpoint, and
    the last bin includes both endpoints. Separate counts record cases
    with a zero bound and cases with a ratio above one.
    """

    def __init__(self, matrix_norms: torch.Tensor, perturbations: Perturbations):
        self.norms = matrix_norms
        self.perturbations = perturbations
        shape = (len(matrix_norms), perturbations.magnitude_bins)
        # Two extra columns count zero bounds and ratios above one.
        self.counts = torch.zeros(
            *shape, perturbations.ratio_bins + 2, dtype=torch.long, device=matrix_norms.device
        )
        self.max_ratios = matrix_norms.new_full(shape, -torch.inf)

    def update(self, feature, actual, magnitude):
        """Add one batch of perturbations for a single feature.

        Flattening the two bin indices lets us count all pairs with one
        call to `torch.bincount`.
        """
        bound = magnitude * self.norms[feature]
        counts = self.counts[feature]
        bins, columns = counts.shape
        ratio_bins = self.perturbations.ratio_bins
        row = (magnitude * bins / self.perturbations.noise_level).long().clamp_max(bins - 1)
        ratio = torch.where(bound > 0, actual / bound, -torch.inf)
        # A ratio of one belongs to the last bin. The two extra columns record exceptions.
        col = (ratio * ratio_bins).clamp(0, ratio_bins - 1).long()
        col[bound == 0] = ratio_bins
        col[ratio > 1] = ratio_bins + 1
        joint = torch.bincount(row * columns + col, minlength=counts.numel())
        counts += joint.view_as(counts)
        self.max_ratios[feature].scatter_reduce_(0, row, ratio, reduce="amax")

    def to_frame(self):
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
                "noise_level": self.perturbations.noise_level,
                "feature_index": feature,
                "feature_name": np.asarray(FEATURE_NAMES)[feature],
                "feature_matrix_norm": self.norms.cpu().numpy()[feature],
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
    perturbations: Perturbations = Perturbations(),
) -> None:
    """Check the requested fits, perturbation settings and histogram counts.

    The counts must account for the same number of test events for every
    feature and model, including undefined ratios and ratios above one.
    """
    expected = dict(
        perturbation_seed=perturbations.seed,
        noise_level=perturbations.noise_level,
        train_size=profile.train_sizes[-1],
    )
    for column, value in expected.items():
        if not results[column].eq(value).all():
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
        magnitude_bin_index=range(perturbations.magnitude_bins),
    )
    if not results.feature_name.eq(results.feature_index.map(dict(enumerate(FEATURE_NAMES)))).all():
        raise ValueError("inconsistent HIGGS feature names")

    _check_bin_counts(results, perturbations.ratio_bins)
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
    features = results.groupby(["dim", "data_seed", "init_seed", "feature_index"], sort=False)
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
        type=float,
        default=Perturbations.noise_level,
        help="Maximum absolute perturbation in standardized feature units.",
    )
    parser.add_argument("--chunk-size", type=int, default=250_000)
    return parser


if __name__ == "__main__":
    main()
