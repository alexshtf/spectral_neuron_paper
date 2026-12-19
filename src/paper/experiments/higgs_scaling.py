"""HIGGS learning curves at comparable parameter counts.

For each spectral neuron we choose the widths of multilayer perceptrons
with one, two and three hidden layers to match its parameter count as
closely as possible. For example, a 3 × 3 symmetric matrix has six free
entries. With 28 inputs and an intercept the spectral neuron therefore
has 29 × 6 = 174 parameters. A linear classifier serves as a common
baseline.

The profile specifies the matrix dimensions to compare.

>>> from paper.experiments.higgs_scaling import HiggsModelSpec, PROFILES
>>> spectral = HiggsModelSpec.grid(PROFILES["small"], variant="spectral")
>>> [spec.dim for spec in spectral]
[3, 7]
"""

from functools import partial
from pathlib import Path
from typing import TextIO

import numpy as np
import pandas as pd
from torch import nn

from paper.datasets.higgs import (
    NUM_FEATURES,
    OFFICIAL_LAYOUT,
    HiggsCorpus,
    HiggsLayout,
    HiggsTask,
    prepare_corpus,
)
from paper.experiments import Run, SeedGrid, scaling
from paper.experiments.scaling import Profile
from paper.models import (
    SpectralNeuron,
    make_mlp,
    make_seeded_model,
    matched_mlp_width,
    mlp_parameter_count,
    spectral_parameter_count,
)

_MLP_DEPTHS = {"mlp-1": 1, "mlp-2": 2, "mlp-3": 3}


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    scaling.run_cli("higgs_scaling", args, PROFILES, run_profile)


def run_profile(
    profile: Profile,
    *,
    raw_path: Path,
    cache_dir: Path,
    layout: HiggsLayout = OFFICIAL_LAYOUT,
    chunk_size: int = 250_000,
    workers: int = 1,
    variant: str | None = None,
    progress: bool = False,
    progress_file: TextIO | None = None,
) -> pd.DataFrame:
    """Train and evaluate the HIGGS classifiers in `profile`.

    We prepare the row permutations once so all runs with the same data
    seed use identical minibatches. Supplying `variant` restricts both
    tuning and evaluation to the specified classifier family.
    """
    specs = HiggsModelSpec.grid(profile, variant)
    corpus = prepare_corpus(
        raw_path,
        cache_dir,
        layout=layout,
        chunk_size=chunk_size,
        progress=progress,
        progress_file=progress_file,
    )
    profile.prepare_orders(corpus)
    return scaling.run_grid(
        profile,
        specs,
        partial(prepare_run, corpus=corpus, batch_size=profile.batch_size),
        train_pool_size=corpus.train_stop,
        workers=workers,
        progress=progress,
        progress_file=progress_file,
    )


def prepare_run(run: Run, *, corpus: HiggsCorpus, batch_size: int) -> tuple[HiggsTask, nn.Module]:
    """Return the training task and the initialized model for a reproducible HIGGS run."""
    spec = HiggsModelSpec(run.model, run.dim)
    task = HiggsTask(corpus, run.data_seed, batch_size)
    model = make_seeded_model(spec.make_model, seed=run.init_seed)
    return task, model


def summarize_results(
    raw: pd.DataFrame, profile: Profile, variant: str | None = None
) -> pd.DataFrame:
    """Return test score quantiles with the actual layer widths and parameter counts."""
    specs = HiggsModelSpec.grid(profile, variant)
    summary = scaling.summarize_results(raw, profile, specs)
    capacities = pd.DataFrame(spec.capacity for spec in specs)
    return summary.merge(capacities, on=["model", "dim"])


class HiggsModelSpec(scaling.ModelSpec):
    """A HIGGS classifier and the spectral dimension used to determine its size.

    For example, `HiggsModelSpec("mlp-2", 3)` selects two hidden layers
    of width five. With 28 input features this gives 181 parameters,
    the closest match to the spectral neuron's 174 at dimension three.
    """

    scaled = (*_MLP_DEPTHS, "spectral")

    def make_model(self, input_dim: int = NUM_FEATURES) -> nn.Module:
        if self.variant == "spectral":
            return SpectralNeuron(input_dim, self.dim)
        return make_mlp(input_dim, self.width(input_dim), self.depth)

    @property
    def capacity(self) -> dict:
        width = self.width(NUM_FEATURES)
        if self.depth:
            count = mlp_parameter_count(NUM_FEATURES, width, self.depth)
        elif self.variant == "spectral":
            count = spectral_parameter_count(NUM_FEATURES, self.dim)
        else:
            count = NUM_FEATURES + 1
        return dict(model=self.variant, dim=self.dim, width=width, num_parameters=count)

    def width(self, input_dim: int) -> int:
        if not self.depth:
            return 0
        target = spectral_parameter_count(input_dim, self.dim)
        return matched_mlp_width(input_dim, self.depth, target)

    @property
    def depth(self) -> int:
        return _MLP_DEPTHS.get(self.variant, 0)


PROFILES: dict[str, Profile] = {
    "sanity": Profile(
        train_sizes=(2**10,),
        dims=(3,),
        lrs=(1e-2,),
        tuning_seeds=SeedGrid(),
        evaluation_seeds=SeedGrid(data_seeds=range(1, 2), init_seeds=range(1, 2)),
        batch_size=256,
    ),
    "small": Profile(
        train_sizes=(2**14, 2**18, 2**22),
        dims=(3, 7),
        lrs=(1e-3, 1e-2, 1e-1),
        tuning_seeds=SeedGrid(init_seeds=range(2)),
        evaluation_seeds=SeedGrid(data_seeds=range(1, 2), init_seeds=range(2, 4)),
    ),
    "full": Profile(
        train_sizes=tuple(2**k for k in (12, 14, 16, 18, 20, 22, 23, 24, 25, 26)),
        dims=(3, 7, 11),
        lrs=tuple(np.geomspace(1e-4, 1e-1, 8).tolist()),
        tuning_seeds=SeedGrid(init_seeds=range(8)),
        evaluation_seeds=SeedGrid(
            data_seeds=range(1, 5),
            init_seeds=range(3, 9),
        ),
    ),
}

VARIANTS = HiggsModelSpec.variants()
build_arg_parser = partial(scaling.build_arg_parser, PROFILES, VARIANTS, 250_000)


if __name__ == "__main__":
    main()
