from bisect import bisect_left
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import TextIO

import numpy as np
import pandas as pd
from torch import nn

from paper.experiments import scaling
from paper.experiments.scaling import Profile, Run
from paper.higgs import (
    NUM_FEATURES,
    OFFICIAL_LAYOUT,
    HiggsCorpus,
    HiggsLayout,
    HiggsTask,
    prepare_corpus,
)
from paper.models import SpectralNeuron, make_seeded_model, spectral_parameter_count
from paper.tuning import SeedGrid

_MLP_DEPTHS = {"mlp-1": 1, "mlp-2": 2, "mlp-3": 3}


def mlp_parameter_count(input_dim: int, width: int, depth: int) -> int:
    return (depth - 1) * width**2 + (input_dim + depth + 1) * width + 1


def matched_mlp_width(
    input_dim: int,
    depth: int,
    target_parameters: int,
) -> int:
    """Return the positive width closest to a target parameter count."""

    def count(width):
        return mlp_parameter_count(input_dim, width, depth)

    # Count is strictly increasing and at least the width.
    upper = bisect_left(range(target_parameters + 1), target_parameters, lo=1, key=count)
    return min(range(max(1, upper - 1), upper + 1), key=lambda w: abs(count(w) - target_parameters))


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


class HiggsModelSpec(scaling.ModelSpec):
    scaled = (*_MLP_DEPTHS, "spectral")

    @property
    def depth(self) -> int:
        return _MLP_DEPTHS.get(self.variant, 0)

    def width(self, input_dim: int) -> int:
        if not self.depth:
            return 0
        target = spectral_parameter_count(input_dim, self.dim)
        return matched_mlp_width(input_dim, self.depth, target)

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

    def make_model(self, input_dim: int = NUM_FEATURES) -> nn.Module:
        if self.variant == "spectral":
            return SpectralNeuron(input_dim, self.dim)
        return _make_mlp(input_dim, self.width(input_dim), self.depth)


def _make_mlp(input_dim: int, width: int, depth: int) -> nn.Sequential:
    dimensions = (input_dim,) + (width,) * depth + (1,)
    layers: list[nn.Module] = []
    for layer_index, (in_features, out_features) in enumerate(pairwise(dimensions)):
        layers.append(nn.Linear(in_features, out_features))
        if layer_index < depth:
            layers.append(nn.ReLU())
    layers.append(nn.Flatten(start_dim=-2, end_dim=-1))
    return nn.Sequential(*layers)


def prepare_run(
    run: Run[HiggsModelSpec], *, corpus: HiggsCorpus, batch_size: int
) -> tuple[HiggsTask, nn.Module]:
    task = HiggsTask(corpus, run.data_seed, batch_size)
    model = make_seeded_model(run.model_spec.make_model, seed=run.init_seed)
    return task, model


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


VARIANTS = HiggsModelSpec.variants()


def summarize_results(
    raw: pd.DataFrame, profile: Profile, variant: str | None = None
) -> pd.DataFrame:
    specs = HiggsModelSpec.grid(profile, variant)
    summary = scaling.summarize_results(raw, profile, specs)
    capacities = pd.DataFrame(spec.capacity for spec in specs)
    return summary.merge(capacities, on=["model", "dim"])


build_arg_parser = partial(scaling.build_arg_parser, PROFILES, VARIANTS, 250_000)


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    scaling.run_cli("higgs_scaling", args, PROFILES, run_profile)


if __name__ == "__main__":
    main()
