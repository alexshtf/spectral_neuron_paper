from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TextIO

import numpy as np
import pandas as pd
from torch import nn

from paper.criteo import (
    NUM_FIELDS,
    CriteoTask,
    EncodedData,
    PreprocessingKind,
    fit_preprocessors,
    prepare_corpus,
    prepare_encoded_data,
)
from paper.experiments import scaling
from paper.experiments.scaling import Run
from paper.models import (
    FactorizationMachine,
    SparseLinear,
    SparseSpectralNeuron,
    make_seeded_model,
    matched_fm_rank,
)
from paper.shuffling import ShuffledEpochs
from paper.tuning import SeedGrid


@dataclass(frozen=True)
class Profile(scaling.Profile):
    preprocessor_fraction: float = 0.1
    preprocessor_seed: int = 0
    min_count: int = 10


PROFILES: dict[str, Profile] = {
    "sanity": Profile(
        train_sizes=(2**10,),
        dims=(3,),
        lrs=(1e-2,),
        tuning_seeds=SeedGrid(),
        evaluation_seeds=SeedGrid(),
        batch_size=256,
    ),
    "small": Profile(
        train_sizes=(2**14, 2**18, 2**22),
        dims=(3, 5),
        lrs=(1e-3, 1e-2, 1e-1),
        tuning_seeds=SeedGrid(init_seeds=range(2)),
        evaluation_seeds=SeedGrid(init_seeds=range(2)),
    ),
    "full": Profile(
        train_sizes=tuple(2**power for power in range(12, 29, 2)),
        dims=(3, 7, 11),
        lrs=tuple(np.geomspace(1e-3, 1e-1, 8).tolist()),
        tuning_seeds=SeedGrid(init_seeds=range(8)),
        evaluation_seeds=SeedGrid(
            data_seeds=range(1, 5),
            init_seeds=range(3, 9),
        ),
    ),
}


class CriteoModelSpec(scaling.ModelSpec):
    baselines = ("linear-bucketed", "linear-continuous")
    scaled = ("fm", "spectral-bucketed", "spectral-continuous")

    @property
    def preprocessing(self) -> PreprocessingKind:
        return "hybrid" if self.variant.endswith("-continuous") else "bucket"

    def make_model(self, num_features: int) -> nn.Module:
        if self.variant in self.baselines:
            return SparseLinear(num_features, NUM_FIELDS)
        if self.variant == "fm":
            return FactorizationMachine(num_features, NUM_FIELDS, matched_fm_rank(self.dim))
        return SparseSpectralNeuron(num_features, NUM_FIELDS, self.dim)


def prepare_run(
    run: Run[CriteoModelSpec],
    *,
    encoded: dict[PreprocessingKind, EncodedData],
    orders: dict[int, ShuffledEpochs],
    batch_size: int,
) -> tuple[CriteoTask, nn.Module]:
    data = encoded[run.model_spec.preprocessing]
    task = CriteoTask(data, orders[run.data_seed], batch_size)
    model = make_seeded_model(run.model_spec.make_model, data.num_features, seed=run.init_seed)
    return task, model


def run_profile(
    profile: Profile,
    *,
    raw_path: Path,
    cache_dir: Path,
    chunk_size: int = 1_000_000,
    workers: int = 1,
    variant: str | None = None,
    progress: bool = False,
    progress_file: TextIO | None = None,
) -> pd.DataFrame:
    specs = CriteoModelSpec.grid(profile, variant)
    corpus = prepare_corpus(
        raw_path,
        cache_dir,
        chunk_size=chunk_size,
        progress=progress,
        progress_file=progress_file,
    )
    sample_size = max(1, round(profile.preprocessor_fraction * corpus.train_stop))
    preprocessor_paths = fit_preprocessors(
        corpus,
        (spec.preprocessing for spec in specs),
        sample_size=sample_size,
        sample_seed=profile.preprocessor_seed,
        min_count=profile.min_count,
        progress=progress,
        progress_file=progress_file,
    )
    orders = profile.prepare_orders(corpus)
    encoded_data: dict[PreprocessingKind, EncodedData] = {
        kind: prepare_encoded_data(
            corpus,
            path,
            progress=progress,
            progress_file=progress_file,
        )
        for kind, path in preprocessor_paths.items()
    }

    return scaling.run_grid(
        profile,
        specs,
        partial(prepare_run, encoded=encoded_data, orders=orders, batch_size=profile.batch_size),
        train_pool_size=corpus.train_stop,
        workers=workers,
        progress=progress,
        progress_file=progress_file,
    )


VARIANTS = CriteoModelSpec.variants()


def summarize_results(
    raw: pd.DataFrame, profile: Profile, variant: str | None = None
) -> pd.DataFrame:
    specs = CriteoModelSpec.grid(profile, variant)
    return scaling.summarize_results(raw, profile, specs)


build_arg_parser = partial(scaling.build_arg_parser, PROFILES, VARIANTS, 1_000_000)


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    scaling.run_cli("criteo_scaling", args, PROFILES, run_profile)


if __name__ == "__main__":
    main()
