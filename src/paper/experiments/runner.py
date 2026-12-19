"""Running experiment profiles from the command line.

A study supplies its profiles and a function that runs one profile.
`run_cli` resolves the output path and writes the resulting table.
`worker_pool` distributes independent fits across processes while
preserving their order in that table.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
from tqdm import tqdm

from .results import DEFAULT_RUNS_DIR, WriteMode, result_path, write_results


@contextmanager
def worker_pool(workers: int, *, progress: bool):
    """Provide an ordered map over independent fits for the duration of a study.

    With one worker the fits run in the current process. With several
    workers we start the processes once and reuse them for evaluation
    after tuning. Each child process uses one PyTorch thread.
    """
    executor = (
        nullcontext()
        if workers == 1
        else ProcessPoolExecutor(
            max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)
        )
    )
    with executor as pool:

        def run_many[T, R](
            function: Callable[[T], R],
            items: Sequence[T],
            *,
            desc: str | None = None,
        ) -> list[R]:
            results = (
                map(function, items)
                if pool is None
                else pool.map(function, items, buffersize=4 * workers)
            )
            bar = tqdm(
                results,
                desc=desc,
                unit="fit",
                total=len(items),
                disable=not progress,
                dynamic_ncols=True,
            )
            return list(bar)

        yield run_many


def run_cli(
    name: str,
    profiles,
    run_profile: Callable,
    args: argparse.Namespace,
    *,
    write_mode: WriteMode = "overwrite",
    **inputs,
) -> None:
    """Run the selected profile with the study's inputs and write its measurements.

    A scaling run restricted to a single classifier includes its variant
    in the default filename so it can coexist with the full comparison.
    """
    out = args.out or result_path(name, args.profile, inputs.get("variant"), directory=args.out_dir)
    if not args.quiet:
        print(f"{name} → {out}", file=sys.stderr)
    rows = run_profile(
        profiles[args.profile], workers=args.workers, progress=not args.quiet, **inputs
    )
    write_results(rows, out, write_mode=write_mode)


def experiment_parser(profiles) -> argparse.ArgumentParser:
    """Create the argument parser common to all experiments.

    The `--out` option specifies a Parquet file. Alternatively, `--out-dir`
    chooses the directory and leaves the filename to the experiment.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=profiles, default="sanity")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--quiet", action="store_true")
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--out", type=_output_path, help="Output .parquet file")
    outputs.add_argument("--out-dir", type=Path, default=DEFAULT_RUNS_DIR)
    return parser


def _output_path(value: str) -> Path:
    path = Path(value)
    if path.suffix != ".parquet":
        raise argparse.ArgumentTypeError("choose a .parquet file for experiment results")
    return path
