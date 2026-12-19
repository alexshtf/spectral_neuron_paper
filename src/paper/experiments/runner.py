"""Command-line options and parallel execution of independent experiment runs."""

import argparse
from collections.abc import Callable, Iterable, Sized
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TextIO

import torch
from tqdm import tqdm

from .results import DEFAULT_RUNS_DIR


def run_many[T, R](
    function: Callable[[T], R],
    items: Iterable[T],
    *,
    workers: int,
    progress: bool,
    unit: str,
    desc: str | None = None,
    progress_file: TextIO | None = None,
) -> list[R]:
    """Apply `function` to each item and return the results in input order.

    With `workers=1`, calls run in the current process. Otherwise each
    worker uses a single PyTorch thread to avoid CPU oversubscription.
    The bounded submission queue lets the caller generate large grids
    of settings lazily.
    """
    if workers < 1:
        raise ValueError(f"workers must be positive; got {workers}")

    progress_options = {
        "desc": desc,
        "unit": unit,
        "total": len(items) if isinstance(items, Sized) else None,
        "disable": not progress,
        "file": progress_file,
        "dynamic_ncols": True,
    }
    if workers == 1:
        return [function(item) for item in tqdm(items, **progress_options)]

    with ProcessPoolExecutor(
        max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)
    ) as pool:
        return list(tqdm(pool.map(function, items, buffersize=4 * workers), **progress_options))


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
