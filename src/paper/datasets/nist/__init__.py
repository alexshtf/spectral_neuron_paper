"""NIST ground-array measurements and chronological power prediction splits."""

from pathlib import Path

from .task import FEATURES, RATED_DC_KW, DaySplit, PowerHoldout, prepare_split, prepare_task

DEFAULT_DATA = Path.home() / "datasets/nist_ground/ground.parquet"

__all__ = [
    "DEFAULT_DATA",
    "FEATURES",
    "RATED_DC_KW",
    "DaySplit",
    "PowerHoldout",
    "prepare_split",
    "prepare_task",
]
