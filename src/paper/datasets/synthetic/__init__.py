"""Synthetic target functions and seeded training tasks."""

from .targets import ArrayTarget, TargetKind, TargetSpec, make_bivariate_target, make_target
from .task import SyntheticTask, make_bivariate_task, make_synthetic_task, make_univariate_task

__all__ = [
    "ArrayTarget",
    "SyntheticTask",
    "TargetKind",
    "TargetSpec",
    "make_bivariate_target",
    "make_bivariate_task",
    "make_synthetic_task",
    "make_target",
    "make_univariate_task",
]
