"""Scalar predictors for dense inputs and weighted sparse feature IDs.

SpectralNeuron and SparseSpectralNeuron return the selected eigenvalue
of an affine symmetric matrix. Both share the packed coordinates and
initialization in pencil.py. Dense models can constrain the last inputs
to have a nondecreasing effect.

The dense baselines are a ReLU network and SmoothMinMax. SparseLinear
and FactorizationMachine use one active ID per field. The helpers in
parameters.py match model sizes and isolate random initialization so
the comparisons can reuse seeds.
"""

from .dense import SmoothMinMax, SpectralNeuron, make_mlp
from .parameters import (
    count_parameters,
    make_seeded_model,
    matched_fm_rank,
    matched_mlp_width,
    mlp_parameter_count,
    spectral_parameter_count,
)
from .pencil import SymmetricEmbedding, symmetric_size
from .sparse import FactorizationMachine, SparseLinear, SparseSpectralNeuron

__all__ = [
    "FactorizationMachine",
    "SmoothMinMax",
    "SparseLinear",
    "SparseSpectralNeuron",
    "SpectralNeuron",
    "SymmetricEmbedding",
    "count_parameters",
    "make_mlp",
    "make_seeded_model",
    "matched_fm_rank",
    "matched_mlp_width",
    "mlp_parameter_count",
    "spectral_parameter_count",
    "symmetric_size",
]
