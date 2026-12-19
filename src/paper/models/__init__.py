"""Spectral neurons and the predictors used for comparison.

A spectral neuron replaces the scalar coefficients of an affine predictor
with symmetric matrices and returns one ordered eigenvalue of the result.
With 1 × 1 matrices we recover an affine predictor.

For dense inputs, `SpectralNeuron` and the smooth min-max network
`SmoothMinMax` can impose monotonicity in a subset of features. The HIGGS
experiments also use multilayer perceptrons constructed by `make_mlp`.

The Criteo models take indices of active features and optional weights.
`SparseSpectralNeuron`, `SparseLinear` and `FactorizationMachine` share this
input convention.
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
