"""Models and parameter budgets for the spectral neuron experiments."""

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
