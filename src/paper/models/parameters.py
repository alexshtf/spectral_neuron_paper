"""Matching the parameter counts of spectral neurons and comparison models.

A symmetric matrix of dimension d has p = d(d + 1)/2 independent entries.
For HIGGS we match the total count, including the intercept, by choosing
the width of a multilayer perceptron.

For Criteo we match the count per feature. A factorization machine uses
one linear weight and a vector of length p − 1 per feature. Its scalar
bias and the spectral neuron's p-parameter intercept account for the
difference in total size when both use the same encoding.
"""

from bisect import bisect_left
from collections.abc import Callable

import torch
from torch import nn

from .pencil import symmetric_size


def make_seeded_model[T: nn.Module](factory: Callable[..., T], *args, seed: int, **kwargs) -> T:
    """Initialize a model with `seed` and restore PyTorch's random state afterwards."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return factory(*args, **kwargs)


def count_parameters(model: nn.Module) -> int:
    """Count all trainable scalars, including every row of each embedding table."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def spectral_parameter_count(input_dim: int, dim: int) -> int:
    """Count the parameters in the intercept and the matrix for each input feature."""
    return (input_dim + 1) * symmetric_size(dim)


def matched_fm_rank(spectral_dim: int) -> int:
    """Return the vector length that matches the spectral model's parameters per feature."""
    return symmetric_size(spectral_dim) - 1


def matched_mlp_width(
    input_dim: int,
    depth: int,
    target_parameters: int,
) -> int:
    """Return the hidden width whose parameter count is closest to `target_parameters`.

    The count increases with width, so only the two widths bracketing
    the target need to be compared. Ties go to the narrower network.
    """

    def count(width):
        return mlp_parameter_count(input_dim, width, depth)

    # Each hidden unit contributes at least one parameter, so the target bounds the width.
    upper = bisect_left(range(target_parameters + 1), target_parameters, lo=1, key=count)
    return min(range(max(1, upper - 1), upper + 1), key=lambda w: abs(count(w) - target_parameters))


def mlp_parameter_count(input_dim: int, width: int, depth: int) -> int:
    """Count weights and biases for `depth` equal-width hidden layers and one scalar output."""
    return (depth - 1) * width**2 + (input_dim + depth + 1) * width + 1
