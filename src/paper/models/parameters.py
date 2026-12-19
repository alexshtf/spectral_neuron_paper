"""Match baseline capacities to a spectral dimension d.

A symmetric coefficient has p = d(d+1)/2 trainable entries. For HIGGS
we match the whole network to the spectral model, including its intercept.
For Criteo we match the cost of each vocabulary entry. The factorization
machine uses one linear weight and p − 1 latent factors per ID. Its single
bias and the spectral model's p-entry intercept account for the remaining
difference in total size.
"""

from bisect import bisect_left
from collections.abc import Callable

import torch
from torch import nn

from .pencil import symmetric_size


def make_seeded_model[T: nn.Module](factory: Callable[..., T], *args, seed: int, **kwargs) -> T:
    """Construct a model deterministically without changing the ambient RNG."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return factory(*args, **kwargs)


def count_parameters(model: nn.Module) -> int:
    """Count trainable scalars, including embedding rows untouched by the current batch."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def spectral_parameter_count(input_dim: int, dim: int) -> int:
    """Include the intercept and one packed matrix per input coordinate."""
    return (input_dim + 1) * symmetric_size(dim)


def matched_fm_rank(spectral_dim: int) -> int:
    """Reserve one scalar per feature for the linear term and use the rest as latent factors."""
    return symmetric_size(spectral_dim) - 1


def matched_mlp_width(
    input_dim: int,
    depth: int,
    target_parameters: int,
) -> int:
    """Choose the closest parameter budget, breaking ties toward the narrower network.

    Parameter count increases with width. Only the two widths on either
    side of the target can minimize the absolute difference.
    """

    def count(width):
        return mlp_parameter_count(input_dim, width, depth)

    # Each hidden unit contributes at least one parameter, so the target bounds the width.
    upper = bisect_left(range(target_parameters + 1), target_parameters, lo=1, key=count)
    return min(range(max(1, upper - 1), upper + 1), key=lambda w: abs(count(w) - target_parameters))


def mlp_parameter_count(input_dim: int, width: int, depth: int) -> int:
    """Count weights and biases for equal-width hidden layers and one scalar output."""
    return (depth - 1) * width**2 + (input_dim + depth + 1) * width + 1
