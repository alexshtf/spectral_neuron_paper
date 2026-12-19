"""Represent a symmetric pencil using one packed row per coefficient.

For example, the three coordinates (a, b, c) represent the matrix

    [[a,    b/√2],
     [b/√2, c   ]].

The two off-diagonal entries together contribute b² to the squared
Frobenius norm. SymmetricEmbedding applies the same convention in any
dimension. Because the map is linear, we can sum the packed coefficients
of A₀ + x₁ A₁ + ⋯ + xₙ Aₙ and expand just one matrix per example.

init_pencil_ chooses the initial coefficients so the selected eigenvalue
is separated from its neighbors throughout the input box.
"""

from math import isfinite, sqrt

import torch
from torch import nn


@torch.no_grad()
def init_pencil_(
    base_tril: torch.Tensor,
    feature_tril: torch.Tensor,
    *,
    embedding: SymmetricEmbedding,
    eig_idx: int,
    fan_in: int,
    init_radius: float,
    n_monotone: int = 0,
) -> None:
    """Initialize the selected eigenvalue with a gap of at least 1/2.

    In a random orthonormal basis the intercept has eigenvalue zero at
    eig_idx, −1 below it and +1 above it. Adding a scalar multiple of the
    identity shifts every eigenvalue equally, preserving the unit gap.

    Let n = fan_in, R = init_radius and b = 1/√n. Each feature starts as
    a scalar identity plus diagonal jitter. The scalar is uniform on
    [−b, b] for a free coefficient and [b/2, b] for a monotone one.
    For a monotone feature each diagonal entry stays positive after
    jitter. Its square root initializes the corresponding diagonal
    entry of the trainable lower-triangular factor.

    Each jitter entry is uniform on [−h, h] with h = 1/(4 n max(5, R)).
    With n active terms of magnitude |xᵢ| ≤ R, their combined jitter has
    operator norm at most n R h ≤ 1/4. Each eigenvalue can therefore
    move by at most 1/4 relative to the common shift. Even if two move
    toward each other, the selected gap is at least 1 − 2(1/4) = 1/2.
    """
    if not isfinite(init_radius) or init_radius <= 0:
        raise ValueError("init_radius must be finite and positive")
    dim = embedding.dim
    bound = fan_in**-0.5
    centers = feature_tril.new_empty(len(feature_tril)).uniform_(-bound, bound)
    split = len(centers) - n_monotone
    # Map [-bound, bound] to [bound/2, bound] using the same seeded draws.
    centers[split:].mul_(0.25).add_(0.75 * bound)

    jitter = 1 / (4 * max(5.0, init_radius) * fan_in)
    entries = feature_tril.new_empty((len(centers), dim)).uniform_(-jitter, jitter)
    entries.add_(centers[:, None])
    entries[split:].sqrt_()
    feature_tril.zero_()
    feature_tril[:, embedding.diagonal] = entries

    base = _rotated_intercept(base_tril, dim, eig_idx)
    base_tril.copy_(embedding.pack(base))


def _rotated_intercept(reference: torch.Tensor, dim: int, eig_idx: int) -> torch.Tensor:
    """Place a simple zero between the −1 and +1 eigenspaces in a random basis."""
    q, r = torch.linalg.qr(reference.new_empty((dim, dim)).normal_())
    q = q * torch.where(r.diagonal() < 0, -1, 1)
    spectrum = (torch.arange(dim, device=q.device) - eig_idx).sign().to(q)
    return (q * spectrum) @ q.mT


class SymmetricEmbedding(nn.Module):
    """Convert between d(d+1)/2 coordinates and a symmetric d by d matrix.

    Each off-diagonal coordinate appears twice, scaled by 1/√2 so that
    the Frobenius norm equals the vector norm. pack reverses this mapping.
    Use lower for a Gram factor whose coordinates are raw entries.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

        self.indices = nn.Buffer(torch.tril_indices(dim, dim), persistent=False)
        i, j = self.indices

        symmetric_indices = torch.empty(dim, dim, dtype=torch.long)
        coordinates = torch.arange(len(i))
        symmetric_indices[i, j] = coordinates
        symmetric_indices[j, i] = coordinates

        self.symmetric_indices = nn.Buffer(symmetric_indices.flatten(), persistent=False)
        self.diagonal = nn.Buffer(i == j, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Isometrically embed lower-triangular coordinates as symmetric matrices."""
        x = torch.where(self.diagonal, x, x * (1 / sqrt(2)))
        return x[..., self.symmetric_indices].view(*x.shape[:-1], self.dim, self.dim)

    def pack(self, matrix: torch.Tensor) -> torch.Tensor:
        """Return isometric coordinates of a symmetric matrix."""
        i, j = self.indices
        x = matrix[..., i, j]
        return torch.where(self.diagonal, x, x * sqrt(2))

    def lower(self, x: torch.Tensor) -> torch.Tensor:
        """Embed raw lower-triangular entries, without symmetric scaling."""
        i, j = self.indices
        matrix = x.new_zeros(*x.shape[:-1], self.dim, self.dim)
        matrix[..., i, j] = x
        return matrix


def symmetric_size(dim: int) -> int:
    """Number of independent entries in a symmetric matrix."""
    return dim * (dim + 1) // 2


def resolve_eig_idx(dim: int, eig_idx: int | None) -> int:
    """Use a zero-based index in ascending order, defaulting to the upper median."""
    eig_idx = dim // 2 if eig_idx is None else eig_idx
    if not 0 <= eig_idx < dim:
        raise ValueError(f"eig_idx must be in [0, {dim}); got {eig_idx}")
    return eig_idx
