"""Represent a symmetric pencil using one packed row per coefficient.

init_pencil_ gives the selected eigenvalue an initial gap. The embedding
lets a model sum coefficients in packed form and expand only the resulting
matrix, saving work for both dense and sparse inputs.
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
    """Pack a rotated, gapped intercept and diagonal, jittered features.

    A diagonal jitter of size at most 1/(4 R fan_in) changes each eigenvalue
    by at most 1/4 on the radius-R box, after removing the scalar shift.
    The monotone tail stores the diagonal of its Gram factor.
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
