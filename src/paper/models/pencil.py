"""Symmetric matrix coordinates and shared spectral initialization."""

from math import isfinite, sqrt

import torch
from torch import nn


def symmetric_size(dim: int) -> int:
    """Number of independent entries in a symmetric matrix."""
    return dim * (dim + 1) // 2


def resolve_eig_idx(dim: int, eig_idx: int | None) -> int:
    eig_idx = dim // 2 if eig_idx is None else eig_idx
    if not 0 <= eig_idx < dim:
        raise ValueError(f"eig_idx must be in [0, {dim}); got {eig_idx}")
    return eig_idx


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

    q, r = torch.linalg.qr(base_tril.new_empty((dim, dim)).normal_())
    q = q * torch.where(r.diagonal() < 0, -1, 1)
    spectrum = (torch.arange(dim, device=q.device) - eig_idx).sign().to(q)
    base = (q * spectrum) @ q.mT
    base_tril.copy_(embedding.pack(base))


class SymmetricEmbedding(nn.Module):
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

    def lower(self, x: torch.Tensor) -> torch.Tensor:
        """Embed raw lower-triangular entries, without symmetric scaling."""
        i, j = self.indices
        matrix = x.new_zeros(*x.shape[:-1], self.dim, self.dim)
        matrix[..., i, j] = x
        return matrix

    def pack(self, matrix: torch.Tensor) -> torch.Tensor:
        """Return isometric coordinates of a symmetric matrix."""
        i, j = self.indices
        x = matrix[..., i, j]
        return torch.where(self.diagonal, x, x * sqrt(2))
