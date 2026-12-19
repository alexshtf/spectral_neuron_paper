"""Coordinates and initialization for symmetric matrix pencils.

We represent each coefficient of A(x) = A₀ + x₁ A₁ + ⋯ + xₙ Aₙ by a
vector of independent entries. For example, `SymmetricEmbedding` maps

    (a, b, c)  ↦  [[a,    b/√2],
                   [b/√2, c   ]].

The two off-diagonal entries contribute b² to the squared Frobenius
norm, so the map is an isometry. Its linearity lets us combine the
coefficient vectors before constructing a single matrix per example.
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
    """Initialize the pencil so the selected eigenvalue has a gap of at least 1/2.

    A repeated eigenvalue can make the prediction nondifferentiable.
    We choose A₀ with a simple zero at `eig_idx`, all smaller eigenvalues
    equal to −1 and all larger ones equal to +1. A random orthogonal
    change of basis preserves the unit gap.

    A scalar multiple of the identity shifts every eigenvalue equally.
    To allow the gaps to vary with the input, we initialize each feature
    matrix as Aᵢ = cᵢ I + Dᵢ, where Dᵢ is a small diagonal perturbation.
    Let n = `fan_in` be the number of active terms and R = `init_radius`.
    We draw the diagonal entries of Dᵢ uniformly from [−h, h], where
    h = 1/(4 n max(5, R)). For |xᵢ| ≤ R,

        ‖Σᵢ xᵢ Dᵢ‖₂ ≤ Σᵢ |xᵢ| ‖Dᵢ‖₂ ≤ n R h ≤ 1/4.

    By Weyl's inequality, each eigenvalue moves by at most 1/4 relative
    to the common shift. The selected eigenvalue therefore remains at
    least 1 − 2(1/4) = 1/2 away from its neighbors.

    With b = 1/√n, we draw cᵢ uniformly from [−b, b] for unrestricted
    features and from [b/2, b] for monotone features. In the latter case
    Aᵢ has positive diagonal entries. Their square roots initialize the
    diagonal of the trainable triangular factor. All its entries on and
    below the diagonal can change during training.

    If we change only `n_monotone` and keep the seed fixed, the same
    random draws produce different shifts cᵢ but identical perturbations
    Dᵢ. Up to rounding, the two initial predictions therefore differ by
    a linear function of x and the eigenvalue gaps are unchanged.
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
    """Return the intercept with a simple zero eigenvalue in a random orthonormal eigenbasis."""
    q, r = torch.linalg.qr(reference.new_empty((dim, dim)).normal_())
    q = q * torch.where(r.diagonal() < 0, -1, 1)
    spectrum = (torch.arange(dim, device=q.device) - eig_idx).sign().to(q)
    return (q * spectrum) @ q.mT


class SymmetricEmbedding(nn.Module):
    """An isometry from d(d + 1)/2 coordinates to symmetric d × d matrices.

    Coordinates follow the lower triangle in row order. Each off-diagonal
    coordinate appears twice, scaled by 1/√2. The inverse map is `pack`.
    For a triangular factor, `lower` uses the coordinates without scaling
    or reflection.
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
        """Convert each coordinate vector to a symmetric matrix, preserving the leading axes."""
        x = torch.where(self.diagonal, x, x * (1 / sqrt(2)))
        return x[..., self.symmetric_indices].view(*x.shape[:-1], self.dim, self.dim)

    def pack(self, matrix: torch.Tensor) -> torch.Tensor:
        """Recover the coordinate vector from the lower triangle of each symmetric matrix."""
        i, j = self.indices
        x = matrix[..., i, j]
        return torch.where(self.diagonal, x, x * sqrt(2))

    def lower(self, x: torch.Tensor) -> torch.Tensor:
        """Fill the lower triangle with the entries of `x` and the upper triangle with zeros."""
        i, j = self.indices
        matrix = x.new_zeros(*x.shape[:-1], self.dim, self.dim)
        matrix[..., i, j] = x
        return matrix


def symmetric_size(dim: int) -> int:
    """Return the number of independent entries in a symmetric matrix of dimension `dim`."""
    return dim * (dim + 1) // 2


def resolve_eig_idx(dim: int, eig_idx: int | None) -> int:
    """Validate a zero-based eigenvalue index in ascending order.

    When `eig_idx` is `None`, use the middle eigenvalue, choosing the
    larger of the two middle values for even `dim`.
    """
    eig_idx = dim // 2 if eig_idx is None else eig_idx
    if not 0 <= eig_idx < dim:
        raise ValueError(f"eig_idx must be in [0, {dim}); got {eig_idx}")
    return eig_idx
