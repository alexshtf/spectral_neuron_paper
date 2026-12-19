"""Predictors for sparse inputs with one active feature per field.

For example, a Criteo impression selects 39 rows of an embedding table,
one per field, regardless of the vocabulary size. Only these rows receive
gradients for that example.

The models take `feature_ids` of shape `(..., num_fields)` and optionally
`feature_values` of the same shape. Omitted weights default to one. Each
model returns one scalar per example, preserving all leading dimensions.
"""

import torch
from torch import nn

from .pencil import SymmetricEmbedding, init_pencil_, resolve_eig_idx, symmetric_size


class SparseSpectralNeuron(nn.Module):
    """A spectral neuron with one symmetric coefficient matrix per feature ID.

    The embedding table stores `num_features` matrices in the coordinates
    of `SymmetricEmbedding`. We add the weighted sum of the selected
    matrices to the intercept and choose an eigenvalue using the same
    `eig_idx` convention as `SpectralNeuron`.

    The sum has `num_fields` terms, even when an ID occurs more than once.
    Using this count for `fan_in` in `init_pencil_` preserves the initial
    spectral gap for any choice of IDs with weights of magnitude at most
    `init_radius`.
    """

    def __init__(
        self,
        num_features: int,
        num_fields: int,
        dim: int,
        eig_idx: int | None = None,
        *,
        init_radius: float = 5.0,
    ) -> None:
        super().__init__()
        if num_features < 1 or num_fields < 1:
            raise ValueError("num_features and num_fields must be positive")
        self.num_fields = num_fields
        self.dim = dim
        self.eig_idx = resolve_eig_idx(dim, eig_idx)
        self.init_radius = init_radius
        num_tril = symmetric_size(dim)
        self.base_tril = nn.Parameter(torch.empty(num_tril))
        self.feature_tril = nn.Embedding(
            num_features,
            num_tril,
            sparse=True,
            _weight=torch.empty(num_features, num_tril),
        )
        self.embedding = SymmetricEmbedding(dim)
        self.reset_parameters()

    def forward(
        self, feature_ids: torch.Tensor, feature_values: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the selected eigenvalue of each example's weighted matrix sum."""
        _check_sparse_input(feature_ids, feature_values, self.num_fields)
        weighted = _weighted_lookup(self.feature_tril, feature_ids, feature_values)
        pencil = self.embedding(self.base_tril + weighted.sum(dim=-2))
        return torch.linalg.eigvalsh(pencil)[..., self.eig_idx]

    def reset_parameters(self) -> None:
        init_pencil_(
            self.base_tril,
            self.feature_tril.weight,
            embedding=self.embedding,
            eig_idx=self.eig_idx,
            fan_in=self.num_fields,
            init_radius=self.init_radius,
        )


class SparseLinear(nn.Module):
    """A linear classifier with one coefficient per feature ID and a shared scalar bias."""

    def __init__(self, num_features: int, num_fields: int):
        super().__init__()
        self.num_fields = num_fields
        self.weight = nn.Embedding(num_features, 1, sparse=True)
        self.bias = nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.weight.weight)

    def forward(
        self,
        feature_ids: torch.Tensor,
        feature_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _check_sparse_input(feature_ids, feature_values, self.num_fields)
        weighted = _weighted_lookup(self.weight, feature_ids, feature_values).squeeze(-1)
        return weighted.sum(dim=-1) + self.bias


class FactorizationMachine(SparseLinear):
    """A linear classifier augmented with pairwise interactions between fields.

    Each feature has a scalar coefficient and a vector of length `rank`.
    Let vᵢ be the vector selected by field i, scaled by its feature weight.
    Each unordered pair of fields contributes ⟨vᵢ, vⱼ⟩ to the logit.
    Expanding the squared norm of the sum gives the total interaction as

        ½ (‖Σᵢ vᵢ‖₂² − Σᵢ ‖vᵢ‖₂²).

    This expression takes linear time in the number of fields for fixed
    `rank` and avoids constructing the matrix of pairwise products.
    """

    def __init__(self, num_features: int, num_fields: int, rank: int):
        if rank < 1:
            raise ValueError(f"rank must be positive; got {rank}")
        super().__init__(num_features, num_fields)
        self.rank = rank
        self.embedding = nn.Embedding(num_features, rank, sparse=True)
        nn.init.normal_(self.embedding.weight, std=1e-2)

    def forward(
        self,
        feature_ids: torch.Tensor,
        feature_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        linear = super().forward(feature_ids, feature_values)
        vectors = _weighted_lookup(self.embedding, feature_ids, feature_values)
        interaction = 0.5 * (
            vectors.sum(dim=-2).square().sum(dim=-1) - vectors.square().sum(dim=(-2, -1))
        )
        return linear + interaction


def _check_sparse_input(
    feature_ids: torch.Tensor,
    feature_values: torch.Tensor | None,
    num_fields: int,
) -> None:
    if feature_ids.shape[-1:] != (num_fields,):
        raise ValueError(
            f"expected input shape (..., {num_fields}); got {tuple(feature_ids.shape)}"
        )
    if feature_values is not None and feature_values.shape != feature_ids.shape:
        raise ValueError(
            f"feature values must have shape {tuple(feature_ids.shape)}; "
            f"got {tuple(feature_values.shape)}"
        )


def _weighted_lookup(
    table: nn.Embedding,
    feature_ids: torch.Tensor,
    feature_values: torch.Tensor | None,
) -> torch.Tensor:
    """Look up the selected rows and multiply each by its weight, if supplied."""
    lookup = table(feature_ids)
    return lookup if feature_values is None else lookup * feature_values.unsqueeze(-1)
