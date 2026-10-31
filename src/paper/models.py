from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Literal

import torch
from torch import nn

type UnconstrainedParametrization = Literal["symmetric", "shifted-gram"]

type ModelKind = Literal["unconstrained", "monotone"]
SPECTRAL_MODEL = "symmetric"


def make_seeded_model(factory: Callable[[], nn.Module], *, seed: int) -> nn.Module:
    """Construct a model deterministically without changing the ambient RNG."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return factory()


def _scale_tril_off_diagonal(
    x: torch.Tensor, diagonal: torch.Tensor, factor: float
) -> torch.Tensor:
    return torch.where(diagonal, x, x * factor)


def _resolve_eig_idx(dim: int, eig_idx: int | None) -> int:
    eig_idx = dim // 2 if eig_idx is None else eig_idx
    if not 0 <= eig_idx < dim:
        raise ValueError(f"eig_idx must be in [0, {dim}); got {eig_idx}")
    return eig_idx


def _identity_bound(fan_in: int) -> float:
    return fan_in**-0.5


@torch.no_grad()
def _reset_spectral_pencil_(
    base_tril: torch.Tensor,
    feature_tril: torch.Tensor,
    *,
    dim: int,
    eig_idx: int,
    fan_in: int,
    init_radius: float,
    n_monotone: int = 0,
) -> None:
    """Initialize A0 with a unit gap and Ai = ci I + Ei in packed coordinates.

    Write R = init_radius and b = fan_in**-0.5. TrilEmbed is an isometry,
    so a coordinate vector's Euclidean norm bounds
    its matrix's operator norm. We enforce ||Ei||_F <= 1/(4 R fan_in): any
    fan_in terms with weights in [-R, R] preserve a selected gap of at least
    1/2. The monotone tail has ci >= b/2 and ||Ei||_F <= b/4, hence is SPD.
    """
    if not isfinite(init_radius) or init_radius <= 0:
        raise ValueError("init_radius must be finite and positive")
    i, j = torch.tril_indices(dim, dim, device=base_tril.device)
    diagonal = i == j
    base_tril.zero_()
    base_tril[diagonal] = (
        torch.arange(dim, device=base_tril.device) - eig_idx
    ).sign().to(base_tril)

    bound = _identity_bound(fan_in)
    if dim > 1:
        feature_tril.normal_()
        diagonals = feature_tril[:, diagonal]
        feature_tril[:, diagonal] = diagonals - diagonals.mean(dim=-1, keepdim=True)
        # Couple every Ai to A0's selected eigenvector, ensuring [A0, Ai] != 0.
        neighbor = (eig_idx + 1) % dim
        coupling = (i == max(eig_idx, neighbor)) & (j == min(eig_idx, neighbor))
        feature_tril[:, coupling] = 1
        epsilon = min(bound / 4, 1 / (4 * init_radius * fan_in))
        norms = torch.linalg.vector_norm(feature_tril, dim=-1, keepdim=True)
        feature_tril.mul_(epsilon / norms)
    else:
        feature_tril.zero_()

    centers = feature_tril.new_empty(len(feature_tril)).uniform_(-bound, bound)
    centers[len(feature_tril) - n_monotone :].uniform_(bound / 2, bound)
    feature_tril[:, diagonal] += centers[:, None]


class TrilEmbed(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

        i, j = torch.tril_indices(dim, dim)

        symmetric_indices = torch.empty(dim, dim, dtype=torch.long)
        coordinates = torch.arange(len(i))
        symmetric_indices[i, j] = coordinates
        symmetric_indices[j, i] = coordinates

        self.register_buffer(
            "symmetric_indices", symmetric_indices.flatten(), persistent=False
        )
        self.register_buffer("diagonal", i == j, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Isometrically embed lower-triangular coordinates as symmetric matrices."""
        x = _scale_tril_off_diagonal(x, self.diagonal, 1 / sqrt(2))
        return x[..., self.symmetric_indices].view(
            *x.shape[:-1], self.dim, self.dim
        )

    def lower(self, x: torch.Tensor) -> torch.Tensor:
        """Embed raw lower-triangular entries, without symmetric scaling."""
        i, j = torch.tril_indices(self.dim, self.dim, device=x.device)
        matrix = x.new_zeros(*x.shape[:-1], self.dim, self.dim)
        matrix[..., i, j] = x
        return matrix

    def pack(self, matrix: torch.Tensor) -> torch.Tensor:
        """Return isometric coordinates of a symmetric matrix."""
        i, j = torch.tril_indices(self.dim, self.dim, device=matrix.device)
        return _scale_tril_off_diagonal(matrix[..., i, j], self.diagonal, sqrt(2))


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
    lookup = table(feature_ids)
    return (
        lookup
        if feature_values is None
        else lookup * feature_values.unsqueeze(-1)
    )


class SparseLinear(nn.Module):
    """A linear logit over weighted sparse features."""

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
        weighted = _weighted_lookup(
            self.weight, feature_ids, feature_values
        ).squeeze(-1)
        return weighted.sum(dim=-1) + self.bias


class FactorizationMachine(SparseLinear):
    """A second-order factorization machine with linear and latent weights."""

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
            vectors.sum(dim=-2).square().sum(dim=-1)
            - vectors.square().sum(dim=(-2, -1))
        )
        return linear + interaction


def matched_fm_rank(spectral_dim: int) -> int:
    """Match FM and spectral models by per-feature parameter width."""
    return spectral_dim * (spectral_dim + 1) // 2 - 1


class KthEigvalMonotone(nn.Module):
    """A dense spectral neuron with PSD coefficients on trailing features.

    The last ``n_monotone`` coefficients are A = L L^T, where the learned
    coordinates are the raw lower-triangular entries of L, including its
    unconstrained diagonal. A0 is always freely symmetric. Preceding coefficients
    use direct symmetric coordinates or scalar-shifted Gram, c I + L L^T,
    selected by ``unconstrained``. Only these features have learned shifts.
    Shifted initialization uses c = mean(diag(A)) - num_features**-0.5,
    preserving the represented matrices and keeping the Gram factors nonsingular.
    Cholesky initializes the factors from SPD matrices; training uses matrix
    multiplication and can reach singular PSD coefficients.

    Initialization gives A0 a unit gap and dense, noncommuting feature matrices.
    The selected gap stays at least 1/2 on ``|x_i| <= init_radius`` initially;
    see ``_reset_spectral_pencil_``. A0 starts diagonal but is freely symmetric
    during training. For dim = 1 the model is affine.

    Inputs have shape ``(..., num_features)``; outputs preserve the leading
    shape. The selected eigenvalue can be nonsmooth at crossings during training.
    """

    def __init__(
        self,
        num_features: int,
        dim: int,
        eig_idx: int | None = None,
        *,
        n_monotone: int,
        unconstrained: UnconstrainedParametrization = "symmetric",
        init_radius: float = 5.0,
    ) -> None:
        super().__init__()
        if num_features < 1:
            raise ValueError(f"num_features must be positive; got {num_features}")
        if not isinstance(n_monotone, int) or not 0 <= n_monotone <= num_features:
            raise ValueError(
                f"n_monotone must be an integer in [0, {num_features}]"
            )
        if unconstrained not in ("symmetric", "shifted-gram"):
            raise ValueError(f"unknown unconstrained parametrization: {unconstrained}")
        self.unconstrained = unconstrained
        self.num_features = num_features
        self.n_monotone = n_monotone
        self.dim = dim
        self.eig_idx = _resolve_eig_idx(dim, eig_idx)
        self.init_radius = init_radius
        num_tril = dim * (dim + 1) // 2
        self.base_tril = nn.Parameter(torch.empty(num_tril))
        self.feature_tril = nn.Parameter(torch.empty(num_features, num_tril))
        self.tril_emb = TrilEmbed(dim)
        n_free = num_features - n_monotone
        self.register_parameter(
            "feature_shifts",
            nn.Parameter(torch.empty(n_free))
            if unconstrained == "shifted-gram" and n_free else None,
        )
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        _reset_spectral_pencil_(
            self.base_tril,
            self.feature_tril,
            dim=self.dim,
            eig_idx=self.eig_idx,
            fan_in=self.num_features,
            init_radius=self.init_radius,
            n_monotone=self.n_monotone,
        )
        # First initialize represented matrices, then encode their factors.
        # beta bounds the perturbation by a comfortable margin: ||Ei|| <= beta/4.
        split = self.num_features - self.n_monotone
        start = split if self.feature_shifts is None else 0
        if start < self.num_features:
            coordinates = self.feature_tril[start:]
            positive = self.tril_emb(coordinates)
            if self.feature_shifts is not None:
                centers = positive[:split].diagonal(dim1=-2, dim2=-1).mean(-1)
                self.feature_shifts.copy_(centers - _identity_bound(self.num_features))
                positive[:split].diagonal(dim1=-2, dim2=-1).sub_(
                    self.feature_shifts[:, None]
                )
            factor = torch.linalg.cholesky(positive)
            i, j = torch.tril_indices(self.dim, self.dim, device=factor.device)
            coordinates.copy_(factor[..., i, j])

    def _feature_coordinates(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        coordinates = self.feature_tril.to(dtype=dtype)
        split = self.num_features - self.n_monotone
        start = split if self.feature_shifts is None else 0
        if start < self.num_features:
            factor = self.tril_emb.lower(coordinates[start:])
            matrices = factor @ factor.mT
            if self.feature_shifts is not None:
                identity = torch.eye(self.dim, dtype=matrices.dtype, device=matrices.device)
                shifts = torch.cat((
                    self.feature_shifts.to(dtype=dtype),
                    coordinates.new_zeros(self.n_monotone),
                ))
                matrices = matrices + shifts[:, None, None] * identity
            coordinates = torch.cat((coordinates[:start], self.tril_emb.pack(matrices)))
        return coordinates

    def coefficient_matrices(
        self, *, dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return A0 (d, d) and all Ai (n, d, d), promoting before embedding."""
        return (
            self.tril_emb(self.base_tril.to(dtype=dtype)),
            self.tril_emb(self._feature_coordinates(dtype)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1:] != (self.num_features,):
            raise ValueError(
                f"expected input shape (..., {self.num_features}); got {tuple(x.shape)}"
            )
        pencil = self.tril_emb(self.base_tril + x @ self._feature_coordinates())
        return torch.linalg.eigvalsh(pencil)[..., self.eig_idx]


class SparseKthEigval(nn.Module):
    """An unconstrained spectral neuron over weighted sparse feature IDs.

    Each input contains ``num_fields`` IDs and optional weights. Coefficients
    are freely symmetric, with sparse lookup gradients. The shared initializer
    uses ``fan_in=num_fields``, preserving the initial gap for any active IDs
    (including repeats) whose weights have magnitude at most ``init_radius``.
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
        self.eig_idx = _resolve_eig_idx(dim, eig_idx)
        self.init_radius = init_radius
        num_tril = dim * (dim + 1) // 2
        self.base_tril = nn.Parameter(torch.empty(num_tril))
        self.feature_tril = nn.Embedding(
            num_features,
            num_tril,
            sparse=True,
            _weight=torch.empty(num_features, num_tril),
        )
        self.tril_emb = TrilEmbed(dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _reset_spectral_pencil_(
            self.base_tril,
            self.feature_tril.weight,
            dim=self.dim,
            eig_idx=self.eig_idx,
            fan_in=self.num_fields,
            init_radius=self.init_radius,
        )

    def forward(
        self, feature_ids: torch.Tensor, feature_values: torch.Tensor | None = None
    ) -> torch.Tensor:
        _check_sparse_input(feature_ids, feature_values, self.num_fields)
        weighted = _weighted_lookup(self.feature_tril, feature_ids, feature_values)
        pencil = self.tril_emb(self.base_tril + weighted.sum(dim=-2))
        return torch.linalg.eigvalsh(pencil)[..., self.eig_idx]


@dataclass(frozen=True)
class ModelSpec:
    dim: int
    n_monotone: int = 0
    eig_idx: int | None = None
    unconstrained: UnconstrainedParametrization = "symmetric"

    @property
    def spectral_model(self) -> str:
        if self.unconstrained == "shifted-gram":
            return "shifted-gram" if not self.n_monotone else "shifted-gram+triangular-gram"
        return "triangular-gram" if self.n_monotone else "symmetric"

    @property
    def kind(self) -> ModelKind:
        return "monotone" if self.n_monotone else "unconstrained"


def make_model(
    spec: ModelSpec, input_dim: int, *, init_radius: float = 5.0
) -> KthEigvalMonotone:
    return KthEigvalMonotone(
        input_dim,
        spec.dim,
        spec.eig_idx,
        n_monotone=spec.n_monotone,
        unconstrained=spec.unconstrained,
        init_radius=init_radius,
    )
