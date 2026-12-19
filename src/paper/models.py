from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Literal

import torch
from torch import nn

type ModelKind = Literal["unconstrained", "monotone"]
SPECTRAL_MODEL = "symmetric"


def make_seeded_model[T: nn.Module](factory: Callable[..., T], *args, seed: int, **kwargs) -> T:
    """Construct a model deterministically without changing the ambient RNG."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return factory(*args, **kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def symmetric_size(dim: int) -> int:
    """Number of independent entries in a symmetric matrix."""
    return dim * (dim + 1) // 2


def spectral_parameter_count(input_dim: int, dim: int) -> int:
    return (input_dim + 1) * symmetric_size(dim)


def _resolve_eig_idx(dim: int, eig_idx: int | None) -> int:
    eig_idx = dim // 2 if eig_idx is None else eig_idx
    if not 0 <= eig_idx < dim:
        raise ValueError(f"eig_idx must be in [0, {dim}); got {eig_idx}")
    return eig_idx


@torch.no_grad()
def _reset_spectral_pencil_(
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
    return lookup if feature_values is None else lookup * feature_values.unsqueeze(-1)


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
        weighted = _weighted_lookup(self.weight, feature_ids, feature_values).squeeze(-1)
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
            vectors.sum(dim=-2).square().sum(dim=-1) - vectors.square().sum(dim=(-2, -1))
        )
        return linear + interaction


def matched_fm_rank(spectral_dim: int) -> int:
    """Match FM and spectral models by per-feature parameter width."""
    return symmetric_size(spectral_dim) - 1


class SpectralNeuron(nn.Module):
    """A dense spectral neuron with PSD coefficients on trailing features.

    The last ``n_monotone`` coefficients are A = L L^T, where the learned
    coordinates are the raw lower-triangular entries of L, including its
    unconstrained diagonal. A0 and preceding feature coefficients are freely
    symmetric. Each factor starts diagonal at the entrywise square roots of
    the positive feature diagonal. Its entire lower triangle is trainable.

    A0 starts in a random orthogonal basis and each feature starts diagonal.
    The selected gap stays at least 1/2 on ``|x_i| <= init_radius`` initially.
    For dim = 1 the model is affine.

    Inputs have shape ``(..., num_features)``; outputs preserve the leading
    shape. The selected eigenvalue can be nonsmooth at crossings during training.
    """

    def __init__(
        self,
        num_features: int,
        dim: int,
        eig_idx: int | None = None,
        *,
        n_monotone: int = 0,
        init_radius: float = 5.0,
    ) -> None:
        super().__init__()
        if num_features < 1:
            raise ValueError(f"num_features must be positive; got {num_features}")
        if not isinstance(n_monotone, int) or not 0 <= n_monotone <= num_features:
            raise ValueError(f"n_monotone must be an integer in [0, {num_features}]")
        self.num_features = num_features
        self.n_monotone = n_monotone
        self.dim = dim
        self.eig_idx = _resolve_eig_idx(dim, eig_idx)
        self.init_radius = init_radius
        num_tril = symmetric_size(dim)
        self.base_tril = nn.Parameter(torch.empty(num_tril))
        self.feature_tril = nn.Parameter(torch.empty(num_features, num_tril))
        self.embedding = SymmetricEmbedding(dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _reset_spectral_pencil_(
            self.base_tril,
            self.feature_tril,
            embedding=self.embedding,
            eig_idx=self.eig_idx,
            fan_in=self.num_features,
            init_radius=self.init_radius,
            n_monotone=self.n_monotone,
        )

    def _feature_coordinates(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        coordinates = self.feature_tril.to(dtype=dtype)
        if self.n_monotone:
            split = self.num_features - self.n_monotone
            factor = self.embedding.lower(coordinates[split:])
            gram = self.embedding.pack(factor @ factor.mT)
            coordinates = torch.cat((coordinates[:split], gram))
        return coordinates

    def coefficient_matrices(
        self, *, dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return A0 (d, d) and all Ai (n, d, d), promoting before embedding."""
        return (
            self.embedding(self.base_tril.to(dtype=dtype)),
            self.embedding(self._feature_coordinates(dtype)),
        )

    def pencil(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the affine symmetric matrix before selecting an eigenvalue."""
        if x.shape[-1:] != (self.num_features,):
            raise ValueError(
                f"expected input shape (..., {self.num_features}); got {tuple(x.shape)}"
            )
        return self.embedding(self.base_tril + x @ self._feature_coordinates())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.linalg.eigvalsh(self.pencil(x))[..., self.eig_idx]


class SmoothMinMax(nn.Module):
    """Igel (2024), Eqs. 7–8, with monotonicity in the last n_monotone inputs.

    Each group computes a smooth maximum of affine functions. A smooth
    minimum combines the groups into one score per example. Both reductions
    share a learned positive inverse temperature.
    """

    def __init__(self, num_features: int, groups: int, width: int, *, n_monotone: int) -> None:
        super().__init__()
        if min(num_features, groups, width) < 1 or not 0 <= n_monotone <= num_features:
            raise ValueError("Invalid SMM dimensions or number of monotone features")
        self.groups = groups
        self.width = width
        self.n_monotone = n_monotone
        self.raw_weight = nn.Parameter(torch.empty(groups * width, num_features))
        self.bias = nn.Parameter(torch.empty(groups * width))
        self.log_beta = nn.Parameter(torch.tensor(-1.0))
        nn.init.trunc_normal_(self.raw_weight)
        nn.init.trunc_normal_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.raw_weight
        if self.n_monotone:
            split = weight.shape[1] - self.n_monotone
            weight = torch.cat((weight[:, :split], weight[:, split:].exp()), dim=1)
        planes = nn.functional.linear(x, weight, self.bias)
        planes = planes.unflatten(-1, (self.groups, self.width))
        beta = self.log_beta.exp()
        # The inner division and outer multiplication by beta cancel.
        maxima = torch.logsumexp(beta * planes, dim=-1)
        return -torch.logsumexp(-maxima, dim=-1) / beta


class SparseSpectralNeuron(nn.Module):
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

    def reset_parameters(self) -> None:
        _reset_spectral_pencil_(
            self.base_tril,
            self.feature_tril.weight,
            embedding=self.embedding,
            eig_idx=self.eig_idx,
            fan_in=self.num_fields,
            init_radius=self.init_radius,
        )

    def forward(
        self, feature_ids: torch.Tensor, feature_values: torch.Tensor | None = None
    ) -> torch.Tensor:
        _check_sparse_input(feature_ids, feature_values, self.num_fields)
        weighted = _weighted_lookup(self.feature_tril, feature_ids, feature_values)
        pencil = self.embedding(self.base_tril + weighted.sum(dim=-2))
        return torch.linalg.eigvalsh(pencil)[..., self.eig_idx]


@dataclass(frozen=True)
class ModelSpec:
    dim: int
    n_monotone: int = 0
    eig_idx: int | None = None

    @property
    def spectral_model(self) -> str:
        return "triangular-gram" if self.n_monotone else "symmetric"

    @property
    def kind(self) -> ModelKind:
        return "monotone" if self.n_monotone else "unconstrained"


def make_model(
    spec: ModelSpec, input_dim: int, *, init_radius: float = 5.0
) -> SpectralNeuron:
    return SpectralNeuron(
        input_dim,
        spec.dim,
        spec.eig_idx,
        n_monotone=spec.n_monotone,
        init_radius=init_radius,
    )
