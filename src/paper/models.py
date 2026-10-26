from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Literal

import torch
from torch import nn

from paper.matrix_functions import matrix_squareplus

type ModelKind = Literal["unconstrained", "monotone"]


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
def _identity_coefficients(
    reference: torch.Tensor,
    shape: torch.Size | tuple[int, ...],
    *,
    fan_in: int,
) -> torch.Tensor:
    """Draw centered, fan-in-scaled coefficients for identity matrices."""
    bound = _identity_bound(fan_in)
    return reference.new_empty(shape).uniform_(-bound, bound)


@torch.no_grad()
def _squareplus_identity_coefficient(
    reference: torch.Tensor, *, fan_in: int
) -> torch.Tensor:
    """Draw a positive coefficient that is safe to invert through squareplus.

    The lower cutoff keeps the inverse c - 1 / (4c) away from its singularity
    at zero while keeping c within a factor of two of the fan-in scale.
    """
    bound = _identity_bound(fan_in)
    return reference.new_empty(()).uniform_(bound / 2, bound)


@torch.no_grad()
def _jittered_identity_diagonals(
    identity_coefficients: torch.Tensor, *, dim: int, fan_in: int
) -> torch.Tensor:
    """Draw diagonals alpha_i + epsilon_i for jittered identity matrices."""
    bound = 1 / (20 * fan_in)
    jitter = identity_coefficients.new_empty(
        (*identity_coefficients.shape, dim)
    ).uniform_(-bound, bound)
    return identity_coefficients.unsqueeze(-1) + jitter


@torch.no_grad()
def _reset_spectral_pencil_(
    base_tril: torch.Tensor,
    feature_tril: torch.Tensor,
    *,
    dim: int,
    eig_idx: int,
    fan_in: int,
) -> None:
    """Initialize a gapped A0 and jittered-identity feature matrices."""
    tril_i, tril_j = torch.tril_indices(dim, dim, device=base_tril.device)
    diag = tril_i == tril_j

    feature_tril.zero_()
    coefficients = _identity_coefficients(
        feature_tril,
        feature_tril.shape[:-1],
        fan_in=fan_in,
    )
    feature_tril[..., diag] = _jittered_identity_diagonals(
        coefficients,
        dim=dim,
        fan_in=fan_in,
    )

    q, r = torch.linalg.qr(base_tril.new_empty(dim, dim).normal_())
    signs = torch.where(r.diagonal() < 0, -1, 1)
    q = q * signs
    spectrum = torch.arange(dim, device=base_tril.device) - eig_idx
    spectrum = spectrum.sign().to(base_tril.dtype)
    base = (q * spectrum) @ q.mT
    base_tril.copy_(
        _scale_tril_off_diagonal(base[tril_i, tril_j], diag, sqrt(2))
    )


@torch.no_grad()
def _reset_positive_diagonal_(raw_diag: torch.Tensor, *, fan_in: int) -> None:
    coefficient = _squareplus_identity_coefficient(raw_diag, fan_in=fan_in)
    diagonal = _jittered_identity_diagonals(
        coefficient,
        dim=raw_diag.numel(),
        fan_in=fan_in,
    )
    raw_diag.copy_(diagonal - 1 / (4 * diagonal))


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


class KthEigval(nn.Module):
    def __init__(self, num_features: int, dim: int, eig_idx: int | None = None):
        super().__init__()
        self.dim = dim
        self.eig_idx = _resolve_eig_idx(dim, eig_idx)

        self.lin = nn.Linear(num_features, dim * (dim + 1) // 2)
        self.tril_emb = TrilEmbed(dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _reset_spectral_pencil_(
            self.lin.bias,
            self.lin.weight.mT,
            dim=self.dim,
            eig_idx=self.eig_idx,
            fan_in=self.lin.in_features,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mat = self.tril_emb(self.lin(x))
        eigvals = torch.linalg.eigvalsh(mat)
        return eigvals[..., self.eig_idx]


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


class SparseMiddleEigval(nn.Module):
    """A middle-eigenvalue neuron over active sparse features."""

    def __init__(
        self,
        num_features: int,
        num_fields: int,
        dim: int,
    ):
        super().__init__()
        self.num_fields = num_fields
        self.dim = dim

        num_tril = dim * (dim + 1) // 2
        self.feature_tril = nn.Embedding(num_features, num_tril, sparse=True)
        self.base_tril = nn.Parameter(torch.empty(num_tril))
        self.tril_emb = TrilEmbed(dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _reset_spectral_pencil_(
            self.base_tril,
            self.feature_tril.weight,
            dim=self.dim,
            eig_idx=self.dim // 2,
            fan_in=self.num_fields,
        )

    def forward(
        self,
        feature_ids: torch.Tensor,
        feature_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _check_sparse_input(feature_ids, feature_values, self.num_fields)
        weighted = _weighted_lookup(
            self.feature_tril, feature_ids, feature_values
        )
        tril = self.base_tril + weighted.sum(dim=-2)
        return torch.linalg.eigvalsh(self.tril_emb(tril))[..., self.dim // 2]


def square_plus(x: torch.Tensor) -> torch.Tensor:
    return (torch.hypot(torch.as_tensor(1.), x) + x) / 2


class KthEigvalLastMonotone(nn.Module):
    """
    f(x) = lambda_k(A0 + x1 A1 + ... + xn An), An = diag(p), p >= 0.

    The last input feature is monotone. eig_idx is zero-based.
    """

    def __init__(
        self, num_features: int, dim: int, eig_idx: int | None = None
    ) -> None:
        super().__init__()
        if num_features < 1:
            raise ValueError(f"num_features must be positive; got {num_features}")

        self.num_features = num_features
        self.dim = dim
        self.eig_idx = _resolve_eig_idx(dim, eig_idx)

        num_tril = dim * (dim + 1) // 2
        self.base_tril = nn.Parameter(torch.empty(num_tril))
        self.feature_tril = nn.Parameter(torch.empty(num_features - 1, num_tril))
        self.last_diag = nn.Parameter(torch.empty(dim))
        self.tril_emb = TrilEmbed(dim)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        _reset_spectral_pencil_(
            self.base_tril,
            self.feature_tril,
            dim=self.dim,
            eig_idx=self.eig_idx,
            fan_in=self.num_features,
        )
        _reset_positive_diagonal_(self.last_diag, fan_in=self.num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1:] != (self.num_features,):
            raise ValueError(
                f"expected input shape (..., {self.num_features}); got {tuple(x.shape)}"
            )

        all_but_last_tril = self.base_tril + x[..., :-1].matmul(self.feature_tril)
        all_but_last_mat = self.tril_emb(all_but_last_tril)
        last_mat = torch.diag_embed(x[..., -1:] * square_plus(self.last_diag))
        return torch.linalg.eigvalsh(all_but_last_mat + last_mat)[..., self.eig_idx]


class KthEigvalMonotone(nn.Module):
    """A dense spectral neuron with squareplus coefficients on trailing features.

    The last ``n_monotone`` feature coefficients are full SPD matrices obtained
    from packed symmetric squareplus coordinates. A0 and the preceding feature
    coefficients are freely symmetric; ``0 <= n_monotone <= num_features``.
    The fixed scale ``alpha`` defaults to ``num_features**-0.5`` and is a buffer.

    Initialization controls the whole pencil over ``|x_i| <= init_radius``:
    A0 has a unit gap around its selected eigenvalue, and Ai = ci I + Ei with
    ``sum_i init_radius * ||Ei||_2 <= 1/4``. Thus the selected gap remains at
    least 1/2 initially. For dim > 1, every Ei couples the selected eigenvector
    of A0 to an orthogonal direction, preventing simultaneous diagonalization.
    Monotone centers dominate these perturbations, so their Ai are SPD before
    conversion into squareplus coordinates. For dim = 1 the model is affine.

    Inputs have shape ``(..., num_features)`` and outputs preserve the leading
    shape. Only first-order differentiation is supported for PSD coefficients;
    the selected eigenvalue can still be nonsmooth at crossings during training.
    """

    def __init__(
        self,
        num_features: int,
        dim: int,
        eig_idx: int | None = None,
        *,
        n_monotone: int,
        alpha: float | None = None,
        init_radius: float = 5.0,
    ) -> None:
        super().__init__()
        if num_features < 1:
            raise ValueError(f"num_features must be positive; got {num_features}")
        if not isinstance(n_monotone, int) or not 0 <= n_monotone <= num_features:
            raise ValueError(
                f"n_monotone must be an integer in [0, {num_features}]"
            )
        if not isfinite(init_radius) or init_radius <= 0:
            raise ValueError("init_radius must be finite and positive")

        self.num_features = num_features
        self.n_monotone = n_monotone
        self.dim = dim
        self.eig_idx = _resolve_eig_idx(dim, eig_idx)
        self.init_radius = init_radius
        num_tril = dim * (dim + 1) // 2
        self.base_tril = nn.Parameter(torch.empty(num_tril))
        self.feature_tril = nn.Parameter(torch.empty(num_features, num_tril))
        self.tril_emb = TrilEmbed(dim)
        scale = self.base_tril.new_tensor(
            _identity_bound(num_features) if alpha is None else alpha
        )
        if scale.ndim != 0 or not torch.isfinite(scale) or scale <= 0:
            raise ValueError(
                "alpha must be a finite, positive scalar in the model dtype"
            )
        self.register_buffer("alpha", scale)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        rotation, r = torch.linalg.qr(
            self.base_tril.new_empty((self.dim, self.dim)).normal_()
        )
        rotation *= torch.where(r.diagonal() < 0, -1, 1)
        spectrum = (
            torch.arange(self.dim, device=self.base_tril.device) - self.eig_idx
        ).sign().to(self.base_tril)
        base = (rotation * spectrum) @ rotation.mT

        bound = _identity_bound(self.num_features)
        centers = self.feature_tril.new_empty((self.num_features,)).uniform_(
            -bound, bound
        )
        centers[self.num_features - self.n_monotone :].uniform_(bound / 2, bound)
        identity = torch.eye(
            self.dim, dtype=self.base_tril.dtype, device=self.base_tril.device
        )
        features = centers[:, None, None] * identity

        if self.dim > 1:
            # Dense, traceless perturbations in A0's eigenbasis. A nonzero
            # selected-row coupling guarantees [A0, Ai] != 0 for every feature.
            raw = self.feature_tril.new_empty(
                (self.num_features, self.dim, self.dim)
            ).normal_()
            perturbations = (raw + raw.mT) / 2
            diagonal = perturbations.diagonal(dim1=-2, dim2=-1)
            diagonal -= diagonal.mean(dim=-1, keepdim=True)
            neighbor = (self.eig_idx + 1) % self.dim
            perturbations[:, self.eig_idx, neighbor] = 1
            perturbations[:, neighbor, self.eig_idx] = 1
            norms = torch.linalg.eigvalsh(perturbations).abs().amax(dim=-1)
            # One shared scale enforces the whole-pencil gap budget and the
            # per-feature positivity margin, including unconstrained features.
            scale = torch.minimum(
                1 / (4 * self.init_radius * norms.sum()), bound / (4 * norms.amax())
            )
            features += rotation @ (scale * perturbations) @ rotation.mT

        # Map the jointly initialized SPD coefficients back to raw S only
        # after establishing their gap, positivity, and noncommutation bounds.
        if self.n_monotone:
            positive = features[-self.n_monotone :]
            inverse = torch.linalg.solve(positive, identity)
            positive.copy_((positive - self.alpha * (self.alpha * inverse)) / 2)

        i, j = torch.tril_indices(self.dim, self.dim, device=self.base_tril.device)
        self.base_tril.copy_(
            _scale_tril_off_diagonal(base[i, j], i == j, sqrt(2))
        )
        self.feature_tril.copy_(
            _scale_tril_off_diagonal(features[:, i, j], i == j, sqrt(2))
        )

    def coefficient_matrices(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return represented A0 of shape (d, d) and features of shape (n, d, d)."""
        features = self.tril_emb(self.feature_tril)
        if self.n_monotone:
            positive = matrix_squareplus(features[-self.n_monotone :], self.alpha)
            features = torch.cat((features[: -self.n_monotone], positive), dim=0)
        return self.tril_emb(self.base_tril), features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1:] != (self.num_features,):
            raise ValueError(
                f"expected input shape (..., {self.num_features}); got {tuple(x.shape)}"
            )
        base, features = self.coefficient_matrices()
        pencil = base + torch.einsum("...i,ijk->...jk", x, features)
        return torch.linalg.eigvalsh(pencil)[..., self.eig_idx]


@dataclass(frozen=True)
class ModelSpec:
    kind: ModelKind
    dim: int
    eig_idx: int | None = None


def make_model(spec: ModelSpec, input_dim: int) -> nn.Module:
    match spec.kind:
        case "unconstrained":
            return KthEigval(input_dim, spec.dim, spec.eig_idx)
        case "monotone":
            return KthEigvalLastMonotone(input_dim, spec.dim, spec.eig_idx)
        case _:
            raise ValueError(spec.kind)
