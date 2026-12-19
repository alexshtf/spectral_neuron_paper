"""Dense spectral neurons, smooth min-max networks and ReLU baselines."""

import torch
from torch import nn

from .pencil import SymmetricEmbedding, init_pencil_, resolve_eig_idx, symmetric_size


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

    Inputs have shape ``(..., num_features)``. Outputs preserve the leading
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
        self.eig_idx = resolve_eig_idx(dim, eig_idx)
        self.init_radius = init_radius
        num_tril = symmetric_size(dim)
        self.base_tril = nn.Parameter(torch.empty(num_tril))
        self.feature_tril = nn.Parameter(torch.empty(num_features, num_tril))
        self.embedding = SymmetricEmbedding(dim)
        self.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Select the same ordered eigenvalue at every input point."""
        return torch.linalg.eigvalsh(self.pencil(x))[..., self.eig_idx]

    def pencil(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the affine symmetric matrix before selecting an eigenvalue."""
        if x.shape[-1:] != (self.num_features,):
            raise ValueError(
                f"expected input shape (..., {self.num_features}); got {tuple(x.shape)}"
            )
        return self.embedding(self.base_tril + x @ self._feature_coordinates())

    def coefficient_matrices(
        self, *, dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return A0 (d, d) and all Ai (n, d, d), promoting before embedding."""
        return (
            self.embedding(self.base_tril.to(dtype=dtype)),
            self.embedding(self._feature_coordinates(dtype)),
        )

    def _feature_coordinates(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Pack all coefficients so the whole pencil needs one matrix multiply.

        Free coefficients already use symmetric coordinates. The monotone
        tail holds raw factors, so we form each Gram matrix before packing.
        Promote the factors first when inspecting the pencil in float64.
        """
        coordinates = self.feature_tril.to(dtype=dtype)
        if self.n_monotone:
            split = self.num_features - self.n_monotone
            factor = self.embedding.lower(coordinates[split:])
            gram = self.embedding.pack(factor @ factor.mT)
            coordinates = torch.cat((coordinates[:split], gram))
        return coordinates

    def reset_parameters(self) -> None:
        init_pencil_(
            self.base_tril,
            self.feature_tril,
            embedding=self.embedding,
            eig_idx=self.eig_idx,
            fan_in=self.num_features,
            init_radius=self.init_radius,
            n_monotone=self.n_monotone,
        )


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


def make_mlp(input_dim: int, width: int, depth: int) -> nn.Sequential:
    """Build a scalar ReLU network, or a linear model when depth is zero."""
    layers: list[nn.Module] = []
    for _ in range(depth):
        layers.extend((nn.Linear(input_dim, width), nn.ReLU()))
        input_dim = width
    return nn.Sequential(*layers, nn.Linear(input_dim, 1), _SqueezeLastDim())


class _SqueezeLastDim(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.squeeze(-1)
