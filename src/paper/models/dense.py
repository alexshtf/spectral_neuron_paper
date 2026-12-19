"""Scalar predictions from dense feature vectors.

The last axis of an input tensor contains the features of one example.
The models preserve all preceding axes. For example, the tensor below
contains two batches of four points in the plane. The spectral neuron
constructs a 5 × 5 matrix at each point and returns its middle eigenvalue.

>>> import torch
>>> from paper.models import SpectralNeuron, make_seeded_model
>>> model = make_seeded_model(SpectralNeuron, num_features=2, dim=5, n_monotone=2, seed=7)
>>> x = torch.zeros(2, 4, 2)
>>> model.pencil(x).shape
torch.Size([2, 4, 5, 5])
>>> model(x).shape
torch.Size([2, 4])
"""

import torch
from torch import nn

from .pencil import SymmetricEmbedding, init_pencil_, resolve_eig_idx, symmetric_size


class SpectralNeuron(nn.Module):
    """A scalar predictor defined by one ordered eigenvalue of a symmetric matrix pencil.

    For n = `num_features` inputs, the model learns symmetric matrices of
    dimension `dim` and evaluates

        A(x) = A₀ + x₁ A₁ + ⋯ + xₙ Aₙ.

    The prediction is the eigenvalue at zero-based index `eig_idx` in
    ascending order. The default `dim // 2` selects the middle eigenvalue
    for odd dimensions and the upper median for even dimensions.

    For the last `n_monotone` inputs, we parameterize Aᵢ as Lᵢ Lᵢᵀ with
    Lᵢ lower triangular. Increasing xᵢ then adds a positive semidefinite
    matrix to A(x), so every ordered eigenvalue is nondecreasing in xᵢ.
    The remaining coefficients and A₀ are unrestricted symmetric matrices.

    The initialization separates the selected eigenvalue from the others
    for |xᵢ| ≤ `init_radius` in every coordinate. Eigenvalue crossings
    later in training can make the prediction nondifferentiable.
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
        """Return one prediction per input, preserving the leading dimensions of `x`.

        The final axis must have length `num_features`. In particular, a batch
        of `n` univariate inputs has shape `(n, 1)` and produces a vector of
        shape `(n,)`.
        """
        return torch.linalg.eigvalsh(self.pencil(x))[..., self.eig_idx]

    def pencil(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate A(x), replacing the feature axis of `x` with two axes of length `dim`."""
        if x.shape[-1:] != (self.num_features,):
            raise ValueError(
                f"expected input shape (..., {self.num_features}); got {tuple(x.shape)}"
            )
        return self.embedding(self.base_tril + x @ self._feature_coordinates())

    def coefficient_matrices(
        self, *, dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return A₀ and the stack of feature matrices, of shapes `(d, d)` and `(n, d, d)`.

        Here `d` is the matrix dimension and `n` the number of features. The
        result includes the products Lᵢ Lᵢᵀ for constrained features. When
        `dtype` is specified we convert the parameters before forming these
        products.
        """
        return (
            self.embedding(self.base_tril.to(dtype=dtype)),
            self.embedding(self._feature_coordinates(dtype)),
        )

    def _feature_coordinates(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Express all coefficients in the coordinates used by `SymmetricEmbedding`.

        Only constrained features require conversion from triangular factors
        to symmetric matrices. Once they share the same representation, we
        can combine all the coefficients in one matrix multiplication.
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
    """A smooth min-max network with optional monotonicity constraints.

    Following Igel (2024), equations 7 and 8, we take a smooth maximum
    over `width` affine functions within each group and a smooth minimum
    over the `groups` resulting values. Both operations share a learned
    positive inverse temperature.

    Exponentiating the weights of the last `n_monotone` inputs makes each
    affine function increasing in those inputs. The smooth maximum and
    minimum preserve this ordering.

    We draw the initial biases and weights from a standard normal
    distribution truncated to [−2, 2], then exponentiate the weights
    of the constrained inputs. The log inverse temperature starts at −1.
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
    """Build a scalar ReLU network with `depth` hidden layers of size `width`.

    Setting `depth=0` gives an affine predictor.
    """
    layers: list[nn.Module] = []
    for _ in range(depth):
        layers.extend((nn.Linear(input_dim, width), nn.ReLU()))
        input_dim = width
    return nn.Sequential(*layers, nn.Linear(input_dim, 1), _SqueezeLastDim())


class _SqueezeLastDim(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.squeeze(-1)
