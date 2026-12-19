"""A spectral neuron can constrain some input coordinates and leave others unrestricted.

We compare its predictions with direct matrix calculations and its
gradients with finite differences. Separate tests check how imposing the
constraint affects the initial matrices and their eigenvalues.
"""

from math import prod

import pytest
import torch

from paper.models import SpectralNeuron, make_seeded_model

# Input shape and number of constrained features


@pytest.mark.parametrize("n_monotone", [-1, 4, 0.5])
def test_monotone_model_rejects_invalid_monotone_counts(n_monotone):
    with pytest.raises(ValueError, match="n_monotone must be an integer"):
        SpectralNeuron(3, 5, n_monotone=n_monotone)


def test_monotone_model_rejects_wrong_input_shape():
    model = SpectralNeuron(3, 5, n_monotone=2)
    with pytest.raises(ValueError, match=r"expected input shape \(\.\.\., 3\)"):
        model(torch.zeros(7, 2))


# Coefficient matrices and their effects on the output


def test_gram_uses_raw_triangular_entries_and_supports_singular_coefficients():
    model = SpectralNeuron(2, 3, n_monotone=2).double()
    entries = torch.tensor(
        [
            [-1.0, 2.0, 0.0, 3.0, -4.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    factors = torch.tensor(
        [
            [[-1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, -4.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ],
        dtype=torch.float64,
    )
    with torch.no_grad():
        model.feature_tril.copy_(entries)
    _, matrices = model.coefficient_matrices()
    torch.testing.assert_close(matrices, factors @ factors.mT)
    torch.testing.assert_close(
        matrices.diagonal(dim1=-2, dim2=-1).sum(-1), entries.square().sum(-1)
    )
    assert torch.linalg.eigvalsh(matrices).min() >= -1e-12


@pytest.mark.parametrize("eig_idx", [0, 1, 2])
def test_monotone_model_matches_dense_affine_path_and_shapes(eig_idx):
    model = SpectralNeuron(3, 3, eig_idx, n_monotone=2).double()
    base = torch.tensor(
        [[1.0, 0.2, -0.3], [0.2, -0.5, 0.1], [-0.3, 0.1, 2.0]],
        dtype=torch.float64,
    )
    features = torch.tensor(
        [
            [[0.2, -0.3, 0.1], [-0.3, -0.7, 0.4], [0.1, 0.4, 0.5]],
            [[1.0, 0.2, 0.0], [0.2, 1.5, -0.1], [0.0, -0.1, 0.8]],
            [[2.0, 0.4, -0.2], [0.4, 1.0, 0.1], [-0.2, 0.1, 1.5]],
        ],
        dtype=torch.float64,
    )
    _set_matrices(model, base, features)

    actual_base, actual_features = model.coefficient_matrices()
    torch.testing.assert_close(actual_base, base)
    torch.testing.assert_close(actual_features, features)
    assert sum(parameter.numel() for parameter in model.parameters()) == 4 * 6
    for shape in ((3,), (7, 3), (2, 4, 3)):
        x = torch.linspace(-2, 2, prod(shape), dtype=torch.float64).reshape(shape)
        expected = torch.linalg.eigvalsh(base + torch.einsum("...i,ijk->...jk", x, features))[
            ..., eig_idx
        ]
        assert model(x).shape == shape[:-1]
        torch.testing.assert_close(model(x), expected)


@pytest.mark.parametrize("eig_idx", [0, 2, 4])
@pytest.mark.parametrize("slope", [-1.0, 0.0, 1.0])
def test_trailing_features_are_monotone_and_preceding_features_have_free_sign(eig_idx, slope):
    model = SpectralNeuron(3, 5, eig_idx, n_monotone=2).double()
    generator = torch.Generator().manual_seed(12)
    with torch.no_grad():
        model.base_tril.normal_(generator=generator)
        model.feature_tril.normal_(std=0.5, generator=generator)
        base, features = model.coefficient_matrices()
        features[0] = slope * torch.eye(5, dtype=torch.float64)
        _set_matrices(model, base, features)

    for feature in (1, 2):
        x = torch.full((101, 3), -0.7, dtype=torch.float64)
        x[:, feature] = torch.linspace(-4, 4, 101, dtype=torch.float64)
        assert torch.all(model(x).diff() >= -1e-10)

    x = torch.tensor([[-1.0, -2.0, 0.3], [2.0, 1.0, -1.0]], dtype=torch.float64)
    shifted = x.clone()
    shifted[:, 0] += 1.25
    torch.testing.assert_close(model(shifted), model(x) + 1.25 * slope)


@torch.no_grad()
def _set_matrices(model, base, features):
    """Load known coefficient matrices so we can evaluate the same model directly."""
    coordinates = _pack(features)
    if model.n_monotone:
        factor = torch.linalg.cholesky(features[-model.n_monotone :])
        i, j = torch.tril_indices(model.dim, model.dim)
        coordinates[-model.n_monotone :] = factor[..., i, j]
    model.base_tril.copy_(_pack(base))
    model.feature_tril.copy_(coordinates)


def _pack(matrix: torch.Tensor) -> torch.Tensor:
    i, j = torch.tril_indices(matrix.shape[-1], matrix.shape[-1])
    return torch.where(i == j, matrix[..., i, j], 2**0.5 * matrix[..., i, j])


# Initialization of the base and the monotone tail


def test_monotone_initialization_is_seeded_without_ambient_rng_changes():
    state = torch.random.get_rng_state().clone()
    first = make_seeded_model(SpectralNeuron, 3, 5, n_monotone=2, seed=19)
    second = make_seeded_model(SpectralNeuron, 3, 5, n_monotone=2, seed=19)

    another = make_seeded_model(SpectralNeuron, 3, 5, n_monotone=2, seed=20)
    assert not torch.allclose(first.base_tril, another.base_tril)
    assert torch.equal(torch.random.get_rng_state(), state)
    for name, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize("eig_idx", [0, 2, 4])
@pytest.mark.parametrize("radius", [0.1, 5.0, 8.0])
@torch.no_grad()
def test_joint_initialization_preserves_gap_and_breaks_commutation(eig_idx, radius):
    model = _seeded_pencil(eig_idx, radius, n_monotone=2)
    base, features = model.coefficient_matrices()
    expected_spectrum = (torch.arange(5) - eig_idx).sign().double()
    torch.testing.assert_close(torch.linalg.eigvalsh(base), expected_spectrum, rtol=0, atol=1e-6)

    diagonals = features.diagonal(dim1=-2, dim2=-1)
    assert torch.equal(features, torch.diag_embed(diagonals))
    assert base.tril(-1).abs().max() > 0
    jitter = min(1 / 20, 1 / (4 * radius)) / model.num_features
    assert torch.all(diagonals.amax(-1) - diagonals.amin(-1) <= 2 * jitter + 1e-6)

    assert torch.all(torch.linalg.matrix_norm(base @ features - features @ base) > 1e-6)
    _assert_monotone_shift(model, base, features, eig_idx, radius, jitter)
    _assert_gap_at_corners(base, features, eig_idx, radius)


def _assert_monotone_shift(model, base, features, eig_idx, radius, jitter):
    """Compare constrained and unconstrained models initialized with the same seed.

    For each constrained feature the two initial coefficient matrices
    should differ by a scalar multiple of the identity.
    """
    free = _seeded_pencil(eig_idx, radius, n_monotone=0)
    free_base, free_features = free.coefficient_matrices()
    torch.testing.assert_close(base, free_base)
    torch.testing.assert_close(features[0], free_features[0])
    delta = (features - free_features).diagonal(dim1=-2, dim2=-1)
    torch.testing.assert_close(delta, delta[:, :1].expand_as(delta))
    positive = features[-model.n_monotone :].diagonal(dim1=-2, dim2=-1)
    bound = model.num_features**-0.5
    assert torch.all((positive >= bound / 2 - jitter) & (positive <= bound + jitter))
    factors = model.embedding.lower(model.feature_tril[-model.n_monotone :])
    torch.testing.assert_close(factors, torch.diag_embed(positive.sqrt()))


def _seeded_pencil(eig_idx, radius, *, n_monotone):
    return make_seeded_model(
        SpectralNeuron, 3, 5, eig_idx, n_monotone=n_monotone, init_radius=radius, seed=12
    ).double()


def _assert_gap_at_corners(base, features, eig_idx, radius):
    bounds = torch.tensor([-radius, radius], dtype=torch.float64)
    corners = torch.cartesian_prod(bounds, bounds, bounds)
    eigenvalues = torch.linalg.eigvalsh(base + torch.einsum("...i,ijk->...jk", corners, features))
    if eig_idx > 0:
        gaps = eigenvalues[:, eig_idx] - eigenvalues[:, eig_idx - 1]
        assert torch.all(gaps >= 0.5 - 1e-6)
    if eig_idx < base.shape[-1] - 1:
        gaps = eigenvalues[:, eig_idx + 1] - eigenvalues[:, eig_idx]
        assert torch.all(gaps >= 0.5 - 1e-6)


# Gradients with zero, some or all inputs constrained


@pytest.mark.parametrize(
    ("num_features", "dim", "n_monotone"),
    [(1, 1, 0), (1, 1, 1), (2, 3, 0), (2, 3, 1), (2, 3, 2)],
)
def test_zero_partial_and_full_monotone_counts_support_forward_and_backward(
    num_features, dim, n_monotone
):
    model = make_seeded_model(
        SpectralNeuron,
        num_features,
        dim,
        n_monotone=n_monotone,
        seed=3,
    )
    _, features = model.coefficient_matrices()
    split = num_features - n_monotone
    torch.testing.assert_close(features[:split], model.embedding(model.feature_tril[:split]))
    if n_monotone:
        assert torch.all(torch.linalg.eigvalsh(features[split:]) > 0)
    x = torch.linspace(-1, 1, 4 * num_features).reshape(4, num_features)
    predictions = model(x)
    assert predictions.shape == (4,)
    assert torch.isfinite(predictions).all()
    predictions.square().sum().backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_gram_backward_matches_finite_differences_without_factorizations(monkeypatch):
    model = SpectralNeuron(2, 3, n_monotone=1).double()
    x = torch.tensor([[0.2, -0.3], [-0.5, 0.4]], dtype=torch.float64)

    def forbidden(*args, **kwargs):
        raise AssertionError("Gram evaluation must not factorize its coefficients")

    monkeypatch.setattr(torch.linalg, "eigh", forbidden)
    monkeypatch.setattr(torch.linalg, "cholesky", forbidden)
    names, parameters = zip(*model.named_parameters())
    assert torch.autograd.gradcheck(
        lambda *values: torch.func.functional_call(model, dict(zip(names, values)), (x,)),
        parameters,
    )
