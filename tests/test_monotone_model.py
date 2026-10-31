from math import prod

import numpy as np
import pytest
import torch

from paper.models import KthEigvalMonotone, make_seeded_model
from paper.tasks import make_bivariate_task
from paper.training import REGRESSION_OBJECTIVE, fit_and_evaluate


@pytest.fixture(params=["symmetric", "shifted-gram"])
def model_factory(request):
    return lambda *args, **kwargs: KthEigvalMonotone(
        *args, unconstrained=request.param, **kwargs
    )


def _pack(matrix: torch.Tensor) -> torch.Tensor:
    i, j = torch.tril_indices(matrix.shape[-1], matrix.shape[-1])
    return torch.where(i == j, matrix[..., i, j], 2**0.5 * matrix[..., i, j])


@torch.no_grad()
def _set_matrices(model, base, features):
    coordinates = _pack(features)
    split = model.num_features - model.n_monotone
    start = split if model.feature_shifts is None else 0
    if start < model.num_features:
        positive = features[start:].clone()
        if model.feature_shifts is not None:
            shifts = torch.linalg.eigvalsh(positive[:split])[:, 0] - 1
            model.feature_shifts.copy_(shifts)
            positive[:split] -= shifts[:, None, None] * torch.eye(model.dim)
        factor = torch.linalg.cholesky(positive)
        i, j = torch.tril_indices(model.dim, model.dim)
        coordinates[start:] = factor[..., i, j]
    model.base_tril.copy_(_pack(base))
    model.feature_tril.copy_(coordinates)


@pytest.mark.parametrize("eig_idx", [0, 1, 2])
def test_monotone_model_matches_dense_affine_path_and_shapes(model_factory, eig_idx):
    model = model_factory(3, 3, eig_idx, n_monotone=2).double()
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
    assert sum(parameter.numel() for parameter in model.parameters()) == 4 * 6 + (model.feature_shifts.numel() if model.feature_shifts is not None else 0)
    for shape in ((3,), (7, 3), (2, 4, 3)):
        x = torch.linspace(-2, 2, prod(shape), dtype=torch.float64).reshape(shape)
        expected = torch.linalg.eigvalsh(
            base + torch.einsum("...i,ijk->...jk", x, features)
        )[..., eig_idx]
        assert model(x).shape == shape[:-1]
        torch.testing.assert_close(model(x), expected)
        if model.feature_shifts is not None:
            gradient, = torch.autograd.grad(model(x).sum(), model.feature_shifts)
            torch.testing.assert_close(gradient, x.reshape(-1, 3)[:, :1].sum(0))


@pytest.mark.parametrize("eig_idx", [0, 2, 4])
@torch.no_grad()
def test_trailing_features_are_monotone_and_preceding_features_can_decrease(model_factory,
    eig_idx
):
    model = model_factory(3, 5, eig_idx, n_monotone=2).double()
    generator = torch.Generator().manual_seed(12)
    model.base_tril.normal_(generator=generator)
    model.feature_tril.normal_(std=0.5, generator=generator)
    if model.feature_shifts is None:
        model.feature_tril[0].copy_(_pack(-torch.eye(5, dtype=torch.float64)))
    else:
        model.feature_tril[0].zero_()
        model.feature_shifts.fill_(-1)

    for feature in (1, 2):
        x = torch.full((101, 3), -0.7, dtype=torch.float64)
        x[:, feature] = torch.linspace(-4, 4, 101, dtype=torch.float64)
        assert torch.all(model(x).diff() >= -1e-10)

    x = torch.tensor([[-1.0, -2.0, 0.3], [2.0, 1.0, -1.0]], dtype=torch.float64)
    shifted = x.clone()
    shifted[:, 0] += 1.25
    torch.testing.assert_close(model(shifted), model(x) - 1.25)


@pytest.mark.parametrize("eig_idx", [0, 2, 4])
@pytest.mark.parametrize("radius", [0.1, 5.0])
@torch.no_grad()
def test_joint_initialization_preserves_gap_and_breaks_commutation(model_factory,
    eig_idx, radius
):
    model = make_seeded_model(
        lambda: model_factory(
            3, 5, eig_idx, n_monotone=2, init_radius=radius
        ),
        seed=12,
    ).double()
    base, features = model.coefficient_matrices()
    expected_spectrum = (torch.arange(5) - eig_idx).sign().double()
    torch.testing.assert_close(
        torch.linalg.eigvalsh(base), expected_spectrum, rtol=0, atol=1e-6
    )

    centers = features.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    perturbations = features - centers[:, None, None] * torch.eye(5)
    norms = torch.linalg.matrix_norm(perturbations, ord=2)
    bound = model.num_features**-0.5
    assert radius * norms.sum() <= 0.25 + 1e-5
    assert norms.amax() <= bound / 4 + 1e-6
    assert torch.all(centers[-model.n_monotone :] >= bound / 2 - 1e-6)
    assert torch.all(torch.linalg.eigvalsh(features[-model.n_monotone :]) > 0)
    assert torch.all(torch.linalg.matrix_norm(base @ features - features @ base) > 1e-6)

    bounds = torch.tensor([-radius, radius], dtype=torch.float64)
    corners = torch.cartesian_prod(bounds, bounds, bounds)
    eigenvalues = torch.linalg.eigvalsh(
        base + torch.einsum("...i,ijk->...jk", corners, features)
    )
    if eig_idx > 0:
        gaps = eigenvalues[:, eig_idx] - eigenvalues[:, eig_idx - 1]
        assert torch.all(gaps >= 0.5 - 1e-6)
    if eig_idx < model.dim - 1:
        gaps = eigenvalues[:, eig_idx + 1] - eigenvalues[:, eig_idx]
        assert torch.all(gaps >= 0.5 - 1e-6)


def test_monotone_initialization_is_seeded_without_ambient_rng_changes(model_factory):
    state = torch.random.get_rng_state().clone()
    first = make_seeded_model(
        lambda: model_factory(3, 5, n_monotone=2), seed=19
    )
    second = make_seeded_model(
        lambda: model_factory(3, 5, n_monotone=2), seed=19
    )

    baseline = make_seeded_model(
        lambda: KthEigvalMonotone(3, 5, n_monotone=2), seed=19
    )
    for actual, expected in zip(first.coefficient_matrices(), baseline.coefficient_matrices()):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(first.base_tril, baseline.base_tril, atol=0, rtol=0)
    assert torch.equal(torch.random.get_rng_state(), state)
    for name, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("num_features", "dim", "n_monotone"),
    [(1, 1, 0), (1, 1, 1), (2, 3, 0), (2, 3, 1), (2, 3, 2)],
)
def test_zero_partial_and_full_monotone_counts_support_forward_and_backward(model_factory,
    num_features, dim, n_monotone
):
    model = make_seeded_model(
        lambda: model_factory(num_features, dim, n_monotone=n_monotone),
        seed=3,
    )
    baseline = make_seeded_model(
        lambda: KthEigvalMonotone(num_features, dim, n_monotone=n_monotone), seed=3
    )
    for actual, expected in zip(model.coefficient_matrices(), baseline.coefficient_matrices()):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    _, features = model.coefficient_matrices()
    split = num_features - n_monotone
    if model.feature_shifts is None:
        torch.testing.assert_close(
            features[:split], model.tril_emb(model.feature_tril[:split])
        )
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


def test_monotone_model_trains_with_finite_gradients_and_metrics(model_factory):
    task = make_bivariate_task(
        lambda x: x[..., 0] + 2 * x[..., 1],
        lower=-2,
        upper=2,
        batch_size=8,
        val_size=16,
        test_size=25,
        validation_seed=2,
        train_seed=3,
    )
    model = make_seeded_model(
        lambda: model_factory(2, 3, n_monotone=2), seed=1
    )
    initial = model.feature_tril.detach().clone()
    metrics = fit_and_evaluate(
        task,
        model,
        objective=REGRESSION_OBJECTIVE,
        lr=1e-2,
        checkpoints=(8, 16, 32),
    )

    assert metrics["train_size"].tolist() == [8, 16, 32]
    assert np.isfinite(metrics[["val_rmse", "test_rmse", "train_seconds"]]).all().all()
    assert not torch.equal(model.feature_tril, initial)
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


@pytest.mark.parametrize("n_monotone", [-1, 4, 0.5])
def test_monotone_model_rejects_invalid_monotone_counts(model_factory, n_monotone):
    with pytest.raises(ValueError, match="n_monotone must be an integer"):
        model_factory(3, 5, n_monotone=n_monotone)


def test_monotone_model_rejects_wrong_input_shape(model_factory):
    model = model_factory(3, 5, n_monotone=2)
    with pytest.raises(ValueError, match=r"expected input shape \(\.\.\., 3\)"):
        model(torch.zeros(7, 2))


def test_gram_uses_raw_triangular_entries_and_supports_singular_coefficients(model_factory):
    model = model_factory(
        2, 3, n_monotone=2
    ).double()
    entries = torch.tensor([
        [-1., 2., 0., 3., -4., 0.],
        [0., 0., 0., 0., 0., 0.],
    ], dtype=torch.float64)
    factors = torch.tensor([
        [[-1., 0., 0.], [2., 0., 0.], [3., -4., 0.]],
        [[0., 0., 0.], [0., 0., 0.], [0., 0., 0.]],
    ], dtype=torch.float64)
    with torch.no_grad():
        model.feature_tril.copy_(entries)
    _, matrices = model.coefficient_matrices()
    torch.testing.assert_close(matrices, factors @ factors.mT)
    torch.testing.assert_close(
        matrices.diagonal(dim1=-2, dim2=-1).sum(-1), entries.square().sum(-1)
    )
    assert torch.linalg.eigvalsh(matrices).min() >= -1e-12


def test_gram_backward_matches_finite_differences_without_factorizations(model_factory, monkeypatch):
    model = model_factory(2, 3, n_monotone=1).double()
    x = torch.tensor([[.2, -.3], [-.5, .4]], dtype=torch.float64)

    def forbidden(*args, **kwargs):
        raise AssertionError("Gram evaluation must not factorize its coefficients")

    monkeypatch.setattr(torch.linalg, "eigh", forbidden)
    monkeypatch.setattr(torch.linalg, "cholesky", forbidden)
    names, parameters = zip(*model.named_parameters())
    assert torch.autograd.gradcheck(
        lambda *values: torch.func.functional_call(model, dict(zip(names, values)), (x,)),
        parameters,
    )
