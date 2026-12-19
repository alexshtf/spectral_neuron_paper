"""Tests of sparse prediction and differentiation.

Small inputs let us evaluate the defining sums explicitly and compare
the resulting predictions and gradients with the sparse implementation.
"""

import pytest
import torch

from paper.models import (
    FactorizationMachine,
    SparseLinear,
    SparseSpectralNeuron,
    SpectralNeuron,
    make_seeded_model,
    matched_fm_rank,
)

# Shared input conventions and capacity


def test_sparse_models_preserve_leading_shape():
    feature_ids = torch.tensor([[[0, 1], [2, 3]], [[1, 2], [3, 4]]])
    feature_values = torch.ones_like(feature_ids, dtype=torch.float32)

    assert SparseLinear(5, 2)(feature_ids, feature_values).shape == (2, 2)
    assert FactorizationMachine(5, 2, rank=3)(feature_ids, feature_values).shape == (2, 2)
    spectral = SparseSpectralNeuron(5, num_fields=2, dim=3)
    assert spectral(feature_ids, feature_values).shape == (2, 2)


def test_sparse_models_treat_implicit_values_as_unit_weights():
    feature_ids = torch.tensor([[0, 1, 2]])
    unit_weights = torch.ones_like(feature_ids, dtype=torch.float32)

    for model in (
        SparseLinear(3, 3),
        FactorizationMachine(3, 3, rank=2),
        SparseSpectralNeuron(3, num_fields=3, dim=3),
    ):
        assert torch.allclose(model(feature_ids), model(feature_ids, unit_weights))


@pytest.mark.parametrize("dim", [3, 5, 9, 15])
def test_fm_and_spectral_match_parameters_per_feature(dim):
    num_features = 17
    parameters_per_feature = dim * (dim + 1) // 2
    fm = FactorizationMachine(
        num_features,
        num_fields=3,
        rank=matched_fm_rank(dim),
    )
    spectral = SparseSpectralNeuron(num_features, num_fields=3, dim=dim)

    fm_lookup_parameters = fm.weight.weight.numel() + fm.embedding.weight.numel()
    spectral_lookup_parameters = spectral.feature_tril.weight.numel()

    assert fm_lookup_parameters == spectral_lookup_parameters
    assert spectral_lookup_parameters == parameters_per_feature * num_features


# Forward passes against direct sums


def test_factorization_machine_matches_pairwise_definition():
    model = FactorizationMachine(num_features=4, num_fields=3, rank=2)
    with torch.no_grad():
        model.bias.fill_(0.25)
        model.weight.weight.copy_(torch.tensor([[1.0], [2.0], [3.0], [4.0]]))
        model.embedding.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 4.0], [0.0, 0.0]]))

    ids = torch.tensor([[0, 1, 2]])
    values = torch.tensor([[1.0, 2.0, 0.5]])
    vectors = model.embedding(ids[0]) * values[0, :, None]
    expected_interaction = sum(
        torch.dot(vectors[i], vectors[j]) for i in range(3) for j in range(i + 1, 3)
    )
    expected = 0.25 + 1.0 + 2.0 * 2.0 + 0.5 * 3.0 + expected_interaction

    assert torch.allclose(model(ids, values), expected.reshape(1))


def test_sparse_spectral_model_sums_feature_matrices():
    model = SparseSpectralNeuron(num_features=3, num_fields=2, dim=2)
    sqrt_2 = 2**0.5
    with torch.no_grad():
        model.base_tril.copy_(torch.tensor([1.0, 0.0, 2.0]))
        model.feature_tril.weight.copy_(
            torch.tensor(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, sqrt_2, 0.0],
                    [0.0, sqrt_2, 3.0],
                ]
            )
        )

    ids = torch.tensor([[0, 2]])
    values = torch.tensor([[2.0, 0.5]])
    expected = torch.linalg.eigvalsh(torch.tensor([[3.0, 0.5], [0.5, 3.5]]))[1]

    assert torch.allclose(model(ids, values), expected.reshape(1))


# Spectral initialization and sparse parameter updates


@pytest.mark.parametrize("num_features", [13, 1009])
@torch.no_grad()
def test_sparse_initialization_controls_any_active_sum(num_features):
    model = make_seeded_model(
        SparseSpectralNeuron,
        num_features,
        num_fields=2,
        dim=3,
        init_radius=5,
        seed=23,
    ).double()
    base = model.embedding(model.base_tril)
    features = model.embedding(model.feature_tril.weight)
    diagonals = features.diagonal(dim1=-2, dim2=-1)
    assert torch.equal(features, torch.diag_embed(diagonals))
    jitter = 1 / (20 * model.num_fields)
    assert torch.all(diagonals.amax(-1) - diagonals.amin(-1) <= 2 * jitter + 1e-6)
    assert diagonals.abs().amax() <= model.num_fields**-0.5 + jitter
    assert torch.all(torch.linalg.matrix_norm(base @ features - features @ base) > 1e-6)

    last = num_features - 1
    ids = torch.tensor([[0, 0], [num_features // 2, last], [last, last]])
    values = torch.tensor([[5.0, -5.0], [-5.0, -5.0], [5.0, 5.0]])
    pencils = base + (features[ids] * values[..., None, None]).sum(dim=-3)
    gaps = torch.linalg.eigvalsh(pencils).diff(dim=-1)
    assert gaps.amin() >= 0.5 - 1e-6


@pytest.mark.parametrize("eig_idx", [0, 1, 2])
def test_sparse_inputs_match_dense_values_and_gradients(eig_idx):
    dense = SpectralNeuron(5, 3, eig_idx, n_monotone=0).double()
    sparse = SparseSpectralNeuron(5, num_fields=3, dim=3, eig_idx=eig_idx).double()
    with torch.no_grad():
        sparse.base_tril.copy_(dense.base_tril)
        sparse.feature_tril.weight.copy_(dense.feature_tril)
    ids = torch.tensor([[[0, 1, 0], [1, 1, 0]], [[0, 0, 4], [1, 0, 4]]])
    values = torch.linspace(-2, 2, ids.numel(), dtype=torch.float64).reshape_as(ids)
    x = torch.zeros(2, 2, 5, dtype=torch.float64).scatter_add(-1, ids, values)

    actual = sparse(ids, values)
    expected = dense(x)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    gradient = sparse.feature_tril.weight.grad
    assert gradient.is_sparse
    assert set(gradient.coalesce().indices()[0].tolist()) == {0, 1, 4}
    torch.testing.assert_close(gradient.to_dense(), dense.feature_tril.grad)
    torch.testing.assert_close(sparse.base_tril.grad, dense.base_tril.grad)

    before = sparse.feature_tril.weight.detach().clone()
    torch.optim.SparseAdam(sparse.feature_tril.parameters(), lr=0.01).step()
    assert torch.equal(before[2:4], sparse.feature_tril.weight[2:4])
    assert not torch.equal(before, sparse.feature_tril.weight)
