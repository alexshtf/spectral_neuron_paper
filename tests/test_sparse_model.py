import pytest
import torch

from paper.models import KthEigvalMonotone, SparseKthEigval, make_seeded_model


@pytest.mark.parametrize("eig_idx", [0, 1, 2])
def test_sparse_inputs_match_dense_values_and_gradients(eig_idx):
    dense = KthEigvalMonotone(5, 3, eig_idx, n_monotone=0).double()
    sparse = SparseKthEigval(5, num_fields=3, dim=3, eig_idx=eig_idx).double()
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


@pytest.mark.parametrize("num_features", [13, 1009])
@torch.no_grad()
def test_sparse_initialization_controls_any_active_sum(num_features):
    model = make_seeded_model(
        lambda: SparseKthEigval(num_features, num_fields=2, dim=3, init_radius=5),
        seed=23,
    ).double()
    base = model.tril_emb(model.base_tril)
    features = model.tril_emb(model.feature_tril.weight)
    centers = features.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    perturbations = features - centers[:, None, None] * torch.eye(3)
    norms = torch.linalg.matrix_norm(perturbations)
    assert 5 * model.num_fields * norms.amax() <= 0.25 + 1e-6
    assert centers.abs().amax() <= model.num_fields**-0.5 + 1e-6
    assert torch.all(torch.linalg.matrix_norm(base @ features - features @ base) > 1e-6)

    last = num_features - 1
    ids = torch.tensor([[0, 0], [num_features // 2, last], [last, last]])
    values = torch.tensor([[5.0, -5.0], [-5.0, -5.0], [5.0, 5.0]])
    pencils = base + (features[ids] * values[..., None, None]).sum(dim=-3)
    gaps = torch.linalg.eigvalsh(pencils).diff(dim=-1)
    assert gaps.amin() >= 0.5 - 1e-6
