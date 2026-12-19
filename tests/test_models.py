import pytest
import torch

from paper.models import (
    FactorizationMachine,
    SmoothMinMax,
    SparseKthEigval,
    SparseLinear,
    TrilEmbed,
    make_seeded_model,
    matched_fm_rank,
)


def test_make_seeded_model_is_reproducible_without_changing_the_ambient_rng():
    torch.manual_seed(17)
    state = torch.random.get_rng_state().clone()

    first = make_seeded_model(lambda: torch.nn.Linear(3, 2), seed=3)
    second = make_seeded_model(lambda: torch.nn.Linear(3, 2), seed=3)

    assert torch.equal(torch.random.get_rng_state(), state)
    for first_parameter, second_parameter in zip(
        first.parameters(), second.parameters(), strict=True
    ):
        torch.testing.assert_close(first_parameter, second_parameter)


def test_smm_smooth_minimum_of_group_maxima_and_partial_monotonicity():
    model = make_seeded_model(
        lambda: SmoothMinMax(3, groups=3, width=2, n_monotone=2), seed=7
    ).double()
    with torch.no_grad():
        model.raw_weight[:, 0].fill_(-0.5)
        model.log_beta.fill_(0.4)
    x = torch.linspace(-0.5, 0.5, 12, dtype=torch.float64).view(2, 2, 3)
    x.requires_grad_()
    # Direct evaluation on small inputs, independently of the log-sum-exp code.
    beta = model.log_beta.exp()
    weight = model.raw_weight.detach().clone()
    weight[:, 1:] = weight[:, 1:].exp()
    planes = (x @ weight.T + model.bias).reshape(2, 2, 3, 2)
    maxima = (beta * planes).exp().sum(-1).log() / beta
    expected = -(-beta * maxima).exp().sum(-1).log() / beta
    scores = model(x)
    torch.testing.assert_close(scores, expected)
    torch.testing.assert_close(model(x[0, 0]), expected[0, 0])
    scores.sum().backward()
    assert (x.grad[..., 0] < 0).all()
    assert (x.grad[..., 1:] > 0).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.log_beta.grad.abs() > 0
    assert torch.isfinite(model(1e4 * x)).all()


def test_tril_embed_is_isometric():
    embed = TrilEmbed(4)
    x = torch.randn(3, 4 * 5 // 2)

    mat = embed(x)

    assert mat.shape == (3, 4, 4)
    assert torch.allclose(mat, mat.transpose(-1, -2))
    torch.testing.assert_close(
        mat.square().sum(dim=(-2, -1)), x.square().sum(dim=-1)
    )
    torch.testing.assert_close(embed.pack(mat), x)


def test_sparse_models_preserve_leading_shape():
    feature_ids = torch.tensor([[[0, 1], [2, 3]], [[1, 2], [3, 4]]])
    feature_values = torch.ones_like(feature_ids, dtype=torch.float32)

    assert SparseLinear(5, 2)(feature_ids, feature_values).shape == (2, 2)
    assert (
        FactorizationMachine(5, 2, rank=3)(feature_ids, feature_values).shape
        == (2, 2)
    )
    spectral = SparseKthEigval(5, num_fields=2, dim=3)
    assert spectral(feature_ids, feature_values).shape == (2, 2)


def test_sparse_models_treat_implicit_values_as_unit_weights():
    feature_ids = torch.tensor([[0, 1, 2]])
    unit_weights = torch.ones_like(feature_ids, dtype=torch.float32)

    for model in (
        SparseLinear(3, 3),
        FactorizationMachine(3, 3, rank=2),
        SparseKthEigval(3, num_fields=3, dim=3),
    ):
        assert torch.allclose(
            model(feature_ids), model(feature_ids, unit_weights)
        )


@pytest.mark.parametrize("dim", [3, 5, 9, 15])
def test_fm_and_spectral_match_parameters_per_feature(dim):
    num_features = 17
    parameters_per_feature = dim * (dim + 1) // 2
    fm = FactorizationMachine(
        num_features,
        num_fields=3,
        rank=matched_fm_rank(dim),
    )
    spectral = SparseKthEigval(num_features, num_fields=3, dim=dim)

    fm_lookup_parameters = fm.weight.weight.numel() + fm.embedding.weight.numel()
    spectral_lookup_parameters = spectral.feature_tril.weight.numel()

    assert fm_lookup_parameters == spectral_lookup_parameters
    assert spectral_lookup_parameters == parameters_per_feature * num_features


def test_factorization_machine_matches_pairwise_definition():
    model = FactorizationMachine(num_features=4, num_fields=3, rank=2)
    with torch.no_grad():
        model.bias.fill_(0.25)
        model.weight.weight.copy_(torch.tensor([[1.0], [2.0], [3.0], [4.0]]))
        model.embedding.weight.copy_(
            torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 4.0], [0.0, 0.0]])
        )

    ids = torch.tensor([[0, 1, 2]])
    values = torch.tensor([[1.0, 2.0, 0.5]])
    vectors = model.embedding(ids[0]) * values[0, :, None]
    expected_interaction = sum(
        torch.dot(vectors[i], vectors[j])
        for i in range(3)
        for j in range(i + 1, 3)
    )
    expected = 0.25 + 1.0 + 2.0 * 2.0 + 0.5 * 3.0 + expected_interaction

    assert torch.allclose(model(ids, values), expected.reshape(1))


def test_sparse_spectral_model_sums_feature_matrices():
    model = SparseKthEigval(num_features=3, num_fields=2, dim=2)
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
