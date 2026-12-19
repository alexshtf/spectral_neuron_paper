"""Tests of model sizing, reproducible initialization and the formulas used by dense predictors."""

from itertools import product

import torch

from paper.models import (
    SmoothMinMax,
    SymmetricEmbedding,
    make_seeded_model,
    matched_mlp_width,
    mlp_parameter_count,
)

# Matching MLP widths to a parameter budget


def test_matched_width_uses_smaller_width_to_break_ties():
    assert mlp_parameter_count(2, 1, 1) == 5
    assert mlp_parameter_count(2, 2, 1) == 9
    assert matched_mlp_width(2, 1, 7) == 1
    assert matched_mlp_width(28, 3, 1) == 1


def test_matched_width_agrees_with_brute_force():
    inputs = (1, 2, 7, 28)
    depths = (1, 2, 3, 5)
    budgets = (1, 2, 7, 31, 100, 499)
    for input_dim, depth, target in product(inputs, depths, budgets):
        # In a tie the smaller width wins because it is the second sort key.
        _, expected = min(
            (abs(mlp_parameter_count(input_dim, width, depth) - target), width)
            for width in range(1, target + 2)
        )
        assert matched_mlp_width(input_dim, depth, target) == expected


# Seeded construction, matrix coordinates and smooth min-max predictions


def test_make_seeded_model_is_reproducible_without_changing_the_ambient_rng():
    state = torch.random.get_rng_state().clone()

    first = make_seeded_model(torch.nn.Linear, 3, 2, seed=3)
    second = make_seeded_model(torch.nn.Linear, 3, 2, seed=3)

    assert torch.equal(torch.random.get_rng_state(), state)
    for first_parameter, second_parameter in zip(
        first.parameters(), second.parameters(), strict=True
    ):
        torch.testing.assert_close(first_parameter, second_parameter)


def test_symmetric_embedding_is_isometric():
    embed = SymmetricEmbedding(4)
    x = torch.randn(3, 4 * 5 // 2)

    mat = embed(x)

    assert mat.shape == (3, 4, 4)
    assert torch.allclose(mat, mat.transpose(-1, -2))
    torch.testing.assert_close(mat.square().sum(dim=(-2, -1)), x.square().sum(dim=-1))
    torch.testing.assert_close(embed.pack(mat), x)


def test_smm_smooth_minimum_of_group_maxima_and_partial_monotonicity():
    model = make_seeded_model(SmoothMinMax, 3, groups=3, width=2, n_monotone=2, seed=7).double()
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
