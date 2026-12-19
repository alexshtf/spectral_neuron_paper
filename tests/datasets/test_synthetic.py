"""Synthetic tasks use a fixed test grid and reproducible training samples."""

import numpy as np
import pytest
import torch

from paper.datasets.synthetic import SyntheticTask, TargetSpec, make_target

# Bivariate test grid


def test_bivariate_task_requires_a_perfect_square_test_size():
    with pytest.raises(ValueError, match="perfect square"):
        SyntheticTask(
            lambda x: x[..., 0],
            input_dim=2,
            lower=-1.0,
            upper=1.0,
            batch_size=4,
            val_size=3,
            test_size=8,
            validation_seed=2,
            train_seed=3,
        )


def test_bivariate_task_uses_a_square_tensor_product_test_grid():
    spec = TargetSpec("general", 5, seed=1, input_dim=2, lower=-1, upper=1)
    task = SyntheticTask.from_spec(
        spec,
        batch_size=4,
        val_size=3,
        test_size=9,
        validation_seed=2,
        train_seed=3,
    )

    grid = np.linspace(-1.0, 1.0, 3)
    expected = np.array([(x1, x2) for x1 in grid for x2 in grid])
    assert task.input_dim == 2
    assert task.validation[0].shape == (3, 2)
    x, y = task.test
    np.testing.assert_allclose(x.numpy(), expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y.numpy(), make_target(spec)(expected), rtol=1e-6, atol=1e-6)


# Training samples and observation noise


def test_training_inputs_match_across_noise_levels():
    ((noiseless, _),) = _identity_task(0.0).training_blocks([12])
    ((noisy, _),) = _identity_task(0.1).training_blocks([12])
    torch.testing.assert_close(noiseless, noisy)


def _identity_task(noise_std):
    return SyntheticTask(
        lambda x: x[..., 0],
        input_dim=1,
        lower=-1.0,
        upper=1.0,
        batch_size=4,
        val_size=3,
        test_size=5,
        validation_seed=0,
        train_seed=1,
        noise_std=noise_std,
    )


@pytest.mark.parametrize("noise_std", [0.0, 0.1])
@pytest.mark.parametrize(
    ("input_dim", "kind"),
    [(1, "general"), (1, "monotone"), (2, "general"), (2, "monotone"), (2, "monotone-both")],
)
def test_prepared_training_data_matches_seeded_minibatch_stream(input_dim, kind, noise_std):
    spec = TargetSpec(kind, complexity=5, seed=2, input_dim=input_dim)
    target = make_target(spec)
    task = SyntheticTask.from_spec(
        spec,
        batch_size=4,
        val_size=3,
        test_size=9,
        validation_seed=2,
        train_seed=3,
        noise_std=noise_std,
    )
    # A partial final batch exercises the same RNG sequence and output slices.
    batches = list(task.training_blocks([4, 8, 11]))
    rng = np.random.default_rng(3)
    assert [len(y) for _, y in batches] == [4, 4, 3]
    for x, y in batches:
        expected_x = rng.uniform(-4, 4, size=(len(y), task.input_dim))
        expected_y = target(expected_x) + rng.normal(0, noise_std, size=len(y))
        torch.testing.assert_close(x, torch.as_tensor(expected_x, dtype=x.dtype), rtol=0, atol=0)
        torch.testing.assert_close(y, torch.as_tensor(expected_y, dtype=y.dtype), rtol=0, atol=0)
