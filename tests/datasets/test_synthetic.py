"""The test set covers a fixed grid while training draws a reproducible stream."""

import numpy as np
import pytest
import torch

from paper.datasets.synthetic import (
    TargetSpec,
    make_bivariate_target,
    make_bivariate_task,
    make_target,
    make_univariate_task,
)

# Bivariate test grid


def test_bivariate_task_requires_a_perfect_square_test_size():
    with pytest.raises(ValueError, match="perfect square"):
        make_bivariate_task(
            lambda x: x[..., 0],
            lower=-1.0,
            upper=1.0,
            batch_size=4,
            val_size=3,
            test_size=8,
            validation_seed=2,
            train_seed=3,
        )


def test_bivariate_task_uses_a_square_tensor_product_test_grid():
    target = make_bivariate_target(TargetSpec(kind="general", complexity=5, seed=1))
    task = make_bivariate_task(
        target,
        lower=-1.0,
        upper=1.0,
        batch_size=4,
        val_size=3,
        test_size=9,
        validation_seed=2,
        train_seed=3,
    )

    grid = np.linspace(-1.0, 1.0, 3)
    expected = np.array([(x1, x2) for x1 in grid for x2 in grid])
    assert task.input_dim == 2
    assert task.x_val.shape == (3, 2)
    np.testing.assert_allclose(task.x_test.numpy(), expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(task.y_test.numpy(), target(expected), rtol=1e-6, atol=1e-6)


# Training samples and observation noise


def test_training_inputs_match_across_noise_levels():
    noiseless = _identity_task(0.0).train_batches(12)
    noisy = _identity_task(0.1).train_batches(12)

    for _ in range(3):
        (x_noiseless,), _ = next(noiseless)
        (x_noisy,), _ = next(noisy)
        torch.testing.assert_close(x_noiseless, x_noisy)


def _identity_task(noise_std):
    return make_univariate_task(
        lambda x: x[..., 0],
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
    ("make_task", "make_function", "kind"),
    [
        (make_univariate_task, make_target, "general"),
        (make_univariate_task, make_target, "monotone"),
        (make_bivariate_task, make_bivariate_target, "general"),
        (make_bivariate_task, make_bivariate_target, "monotone"),
        (make_bivariate_task, make_bivariate_target, "monotone-both"),
    ],
)
def test_prepared_training_data_matches_seeded_minibatch_stream(
    make_task, make_function, kind, noise_std
):
    target = make_function(TargetSpec(kind, complexity=5, seed=2))
    task = make_task(
        target,
        lower=-4,
        upper=4,
        batch_size=4,
        val_size=3,
        test_size=9,
        validation_seed=2,
        train_seed=3,
        noise_std=noise_std,
    )
    # A partial final batch exercises the same RNG sequence and output slices.
    batches = list(task.train_batches(11))
    rng = np.random.default_rng(3)
    assert [len(y) for _, y in batches] == [4, 4, 3]
    for (x,), y in batches:
        expected_x = rng.uniform(-4, 4, size=(len(y), task.input_dim))
        expected_y = target(expected_x) + rng.normal(0, noise_std, size=len(y))
        torch.testing.assert_close(x, torch.as_tensor(expected_x, dtype=x.dtype), rtol=0, atol=0)
        torch.testing.assert_close(y, torch.as_tensor(expected_y, dtype=y.dtype), rtol=0, atol=0)
