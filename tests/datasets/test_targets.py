"""Tests of reproducibility and shape constraints for synthetic targets.

Evaluating between grid points lets us check that interpolation preserves
the required properties of each curve or surface.
"""

import numpy as np
import pytest

from paper.datasets.synthetic import (
    TargetSpec,
    make_bivariate_target,
    make_target,
)
from paper.datasets.synthetic.targets import random_monotone_2d, random_monotone_both_2d

# Univariate curves


def test_target_seed_reproducible():
    spec = TargetSpec(kind="general", complexity=6, seed=123)
    x = np.linspace(spec.lower, spec.upper, 100)

    y1 = make_target(spec)(x)
    y2 = make_target(spec)(x)

    np.testing.assert_allclose(y1, y2)


def test_monotone_target_is_monotone_on_grid():
    spec = TargetSpec(kind="monotone", complexity=8, seed=123)
    x = np.linspace(spec.lower, spec.upper, 500)
    y = make_target(spec)(x)

    assert np.all(np.diff(y) >= -1e-10)


def test_convex_target_is_convex_on_grid():
    spec = TargetSpec(kind="convex", complexity=8, seed=123)
    x = np.linspace(spec.lower, spec.upper, 500)
    y = make_target(spec)(x)

    assert np.all(np.diff(y, n=2) >= -1e-10)


# Surfaces monotone in the second input


def test_monotone_2d_target_is_reproducible():
    points = np.array([[-2.0, -1.0], [0.0, 0.5], [3.0, 2.0]])
    y1 = random_monotone_2d(5, rng=np.random.default_rng(123))(points)
    y2 = random_monotone_2d(5, rng=np.random.default_rng(123))(points)

    np.testing.assert_allclose(y1, y2)


@pytest.mark.parametrize("complexity", [2, 5, 10])
def test_monotone_2d_target_is_monotone_in_second_coordinate(complexity):
    target = random_monotone_2d(complexity, rng=np.random.default_rng(123))
    x1, x2 = np.meshgrid(np.linspace(-4.0, 4.0, 51), np.linspace(-4.0, 4.0, 101), indexing="ij")
    values = target(np.stack((x1, x2), axis=-1))

    assert values.shape == x1.shape
    assert np.all(np.diff(values, axis=1) >= -1e-10)


def test_monotone_2d_target_is_nonlinear_in_second_coordinate():
    target = random_monotone_2d(10, rng=np.random.default_rng(123))
    x2 = np.linspace(-4.0, 4.0, 101)
    values = target(np.column_stack((np.zeros_like(x2), x2)))
    chord = np.linspace(values[0], values[-1], values.size)

    assert np.max(np.abs(values - chord)) > 0.1


# Tensor-product splines monotone in both inputs


def test_monotone_both_target_requires_enough_coefficients_for_a_cubic():
    with pytest.raises(ValueError, match="complexity >= 4"):
        random_monotone_both_2d(3)


def test_monotone_both_target_is_reproducible_and_seed_dependent():
    points = np.random.default_rng(17).uniform(-4, 4, size=(32, 2))
    first = make_bivariate_target(TargetSpec("monotone-both", 9, 123))(points)
    repeated = make_bivariate_target(TargetSpec("monotone-both", 9, 123))(points)
    different = make_bivariate_target(TargetSpec("monotone-both", 9, 124))(points)

    np.testing.assert_array_equal(first, repeated)
    assert not np.allclose(first, different)


@pytest.mark.parametrize("complexity", [4, 5, 9, 13])
def test_monotone_both_target_preserves_order_on_both_axes(complexity):
    spec = TargetSpec("monotone-both", complexity, seed=123, lower=-2, upper=3)
    target = make_bivariate_target(spec)
    grid = np.linspace(spec.lower, spec.upper, 101)
    points = np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1)
    values = target(points)

    assert values.shape == points.shape[:-1]
    assert np.isfinite(values).all()
    assert np.all(np.diff(values, axis=0) >= -1e-12)
    assert np.all(np.diff(values, axis=1) >= -1e-12)
    np.testing.assert_allclose(target(points.reshape(-1, 2)), values.ravel())
    np.testing.assert_allclose(target(points[0, 0]), values[0, 0])


def test_monotone_both_target_allows_both_signs_of_interaction():
    target = random_monotone_both_2d(9, rng=np.random.default_rng(123))
    grid = np.linspace(-4, 4, 101)
    values = target(np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1))
    mixed = np.diff(np.diff(values, axis=0), axis=1)

    # Detect accidental additivity or supermodularity from double cumulative sums.
    assert mixed.min() < -1e-4
    assert mixed.max() > 1e-4


def test_monotone_both_target_is_c2_across_interior_knots():
    target = random_monotone_both_2d(9, rng=np.random.default_rng(123))
    knots = np.linspace(-4, 4, 7)[1:-1]
    h = 1e-4
    for axis in (0, 1):
        points = np.full((len(knots), 5, 2), 0.3)
        points[..., axis] = knots[:, None] + h * np.arange(-2, 3)
        values = target(points)
        first = np.diff(values, axis=-1) / h
        second = np.diff(values, n=2, axis=-1) / h**2

        np.testing.assert_allclose(first[:, 1], first[:, 2], atol=1e-4)
        np.testing.assert_allclose(second[:, 0], second[:, 2], atol=2e-4)
