"""Random target functions on an interval or a square.

The target family specifies which shape constraints hold by construction.
For example, a surface that is monotone in its second coordinate can still
vary freely in the first. This lets us test how well a model approximates
a function when only some inputs have a known monotone effect.

The random draws take place when we construct the function. Evaluating
it at new points does not resample its coefficients.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal

import numpy as np
import scipy.interpolate as interp

type ArrayTarget = Callable[[np.ndarray], np.ndarray]
type TargetKind = Literal["general", "monotone", "monotone-both", "convex"]


@dataclass(frozen=True)
class TargetSpec:
    """The family, complexity, domain and random seed of a target function.

    `complexity` specifies the number of grid points per axis. For
    `"monotone-both"` it specifies the number of B-spline coefficients
    per axis instead. Each coordinate ranges from `lower` to `upper`.
    """

    kind: TargetKind
    complexity: int
    seed: int
    lower: float = -4.0
    upper: float = 4.0


def make_target(spec: TargetSpec, *, input_dim: int = 1) -> ArrayTarget:
    """Construct the target function specified by `spec`.

    The returned function maps a NumPy array of shape `(n, input_dim)`
    to an array of shape `(n,)`, with one value per input point.

    For curves (`input_dim=1`), the available families are `"general"`,
    `"monotone"` and `"convex"`. For surfaces (`input_dim=2`), `"general"`
    leaves the shape unrestricted, `"monotone"` constrains only the second
    coordinate and `"monotone-both"` constrains both coordinates.
    """
    factories = {
        (1, "general"): random_general_1d,
        (1, "monotone"): random_monotone_1d,
        (1, "convex"): random_convex_1d,
        (2, "general"): random_general_2d,
        (2, "monotone"): random_monotone_2d,
        (2, "monotone-both"): random_monotone_both_2d,
    }
    factory = factories[input_dim, spec.kind]
    return factory(
        spec.complexity,
        lower=spec.lower,
        upper=spec.upper,
        rng=np.random.default_rng(spec.seed),
    )


make_bivariate_target = partial(make_target, input_dim=2)


def random_general_1d(
    complexity: int,
    *,
    lower: float = -4.0,
    upper: float = 4.0,
    rng: np.random.Generator | None = None,
) -> ArrayTarget:
    """Return a natural cubic spline through independent Gaussian values on a uniform grid."""
    if rng is None:
        rng = np.random.default_rng(42)

    knots = np.linspace(lower, upper, complexity)
    values = rng.normal(0.0, 1.0, size=complexity)
    spline = interp.CubicSpline(knots, values, bc_type="natural", extrapolate=True)
    return lambda x_np: _eval_1d(spline, x_np)


def random_monotone_1d(
    complexity: int,
    *,
    lower: float = -4.0,
    upper: float = 4.0,
    rng: np.random.Generator | None = None,
) -> ArrayTarget:
    """Return an increasing curve through `complexity` equally spaced grid points.

    We take cumulative sums of independent lognormal increments and
    standardize the resulting values. Piecewise cubic Hermite interpolation
    (PCHIP) preserves monotonicity between the grid points.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    knots = np.linspace(lower, upper, complexity)
    increments = np.exp(rng.normal(0.0, 1.0, size=complexity))
    values = _standardize(np.cumsum(increments))
    spline = interp.PchipInterpolator(knots, values, extrapolate=True)
    return lambda x_np: _eval_1d(spline, x_np)


def random_convex_1d(
    complexity: int,
    *,
    lower: float = -4.0,
    upper: float = 4.0,
    rng: np.random.Generator | None = None,
) -> ArrayTarget:
    """Return a convex, piecewise linear function on a uniform grid.

    We generate increasing slopes by taking cumulative sums of positive
    lognormal increments.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    knots = np.linspace(lower, upper, complexity)
    dx = np.diff(knots)
    slopes = np.cumsum(np.exp(rng.normal(0.0, 0.5, size=complexity - 1)))
    values = np.r_[0.0, np.cumsum(slopes * dx)]
    values = _standardize(values)
    spline = interp.make_interp_spline(knots, values, k=1)
    return lambda x_np: _eval_1d(spline, x_np)


def _eval_1d(spline: Callable[[np.ndarray], np.ndarray], x_np: np.ndarray) -> np.ndarray:
    """Evaluate a univariate spline and restore the batch shape of the input."""
    x = np.asarray(x_np, dtype=float)
    y = np.asarray(spline(x.reshape(-1)), dtype=float)
    if x.ndim > 0 and x.shape[-1] == 1:
        return y.reshape(x.shape[:-1])
    return y.reshape(x.shape)


def random_general_2d(
    complexity: int,
    *,
    lower: float = -4.0,
    upper: float = 4.0,
    rng: np.random.Generator | None = None,
) -> ArrayTarget:
    """Return a surface that interpolates independent Gaussian values on a square grid.

    We use cubic interpolation when there are at least four points on
    each axis and linear interpolation on coarser grids.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    knots = np.linspace(lower, upper, complexity)
    values = rng.normal(0.0, 1.0, size=(complexity, complexity))
    method = "cubic" if complexity >= 4 else "linear"
    return interp.RegularGridInterpolator((knots, knots), values, method=method)


def random_monotone_2d(
    complexity: int,
    *,
    lower: float = -4.0,
    upper: float = 4.0,
    rng: np.random.Generator | None = None,
) -> ArrayTarget:
    """Return a surface that is nondecreasing in its second coordinate.

    At each grid point κᵢ along the first axis, we construct an increasing
    curve pᵢ along the second axis. We use cumulative sums of independent
    lognormal increments and standardize the grid with a single mean and
    standard deviation. Piecewise cubic Hermite interpolation (PCHIP)
    preserves monotonicity within each slice.

    To preserve monotonicity between slices, we interpolate with weights
    that depend only on x₁. For κᵢ ≤ x₁ ≤ κᵢ₊₁, we set

        t = (x₁ − κᵢ) / (κᵢ₊₁ − κᵢ),
        w(t) = 6t⁵ − 15t⁴ + 10t³,
        f(x₁, x₂) = (1 − w(t))pᵢ(x₂) + w(t)pᵢ₊₁(x₂).

    Since w′(t) = 30t²(1 − t)² ≥ 0, w increases from 0 to 1. For fixed
    x₁ the result is therefore a convex combination of increasing functions
    of x₂. The first two derivatives of w vanish at both endpoints, so the
    surface is C² in x₁ and inherits C¹ continuity in x₂ from PCHIP.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    knots = np.linspace(lower, upper, complexity)
    values = np.cumsum(np.exp(rng.normal(0.0, 1.0, size=(complexity, complexity))), axis=1)
    rows = interp.PchipInterpolator(knots, _standardize(values).T, axis=0, extrapolate=False)

    def target(x_np: np.ndarray) -> np.ndarray:
        x = np.asarray(x_np, dtype=float)
        x1 = x[..., 0]
        left = np.clip(
            np.searchsorted(knots, x1, side="right") - 1,
            0,
            complexity - 2,
        )
        t = (x1 - knots[left]) / (knots[left + 1] - knots[left])
        # Quintic smootherstep: a C2 convex blend between the adjacent rows.
        weight = t**3 * (10.0 + t * (-15.0 + 6.0 * t))
        row_values = rows(x[..., 1])
        left_values = np.take_along_axis(row_values, left[..., None], axis=-1)[..., 0]
        right_values = np.take_along_axis(row_values, (left + 1)[..., None], axis=-1)[..., 0]
        return np.asarray((1.0 - weight) * left_values + weight * right_values)

    return target


def random_monotone_both_2d(
    complexity: int,
    *,
    lower: float = -4.0,
    upper: float = 4.0,
    rng: np.random.Generator | None = None,
) -> ArrayTarget:
    """Return a tensor-product cubic B-spline that increases in both coordinates.

    We use a sufficient condition for monotonicity of a B-spline. Each
    partial derivative is a linear combination of adjacent coefficient
    differences along the corresponding axis, with nonnegative weights.
    It therefore suffices to make the coefficients increase along every
    row and column.

    Starting at zero, we accumulate lognormal increments along the first
    row and column. At each interior position we add a fresh increment to
    the larger of the coefficients immediately above and to the left.
    This preserves both orderings while allowing the mixed partial
    derivative to take either sign.

    `complexity` specifies the number of coefficients per axis and must
    be at least four. We use clamped cubic splines with simple, equally
    spaced interior knots for C² continuity. The function returns `NaN`
    outside the square.
    """
    if complexity < 4:
        raise ValueError("cubic B-splines require complexity >= 4")
    if rng is None:
        rng = np.random.default_rng(42)

    coefficients = rng.lognormal(size=(complexity, complexity))
    coefficients[0, 0] = 0
    coefficients[0, :] = np.cumsum(coefficients[0, :])
    coefficients[:, 0] = np.cumsum(coefficients[:, 0])
    for i in range(1, complexity):
        for j in range(1, complexity):
            coefficients[i, j] += max(coefficients[i - 1, j], coefficients[i, j - 1])
    coefficients = _standardize(coefficients)

    knots = np.r_[
        np.repeat(lower, 3),
        np.linspace(lower, upper, complexity - 2),
        np.repeat(upper, 3),
    ]
    basis = interp.BSpline(knots, np.eye(complexity), k=3, extrapolate=False)

    def target(x_np: np.ndarray) -> np.ndarray:
        x = np.asarray(x_np, dtype=float)
        return np.einsum("...i,ij,...j->...", basis(x[..., 0]), coefficients, basis(x[..., 1]))

    return target


def _standardize(values: np.ndarray) -> np.ndarray:
    """Center and scale the entire grid with a single mean and standard deviation."""
    std = values.std()
    if std == 0:
        return values - values.mean()
    return (values - values.mean()) / std
