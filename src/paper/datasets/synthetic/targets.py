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
from typing import Literal

import numpy as np
import scipy.interpolate as interp

type ArrayTarget = Callable[[np.ndarray], np.ndarray]
type TargetKind = Literal["general", "monotone", "monotone-both", "convex"]


@dataclass(frozen=True)
class TargetSpec:
    """The family, complexity, domain and random seed of a target function.

    The input dimension selects a curve (`input_dim=1`) or a surface
    (`input_dim=2`). Each coordinate ranges from `lower` to `upper`.
    For a surface monotone in both coordinates, `complexity` counts
    B-spline coefficients along each axis. For all other families it
    counts interpolation points along each axis.
    """

    kind: TargetKind
    complexity: int
    seed: int
    lower: float = -4.0
    upper: float = 4.0
    input_dim: int = 1


def make_target(spec: TargetSpec) -> ArrayTarget:
    """Construct the target function specified by `spec`.

    The returned function maps a NumPy array of shape `(n, input_dim)`
    to an array of shape `(n,)`, with one value per input point.

    For curves (`input_dim=1`), the available families are `"general"`,
    `"monotone"` and `"convex"`. For surfaces (`input_dim=2`), `"general"`
    leaves the shape unrestricted, `"monotone"` constrains only the second
    coordinate and `"monotone-both"` constrains both coordinates.
    """
    rng = np.random.default_rng(spec.seed)
    if spec.input_dim == 2 and spec.kind == "monotone-both":
        return _monotone_tensor_spline(spec, rng)

    grid = np.linspace(spec.lower, spec.upper, spec.complexity)
    if spec.input_dim == 1:
        return _curve(spec.kind, grid, rng)
    if spec.input_dim == 2 and spec.kind == "general":
        return _general_surface(grid, rng)
    if spec.input_dim == 2 and spec.kind == "monotone":
        return _monotone_surface(grid, rng)
    raise ValueError(f"Unknown target family {spec.kind!r} for {spec.input_dim} inputs")


def _curve(kind: TargetKind, grid: np.ndarray, rng: np.random.Generator) -> ArrayTarget:
    """Interpolate a random sequence of values on an equally spaced grid.

    For general curves we fit a natural cubic spline to independent
    Gaussian values. For increasing curves we accumulate positive
    increments and use piecewise cubic Hermite interpolation (PCHIP),
    which preserves monotonicity between grid points. For convex curves
    we accumulate positive increments in the slopes of successive line
    segments.
    """
    n = len(grid)
    match kind:
        case "general":
            spline = interp.CubicSpline(grid, rng.normal(size=n), bc_type="natural")
        case "monotone":
            values = _standardize(np.cumsum(np.exp(rng.normal(size=n))))
            spline = interp.PchipInterpolator(grid, values)
        case "convex":
            slopes = np.cumsum(np.exp(rng.normal(scale=0.5, size=n - 1)))
            values = _standardize(np.r_[0.0, np.cumsum(slopes * np.diff(grid))])
            spline = interp.make_interp_spline(grid, values, k=1)
        case _:
            raise ValueError(f"Unknown univariate target family {kind!r}")

    def target(x: np.ndarray) -> np.ndarray:
        # Both a vector of x values and a matrix with one column describe a curve.
        x = np.asarray(x)
        return spline(x[..., 0] if x.shape[-1:] == (1,) else x)

    return target


def _general_surface(grid: np.ndarray, rng: np.random.Generator) -> ArrayTarget:
    """Interpolate independent Gaussian values on a square grid.

    Cubic interpolation requires at least four points per axis. On
    coarser grids we use bilinear interpolation.
    """
    n = len(grid)
    values = rng.normal(size=(n, n))
    method = "cubic" if n >= 4 else "linear"
    return interp.RegularGridInterpolator((grid, grid), values, method=method)


def _monotone_surface(grid: np.ndarray, rng: np.random.Generator) -> ArrayTarget:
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
    n = len(grid)
    values = np.cumsum(np.exp(rng.normal(size=(n, n))), axis=1)
    rows = interp.PchipInterpolator(grid, _standardize(values).T, extrapolate=False)

    def target(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        x1 = x[..., 0]
        left = np.clip(np.searchsorted(grid, x1, side="right") - 1, 0, n - 2)
        t = (x1 - grid[left]) / (grid[left + 1] - grid[left])
        weight = t**3 * (10.0 + t * (-15.0 + 6.0 * t))
        row_values = rows(x[..., 1])
        pair = np.take_along_axis(row_values, left[..., None] + [0, 1], axis=-1)
        return (1.0 - weight) * pair[..., 0] + weight * pair[..., 1]

    return target


def _monotone_tensor_spline(spec: TargetSpec, rng: np.random.Generator) -> ArrayTarget:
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
    complexity = spec.complexity
    if complexity < 4:
        raise ValueError("cubic B-splines require complexity >= 4")

    coefficients = rng.lognormal(size=(complexity, complexity))
    coefficients[0, 0] = 0
    coefficients[0, :] = np.cumsum(coefficients[0, :])
    coefficients[:, 0] = np.cumsum(coefficients[:, 0])
    for i in range(1, complexity):
        for j in range(1, complexity):
            coefficients[i, j] += max(coefficients[i - 1, j], coefficients[i, j - 1])
    coefficients = _standardize(coefficients)

    knots = np.r_[
        np.repeat(spec.lower, 3),
        np.linspace(spec.lower, spec.upper, complexity - 2),
        np.repeat(spec.upper, 3),
    ]
    basis = interp.BSpline(knots, np.eye(complexity), k=3, extrapolate=False)

    def target(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.einsum("...i,ij,...j->...", basis(x[..., 0]), coefficients, basis(x[..., 1]))

    return target


def _standardize(values: np.ndarray) -> np.ndarray:
    """Center and scale the entire grid with a single mean and standard deviation."""
    std = values.std()
    if std == 0:
        return values - values.mean()
    return (values - values.mean()) / std
