import pytest
import torch

from paper.matrix_functions import matrix_squareplus
from paper.models import TrilEmbed


def _random_matrix(shape: tuple[int, ...]) -> torch.Tensor:
    return torch.randn(
        shape, dtype=torch.float64, generator=torch.Generator().manual_seed(23)
    )


@pytest.mark.parametrize("batch_shape", [(), (2,), (2, 3)])
@pytest.mark.parametrize("dim", [1, 4])
def test_squareplus_is_positive_definite_and_invertible(batch_shape, dim):
    matrix = _random_matrix((*batch_shape, dim, dim))
    symmetric = (matrix + matrix.mT) / 2
    alpha = 0.7

    result = matrix_squareplus(symmetric, alpha)

    assert result.shape == symmetric.shape
    assert result.dtype == symmetric.dtype
    assert result.device == symmetric.device
    torch.testing.assert_close(result, result.mT, rtol=0, atol=1e-14)
    assert torch.all(torch.linalg.eigvalsh(result) > 0)
    inverse = torch.linalg.solve(result, torch.eye(dim, dtype=result.dtype))
    recovered = (result - alpha**2 * inverse) / 2
    torch.testing.assert_close(recovered, symmetric, rtol=1e-11, atol=1e-11)


def test_squareplus_is_orthogonally_equivariant():
    matrix = _random_matrix((2, 3, 4, 4))
    symmetric = (matrix + matrix.mT) / 2
    rotation = torch.linalg.qr(matrix).Q
    alpha = 0.4

    rotated_matrix = rotation @ symmetric @ rotation.mT
    rotated = matrix_squareplus((rotated_matrix + rotated_matrix.mT) / 2, alpha)
    expected = rotation @ matrix_squareplus(symmetric, alpha) @ rotation.mT

    torch.testing.assert_close(rotated, expected, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize(
    "spectrum",
    [(-1.4, 0.3, 2.0), (-0.8, -0.8, 1.1), (0.0, 0.0, 0.0)],
    ids=["distinct", "repeated", "zero"],
)
def test_squareplus_gradcheck_through_symmetric_coordinates(spectrum):
    rotation = torch.linalg.qr(_random_matrix((2, 3, 3))).Q
    eigenvalues = torch.tensor(spectrum, dtype=torch.float64)
    symmetric = (rotation * eigenvalues) @ rotation.mT
    i, j = torch.tril_indices(3, 3)
    coordinates = torch.where(
        i == j, symmetric[..., i, j], 2**0.5 * symmetric[..., i, j]
    ).requires_grad_()
    embed = TrilEmbed(3)

    assert torch.autograd.gradcheck(
        lambda packed: matrix_squareplus(embed(packed), 0.7),
        (coordinates,),
        atol=1e-5,
        rtol=1e-4,
    )


def test_squareplus_at_zero_has_identity_derivative_on_symmetric_matrices():
    matrix = torch.zeros(2, 3, 3, 3, dtype=torch.float64, requires_grad=True)
    upstream = _random_matrix(tuple(matrix.shape))
    alpha = 0.3

    result = matrix_squareplus(matrix, alpha)
    gradient, = torch.autograd.grad(result, matrix, upstream)

    torch.testing.assert_close(
        result, (alpha * torch.eye(3, dtype=matrix.dtype)).expand_as(matrix)
    )
    torch.testing.assert_close(gradient, (upstream + upstream.mT) / 2)


def test_squareplus_backward_symmetrizes_upstream_gradient():
    matrix = _random_matrix((3, 3))
    symmetric = ((matrix + matrix.mT) / 2).requires_grad_()
    upstream = _random_matrix((3, 3)).mT

    result = matrix_squareplus(symmetric, 0.7)
    gradient, = torch.autograd.grad(result, symmetric, upstream, retain_graph=True)
    expected, = torch.autograd.grad(result, symmetric, (upstream + upstream.mT) / 2)

    torch.testing.assert_close(gradient, expected)
    torch.testing.assert_close(gradient, gradient.mT)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("alpha", [0.3, 1e-20, 1e20])
def test_squareplus_numerical_tails(dtype, alpha):
    ratios = torch.tensor([-1e4, -1.0, 0.0, 1.0, 1e4], dtype=torch.float64)
    matrix = torch.diag((alpha * ratios).to(dtype)).requires_grad_()
    upstream = torch.arange(1, 26, dtype=dtype).reshape(5, 5)

    result = matrix_squareplus(matrix, alpha)
    gradient, = torch.autograd.grad(result, matrix, upstream)

    # Independent float64 reference: scalar values and divided differences
    # at these distinct, diagonal eigenvalues (the diagonal uses f'(s)).
    values = ratios.asinh().exp()
    gaps = ratios[:, None] - ratios[None, :]
    slopes = (values[:, None] - values[None, :]) / gaps.masked_fill(gaps == 0, 1)
    slopes.diagonal().copy_(values / torch.hypot(ratios, torch.ones_like(ratios)))
    tolerance = 2e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(
        result,
        torch.diag((alpha * values).to(dtype)),
        rtol=tolerance,
        atol=0,
    )
    torch.testing.assert_close(
        gradient,
        slopes.to(dtype) * (upstream + upstream.mT) / 2,
        rtol=tolerance,
        atol=0,
    )
    assert torch.all(result.diagonal() > 0)

    # Dense reconstruction can lose tiny eigenvalues to roundoff even though
    # the scalar transform above remains positive in the negative tail.
    rotation = torch.linalg.qr(_random_matrix((5, 5))).Q.to(dtype)
    dense = rotation @ matrix.detach() @ rotation.mT
    dense = ((dense + dense.mT) / 2).requires_grad_()
    dense_result = matrix_squareplus(dense, alpha)
    dense_gradient, = torch.autograd.grad(dense_result, dense, upstream)
    assert torch.isfinite(dense_result).all()
    assert torch.isfinite(dense_gradient).all()
    spectrum = torch.linalg.eigvalsh(dense_result)
    roundoff = 5 * torch.finfo(dtype).eps * spectrum.abs().amax()
    assert spectrum.amin() >= -roundoff


@pytest.mark.parametrize("alpha", [0.0, -1.0, float("nan"), float("inf"), 1e-50, 1e40])
def test_squareplus_requires_positive_finite_scale_in_working_dtype(alpha):
    with pytest.raises(ValueError, match="finite, positive scalar"):
        matrix_squareplus(torch.zeros(2, 2, dtype=torch.float32), alpha)


def test_squareplus_requires_a_fixed_scalar_scale():
    matrix = torch.zeros(2, 2)
    with pytest.raises(ValueError, match="scalar"):
        matrix_squareplus(matrix, torch.ones(2))
    with pytest.raises(ValueError, match="fixed"):
        matrix_squareplus(matrix, torch.tensor(0.7, requires_grad=True))
    torch.testing.assert_close(
        matrix_squareplus(matrix, torch.tensor(0.7, dtype=torch.float64)),
        matrix_squareplus(matrix, 0.7),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.complex64])
def test_squareplus_rejects_unsupported_dtypes(dtype):
    with pytest.raises(TypeError, match="float32 or float64"):
        matrix_squareplus(torch.zeros(2, 2, dtype=dtype), 0.7)


def test_squareplus_requires_square_matrix_axes():
    with pytest.raises(ValueError, match="shape"):
        matrix_squareplus(torch.zeros(2, 3), 0.7)


def test_squareplus_rejects_second_derivatives():
    matrix = _random_matrix((3, 3))
    matrix = ((matrix + matrix.mT) / 2).requires_grad_()
    loss = matrix_squareplus(matrix, 0.7).square().sum()
    gradient, = torch.autograd.grad(loss, matrix, create_graph=True)

    with pytest.raises(RuntimeError, match="once_differentiable"):
        gradient.sum().backward()
