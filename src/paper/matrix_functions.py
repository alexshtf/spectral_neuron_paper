import torch
from torch.autograd.function import once_differentiable


class _MatrixSquareplus(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        eigenvalues, vectors = torch.linalg.eigh(matrix)
        radius = torch.hypot(eigenvalues, alpha)
        magnitude = eigenvalues.abs()
        values = torch.where(
            eigenvalues >= 0,
            eigenvalues + radius,
            alpha * (alpha / (radius + magnitude)),
        )

        # log(values / alpha) = asinh(eigenvalues / alpha), without forming
        # either potentially overflowing ratio or an underflowing product.
        log_ratio = eigenvalues.sign() * (
            radius.log() - alpha.log() + torch.log1p(magnitude / radius)
        )
        ctx.save_for_backward(vectors, log_ratio)
        return (vectors * values.unsqueeze(-2)) @ vectors.mT

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        vectors, log_ratio = ctx.saved_tensors
        symmetric_grad = grad_output / 2 + grad_output.mT / 2
        spectral_grad = vectors.mT @ symmetric_grad @ vectors
        # C[p, q] = 2 a[p] a[q] / (a[p] a[q] + alpha**2).
        # This also holds at repeated eigenvalues; no eigenvalue gaps appear.
        weights = 2 * torch.sigmoid(
            log_ratio.unsqueeze(-1) + log_ratio.unsqueeze(-2)
        )
        return vectors @ (weights * spectral_grad) @ vectors.mT, None


def matrix_squareplus(
    matrix: torch.Tensor, alpha: float | torch.Tensor
) -> torch.Tensor:
    """Return ``S + sqrt(S @ S + alpha**2 I)`` for symmetric ``S = matrix``.

    The square root is the principal matrix square root, with no outer factor
    of one half. Input and output have shape ``(..., d, d)`` and use real
    float32 or float64 tensors. Input must already be symmetric, for example
    from ``TrilEmbed``. Symmetry is a caller precondition and is not checked;
    ``eigh`` reads the lower triangle.

    ``alpha`` is a fixed scalar, finite and positive in the input dtype. A
    scalar tensor is accepted and converted to the input dtype and device;
    learning alpha is unsupported. For finite symmetric inputs the output is
    positive definite in exact arithmetic; singular PSD matrices are limits.

    The custom backward symmetrizes the upstream gradient and supports
    first-order reverse-mode differentiation on the symmetric-matrix domain,
    including repeated eigenvalues of S. Differentiate through symmetric
    coordinates, such as ``TrilEmbed`` inputs. Higher-order derivatives are
    not supported. At zero, the output is ``alpha * I`` and the derivative
    on symmetric perturbations is the identity.
    """
    if matrix.dtype not in (torch.float32, torch.float64):
        raise TypeError("matrix_squareplus requires real float32 or float64 input")
    if matrix.ndim < 2 or matrix.shape[-2] != matrix.shape[-1]:
        raise ValueError("matrix_squareplus expects shape (..., d, d)")

    scale = torch.as_tensor(alpha, dtype=matrix.dtype, device=matrix.device)
    if scale.ndim != 0 or not torch.isfinite(scale) or scale <= 0:
        raise ValueError("alpha must be a finite, positive scalar in the input dtype")
    if scale.requires_grad:
        raise ValueError("alpha must be fixed (requires_grad=False)")
    return _MatrixSquareplus.apply(matrix, scale)
