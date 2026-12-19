"""Compare two GPU methods for computing the middle eigenvalue of a symmetric matrix.

The baseline computes all eigenvalues with `torch.linalg.eigvalsh` in
single precision. The alternative uses a mixed-precision golden-section
search for the middle eigenvalue. Before timing either method we check
both against `torch.linalg.eigvalsh` in double precision.

We time only forward evaluation on matrices already on the GPU. The
measurements exclude gradient computation and training.
"""

import argparse
import csv
import gc
import hashlib
import inspect
import json
import platform
import statistics
import time
from functools import partial
from pathlib import Path

import torch

from paper.models import SpectralNeuron, make_seeded_model

DIMS = (5, 9, 15)
BATCHES = (32, 256, 4096)
OUTER_STEPS = 32
INNER_STEPS = 36
TOLERANCE = 2e-6  # Covers float32 eigvalsh's observed error on initialized pencils.


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("local-runs/eigenvalue_search_benchmark"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    metadata = environment()
    (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)
    accuracy = check_accuracy()
    write_csv(args.out / "accuracy.csv", accuracy)
    required = [row for row in accuracy if row["method"] in ("eigvalsh", "ns_mixed")]
    assert all(row["passed"] for row in required), "Matched-accuracy gate failed; see accuracy.csv"
    timings = benchmark_timings(args.out)
    write_csv(args.out / "timings.csv", timings)


def check_accuracy():
    """Compare the eigenvalue estimates with a double-precision reference.

    We compute the reference from the same single-precision input the
    methods receive. This matters for a repeated eigenvalue, which may
    split into distinct values as the matrix is rounded.
    """
    rows = []
    for dim in DIMS:
        for family, matrix in matrix_cases(dim, 256, seed=20261107 + dim).items():
            reference = torch.linalg.eigvalsh(matrix.double())[..., dim // 2]
            estimates = {
                "eigvalsh": torch.linalg.eigvalsh(matrix)[..., dim // 2],
                "ns_float32": golden_eigenvalue(matrix, dim // 2, work_dtype=torch.float32),
                "ns_float64": golden_eigenvalue(matrix, dim // 2, sign_dtype=torch.float64),
                "ns_mixed": golden_eigenvalue(matrix, dim // 2),
            }
            for method, estimate in estimates.items():
                row = error_row(estimate, matrix, reference, method, dim, family)
                rows.append(row)
                print(json.dumps({"phase": "accuracy", **row}), flush=True)
    return rows


def benchmark_timings(output):
    """Time both methods and compare two ways of running the search on the GPU.

    For the search, we time ordinary PyTorch calls and replay of a
    recorded CUDA graph. Before timing replay we rescale the input and
    check that the graph recomputes the eigenvalue for the new matrix.
    """
    rows = []
    for batch in BATCHES:
        for dim in DIMS:
            matrix = matrix_cases(dim, batch, seed=72 + dim)["general"]
            candidate = partial(golden_eigenvalue, matrix, dim // 2)

            def baseline():
                return torch.linalg.eigvalsh(matrix)[..., dim // 2]

            for method, function, repeats, trials in (
                ("eigvalsh", baseline, 50, 7),
                ("ns_mixed_eager", candidate, 1, 3),
            ):
                row = dict(
                    batch=batch,
                    dim=dim,
                    method=method,
                    **measure(function, repeats=repeats, trials=trials),
                )
                rows.append(row)
                print(json.dumps({"phase": "timing", **row}), flush=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = candidate()
            # Prove replay recomputes for a changed input rather than reusing
            # a stored eigenvalue. The input copy is outside the timed region.
            matrix.mul_(1.25)
            graph.replay()
            reference = torch.linalg.eigvalsh(matrix.double())[..., dim // 2]
            check = error_row(result, matrix, reference, "ns_graph", dim, "changed_input")
            assert check["passed"], check
            matrix.div_(1.25)
            row = dict(batch=batch, dim=dim, method="ns_mixed_graph", **measure(graph.replay))
            rows.append(row)
            print(json.dumps({"phase": "timing", **row}), flush=True)
            del graph, result
            gc.collect()
            (output / "timings.json").write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def measure(function, *, repeats=3, trials=5):
    """Measure elapsed wall time and GPU time in microseconds per call.

    After three warmup calls, each trial averages `repeats` calls. We
    synchronize the GPU at the end of the trial so that the wall time
    includes the work submitted by the last call.
    """
    for _ in range(3):
        function()
    torch.cuda.synchronize()
    wall, device = [], []
    for _ in range(trials):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        before = time.perf_counter()
        start.record()
        for _ in range(repeats):
            function()
        end.record()
        end.synchronize()
        wall.append((time.perf_counter() - before) * 1e6 / repeats)
        device.append(start.elapsed_time(end) * 1e3 / repeats)
    return dict(
        wall_median_us=statistics.median(wall),
        wall_min_us=min(wall),
        wall_max_us=max(wall),
        cuda_median_us=statistics.median(device),
        wall_samples_us=wall,
        cuda_samples_us=device,
        repeats=repeats,
        trials=trials,
    )


def error_row(estimate, matrix, reference, method, dim, family):
    """Summarize absolute eigenvalue errors relative to the scale of each matrix.

    The middle eigenvalue can be zero even for a matrix with large entries.
    We therefore divide the absolute error by the spectral norm of the
    matrix, with a lower limit of `1e-30` on the denominator.
    """
    norm = torch.linalg.matrix_norm(matrix.double(), ord=2)
    errors = (estimate.double() - reference).abs() / norm.clamp_min(1e-30)
    quantiles = torch.quantile(errors, errors.new_tensor([0.5, 0.95, 1.0])).cpu().tolist()
    return dict(
        dim=dim,
        family=family,
        method=method,
        count=len(matrix),
        median_error=quantiles[0],
        p95_error=quantiles[1],
        max_error=quantiles[2],
        passed=bool(torch.isfinite(errors).all().item() and quantiles[2] <= TOLERANCE),
    )


def matrix_cases(dim, count, seed):
    """Construct batches of test matrices on the GPU.

    The cases include random symmetric matrices at several scales,
    matrices with close or repeated eigenvalues, scalar multiples of the
    identity and matrices from newly initialized spectral neurons.
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)
    raw = torch.randn(count, dim, dim, generator=generator, device="cuda")
    general = (raw + raw.mT) / (2 * dim**0.5)
    rotation, _ = torch.linalg.qr(raw.double())
    spectrum = (
        torch.linspace(-1, 1, dim, dtype=torch.float64, device="cuda").expand(count, -1).clone()
    )
    spectrum[:, dim // 2 + 1] = torch.logspace(-10, -2, count, device="cuda")
    paired = (rotation * spectrum.unsqueeze(-2)) @ rotation.mT
    spectrum[:, dim // 2 - 1 : dim // 2 + 2] = 0
    repeated = (rotation * spectrum.unsqueeze(-2)) @ rotation.mT
    # Casting after construction tests the eigenvalues of the actual inputs,
    # including any tiny splitting of a nominally repeated eigenvalue.
    cases = {"general": general, "small_gap": paired.float(), "repeated": repeated.float()}
    magnitudes = torch.logspace(-4, 4, count, device="cuda")
    cases["scaled_general"] = general * magnitudes[:, None, None]
    eye = torch.eye(dim, device="cuda")
    offsets = torch.linspace(-100, 100, count, device="cuda")
    cases["scalar"] = offsets[:, None, None] * eye
    cases["scalar"][0] = 0
    for n_monotone in (0, 1, 2):
        model = make_seeded_model(
            SpectralNeuron, 2, dim, n_monotone=n_monotone, seed=seed + n_monotone
        ).cuda()
        x = 10 * torch.rand(count, 2, generator=generator, device="cuda") - 5
        cases[f"initialized_{n_monotone}_monotone"] = model.pencil(x)
    return cases


def golden_eigenvalue(
    matrix,
    index,
    *,
    outer_steps=OUTER_STEPS,
    inner_steps=INNER_STEPS,
    work_dtype=torch.float64,
    sign_dtype=torch.float32,
):
    """Approximate an ordered eigenvalue of each symmetric matrix by golden-section search.

    For A = diag(1, 3, 8), the nuclear norm of A − tI is the sum
    |1 − t| + |3 − t| + |8 − t|. Its minimizer is the median, 3.

    For any symmetric d × d matrix the same argument applies in an
    eigenbasis. To select the eigenvalue at zero-based position k = `index`
    in ascending order, we minimize

        g(t) = ‖A − tI‖_* + (d − 1 − 2k)t.

    Between consecutive eigenvalues, let j count the eigenvalues below t.
    The slope of the nuclear norm is j − (d − j), so the slope of g is
    2(j − k) − 1. It changes from negative to positive at the desired
    eigenvalue.

    We center and scale each matrix and use the Gershgorin bounds to
    bracket its spectrum. A fixed number of iterations with `torch.where`
    keeps the search on the GPU. We return the estimate on the original
    scale and in the input dtype.
    """
    output_dtype = matrix.dtype
    matrix = matrix.to(work_dtype)
    dim = matrix.shape[-1]
    eye = torch.eye(dim, dtype=work_dtype, device=matrix.device)
    center = matrix.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    centered = matrix - center[..., None, None] * eye
    scale = torch.linalg.vector_norm(centered, dim=(-2, -1))
    normalized = centered / scale.clamp_min(torch.finfo(work_dtype).tiny)[..., None, None]
    diagonal = normalized.diagonal(dim1=-2, dim2=-1)
    radii = normalized.abs().sum(dim=-1) - diagonal.abs()
    lower = (diagonal - radii).amin(dim=-1)
    upper = (diagonal + radii).amax(dim=-1)
    ratio = (5**0.5 - 1) / 2
    left = upper - ratio * (upper - lower)
    right = lower + ratio * (upper - lower)
    coefficient = dim - 1 - 2 * index
    objective = partial(
        sign_objective,
        normalized,
        eye=eye,
        coefficient=coefficient,
        iterations=inner_steps,
        sign_dtype=sign_dtype,
    )
    # Each iteration reuses the value at one interior point and evaluates the other.
    left_value = objective(left)
    right_value = objective(right)
    for _ in range(outer_steps):
        take_left = left_value <= right_value
        lower = torch.where(take_left, lower, left)
        upper = torch.where(take_left, right, upper)
        kept_point = torch.where(take_left, left, right)
        kept_value = torch.where(take_left, left_value, right_value)
        point = torch.where(
            take_left,
            upper - ratio * (upper - lower),
            lower + ratio * (upper - lower),
        )
        value = objective(point)
        left = torch.where(take_left, point, kept_point)
        right = torch.where(take_left, kept_point, point)
        left_value = torch.where(take_left, value, kept_value)
        right_value = torch.where(take_left, kept_value, value)
    return (center + scale * ((lower + upper) / 2)).to(output_dtype)


def sign_objective(matrix, point, eye, coefficient, iterations, sign_dtype):
    """Approximate the objective in `golden_eigenvalue` at each trial point.

    For a symmetric matrix B, the Frobenius inner product of B with its
    matrix sign equals the sum of the absolute eigenvalues of B. We use
    this identity with B = A − tI to estimate the nuclear norm.

    In the mixed-precision search, we approximate the matrix sign by
    Newton–Schulz iteration in single precision. The last two updates
    and the final inner product use double precision to reduce roundoff
    when comparing nearby objective values.
    """
    shifted = matrix - point[..., None, None] * eye
    scale = torch.linalg.vector_norm(shifted, dim=(-2, -1), keepdim=True)
    dim = matrix.shape[-1]
    iterate = (shifted / scale.clamp_min(torch.finfo(matrix.dtype).tiny)).to(sign_dtype)
    iterate = iterate.reshape(-1, dim, dim)
    # baddbmm fuses the linear combination into the second matrix product:
    # Y <- 1.5 Y - 0.5 Y^3. There are two batched products per update.
    for _ in range(iterations - 2):
        iterate = torch.baddbmm(iterate, iterate, torch.bmm(iterate, iterate), beta=1.5, alpha=-0.5)
    iterate = iterate.to(matrix.dtype)
    for _ in range(2):
        iterate = torch.baddbmm(iterate, iterate, torch.bmm(iterate, iterate), beta=1.5, alpha=-0.5)
    return (shifted * iterate.reshape_as(shifted)).sum(dim=(-2, -1)) + coefficient * point


def environment():
    """Record the hardware, software versions, numerical settings and source hashes for the run."""
    return dict(
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        python=platform.python_version(),
        input_dtype="float32",
        dimensions=DIMS,
        batches=BATCHES,
        outer_steps=OUTER_STEPS,
        inner_steps=INNER_STEPS,
        float64_refinement_steps=2,
        tolerance=TOLERANCE,
        tf32=False,
        reference="torch.linalg.eigvalsh on the same input promoted to float64",
        scope="Forward eigenvalue only; no gradients or training timings",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        model_source_sha256=hashlib.sha256(inspect.getsource(SpectralNeuron).encode()).hexdigest(),
    )


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
