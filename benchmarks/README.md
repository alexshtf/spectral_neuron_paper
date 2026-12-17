# GPU eigenvalue-search benchmark

Measured 2026-10-31 on an NVIDIA RTX PRO 500 Blackwell Generation Laptop GPU,
with PyTorch 2.14.0+cu130, CUDA 13.0, and TF32 disabled.
No model or training code was changed.

Newton–Schulz plus golden-section search is substantially slower than
`torch.linalg.eigvalsh` in this benchmark, even with CUDA Graph replay.
This measures forward eigenvalue computation, not gradients or training.
It does not benchmark a custom fused CUDA/Triton solver.

## Algorithm and accuracy

For zero-based index k, minimize `||A - t I||_* + (d - 1 - 2k)t`.
The inner approximation uses `Y <- 1.5 Y - 0.5 Y^3`, initialized with
`(A - t I) / ||A - t I||_F`, and evaluates `tr((A - t I) Y)`.
`torch.bmm` and `torch.baddbmm` implement the two matrix products per update.
Centering, scaling and a Gershgorin bracket require no decomposition.

Both loops are fixed: **32 outer steps and 36 inner steps**. Every interval
choice uses `torch.where`; there are no data-dependent Python branches,
convergence checks, scalar extractions, or host synchronizations in the solver.
There are 34 objective evaluations, hence 2,448 batched matrix products per solve.

The timed candidate uses 34 float32 inner updates followed by two float64
refinements. Bracketing, normalization and objective reductions use float64;
inputs and outputs are float32. All conversions are included in timings.
The uniformly float32 implementation missed the shared accuracy target.

The criterion is `abs(estimate - reference) / ||A||_2 <= 2e-6`, using float64
`eigvalsh` on the identical input as reference. Exact zero matrices are checked
separately by the same finite-error gate. The threshold was calibrated on a
pilot set where float32 `eigvalsh` reached 1.66e-6; final validation uses a fresh
seed (20261107 + dimension), with no per-input choice of iteration counts.

Validation covers 6,144 matrices: 256 inputs in each of eight families at each
size. Families include general symmetric matrices, asymmetric small gaps,
repeated eigenvalues, scales from 1e-4 to 1e4, scalar/zero matrices, and initialized
bivariate pencils with zero, one, or two monotone features. Worst normalized
errors on this independent set:

| Method | Maximum error | Meets 2e-6 |
| --- | ---: | :---: |
| float32 eigvalsh | 1.675e-6 | Yes |
| uniform float32 Newton–Schulz/search | 3.121e-6 | No |
| uniform float64 Newton–Schulz/search | 5.929e-7 | Yes |
| mixed precision Newton–Schulz/search, timed below | 5.833e-7 | Yes |

This is empirical accuracy on these inputs, not an all-matrix error guarantee.

## GPU timings

Times below are microseconds per **whole batch**. Inputs are already on the GPU;
matrix generation, reference calculations, warmup and graph capture are excluded.
The benchmark records both CUDA-event time and synchronized wall time; the table
uses median wall time. Both methods run without autograd.

`eigvalsh` uses seven trials of 50 calls. Newton–Schulz graph replay uses five
trials of three calls. The JSON includes all samples and eager-mode timings.
Graph replay is checked against a changed input to ensure it recomputes results.
`eigvalsh` graph capture failed on this installation, so its ordinary API is timed.

| Batch | Matrix dimension | eigvalsh, us | Newton–Schulz graph, us | Slowdown |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 5 | 69.8 | 5982.0 | 85.8x |
| 32 | 9 | 81.5 | 7732.4 | 94.9x |
| 32 | 15 | 94.8 | 14718.0 | 155.2x |
| 256 | 5 | 105.5 | 14987.5 | 142.1x |
| 256 | 9 | 145.9 | 33214.4 | 227.6x |
| 256 | 15 | 192.5 | 66679.9 | 346.3x |
| 4096 | 5 | 586.1 | 188930.7 | 322.4x |
| 4096 | 9 | 1076.7 | 483941.2 | 449.5x |
| 4096 | 15 | 2113.7 | 1010077.9 | 477.9x |

The standard synthetic training batch is 32; 4,096 is the default evaluation
size. Larger batches did not reverse the result. Removing host synchronization
is insufficient here: the search still performs thousands of sequential small
matrix products. A custom fused kernel would require a separate benchmark.

## Reproduce

The project's regular environment is CPU-only. Use a separate CUDA-enabled
PyTorch environment to run the benchmark from the repository root. The
script constructs its test pencils with the checked-out model initializer,
which has changed since the measurements above. It records the model and
script hashes in `environment.json`.

```bash
UV_CACHE_DIR=/tmp/uv-cache uv venv --python 3.14 /tmp/eigen-bench
UV_CACHE_DIR=/tmp/uv-cache uv pip install --python /tmp/eigen-bench/bin/python --index https://download.pytorch.org/whl/cu130 torch==2.14.0
PYTHONPATH=src /tmp/eigen-bench/bin/python benchmarks/eigenvalue_search.py
```

The script stops before timing unless both compared methods meet the accuracy
criterion. It writes `environment.json`, `accuracy.csv`, `timings.json` and
`timings.csv` in `local-runs/eigenvalue_search_benchmark/` by default.
