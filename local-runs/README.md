# Retained results

These frozen artifacts are retained inputs for the analysis notebooks.
Where a producing commit is recorded, check out that commit for the
corresponding experiment code. Uncommitted run provenance is noted below.

Experiment outputs and retained artifacts share this directory. The files
listed below are tracked by Git; additional local outputs remain ignored.

| Artifact | Profile | Producing commit | Rows | Source dataset identity |
|---|---|---:|---:|---|
| `bivariate_full.csv.zst` | bivariate `full` | Uncommitted working tree based on `4912ec0` | 539,136 | Synthetic; direct symmetric unconstrained coefficients and triangular-Gram monotone coefficients |
| `bivariate_monotone_both_full.csv.zst` | bivariate monotone-both `full` | Uncommitted comparison based on `2a4adeb` | 539,136 | Synthetic cubic B-splines monotone in both inputs; unconstrained, matrix-squareplus, and triangular-Gram models |
| `criteo_scaling_full_repeated_shuffle.csv` | Criteo scaling `full` | `16db39b` (run), `31ec192` (labels) | 8,712 | Criteo Display Advertising Challenge `train.txt` |
| `higgs_scaling_full_repeated_shuffle.csv` | HIGGS scaling `full` | `223de70` | 11,440 | HIGGS `HIGGS.csv`, 11,000,000 rows |
| `higgs_robustness_full_noise_0p5_repeated_shuffle.csv.zst` | HIGGS robustness `full`, noise 0.5 | `87c81f1` | 32,256 | HIGGS test split and the retained HIGGS scaling result |

The bivariate-both file retains all three arms from the comparison run made
before the squareplus implementation was removed. Its exact producing working
tree was not committed. The current notebook expects a new comparison of direct symmetric, shifted-Gram,
and monotone Gram coefficients; this retained log predates the shifted-Gram arm.
The full log and exported comparison plots preserve the original evidence.
The `previous_*` plots in `plots/bivariate_monotone_both_comparison/` use the
earlier two-arm results and analysis from `2a4adeb`; `current_*` shows the
three-arm comparison before the notebook was simplified.

The regular bivariate notebook was refreshed from the new full run on 2026-10-31.
`plots/bivariate_fitting_2026-10-31/` preserves its earlier notebook and before/after
plots. The `_repeat` directory records the subsequent identical rerun.
