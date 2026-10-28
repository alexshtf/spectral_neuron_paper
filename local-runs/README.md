# Retained results

These frozen artifacts are retained inputs for the analysis notebooks.
Their contents are preserved from the listed producing commits; check out that commit for
byte-for-byte reproduction with the corresponding experiment code.

Experiment outputs and retained artifacts share this directory. The files
listed below are tracked by Git; additional local outputs remain ignored.

| Artifact | Profile | Producing commit | Rows | Source dataset identity |
|---|---|---:|---:|---|
| `bivariate_full.csv.zst` | bivariate `full` | `de778f4` | 539,136 | Synthetic; no external dataset |
| `bivariate_monotone_both_full.csv.zst` | bivariate monotone-both `full` | `0612a54` | 359,424 | Synthetic cubic B-splines monotone in both inputs; matrix-squareplus models |
| `criteo_scaling_full_repeated_shuffle.csv` | Criteo scaling `full` | `16db39b` (run), `31ec192` (labels) | 8,712 | Criteo Display Advertising Challenge `train.txt` |
| `higgs_scaling_full_repeated_shuffle.csv` | HIGGS scaling `full` | `223de70` | 11,440 | HIGGS `HIGGS.csv`, 11,000,000 rows |
| `higgs_robustness_full_noise_0p5_repeated_shuffle.csv.zst` | HIGGS robustness `full`, noise 0.5 | `87c81f1` | 32,256 | HIGGS test split and the retained HIGGS scaling result |
