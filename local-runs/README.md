# Experiment results

The synthetic notebooks validate their input against the corresponding full profile.
The table records the source of each retained run. The saved synthetic results
predate the rotated-intercept, diagonal-feature initializer.

| Artifact | Profile | Producing commit | Rows | Source dataset identity |
|---|---|---:|---:|---|
| `univariate_full.csv.zst` | univariate `full` | Run completed November 11 | 539,136 | Synthetic general and monotone targets; symmetric and triangular Gram models |
| `bivariate_full.csv.zst` | bivariate `full` | Uncommitted comparison run, completed November 3 | 539,136 | Synthetic general and one-feature-monotone targets; symmetric and PSD Gram models |
| `bivariate_monotone_both_full.csv.zst` | bivariate monotone-both `full` | Uncommitted comparison run, completed November 3 | 359,424 | Synthetic cubic B-splines monotone in both inputs; symmetric and fully PSD Gram models |
| `rainfall_full.csv.zst` | rainfall `full` | Run completed December 17 | 3,456 | ECCC IDF v3.40 annual maxima, 751 stations, station split seed 2026 |
| `rainfall_comparison_full.csv.zst` | rainfall `full` | Run completed December 18 | 5,184 | Both spectral arms from `rainfall_full.csv.zst` plus SMM on the same station subsets |
| `nist_days_full.csv.zst` | NIST `full` | Run completed December 18 | 5,832 | NIST ground array, 4–1,024 training days, chronological holdouts, all three arms |
| `criteo_scaling_full_repeated_shuffle.csv` | Criteo scaling `full` | `16db39b` (run), `31ec192` (labels) | 8,712 | Criteo Display Advertising Challenge `train.txt` |
| `higgs_scaling_full_repeated_shuffle.csv` | HIGGS scaling `full` | `223de70` | 11,440 | HIGGS `HIGGS.csv`, 11,000,000 rows |
| `higgs_robustness_full_noise_0p5_repeated_shuffle.csv.zst` | HIGGS robustness `full`, noise 0.5 | `87c81f1` | 32,256 | HIGGS test split and the retained HIGGS scaling result |

Earlier run files and comparison notebooks are preserved in `archive/`.
