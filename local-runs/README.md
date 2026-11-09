# Retained results

Experiment outputs and retained artifacts share this directory. The default
bivariate logs contain the freely symmetric and PSD Gram baseline results.
They are exact row subsets of the completed multi-parametrization runs; no
metrics were recomputed and no models were retrained during cleanup.

| Artifact | Profile | Producing commit | Rows | Source dataset identity |
|---|---|---:|---:|---|
| `bivariate_full.csv.zst` | bivariate `full` | Uncommitted comparison run, completed November 3 | 539,136 | Synthetic general and one-feature-monotone targets; symmetric and PSD Gram models |
| `bivariate_monotone_both_full.csv.zst` | bivariate monotone-both `full` | Uncommitted comparison run, completed November 3 | 359,424 | Synthetic cubic B-splines monotone in both inputs; symmetric and fully PSD Gram models |
| `criteo_scaling_full_repeated_shuffle.csv` | Criteo scaling `full` | `16db39b` (run), `31ec192` (labels) | 8,712 | Criteo Display Advertising Challenge `train.txt` |
| `higgs_scaling_full_repeated_shuffle.csv` | HIGGS scaling `full` | `223de70` | 11,440 | HIGGS `HIGGS.csv`, 11,000,000 rows |
| `higgs_robustness_full_noise_0p5_repeated_shuffle.csv.zst` | HIGGS robustness `full`, noise 0.5 | `87c81f1` | 32,256 | HIGGS test split and the retained HIGGS scaling result |

The complete comparison logs and pre-cleanup notebooks are preserved locally in
`archive/parametrizations_2026-11-09/`. Its `manifest.json` records SHA-256 hashes,
original model labels, row counts, and retained subset counts. These local
archives remain ignored by Git, like other additional run outputs.

The previous univariate `full` and `small` logs used squareplus. They were moved
to the same archive: their metrics cannot be relabeled as Gram results. Run
`make univariate` before executing the full univariate notebook. Its stale
outputs have been cleared; the notebook was verified separately on a sanity run.

Historical exported comparison plots and provenance remain under `plots/`,
including the November 3 bivariate and November 4 monotone-both comparisons.
Those snapshots describe the models used at the time, not the current API.
