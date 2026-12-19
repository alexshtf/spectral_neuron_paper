# Spectral neuron experiments

The [spectral neuron paper](https://arxiv.org/abs/2608.08003) studies scalar models of the form

```text
x ↦ λₖ(A₀ + x₁A₁ + ⋯ + xₙAₙ),
```

where the learned matrices are symmetric and `λₖ` selects one ordered
eigenvalue. The experiments study whether these models are straightforward to
train and improve with scale while retaining useful spectral structure, such as
shape control and explicit feature-sensitivity bounds.

[SpectralNeuron](src/paper/models/dense.py) takes dense features. Its last
`n_monotone` coefficients are positive semidefinite, each represented by a
lower-triangular factor. The intercept and the remaining coefficients are
freely symmetric. Set `n_monotone=0` for an unconstrained fit, `1` for the
last input, or `2` for both inputs of a bivariate model. Criteo uses
`SparseSpectralNeuron` with weighted feature IDs and sparse gradients.
Both classes share the same initialization.

The `model` column identifies the model in every comparison. Synthetic,
rainfall and NIST fits use `symmetric` or `triangular-gram` for the spectral
neuron and record the number of constrained features in `n_monotone`.
Rainfall and NIST also include `smm`. HIGGS and Criteo always use freely
symmetric spectral coefficients.

## Setup

The experiments use Python 3.14 and FitStream 0.5. Run these commands from
the repository root to install the locked environment with
[uv](https://docs.astral.sh/uv/) and check it.

```bash
uv sync --locked
uv run pytest
```

Launch the notebooks from the repository root so their relative result paths
resolve correctly.

```bash
uv run jupyter lab
```

## Repository layout

For a guided walkthrough of the architecture and end-to-end experiment flows,
see [Code structure](code_structure.md).

- [`paper.models`](src/paper/models/) implements dense and sparse models,
  their initialization and parameter counts.
- [`paper.datasets`](src/paper/datasets/) groups data preparation, splits
  and tensor batches by dataset. It also contains the synthetic targets.
- [`paper.training`](src/paper/training/) provides FitStream event sources,
  validation metrics and early stopping.
- [`paper.experiments`](src/paper/experiments/) defines the experiment grids,
  CLI commands, learning-rate selection and result files.
- [`paper.plotting`](src/paper/plotting/) provides the figure functions.
- `notebooks/` loads saved results, summarizes them, and produces the figures.
- `local-runs/` contains experiment outputs, retained results, and their
  [provenance manifest](local-runs/README.md).
- `plots/` and `visuals/` contain manuscript-ready figure exports.
- `tests/` protects the model mathematics and experiment-selection contracts.

## Running experiments with Make

The Makefile provides one target per experiment. Override the defaults at
the top of the file through the environment or on the command line.

```bash
make univariate WORKERS=8
WORKERS=8 PROFILE=sanity OUT_DIR=local-runs/check make bivariate
make bivariate-both PROFILE=sanity WORKERS=8

make higgs-scaling HIGGS=/path/to/higgs.csv.zstd WORKERS=8
make criteo-scaling CRITEO=/path/to/train.txt.zstd WORKERS=8
make higgs-robustness HIGGS=/path/to/higgs.csv.zstd WORKERS=8
```

`WORKERS` defaults to `1`, `OUT_DIR` to `local-runs`, and `PROFILE` to
`full`. Each target creates the output directory and writes an
experiment-specific filename that includes the profile. Run `higgs-scaling`
before `higgs-robustness`, using the same `PROFILE` and `OUT_DIR`, so the
robustness experiment can read its scaling results.

Experiment targets require Linux `taskset` and restrict the experiment process
and its workers to CPUs `0` through `WORKERS - 1` (the first `WORKERS` CPUs).

Make exports `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` before Python starts
to avoid nested numerical parallelism across workers. These defaults can also
be edited or overridden. The experiment runners also set PyTorch to
one thread per worker whenever `WORKERS` is greater than one. Make runs targets
sequentially even with `-j`, so `WORKERS` controls experiment concurrency.
The thread variables are described in the
[PyTorch documentation](https://docs.pytorch.org/docs/stable/threading_environment_variables.html).

## Synthetic experiments

The univariate and bivariate experiments compare unconstrained and
shape-constrained spectral models on randomly generated target functions. The
test inputs are fixed grids and the test targets are noiseless.

Each synthetic fit prepares its training samples in memory and evaluates the
target once, then trains on minibatch slices. This avoids repeating spline-call
and tensor-conversion overhead at every step while preserving the seeded input
and noise sequence. Memory usage grows with the fit's training-sample budget.

`bivariate_monotone_both` compares unconstrained (`n_monotone=0`) and fully
monotone (`n_monotone=2`) spectral neurons on targets increasing in both inputs.
Gram learns raw lower-triangular entries of L and forms `A = L @ L.T`, with
diagonal factors initialized by entrywise square roots. Its parameter count matches the direct
symmetric baseline; Adam uses no weight decay, and each arm selects its own learning rate.
The targets are tensor-product cubic B-splines with ordered coefficient grids;
mixed interactions may have either sign. Complexity is the number of B-spline
coefficients per axis (5, 9, or 13), with degree fixed at three. The
`bivariate` experiment constrains only the second coordinate.

All three experiments use the same profiles (`sanity`, `small`, and `full`),
validation-based learning-rate selection, parallel workers, and progress bar.
The bivariate-both experiment labels its targets `monotone-both`.
Run a quick check first and switch to `full` to reproduce the paper grid.

```bash
make univariate bivariate bivariate-both PROFILE=sanity
make univariate bivariate bivariate-both PROFILE=full WORKERS=8
```

Synthetic experiments use freely symmetric A0 and unconstrained coefficients,
and A = L L^T for the last `n_monotone` coefficients. L stores raw lower-triangular
entries, including an unconstrained diagonal. Both representations use d(d+1)/2
parameters per coefficient.

Initialization randomly rotates the gapped intercept and starts each feature at
a scalar identity plus independent diagonal jitter. For monotone features the
initial diagonal is positive. Every lower-triangular factor entry can move
during training, including those initialized at zero.
Changing `n_monotone` changes the initial affine slopes, while the initial
nonlinear component and eigenvalue gaps match for a fixed seed. Adam uses no
weight decay. Validation RMSE determines the learning rates and checkpoints.

At each grid point, `make univariate` and `make bivariate` fit the symmetric model
to both target families and the constrained model to the monotone targets.
`make bivariate-both` compares the symmetric model with a model constrained
in both features. Profiles, worker parallelism,
and progress reporting apply to each complete grid.

The [bivariate-both analysis notebook](notebooks/bivariate_monotone_both_fitting.ipynb)
validates the run, plots the target surfaces and learning curves, and compares
the two models at the largest training budget.

## Comparing monotone models on rainfall and solar power

Both experiments compare an unconstrained spectral neuron, a triangular Gram
spectral neuron and a [smooth min-max network (Igel, 2024)](https://proceedings.mlr.press/v235/igel24a.html).
For spectral dimension `d`, SMM computes a smooth maximum of `(d+1)/2` affine
functions in each of `d` groups, then a smooth minimum over the groups. The
last two input slopes of each affine function are exponentials of learned
weights. The other slopes are free. Both reductions preserve monotonicity.

We use log-sum-exp with a single learned positive inverse temperature,
initialized with log inverse temperature −1. Raw weights and biases start
from a standard normal truncated to [−2, 2]. With `n` features, each spectral
neuron has `(n+1)d(d+1)/2` trainable parameters. SMM has one extra parameter
for the inverse temperature. Each arm selects its own learning rate, using
the same subsets, initialization seeds and stopping rule.

## NIST ground-array solar power

Run `uv run python -m paper.datasets.nist.prepare` to prepare the one-minute ground-array
measurements from the [NIST PV portal](https://pvdata.nist.gov/). The optional
positional argument changes the default directory, `~/datasets/nist_ground`.
The script caches the 2015–2020 ZIP archives under `raw/` and writes
`ground.parquet` with internal Zstandard compression and `citation.bib`.

Each row represents one operating minute in the source time zone (UTC−05:00).
We require irradiance of at least 20 W/m² on the panel plane, positive DC power,
inverter status 5, zero main fault code, valid nonnegative wind speed, and
complete inputs. We take the median of at least five backsheet readings in
[−40, 100] °C from probes 1–9. Probe 10 measures inverter temperature.
See the [NIST data dictionary](https://www.nist.gov/file/391591).

Run `make nist WORKERS=14` to train all three models. Each uses ambient
temperature, wind speed, irradiance, and negated module temperature.
Triangular Gram and SMM constrain the last two inputs, so predicted
power is nondecreasing in irradiance and nonincreasing in module
temperature. The file stores DC power in kW. Training divides it by the
[271 kW rated DC power](https://www.nist.gov/el/beed/heat-transfer-alternative-energy-systems/photovoltaic-testbeds).
The [NIST analysis notebook](notebooks/nist_scaling.ipynb) converts RMSE back
to kW.

We split distinct operating days chronologically. The earliest 80% form the
training pool, the next 10% are used for validation, and the last 10% for
testing. Both boundaries round down to whole days. Coverage has gaps,
particularly in 2019. Each data seed permutes the training days. The full
profile takes nested prefixes of 4, 8, …, 1,024 days. We use every retained
minute of each selected day, standardize inputs on those minutes alone,
shuffle them each epoch, and fit a fresh model at each budget.

All three arms share the same days, minibatch order and initialization seeds.
For each budget, dimension (3, 7, 11) and arm, we select the learning rate
(0.003, 0.01, 0.03) by median best validation RMSE over four day permutations
and two initializations. We retrain with eight new permutations and six new
initializations. Each fit checks validation RMSE after whole epochs totaling
at least 128 Adam steps (batch size 512). We stop after six checks without an
improvement exceeding 0.00001 in normalized RMSE or after 60 checks, then
restore the best validation checkpoint. Only evaluation fits score the test set.

Use `PROFILE=sanity|small|full`, `OUT_DIR`, or `NIST=/path/to/ground.parquet`
to override the defaults. The full run writes `local-runs/nist_full.parquet`.

## Canadian annual rainfall maxima

Run `uv run python -m paper.datasets.rainfall.prepare` to prepare the
[ECCC short-duration rainfall archive](https://collaboration.cmc.ec.gc.ca/cmc/climate/Engineer_Climate/IDF/)
(version 3.40). The optional directory argument defaults to `~/datasets/rainfall`.
The script caches the ZIP in `raw/` and writes `citation.bib` and
`annual_maxima.parquet` with internal Zstandard compression.

Each row contains one observed annual maximum depth in millimeters for a station,
year, and duration (5 minutes to 24 hours). Missing durations are omitted individually.
The file retains latitude and longitude in degrees, elevation in meters, and
station ID for splitting. It also includes unit-sphere coordinates
(`geo_x`, `geo_y`, `geo_z`) and the natural log of duration in minutes.
For an exceedance query at threshold h in millimeters, the label is
`rainfall_mm >= h`. Generate queries after splitting by station and estimate
standardization statistics on the training partition.

### Predicting exceedances at unseen stations

Run `make rainfall WORKERS=14` to train only SMM and combine it with the two
spectral arms in `local-runs/rainfall_full.csv.zst`. The full run checks the
saved split seed, training row counts, parameter counts, seed grids and
selected learning rates before training 576 tuning and 1,152 evaluation
fits. The 5,184 combined rows go to `local-runs/rainfall_full.parquet`.
The source file stays unchanged.

Use `make rainfall RAINFALL_SPECTRAL= WORKERS=14` to train all three arms
from scratch. The `sanity` and `small` profiles train all arms by default.
Set `RAINFALL_SPECTRAL` to a two-arm file from the same dataset and profile
to reuse it. Use `RAINFALL` for the input Parquet path and `OUT_DIR` for outputs.

The full experiment varies the number of training stations from 4 to 512 in
powers of two. A fixed split (seed 2026) reserves 113 stations for validation
and 113 for testing. Each data seed permutes the remaining 525 stations once.
Each budget uses a prefix of that permutation and fits a fresh model. All arms
share station subsets, minibatch orders, threshold draws and initialization seeds.

Each pass shuffles the annual maxima and draws a fresh log-uniform threshold
between 1 and 256 mm per observation. The model sees the three unit-sphere
coordinates, elevation, year, log duration and negative log threshold. The first
six inputs use the selected training stations' means and standard deviations.
The last uses the known moments of the log-uniform design. Triangular Gram and
SMM enforce nondecreasing probability with duration and nonincreasing probability
with threshold.

Validation and test use 17 fixed thresholds spaced uniformly in log space from
1 to 256 mm. The full profile checks validation log-loss after each block of
whole epochs containing at least 128 Adam steps (batch size 512). Training stops
after six checks without an improvement exceeding 0.0001, or after 60 checks.
The log records the best epoch, total training epochs and steps, and whether
the fit reached the cap.

For each station count, dimension (3, 7, 11), and arm, select the learning rate
(0.003, 0.01, 0.03) by median best validation log-loss over four data seeds
and two initialization seeds. Retrain with eight new data seeds and six new
initializations, restoring each fit's best validation checkpoint before testing.
Report test log-loss and Brier score over all observed row–threshold pairs.
For each monotone axis, record the fraction of adjacent comparisons violating
the constraint by more than 1e-6 in probability and the mean magnitude among
violations (zero if none). Duration comparisons stay within station and year
and use consecutive available durations. The
[rainfall analysis notebook](notebooks/rainfall_scaling.ipynb) compares test
scores, paired changes in log-loss and the incidence of violations.

## Real-data experiments

Set the two source paths before using the commands below.

```bash
HIGGS=/path/to/higgs.csv.zstd
CRITEO=/path/to/train.txt.zstd
```

Both inputs must be headerless and may be either uncompressed or compressed
with the `.zstd` suffix. The first run streams each source into memory-mapped
arrays in a directory beside the source, for example `.HIGGS.csv.cache/`.
The cache is disposable. The first run builds it from scratch and leaves old
versioned directories alone. If you use `--cache-dir`, choose a fresh directory
when changing the source or preprocessing code.

Download [`HIGGS.csv.gz` from UCI](https://archive.ics.uci.edu/dataset/280/higgs),
then decompress it to `HIGGS.csv` or recompress the CSV stream as `.zstd`.
Download `kaggle-display-advertising-challenge-dataset.tar.gz` from
[Criteo's dataset page](https://ailab.criteo.com/ressources/) under its terms,
extract the headerless TSV `train.txt`, and use it directly or recompress it as
`.zstd`. The similarly named Criteo 1-TB dataset is different.

HIGGS uses the first 10 million rows for training, the next 500,000 for
validation, and the final 500,000 for test. All 28 fields remain numeric and
are standardized using training-only statistics.

Criteo uses the first 80% of rows for training, the next 10% for validation,
and the final 10% for test. Its 13 numeric and 26 categorical fields are fitted
on a reproducible sample of the training split. Categorical values receive
exact field-local IDs. Numeric fields use either buckets or a hybrid continuous
representation. Each preprocessing directory stores the fitted parameters in
`parameters.pkl.zstd`. The `encoded/` directory contains the feature IDs in
source order and, for the hybrid encoding, the 13 numeric weights per row.
If you have separate `train/` and `holdout/` caches, the next run rebuilds
the encoded arrays automatically. It reuses the raw corpus, permutations and
fitted parameters. Once the new cache is ready, the old directories can be
removed to reclaim disk space.

Use the sanity profile to check data preparation and training. The robustness
experiment reads the selected rates from HIGGS scaling in the same directory.

```bash
make higgs-scaling higgs-robustness PROFILE=sanity HIGGS="$HIGGS"
make criteo-scaling PROFILE=sanity CRITEO="$CRITEO"
```

For a full run, either use Make or write model families one at a time.
Overwrite the first shard and append each remaining family to the same file.

```bash
uv run python -m paper.experiments.higgs_scaling \
  --data "$HIGGS" --profile full --variant linear --out local-runs/higgs_scaling_full.parquet

for variant in mlp-1 mlp-2 mlp-3 spectral; do
  uv run python -m paper.experiments.higgs_scaling \
    --data "$HIGGS" --profile full --variant "$variant" \
    --out local-runs/higgs_scaling_full.parquet --write-mode append
done
make higgs-robustness HIGGS="$HIGGS"
```

```bash
uv run python -m paper.experiments.criteo_scaling \
  --data "$CRITEO" --profile full --variant linear-bucketed --out local-runs/criteo_scaling_full.parquet

for variant in linear-continuous fm spectral-bucketed spectral-continuous; do
  uv run python -m paper.experiments.criteo_scaling \
    --data "$CRITEO" --profile full --variant "$variant" \
    --out local-runs/criteo_scaling_full.parquet --write-mode append
done
```

HIGGS robustness measures the observed change in each test logit against its
spectral-norm feature bound over all 500,000 test rows. The default maximum
perturbation is 0.5 in standardized units. Use `--noise-level` to change it.

## Scaling protocol

HIGGS and Criteo use the `repeated_shuffle` protocol. A `data_seed` defines a
deterministic sequence of fresh permutations of the fixed training pool. These
permutations form one continuous minibatch stream, so `train_size` means the
exact number of examples seen by the optimizer rather than the number of
distinct rows.

At each requested `train_size`, each model and capacity selects the learning
rate with the lowest median validation loss across tuning seeds. Fresh
evaluation trajectories then report test metrics only for the selected rate.
Learning rates, checkpoints, and summaries are therefore selected without test
data. Reported curves aggregate evaluation seeds with medians and interquartile
ranges.

The full profiles are substantial. `--workers` runs independent trajectories
in parallel, while `--quiet` suppresses progress output. Each module exposes
all available options through `--help`.

## Results and notebooks

Experiments write Zstandard-compressed Parquet files. Read them with
`pd.read_parquet(path)`. Parquet preserves the exact learning rates,
including those generated on logarithmic grids. All experiment CLIs accept
`--out-dir` or a specific `--out FILE.parquet`. Make uses `OUT_DIR`.
The notebooks look in `local-runs/` by default. Adjust their paths if using
another directory.

| Make target | Full-profile output | What each row records |
| --- | --- | --- |
| `univariate`, `bivariate`, `bivariate-both` | `univariate_full.parquet`, `bivariate_full.parquet`, `bivariate_monotone_both_full.parquet` | A checkpoint with validation and test RMSE. The `model` field identifies the representation. |
| `nist`, `rainfall` | `nist_full.parquet`, `rainfall_full.parquet` | A tuning or evaluation fit with the same fields as the retained comparisons. |
| `higgs-scaling`, `criteo-scaling` | `higgs_scaling_full.parquet`, `criteo_scaling_full.parquet` | A checkpoint with the pool size, phase, model, dimension, training budget, seeds, rate and scores. |
| `higgs-robustness` | `higgs_robustness_full_noise_0p5.parquet` | One feature and magnitude bin per fit. `ratio_counts` holds the histogram as an array. |

Run HIGGS scaling before robustness. Use the same profile and data when
combining shards. The profile specifies the optimizer and preprocessing
settings. The HIGGS summary derives MLP widths and parameter counts from
the model grid.

The [manifest](local-runs/README.md) documents the retained CSV results.
New runs leave those files alone. To reproduce an archived analysis, use
its producing revision. To refresh a current notebook after generating its
Parquet input, run it from the repository root.

```bash
uv run jupyter execute --inplace notebooks/univariate_fitting.ipynb
```

The notebooks cover the following experiments.

- `math_props.ipynb` — elementary spectral properties
- `univariate_fitting.ipynb` and `bivariate_fitting.ipynb` — synthetic scaling
- `bivariate_monotone_both_fitting.ipynb` — scaling and target surfaces for
  bivariate functions monotone in both inputs, with final-budget comparisons
- `nist_scaling.ipynb` and `rainfall_scaling.ipynb` — comparisons across
  training days and stations
- `higgs_scaling.ipynb` and `criteo_scaling.ipynb` — real-data scaling
- `higgs_robustness.ipynb` — feature-sensitivity histograms

## Citation and license

Formal citation metadata will be added with the public paper record. Until then,
identify reproduced results by the repository URL and the producing commit in
the result manifest.

The code is released under the [BSD 3-Clause License](LICENSE).
