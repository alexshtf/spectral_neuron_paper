# Spectral neuron experiments

The graph of an affine function of one variable is a straight line. What
shapes can we obtain by replacing its coefficients with symmetric matrices
and taking one eigenvalue of the result? The [spectral neuron paper](https://arxiv.org/abs/2608.08003)
studies models of the form

$$
\boldsymbol{x} \mapsto
\lambda_k\left(\boldsymbol{A}_0 + x_1\boldsymbol{A}_1 + \cdots + x_n\boldsymbol{A}_n\right),
$$

where $\lambda_k$ is the $k$th eigenvalue in ascending order. The
[illustrated examples](notebooks/math_props.ipynb) show how the choice
of eigenvalue affects the shape of the function.

We study how prediction error changes with model size and training data,
when enforcing monotonicity helps, and how tightly the spectral norms of
the learned matrices bound sensitivity to individual features.

For dense inputs, [`SpectralNeuron`](src/paper/models/dense.py) can require
the prediction to be nondecreasing in the last `n_monotone` features. We
represent each corresponding matrix as $\boldsymbol{L}\boldsymbol{L}^T$
with $\boldsymbol{L}$ lower triangular. Increasing the feature then adds a
positive semidefinite matrix, so no ordered eigenvalue can decrease. The
intercept and the remaining matrices are unrestricted and symmetric.
On Criteo, [`SparseSpectralNeuron`](src/paper/models/sparse.py) takes feature
IDs and optional weights. Both models use the same
[initialization](src/paper/models/pencil.py).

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

[Code structure](code_structure.md) walks through a complete experiment
and links to the modules that define the datasets, models, FitStream
pipelines, experiment profiles and figures. The [tests](tests/) follow
the same layout.

The [notebooks](notebooks/) read experiment results from `local-runs/`.
The [result manifest](local-runs/README.md) identifies the archived runs.
The directories `plots/` and `visuals/` contain figure exports.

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

How much do we gain by imposing a shape constraint that we know the
target satisfies? We fit the same observations with an unrestricted
spectral neuron and a monotone one. Both have $d(d+1)/2$ free parameters
per matrix of dimension $d$. For a target with no shape constraint, we
fit only the unrestricted model.

| Make target | Target domain | Shape constraints compared | Meaning of complexity |
| --- | --- | --- | --- |
| [`univariate`](notebooks/univariate_fitting.ipynb) | $[-4,4]$ | Unrestricted or increasing | Interpolation points |
| [`bivariate`](notebooks/bivariate_fitting.ipynb) | $[-4,4]^2$ | Unrestricted or increasing in the second input | Interpolation points per axis |
| [`bivariate-both`](notebooks/bivariate_monotone_both_fitting.ipynb) | $[-4,4]^2$ | Unrestricted or increasing in both inputs | Cubic B-spline coefficients per axis |

We sample training inputs uniformly and add Gaussian noise to the
responses in the noisy runs. Each Adam update uses 32 fresh examples.
A larger training budget therefore increases both the sample size and
the number of updates. We evaluate the [target function](src/paper/datasets/synthetic/targets.py)
once on the entire training sample, so memory use grows with the largest
budget in the profile.

At each budget we select the checkpoint with the lowest validation RMSE
so far within each run. We then choose the learning rate with the lowest
median validation RMSE across seeds. We report test RMSE against the
exact target on a fixed grid. The full profile uses 32 target functions
per complexity and three initializations per target.

```bash
make univariate bivariate bivariate-both PROFILE=sanity
make univariate bivariate bivariate-both PROFILE=full WORKERS=8
```

## Comparing monotone models on rainfall and solar power

We vary the number of training stations or operating days. At each size
we fit two spectral neurons and a
[smooth min-max network (SMM)](https://proceedings.mlr.press/v235/igel24a.html).
The `model` column identifies the three models.

| Model | Constraint |
| --- | --- |
| `symmetric` | An unrestricted spectral neuron |
| `triangular-gram` | A spectral neuron that is nondecreasing in the last two inputs |
| `smm` | A smooth min-max network with the same monotonicity constraints |

For spectral dimension $d$, SMM takes a smooth maximum of $(d+1)/2$
affine functions in each of $d$ groups and a smooth minimum over the
groups. It has the same number of coefficients as either spectral neuron,
plus one learned inverse temperature. See [`SmoothMinMax`](src/paper/models/dense.py)
for the parameterization.

The two studies share a [training protocol](src/paper/experiments/sample_efficiency.py).
For each sample size, the three models use the same observations, minibatch
orders and initialization seeds. In the full profiles we compare dimensions
3, 7 and 11. For each model, dimension and sample size we choose among
learning rates 0.003, 0.01 and 0.03 by median validation error over four
data seeds and two initialization seeds. We retrain at the selected rate
with eight new data seeds and six new initialization seeds.

Each validation check follows the smallest whole number of epochs that
gives at least 128 Adam updates, with a batch size of 512. We stop after
six checks without a sufficient improvement or after 60 checks in total.
The threshold for improvement is $10^{-5}$ in normalized RMSE for solar
power and $10^{-4}$ in log loss for rainfall. Each evaluation fit restores
its lowest-error validation checkpoint before testing, even if the last
improvement was smaller than this threshold.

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

Use `PROFILE=sanity|small|full`, `OUT_DIR` or `NIST=/path/to/ground.parquet`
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

Run `make rainfall WORKERS=14` to fit all three models. The full profile
writes 1,728 tuning fits and 3,456 evaluation fits to
`local-runs/rainfall_full.parquet`. Set `RAINFALL` to choose another input
Parquet file and `OUT_DIR` to choose the output directory.

The full experiment varies the number of training stations from 4 to 512 in
powers of two. A fixed split (seed 2026) reserves 113 stations for validation
and 113 for testing. Each data seed permutes the remaining 525 stations once.
At each budget we take the first stations in that order and train new
models. All three models use the same thresholds for each observation.

Each pass shuffles the annual maxima and draws a fresh log-uniform threshold
between 1 and 256 mm per observation. The model sees the three unit-sphere
coordinates, elevation, year, log duration and negative log threshold. The first
six inputs use the selected training stations' means and standard deviations.
The last uses the known moments of the log-uniform design. Triangular Gram and
SMM enforce nondecreasing probability with duration and nonincreasing probability
with threshold.

Validation and test use 17 fixed thresholds spaced uniformly in log space from
1 to 256 mm. We average log loss and the Brier score over every combination
of a test observation and a threshold. We also measure how often and by
how much adjacent probabilities violate each constraint, allowing a
tolerance of $10^{-6}$. For duration we compare consecutive observations
from the same station and year at a fixed threshold.
The [rainfall analysis notebook](notebooks/rainfall_scaling.ipynb)
shows the test scores, paired changes in log loss and the fraction of
fits with any violation.

## HIGGS and Criteo

Set the source paths in the shell where you run the experiments.

```bash
HIGGS=/path/to/higgs.csv.zstd
CRITEO=/path/to/train.txt.zstd
```

Both inputs must be headerless and may be either uncompressed or compressed
with the `.zstd` suffix. The first run streams each source into memory-mapped
arrays in a directory beside the source, for example `.HIGGS.csv.cache/`.
Each run reuses these files. If you change the source data or preprocessing,
use `--cache-dir` to choose a fresh directory when running the Python module.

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
and the final 10% for testing. We fit the [feature encodings](src/paper/datasets/criteo/preprocessing.py)
on the same 10% sample of the training split. Each of the 26 categorical
fields has its own vocabulary, with separate IDs for missing values and
for rare or unseen categories. The 13 integer fields use either logarithmic
buckets or a hybrid representation with continuous weights.

Each preprocessing directory stores the fitted parameters in
`parameters.pkl.zstd`. The `encoded/` directory contains the feature IDs in
source order and, for the hybrid encoding, the 13 numeric weights per row.
If you have separate `train/` and `holdout/` caches, the next run rebuilds
the encoded arrays automatically. It reuses the raw corpus, permutations and
fitted parameters. Once the new cache is ready, the old directories can be
removed to reclaim disk space.

Use the sanity profile to check data preparation and training. It runs
a small number of updates but still prepares the full dataset. The HIGGS
robustness experiment reads the selected rates from the scaling results
in the same directory.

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

For each `data_seed` we shuffle the training pool once per pass. We form
minibatches from the concatenated permutations. The horizontal axis,
`train_size`, counts every example seen by the optimizer, including repeats.
For example, after two passes through a million observations, `train_size`
is two million and `train_pool_size` is one million.

At each checkpoint we choose a learning rate separately for each model
and dimension by minimizing the median validation log loss across tuning
runs. We train new models at the selected rates. Checkpoints with the
same rate can share a fit. The curves show the median test score and
interquartile range across evaluation fits.

Use `--workers` to train independent models in parallel and `--quiet` to
suppress progress output. Each experiment lists its options with `--help`.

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
| `nist`, `rainfall` | `nist_full.parquet`, `rainfall_full.parquet` | One fit, including its sample size, seeds, rate, best epoch and scores. |
| `higgs-scaling`, `criteo-scaling` | `higgs_scaling_full.parquet`, `criteo_scaling_full.parquet` | A checkpoint with the pool size, phase, model, dimension, training budget, seeds, rate and scores. |
| `higgs-robustness` | `higgs_robustness_full_noise_0p5.parquet` | One feature and magnitude bin per fit. `ratio_counts` holds the histogram as an array. |

Each raw table records the model in `model` and the learning rate in
`lr`. The synthetic, HIGGS and Criteo summaries call the chosen rate
`selected_lr`. The solar and rainfall notebooks use the individual
evaluation fits so that they can compare models on the same samples
before taking medians.

The saved notebook outputs illustrate earlier runs. Their figures and
tables may differ from what the current code produces. The
[manifest](local-runs/README.md) documents the retained CSV files. New
runs leave these files untouched. To update a notebook, generate its
Parquet input and execute it from the repository root.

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
