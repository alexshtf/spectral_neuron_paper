# Code structure

The repository is easiest to understand as a research pipeline rather than as
a collection of modules:

```mermaid
flowchart LR
    A["Profile / run grid"] --> B["Target or raw corpus"]
    A --> C["Seeded model"]
    B --> D["Task: tensor batches"]
    C --> E["FitStream training events"]
    D --> E
    E --> F["Raw result rows"]
    F --> G["Validation selection and summaries"]
    G --> H["Plotting API"]
    H --> I["Thin notebooks / paper figures"]
```

The main code lives under [`src/paper/`](src/paper/). Targets and raw datasets
produce tasks, tasks feed tensor batches to models, and the training layer emits
checkpoint events. Experiment modules turn those events into result tables;
selection and plotting happen afterward.

## 1. Core contracts

### Tasks define the data/training boundary

[`tasks.py`](src/paper/tasks.py) defines the common batch contract:

```text
(model_inputs, labels)
```

`model_inputs` is always a tuple, allowing training to call
`model(*model_inputs)` uniformly:

- dense models receive `((x,), y)`;
- sparse models can receive `((feature_ids, feature_values), y)`.

`TrainTask` promises training batches, while `Task` adds fresh validation and
test iterators. These are structural protocols rather than framework base
classes, so `SyntheticTask`, `HiggsTask`, and `CriteoTask` can implement the
same small interface without sharing an artificial inheritance hierarchy.

Tasks own sampling, data access, and NumPy-to-Torch conversion. Models and
training code operate only on tensors.

For synthetic data, `SyntheticTask` prepares the requested training budget in
memory, evaluating the target and converting to tensors once before yielding
minibatch slices. Input and noise draws remain interleaved per minibatch to
preserve the seeded sample sequence. The univariate test set is linearly spaced;
the bivariate test set is
a tensor-product grid. Test labels are exact target values without training
noise.

### Models contain the mathematical primitives

[`models.py`](src/paper/models.py) contains the spectral neurons and comparison
models:

- `TrilEmbed` maps compact lower-triangular coordinates to a symmetric matrix;
  `pack` provides the inverse map. Both preserve Euclidean/Frobenius norms.
- `KthEigvalMonotone` implements the dense spectral neuron:

  ```text
  features
    -> affine triangular coordinates (with Gram on monotone coefficients)
    -> symmetric matrix
    -> ordered eigenvalues
    -> selected eigenvalue
  ```

  The last `n_monotone` features have full SPD coefficients; the preceding
  coefficients and A0 are freely symmetric.
- `SparseKthEigval` implements the unconstrained spectral neuron for weighted
  sparse feature IDs. It sums embedding lookups in packed coordinates, with
  sparse gradients. Criteo uses this class.
- `_reset_spectral_pencil_` initializes both models using the same mathematical
  bound. Dense models pass the number of features as `fan_in`; sparse models
  pass the number of active fields.
- `SparseLinear` and `FactorizationMachine` implement the Criteo comparison
  families with the same sparse-input convention.
- `ModelSpec` and `make_model` form the small factory used by synthetic
  experiments. A spec declares `dim` and `n_monotone`; its model label follows
  from whether the monotone tail is empty.
- `make_seeded_model` scopes model initialization with
  `torch.random.fork_rng`, preserving the caller's global RNG state.

[`targets.py`](src/paper/targets.py) contains the NumPy-only synthetic target
generators: general, monotone, and convex targets in one or two dimensions.
`TargetSpec` is their reproducible identity, while `make_target` and
`make_bivariate_target` perform seeded dispatch.

Synthetic profiles declare `FitSpec(target_kind, n_monotone, unconstrained)` entries. The original
profiles use `n_monotone=1` for monotone fits and `0` for unconstrained fits;
their bivariate monotone targets constrain only the second coordinate.
`bivariate_monotone_both` compares unconstrained and `n_monotone=2` Gram
neurons on `monotone-both` targets:
tensor-product cubic B-splines with coefficients increasing along both axes,
without requiring nonnegative mixed differences. It reuses the synthetic
runner, profiles, result schema, and validation-based summary functions.
HIGGS uses `n_monotone=0`; Criteo's sparse model is unconstrained.
Both therefore record `n_monotone=0` in results. The old spectral model
classes and diagonal-only monotone coefficient are removed. To use a larger
monotone tail directly:

```python
from paper.models import KthEigvalMonotone

model = KthEigvalMonotone(
    num_features=3, dim=5, eig_idx=2, n_monotone=2, init_radius=5.0
)
```

The last `n_monotone` columns are monotone; preceding columns are
unconstrained. Counts from zero through `num_features` are supported.
`coefficient_matrices(dtype=...)` returns A0
and the represented feature matrices, optionally promoting coordinates before
embedding them. This is also the interface used by HIGGS robustness. Each
forward transforms the monotone coefficients once and sums in packed symmetric
coordinates before constructing the input pencils.

Initialization is designed jointly for the entire pencil. A0 starts diagonal,
with selected eigenvalue zero, lower eigenvalues at -1 and higher ones at +1.
Its parameters still span every symmetric matrix. Feature matrices start as
`Ai = ci I + Ei`, with `b = fan_in**-0.5` and centers in `[-b, b]`, or
`[b/2, b]` for monotone features. Dense, traceless perturbations are sampled
directly in packed coordinates. A nonzero coupling to A0's selected eigenvector
ensures that every feature matrix fails to commute with A0 when dimension
exceeds one.

Each perturbation is normalized to Frobenius norm
`min(b/4, 1/(4 R fan_in))`, where `R = init_radius`. This uses the isometry of
`TrilEmbed` and requires neither dense batches of matrices nor eigensolves.
For any `fan_in` terms with weights bounded by R, the perturbation of the pencil
has operator norm at most 1/4. Weyl's inequality then leaves the selected gap
at least 1/2. The positive centers dominate their perturbations, so monotone
coefficients are SPD before conversion to Gram coordinates via Cholesky.
Gram stores the raw lower
triangle of L (no off-diagonal scaling and no diagonal transform) and forms
`A = L @ L.T`. This needs no coefficient factorization during training and
allows singular PSD matrices. Dimension one is necessarily affine.

For sparse inputs, `num_features` is the vocabulary size and `num_fields` is
the number of active IDs per example. The same bound applies even when IDs
repeat. Initialization fills the packed parameter table in place, and training
looks up only active rows. The sparse class needs no dense input vectors,
monotone-coordinate transformation, or dataset-specific initialization policy.

Result files record `spectral_model` as `symmetric` or `triangular-gram`,
along with `n_monotone`. Run identity,
checkpoint and learning-rate selection, summaries, and plots distinguish these
arms. HIGGS and Criteo use `symmetric`; HIGGS robustness
validates it when selecting learning rates from scaling results. The CLI and notebook default paths now
use `local-runs/`, matching Make's default output directory.

Synthetic experiments use freely symmetric A0 and unconstrained coefficients,
and A = L L^T for the last `n_monotone` coefficients. L stores raw lower-triangular
entries, including an unconstrained diagonal. Both representations use d(d+1)/2
parameters per coefficient. There is no parametrization selector.

Initialization constructs Ai = ai I + Ei with dense, noncommuting perturbations
and a controlled selected eigenvalue gap. Monotone features have positive centers
and are encoded with L = chol(Ai); other coefficients stay directly symmetric.
Changing `n_monotone` changes the initial affine slopes, while the initial
nonlinear component and eigenvalue gaps match for a fixed seed. Adam uses no
weight decay; learning rates and checkpoints are selected using validation.

`make univariate` and `make bivariate` each run three fits per grid point:
unconstrained models on general and monotone targets, and a model enforcing
monotonicity on the monotone targets. `make bivariate-both` runs two fits:
fully unconstrained and monotone in both features. Profiles, worker parallelism,
and progress reporting apply to each complete grid.

`make bivariate-both` invokes `bivariate_monotone_both` and writes
`local-runs/bivariate_monotone_both_<profile>.csv.zst`. The notebooks validate
the current grid before plotting. Completed parametrization comparisons are
preserved as historical artifacts under `local-runs/archive/` and `plots/`.

## 2. FitStream-native training

[`training.py`](src/paper/training.py) is the center of the experiment
infrastructure. `train_events` is the single training loop. It consumes one
continuous training iterator and yields a FitStream event at each requested
checkpoint containing:

- the live model;
- optimizer step;
- cumulative number of examples seen;
- cumulative training time.

Downstream FitStream transformations consume an event before training resumes,
so metrics are evaluated against the model at exactly that checkpoint.

The synthetic path composes the stream as follows:

```text
train_events
  -> augment with validation metrics
  -> augment with test metrics
  -> collect_pd
```

The relevant functions are `train_events`, `evaluate_on`, and
`fit_and_evaluate`. `Objective` bundles the loss and the validation/test metric
sets.

Real-data scaling uses the same event source but separates selection from final
reporting:

- `fit_validation_trajectory` evaluates every tuning checkpoint;
- validation metrics select learning rates and checkpoints;
- `fit_test_trajectory` trains a fresh model continuously and evaluates only
  the selected checkpoints.

[`tuning.py`](src/paper/tuning.py) contains validation-only learning-rate
selection. It scores each candidate by median validation performance across
seeds, rejects candidates with nonfinite trials, and breaks exact ties toward
the lower learning rate.

[`shuffling.py`](src/paper/shuffling.py) supports the large datasets. Its
`ShuffledEpochs` object persists deterministic permutations and exposes them as
one continuous minibatch stream. Row IDs are sorted within each minibatch for
memory-mapped access without changing random batch membership.

## 3. Experiment orchestration

The experiment layer has one synthetic path, one shared real-data scaling path,
and one downstream robustness analysis:

| Experiment | Entry module | Data/task layer | Orchestration |
| --- | --- | --- | --- |
| Univariate | [`univariate.py`](src/paper/experiments/univariate.py) | [`tasks.py`](src/paper/tasks.py) | [`synthetic.py`](src/paper/experiments/synthetic.py) |
| Bivariate | [`bivariate.py`](src/paper/experiments/bivariate.py) | [`tasks.py`](src/paper/tasks.py) | [`synthetic.py`](src/paper/experiments/synthetic.py) |
| HIGGS scaling | [`higgs_scaling.py`](src/paper/experiments/higgs_scaling.py) | [`higgs.py`](src/paper/higgs.py) | [`scaling.py`](src/paper/experiments/scaling.py) |
| Criteo scaling | [`criteo_scaling.py`](src/paper/experiments/criteo_scaling.py) | [`criteo.py`](src/paper/criteo.py) | [`scaling.py`](src/paper/experiments/scaling.py) |
| HIGGS robustness | [`higgs_robustness.py`](src/paper/experiments/higgs_robustness.py) | [`higgs.py`](src/paper/higgs.py) | Selected HIGGS scaling runs |

[`runner.py`](src/paper/experiments/runner.py) provides serial or
process-parallel mapping with progress reporting. [`results.py`](src/paper/experiments/results.py)
owns result writing and median/interquartile summaries.

### Synthetic experiments

[`synthetic.py`](src/paper/experiments/synthetic.py) contains the complete
synthetic workflow:

- `Profile` defines sweep axes;
- `RunGrid` expands target, model, learning-rate, noise, and seed combinations;
- `run_config` constructs one target, task, seeded model, and training
  trajectory;
- `run_profile` maps `run_config` over the grid;
- `summarize_results` selects checkpoints and learning rates using validation
  RMSE, then summarizes test RMSE across evaluation seeds.

[`univariate.py`](src/paper/experiments/univariate.py) and
[`bivariate.py`](src/paper/experiments/bivariate.py) are intentionally thin.
They provide the appropriate target factory, task factory, and complexity set,
then delegate to the shared synthetic workflow.

An end-to-end univariate run follows this path:

```text
univariate entry point
  -> synthetic Profile and RunGrid
  -> run_config
  -> target + SyntheticTask + model
  -> training.fit_and_evaluate
  -> raw checkpoint table
  -> synthetic.summarize_results
  -> plotting.plot_general_scaling or plot_monotone_scaling
```

### Shared real-data scaling

[`scaling.py`](src/paper/experiments/scaling.py) defines the generic protocol
used by HIGGS and Criteo:

- `ScalingSchema` describes the persisted result table;
- `SeedGrid`, `RunConfig`, and `SelectedRun` describe tuning and evaluation
  runs;
- `ScalingRunner` accepts domain callbacks for task/model construction and
  metadata;
- `run_tuning_and_evaluation` runs tuning, selects configurations, retrains
  fresh models, and evaluates their test metrics;
- `select_evaluations` and `summarize_evaluations` produce the plotting table;
- `validate_results` checks that a retained artifact represents the expected
  experiment grid.

The shared runner owns the experiment protocol; dataset modules retain their
actual data and model policies.

### HIGGS

[`higgs.py`](src/paper/higgs.py) streams the raw CSV into memory-mapped features
and labels, computes training-only normalization statistics, exposes the fixed
train/validation/test split, and implements `HiggsTask`.

[`higgs_scaling.py`](src/paper/experiments/higgs_scaling.py) defines profiles,
capacity-matched linear/MLP/spectral model specifications, model construction,
and the callbacks passed to `ScalingRunner`.

The path is:

```text
prepare_corpus
  -> HiggsCorpus + ShuffledEpochs
  -> HiggsTask + model
  -> ScalingRunner tuning trajectories
  -> validation-selected configurations
  -> fresh test trajectories
  -> summarized binary metrics
```

### Criteo

[`criteo.py`](src/paper/criteo.py) is larger because it owns the full sparse
data pipeline:

- raw TSV to numeric, categorical, and label memmaps;
- training-only vocabulary and numeric preprocessing;
- bucketed and hybrid-continuous representations;
- cached encoded train/holdout arrays;
- `CriteoTask`, which emits the input tuple required by each sparse model.

[`criteo_scaling.py`](src/paper/experiments/criteo_scaling.py) binds the linear,
factorization-machine, and spectral variants to their required preprocessing
and delegates the training protocol to the same `ScalingRunner` used by HIGGS.

### HIGGS robustness

[`higgs_robustness.py`](src/paper/experiments/higgs_robustness.py) is downstream
scientific analysis rather than another scaling framework. It reads selected
spectral configurations from the HIGGS scaling artifact, retrains them, extracts
their feature matrices, and measures perturbation deviations over the complete
test split. Its output is a compact histogram table rather than per-example
rows.

## 4. Results, plotting, and notebooks

[`plotting/__init__.py`](src/paper/plotting/__init__.py) is the curated public
plotting API. Notebook code should import from this facade instead of private
plotting modules.

The implementation is split by scientific domain:

- [`plotting/_common.py`](src/paper/plotting/_common.py) contains shared curve
  styles, facet construction, median lines, and interquartile bands;
- [`plotting/synthetic.py`](src/paper/plotting/synthetic.py) contains the
  general and monotone synthetic layouts;
- [`plotting/higgs.py`](src/paper/plotting/higgs.py) and
  [`plotting/criteo.py`](src/paper/plotting/criteo.py) contain real-data scaling
  views;
- [`plotting/robustness.py`](src/paper/plotting/robustness.py) aggregates and
  renders perturbation histogram shells;
- [`plotting/targets.py`](src/paper/plotting/targets.py) renders target
  galleries.

The notebooks in [`notebooks/`](notebooks/) are deliberately thin. They load a
raw artifact from `local-runs/`, validate its expected grid, select and summarize
it, and call the plotting API. Retained artifacts and their manifest also live in
[`local-runs`](local-runs/README.md); use their recorded producing
commits to reproduce the old models and result schemas.

## 5. Tests as executable documentation

The most useful files to read beside the implementation are:

- [`test_models.py`](tests/test_models.py): model mathematics, initialization,
  and shape contracts;
- [`test_monotone_model.py`](tests/test_monotone_model.py) and
  [`test_sparse_model.py`](tests/test_sparse_model.py): gap and noncommutation
  guarantees, monotonicity, and equivalence of sparse and dense evaluations;
- [`test_tasks.py`](tests/test_tasks.py): task and data-boundary contracts;
- [`test_training.py`](tests/test_training.py): FitStream events and checkpoint
  behavior;
- [`test_tuning.py`](tests/test_tuning.py): validation-only selection;
- [`test_scaling.py`](tests/test_scaling.py): shared real-data orchestration;
- [`tests/plotting/`](tests/plotting/): pure plotting transforms and sparse
  visual-contract tests.

The dataset and experiment test modules add small end-to-end checks for HIGGS,
Criteo, synthetic profiles, and robustness analysis.

## Recommended reading order

For a first pass through the code:

1. Read [`tasks.py`](src/paper/tasks.py) to learn the batch contract.
2. Read [`models.py`](src/paper/models.py), especially `TrilEmbed` and
   `KthEigvalMonotone`.
3. Follow `train_events` through `fit_and_evaluate` in
   [`training.py`](src/paper/training.py), with
   [`test_training.py`](tests/test_training.py) open beside it.
4. Trace [`univariate.py`](src/paper/experiments/univariate.py) into
   [`synthetic.py`](src/paper/experiments/synthetic.py) for the shortest complete
   experiment.
5. Read `ScalingRunner` in
   [`scaling.py`](src/paper/experiments/scaling.py), then its concrete HIGGS
   binding in [`higgs_scaling.py`](src/paper/experiments/higgs_scaling.py).
6. Read [`higgs.py`](src/paper/higgs.py) to see the real-data task boundary.
7. Read Criteo afterward; its architecture is the same, but preprocessing and
   cached sparse encodings add another layer.
8. Finish with the plotting facade and one corresponding notebook.
9. Read HIGGS robustness last: it demonstrates how selected scaling runs feed a
   second scientific analysis.

If inspecting only one function in depth, choose `train_events`: it is where
task iteration, model optimization, checkpoint semantics, and FitStream
composition meet.
