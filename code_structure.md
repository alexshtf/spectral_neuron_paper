# Code structure

To see how the monotonicity constraint affects a fit, we can train two
models on the same bivariate target. Only the second model constrains both
coordinates. This is the experiment in
[`bivariate_monotone_both.py`](src/paper/experiments/bivariate_monotone_both.py).

```python
from paper.experiments import synthetic

profiles = synthetic.standard_profiles(
    (5, 9, 13),
    fits=(synthetic.FitSpec("monotone-both", 0), synthetic.FitSpec("monotone-both", 2)),
)
profile = profiles["sanity"]
raw = synthetic.run_profile(profile, input_dim=2)
summary = synthetic.summarize_results(raw, profile)
```

`RunGrid(profile)` takes the Cartesian product of the dimensions, target
complexities, target seeds, fits, noise levels, learning rates and
initialization seeds. Each `Run` produces one row per checkpoint. Changing
the fit leaves the seeds and training budgets fixed. The test grid is
noiseless, so we can compare the two learned functions directly.

## Models and data

A dense model takes features of shape `(..., num_features)` and returns one
value per leading index. For example, two batches of four points yield eight
scalar predictions.

```python
import torch
from paper.models import SpectralNeuron, make_seeded_model

model = make_seeded_model(SpectralNeuron, num_features=2, dim=5, n_monotone=2, seed=7)
x = torch.zeros(2, 4, 2)
assert model.pencil(x).shape == (2, 4, 5, 5)
assert model(x).shape == (2, 4)
```

[`models.py`](src/paper/models.py) stores a symmetric matrix of dimension
$d$ in $d(d+1)/2$ coordinates. `SymmetricEmbedding` divides each off-diagonal
coordinate by $\sqrt{2}$ and places it in two symmetric positions. This
preserves the norm. Its `pack` method is the inverse. For the last
`n_monotone` features we instead learn a lower triangle $\boldsymbol{L}$,
then pack $\boldsymbol{L}\boldsymbol{L}^T$. Both choices use the same number
of parameters. `coefficient_matrices(dtype=...)` exposes the matrices for
inspection, including the intercept.

The intercept starts with eigenvalue zero at the selected index, −1 below
it and +1 above it, in a random orthogonal basis. Each feature starts as a
scalar identity plus independent diagonal jitter. With $n$ active inputs
and $b=1/\sqrt{n}$, the scalar is uniform on $[-b,b]$ for a free coefficient
and $[b/2,b]$ for a monotone one. For input radius $R$, the jitter has
half-width $1/(4n\max(5,R))$. The combined perturbation has operator norm
at most $1/4$, so the initial gap to any other eigenvalue is at least $1/2$.
The scalar shifts leave this gap unchanged. `SparseSpectralNeuron` uses the
same rule with $n$ equal to the number of active fields, even for repeated IDs.

[`targets.py`](src/paper/targets.py) defines NumPy target functions.
[`tasks.py`](src/paper/tasks.py) handles sampling and conversion to tensors.
A minibatch is `(inputs, labels)`, so `model(*inputs)` works for dense
`(x,)` and sparse `(feature_ids, feature_values)` inputs. Synthetic tasks
interleave input and noise draws per minibatch to preserve their seeded
sequence, then evaluate the target once for the entire training budget.

## Training with FitStream

The experiment chooses the stream source and composes the stages with
`fts.pipe`. Each event carries a live model. Evaluate it before advancing
the stream, or take a snapshot with `fts.best_model`.

| Experiment | Event source | What happens at a checkpoint |
| --- | --- | --- |
| [Synthetic](src/paper/experiments/synthetic.py) | `train_events` | Two `fts.evaluate` augmenters compute validation and test RMSE on fixed tensors. `fts.collect_pd` collects the history. |
| [HIGGS and Criteo](src/paper/experiments/scaling.py) | `train_events` | `evaluate_on` streams validation batches during tuning and test batches during retraining. |
| [NIST](src/paper/experiments/nist.py) | `fts.epoch_stream` | Take one event per block of complete epochs, up to the profile cap. |
| [Rainfall](src/paper/experiments/rainfall.py) | `train_events` | Check after the same kind of epoch block, drawing fresh thresholds in each minibatch. |
| [HIGGS robustness](src/paper/experiments/higgs_robustness.py) | `train_events` | Use the model at the final budget to measure the effect of perturbing each coordinate. |

[`training.py`](src/paper/training.py) defines `train_events` for exact
example budgets. One iterator and one set of optimizer states serve every
checkpoint. `step` counts optimizer updates and `train_size` counts examples.
Adam updates dense parameters and SparseAdam updates sparse embeddings.
Batched metrics accumulate totals across observations, so a short last
batch gets its proper weight.

For [NIST and rainfall](src/paper/experiments/sample_efficiency.py),
`fit_until_plateau` augments each check with the validation score.
`fts.early_stop` uses `min_delta` to decide when to reset patience.
`fts.best_model` saves every strict improvement, including one smaller than
`min_delta`. Nonfinite checks count toward patience. `fts.collect` keeps the
scores and the last valid snapshot, so we restore the earliest finite
validation minimum before testing.

## Scaling and selection

A model specification declares whether a variant runs once or once per
capacity. The same declaration drives model construction, the CLI choices
and validation of result files.

```python
from paper.experiments.higgs_scaling import HiggsModelSpec, PROFILES

specs = HiggsModelSpec.grid(PROFILES["small"])
spectral = HiggsModelSpec.grid(PROFILES["small"], variant="spectral")
assert [spec.dim for spec in spectral] == [3, 7]
```

- [HIGGS](src/paper/experiments/higgs_scaling.py) chooses the MLP width
  closest to the spectral parameter count for each depth.
- [Criteo](src/paper/experiments/criteo_scaling.py) matches the factorization
  machine to the spectral parameter count per feature. Each variant chooses
  bucketed or continuous numeric features.
- [Dataset I/O](src/paper/io.py) caches ZIP downloads and publishes complete
  Parquet files. [Corpus I/O](src/paper/corpus.py) prepares memory-mapped arrays in chunks.
  [HIGGS](src/paper/higgs.py) estimates normalization on the training pool.
  [Criteo](src/paper/criteo.py) fits the vocabularies and numeric encodings
  on a training sample. It stores IDs relative to each field's offset.
- [Shuffling](src/paper/shuffling.py) caches successive permutations by data
  seed. Batches can span epochs. Sorting row IDs within a batch improves
  locality and preserves membership.

[`tuning.py`](src/paper/tuning.py) chooses the lowest median validation
score across seeds, breaking ties toward the lower learning rate. A
nonfinite trial disqualifies its candidate. Synthetic fits first choose
the best validation checkpoint within each budget. Scaling groups budgets
that select the same rate so they share one retraining run per seed pair.
NIST and rainfall train a fresh model for each nested subset of days or
stations. `SeedGrid` pairs each data seed with each initialization seed.
`TuningGrid` checks the tuning and evaluation fits against those grids
and verifies that every reported test score used the selected rate.

## Reading results

The [notebooks](notebooks/) load the raw rows, validate the experiment grid
and summarize the selected test scores. [`results.py`](src/paper/experiments/results.py)
writes Parquet files and computes medians and quartiles. Scaling notebooks
call `summarize_results(raw, profile)` to validate the two phases and
compute the curves. HIGGS robustness stores an array of ratio counts for
each feature and magnitude bin. We add counts within each run, normalize
by the number of defined ratios, then average the probabilities over seeds.
[`paper.plotting`](src/paper/plotting/__init__.py) exposes the figure functions.
See the [README](README.md) for commands and the
[result manifest](local-runs/README.md) for the versions that produced the
retained files.

For executable examples of the selection rules, see
[training](tests/test_training.py), [synthetic fitting](tests/test_synthetic.py),
[scaling](tests/test_scaling.py) and [early stopping](tests/test_rainfall_experiment.py).
