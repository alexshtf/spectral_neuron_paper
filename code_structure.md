# Code structure

## Follow an experiment from profile to figure

To compare unconstrained and monotone models on the same bivariate target,
run the smallest profile from [the two-coordinate experiment](src/paper/experiments/bivariate_monotone_both.py).

```python
from paper.experiments import bivariate_monotone_both, synthetic
from paper.plotting import plot_monotone_scaling

profile = bivariate_monotone_both.PROFILES["sanity"]
raw = bivariate_monotone_both.run_profile(profile)
summary = synthetic.summarize_results(raw, profile)
figure = plot_monotone_scaling(summary)
```

To trace a single fit, start at [`run_one`](src/paper/experiments/synthetic.py).
It builds a [task](src/paper/datasets/synthetic/task.py) and a
[model](src/paper/models/dense.py). Follow `fit` into
[`train_blocks`](src/paper/training/events.py), then return to
`summarize_results` to see how the notebook gets its curves.

For a real dataset, start with the study's `run_profile` and follow
[`TuningGrid.run`](src/paper/experiments/tuning.py) through learning rate
selection and evaluation. Compare the [HIGGS and Criteo checkpoints](src/paper/experiments/scaling.py)
with the [separate fits for each sample of days or stations](src/paper/experiments/sample_efficiency.py).

## Find a study

Each dataset link opens the package docstring describing a row, its
preprocessing and the split. The experiment modules define the profiles.

| Dataset | Experiment | Shared experiment code |
| --- | --- | --- |
| [Synthetic](src/paper/datasets/synthetic/__init__.py) | [One input](src/paper/experiments/univariate.py), [two inputs](src/paper/experiments/bivariate.py), [both monotone](src/paper/experiments/bivariate_monotone_both.py) | [Synthetic fitting](src/paper/experiments/synthetic.py) |
| [HIGGS](src/paper/datasets/higgs/__init__.py) | [Scaling](src/paper/experiments/higgs_scaling.py) and [sensitivity after scaling](src/paper/experiments/higgs_robustness.py) | [Scaling](src/paper/experiments/scaling.py) |
| [Criteo](src/paper/datasets/criteo/__init__.py) | [Click prediction](src/paper/experiments/criteo_scaling.py) | [Scaling](src/paper/experiments/scaling.py) |
| [NIST](src/paper/datasets/nist/__init__.py) | [Solar power](src/paper/experiments/nist.py) | [Sample efficiency](src/paper/experiments/sample_efficiency.py) |
| [Rainfall](src/paper/datasets/rainfall/__init__.py) | [Rainfall exceedance](src/paper/experiments/rainfall.py) | [Sample efficiency](src/paper/experiments/sample_efficiency.py) |

## Find the code to change

The packages expose their public interfaces through `__init__.py`.
The [tests](tests/) follow the same package layout.

| To change | Start here |
| --- | --- |
| Model construction and capacity | [`paper.models`](src/paper/models/__init__.py), [matrix pencils](src/paper/models/pencil.py), [parameter matching](src/paper/models/parameters.py) |
| Data preparation and batching | [`paper.datasets`](src/paper/datasets/__init__.py), then the dataset's `task.py` |
| FitStream pipelines | [`paper.training`](src/paper/training/__init__.py), [metrics](src/paper/training/metrics.py), [early stopping](src/paper/training/stopping.py) |
| Run grids and results | [`paper.experiments`](src/paper/experiments/__init__.py), [tuning](src/paper/experiments/tuning.py), [Parquet files](src/paper/experiments/results.py) |
| Figures | [`paper.plotting`](src/paper/plotting/__init__.py), [learning curves](src/paper/plotting/_common.py), [eigenvalues](src/paper/plotting/pencil.py) and the [analysis notebooks](notebooks/) |

See the [README](README.md) for setup and commands. The
[result manifest](local-runs/README.md) identifies the versions that
produced the saved runs.
