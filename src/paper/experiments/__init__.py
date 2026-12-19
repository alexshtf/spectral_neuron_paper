"""Experimental protocols and model selection for the spectral neuron studies.

Each study defines profiles specifying the models, sample sizes, learning
rates and random seeds to compare. Its `run_profile` function returns
a table of measurements. The interpretation of a row depends on the
protocol.

* In `synthetic`, each row is a checkpoint. For each training budget
  we select a checkpoint within each run, then a learning rate across
  runs, using validation RMSE for both decisions.
* In `scaling`, each row reports HIGGS or Criteo performance after a
  given number of examples. We select learning rates on validation
  data and retrain at those rates for testing.
* In `sample_efficiency`, each row describes a fit on a subset of days or
  stations. Validation determines both the stopping epoch and the
  learning rate.

All three protocols reserve test scores for reporting. The separate
`higgs_robustness` study reproduces selected HIGGS fits to measure the
sensitivity of the logit to each feature.
"""

from .results import DEFAULT_RUNS_DIR, PROJECT_ROOT, result_path, summarize_quantiles, write_results
from .runner import experiment_parser, run_many
from .tuning import SeedGrid, TuningGrid, select_learning_rates, select_rows_at_learning_rates

__all__ = [
    "DEFAULT_RUNS_DIR",
    "PROJECT_ROOT",
    "SeedGrid",
    "TuningGrid",
    "experiment_parser",
    "result_path",
    "run_many",
    "select_learning_rates",
    "select_rows_at_learning_rates",
    "summarize_quantiles",
    "write_results",
]
