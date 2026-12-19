"""Run the paper's experiments and turn their raw measurements into curves.

Start in the dataset's experiment module. Its profiles specify the grid of fits
and run_profile returns a table that can be saved with write_results. The unit
of a row and the point at which we choose a learning rate depend on the study.

* synthetic records each checkpoint. At each budget we select a checkpoint
  per run and then a learning rate across seeds, both by validation RMSE.
* scaling tunes on HIGGS or Criteo and retrains at the selected rates. A row
  measures one budget along a trajectory. higgs_robustness replays the final
  spectral fits to measure sensitivity to individual features.
* sample_efficiency fits each number of NIST days or rainfall stations
  separately. One row describes a fit after validation-based early stopping.

The plotting modules consume summaries or checked evaluation rows. Test scores
are reserved for reporting in all three studies.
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
