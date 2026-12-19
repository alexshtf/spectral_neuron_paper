"""Matplotlib figures for the spectral neuron experiments.

Learning curves show median test scores and interquartile ranges across
repeated fits. The synthetic, HIGGS and Criteo plots take the summaries
returned by each experiment's `summarize_results`. Solar power and rainfall
plots take individual evaluation fits from `select_evaluations` so that
we can compute paired differences before aggregating across seeds.

The target galleries use `TargetSpec` objects. The HIGGS sensitivity plot
uses the histograms produced by `higgs_robustness`. Each plotting function
returns a Matplotlib figure.
"""

from .criteo import (
    plot_criteo_fm_dimensions,
    plot_criteo_models_by_dimension,
    plot_criteo_spectral_comparison,
    plot_criteo_spectral_dimensions,
)
from .higgs import (
    plot_higgs_models_by_dimension,
    plot_higgs_spectral_dimensions,
)
from .robustness import plot_higgs_deviation_shell_grid
from .sample_efficiency import paired_scores, plot_differences, plot_scores
from .synthetic import (
    plot_general_scaling,
    plot_monotone_scaling,
)
from .targets import (
    plot_bivariate_target_gallery,
    plot_target_gallery,
)

__all__ = [
    "paired_scores",
    "plot_bivariate_target_gallery",
    "plot_criteo_fm_dimensions",
    "plot_criteo_models_by_dimension",
    "plot_criteo_spectral_comparison",
    "plot_criteo_spectral_dimensions",
    "plot_differences",
    "plot_general_scaling",
    "plot_higgs_deviation_shell_grid",
    "plot_higgs_models_by_dimension",
    "plot_higgs_spectral_dimensions",
    "plot_monotone_scaling",
    "plot_scores",
    "plot_target_gallery",
]
