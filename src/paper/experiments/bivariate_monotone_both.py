"""Approximation of surfaces that increase in both coordinates.

We fit two spectral neurons to the same observations. The first allows
any symmetric coefficient matrices. The second requires both feature
matrices to be positive semidefinite, so increasing either input cannot
decrease the prediction.
"""

from paper.experiments import experiment_parser, run_cli
from paper.experiments.synthetic import FitSpec, run_profile, standard_profiles

PROFILES = standard_profiles(
    input_dim=2,
    complexities=(5, 9, 13),
    fits=(FitSpec("monotone-both", 0), FitSpec("monotone-both", 2)),
)


def main(argv: list[str] | None = None) -> None:
    args = experiment_parser(PROFILES).parse_args(argv)
    run_cli("bivariate_monotone_both", PROFILES, run_profile, args)


if __name__ == "__main__":
    main()
