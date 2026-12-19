"""Approximation of surfaces with a shape constraint on one coordinate.

For the monotone targets, increasing the second input cannot decrease the
target value. The first input may have either effect. We fit models with
and without this constraint to the same observations. The experiment also
includes general surfaces, for which we fit only the unconstrained model.
"""

from paper.experiments import experiment_parser, run_cli
from paper.experiments.synthetic import run_profile, standard_profiles

PROFILES = standard_profiles(input_dim=2, complexities=(5, 9, 13))


def main(argv: list[str] | None = None) -> None:
    args = experiment_parser(PROFILES).parse_args(argv)
    run_cli("bivariate", PROFILES, run_profile, args)


if __name__ == "__main__":
    main()
