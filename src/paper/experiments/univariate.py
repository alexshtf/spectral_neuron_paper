"""Approximating univariate functions with spectral neurons.

We fit an unconstrained model to each curve. For increasing targets we
also fit a monotone model to the same sample to measure the effect of
imposing a known shape constraint.
"""

from paper.experiments import experiment_parser, run_cli
from paper.experiments.synthetic import run_profile, standard_profiles

PROFILES = standard_profiles(input_dim=1, complexities=(5, 10, 20))


def main(argv: list[str] | None = None) -> None:
    args = experiment_parser(PROFILES).parse_args(argv)
    run_cli("univariate", PROFILES, run_profile, args)


if __name__ == "__main__":
    main()
