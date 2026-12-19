"""Approximating univariate functions with spectral neurons.

We fit an unconstrained model to each curve. For increasing targets we
also fit a monotone model to the same sample to measure the effect of
imposing a known shape constraint.
"""

from functools import partial

from paper.experiments import synthetic

PROFILES = synthetic.standard_profiles((5, 10, 20))
run_profile = partial(synthetic.run_profile, input_dim=1)


def main(argv: list[str] | None = None) -> None:
    synthetic.run_cli("univariate", PROFILES, run_profile, argv=argv)


if __name__ == "__main__":
    main()
