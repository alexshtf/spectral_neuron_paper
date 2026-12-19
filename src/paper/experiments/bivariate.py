"""Approximation of surfaces with a shape constraint on one coordinate.

For the monotone targets, increasing the second input cannot decrease the
target value. The first input may have either effect. We fit models with
and without this constraint to the same observations. The experiment also
includes general surfaces, for which we fit only the unconstrained model.
"""

from functools import partial

from paper.experiments import synthetic

PROFILES = synthetic.standard_profiles((5, 9, 13))
run_profile = partial(synthetic.run_profile, input_dim=2)


def main(argv: list[str] | None = None) -> None:
    synthetic.run_cli("bivariate", PROFILES, run_profile, argv=argv)


if __name__ == "__main__":
    main()
