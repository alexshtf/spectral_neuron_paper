"""Fit general surfaces and compare constraints for targets monotone in the last input."""

from functools import partial

from paper.experiments import synthetic

PROFILES = synthetic.standard_profiles((5, 9, 13))
run_profile = partial(synthetic.run_profile, input_dim=2)


def main(argv: list[str] | None = None) -> None:
    synthetic.run_cli("bivariate", PROFILES, run_profile, argv=argv)


if __name__ == "__main__":
    main()
