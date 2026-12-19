"""Fit general and monotone curves, with and without a monotone model constraint."""

from functools import partial

from paper.experiments import synthetic

PROFILES = synthetic.standard_profiles((5, 10, 20))
run_profile = partial(synthetic.run_profile, input_dim=1)


def main(argv: list[str] | None = None) -> None:
    synthetic.run_cli("univariate", PROFILES, run_profile, argv=argv)


if __name__ == "__main__":
    main()
