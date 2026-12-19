"""Fit targets monotone in both coordinates with unconstrained and PSD pencils."""

from functools import partial

from paper.experiments import synthetic

PROFILES = synthetic.standard_profiles(
    (5, 9, 13),
    fits=(synthetic.FitSpec("monotone-both", 0), synthetic.FitSpec("monotone-both", 2)),
)
run_profile = partial(synthetic.run_profile, input_dim=2)


def main(argv: list[str] | None = None) -> None:
    synthetic.run_cli("bivariate_monotone_both", PROFILES, run_profile, argv=argv)


if __name__ == "__main__":
    main()
