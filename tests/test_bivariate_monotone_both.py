from dataclasses import replace
from io import StringIO

import pandas as pd

from paper.experiments import bivariate_monotone_both, synthetic


def _tiny_profile():
    return replace(
        bivariate_monotone_both.PROFILES["sanity"],
        complexities=(4,),
        target_seeds=range(1),
        init_seeds=range(1),
        dims=(3,),
        lrs=(1e-2,),
        train_sizes=(4, 8),
        batch_size=4,
        noise_stds=(0.0, 0.1),
    )


def test_profile_fits_both_monotone_features_and_reports_progress(monkeypatch):
    constructed = []
    make_model = synthetic.make_model

    def record(*args, **kwargs):
        model = make_model(*args, **kwargs)
        constructed.append((model.num_features, model.n_monotone, model.unconstrained))
        return model

    monkeypatch.setattr(synthetic, "make_model", record)
    progress = StringIO()
    profile = _tiny_profile()
    raw = bivariate_monotone_both.run_profile(
        profile, val_size=16, test_size=16, progress=True, progress_file=progress
    )

    synthetic.validate_raw(raw, profile)
    assert sorted(constructed) == sorted([
        (2, 0, "symmetric"), (2, 0, "shifted-gram"), (2, 2, "symmetric")
    ] * 2)
    assert set(raw["spectral_model"]) == {"symmetric", "shifted-gram", "triangular-gram"}
    assert set(raw["target_kind"]) == {"monotone-both"}
    assert set(zip(raw["model"], raw["n_monotone"])) == {
        ("unconstrained", 0), ("monotone", 2)
    }
    summary = synthetic.summarize_results(raw)
    assert len(summary) == 12  # Three arms, two noise levels, two budgets.
    assert summary["n"].eq(1).all()
    assert "6/6" in progress.getvalue()


def test_parallel_cli_matches_serial_profile(tmp_path, monkeypatch):
    profile = _tiny_profile()
    serial = bivariate_monotone_both.run_profile(profile)
    monkeypatch.setattr(bivariate_monotone_both, "PROFILES", {"tiny": profile})
    out = tmp_path / "bivariate_monotone_both.csv.zst"

    bivariate_monotone_both.main(
        ["--profile", "tiny", "--workers", "2", "--quiet", "--out", str(out)]
    )
    parallel = pd.read_csv(out)

    synthetic.validate_raw(parallel, profile)
    pd.testing.assert_frame_equal(serial, parallel)
