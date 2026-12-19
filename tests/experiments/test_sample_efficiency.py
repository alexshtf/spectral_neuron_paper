import pytest

from paper.experiments.sample_efficiency import Arm


@pytest.mark.parametrize("dim", [3, 7, 11])
@pytest.mark.parametrize("features", [4, 7])
def test_smm_matches_spectral_capacity_except_temperature(dim, features):
    smm = Arm.SMM.make_model(features, dim)
    assert (smm.groups, smm.width) == (dim, (dim + 1) // 2)
    count = sum(p.numel() for p in smm.parameters())
    for arm in (Arm.SYMMETRIC, Arm.GRAM):
        model = arm.make_model(features, dim)
        assert count == sum(p.numel() for p in model.parameters()) + 1
