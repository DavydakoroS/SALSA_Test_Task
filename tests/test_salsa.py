import math

import pytest
import torch

from foasalsa import FoaSalsa, scenes
from foasalsa.converter import unit_vector

FS, DURATION = 24000, 2.0


def salsa_of(sources):
    foa = scenes.ideal_foa(sources, FS, DURATION)
    foa = foa + 1e-3 * torch.randn(foa.shape, generator=torch.Generator().manual_seed(0))
    return FoaSalsa(sample_rate=FS).compute(foa[None])[0]


def noise_source(azimuth, elevation=0.0, seed=1, t_on=0.2):
    return scenes.Source(scenes.gated(scenes.noise(100, 11000, seed=seed), t_on, DURATION), azimuth, elevation)


def has_eiv(features):
    return features[4:].abs().sum(0) > 0


def test_output_shape():
    out = FoaSalsa().compute(torch.randn(2, 4, 48000))
    assert out.shape == (2, 7, 200, 1 + 48000 // 300)
    assert torch.all(out[:, 4:, 191:] == 0)  # EIVs only up to 9 kHz


@pytest.mark.parametrize("azimuth, elevation", [(90, 0), (-150, 30)])
def test_eiv_points_to_the_source(azimuth, elevation):
    feats = salsa_of([noise_source(math.radians(azimuth), math.radians(elevation))])
    eiv = feats[4:].reshape(3, -1)
    ok = has_eiv(feats).reshape(-1)
    assert ok.float().mean() > 0.5
    torch.testing.assert_close(eiv[:, ok].norm(dim=0), torch.ones(int(ok.sum())))
    truth = unit_vector(math.radians(azimuth), math.radians(elevation)).float()
    angle = torch.rad2deg(torch.acos((truth @ eiv[:, ok]).clamp(-1, 1)))
    # a few background bins in the first frames still pass while the noise floor settles
    assert (angle < 2.0).float().mean() > 0.999


def test_background_before_the_source_is_rejected():
    feats = salsa_of([noise_source(0.0, t_on=0.5)])
    assert not has_eiv(feats)[:, 5:int(0.4 * FS / 300)].any()


def test_overlapping_sources_are_rejected():
    one = salsa_of([noise_source(math.radians(90))])
    two = salsa_of([noise_source(math.radians(90)), noise_source(math.radians(-90), seed=2)])
    assert has_eiv(two).float().mean() < 0.2 * has_eiv(one).float().mean()
