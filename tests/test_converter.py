import math

import pytest
import torch

from foasalsa import FoaConverter, scenes

FS = 24000
SQUARE = scenes.square_array(0.02)
A = 0.015
TETRAHEDRON = torch.tensor([[A, A, A], [A, -A, -A], [-A, A, -A], [-A, -A, A]], dtype=torch.float64)


def convert_noise(mics, azimuth, elevation=0.0, duration=0.5):
    """Noise inside the dipole band from one direction: returns converted and ideal FOA (W, Y, Z, X)."""
    conv = FoaConverter(sample_rate=FS)
    f_lo, f_hi = conv.dipole_band(mics)
    src = [scenes.Source(scenes.noise(2 * f_lo, 0.9 * f_hi, seed=1), math.radians(azimuth), math.radians(elevation))]
    audio = scenes.simulate(src, mics, FS, duration)[None]
    return conv.convert(audio, mics)[0], scenes.ideal_foa(src, FS, duration)


def gain(y, w):
    """Least-squares gain of y relative to w; for SN3D, X / W = cos(azimuth) on the horizon."""
    return float((y * w).sum() / (w * w).sum())


@pytest.mark.parametrize("azimuth, gx, gy", [(0, 1, 0), (90, 0, 1), (180, -1, 0), (270, 0, -1), (45, 0.707, 0.707)])
def test_planar_array_signs_and_gains(azimuth, gx, gy):
    (w, y, z, x), _ = convert_noise(SQUARE, azimuth)
    assert gain(x, w) == pytest.approx(gx, abs=0.05)
    assert gain(y, w) == pytest.approx(gy, abs=0.05)
    assert torch.all(z == 0)


@pytest.mark.parametrize("elevation", [40, -40])
def test_3d_array_recovers_elevation(elevation):
    (w, y, z, x), _ = convert_noise(TETRAHEDRON, azimuth=30, elevation=elevation)
    el = math.radians(elevation)
    assert gain(z, w) == pytest.approx(math.sin(el), abs=0.05)
    assert gain(x, w) == pytest.approx(math.cos(el) * math.cos(math.radians(30)), abs=0.05)


def test_matches_ideal_foa_inside_band():
    foa, ideal = convert_noise(SQUARE, azimuth=120)
    inner = slice(1000, -1000)  # skip the STFT edges
    err = (foa - ideal)[:, inner].norm(dim=1) / ideal[:, inner].norm(dim=1).clamp_min(1e-9)
    assert torch.all(err[[0, 1, 3]] < 0.1), err  # W, Y, X within 10 %


def test_shape_and_batch():
    audio = torch.randn(3, 4, 12345, generator=torch.Generator().manual_seed(0))  # not a multiple of the hop
    conv = FoaConverter(sample_rate=FS)
    foa = conv.convert(audio, SQUARE)
    assert foa.shape == (3, 4, 12345) and foa.dtype == torch.float32
    torch.testing.assert_close(foa[1:2], conv.convert(audio[1:2], SQUARE))


@pytest.mark.parametrize("mics", [
    torch.tensor([[0.01, 0, 0.01], [0, 0.01, 0], [-0.01, 0, -0.01], [0, -0.01, 0]]),  # tilted plane
    torch.tensor([[0.01, 0.01, 0.1], [0.01, -0.01, 0.1], [-0.01, -0.01, 0.1], [-0.01, 0.01, 0.1]]),  # plane at z = 10 cm
    torch.tensor([[-0.01, 0, 0], [0, 0, 0], [0.01, 0, 0]]),  # on a line
    torch.tensor([[0.01, 0, 0], [-0.01, 0, 0]]),  # two microphones
])
def test_unsupported_arrays_raise(mics):
    with pytest.raises(ValueError):
        FoaConverter().convert(torch.zeros(1, len(mics), 4800), mics)


def test_mismatched_inputs_raise():
    with pytest.raises(ValueError):
        FoaConverter().convert(torch.zeros(1, 3, 4800), SQUARE)
    with pytest.raises(ValueError):
        FoaConverter().convert(torch.zeros(4, 4800), SQUARE)
