"""Synthetic far-field scenes with exact ground truth, for the examples and tests.

Every source signal is an analytic function of time, so each microphone is evaluated exactly at
its own delayed time, p(r, t) = s(t + r . u / c). This gives sub-sample delays without an
interpolation filter, which would itself colour the high frequencies where aliasing shows up.
A moving source is the same formula with u changing over time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch

from .converter import unit_vector

Signal = Callable[[torch.Tensor], torch.Tensor]


def multisine(freqs, amps, phases) -> Signal:
    """Sum of sinusoids (Hz, amplitude, radians)."""
    f, a, p = (torch.as_tensor(v, dtype=torch.float64) for v in (freqs, amps, phases))

    def signal(t: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(t)
        for i in range(0, len(f), 64):  # in chunks, to keep memory small
            arg = 2 * math.pi * t[..., None] * f[i:i + 64] + p[i:i + 64]
            out += (a[i:i + 64] * torch.sin(arg)).sum(dim=-1)
        return out

    return signal


def tone(freq: float, amplitude: float = 1.0) -> Signal:
    return multisine([freq], [amplitude], [0.0])


def harmonic(f0: float, n_harmonics: int = 8, seed: int = 0) -> Signal:
    """Buzz with harmonics k * f0 and 1/k amplitudes (motor or propeller), RMS about 1."""
    k = torch.arange(1, n_harmonics + 1, dtype=torch.float64)
    amps = math.sqrt(2) * (1 / k) / (1 / k).norm()
    phases = 2 * math.pi * torch.rand(n_harmonics, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return multisine(f0 * k, amps, phases)


def noise(f_lo: float, f_hi: float, n_components: int = 600, seed: int = 0) -> Signal:
    """Band-limited noise with RMS 1, made of many random sinusoids so that it can be delayed exactly."""
    g = torch.Generator().manual_seed(seed)
    freqs = f_lo + (f_hi - f_lo) * torch.rand(n_components, generator=g, dtype=torch.float64)
    phases = 2 * math.pi * torch.rand(n_components, generator=g, dtype=torch.float64)
    return multisine(freqs, torch.full((n_components,), math.sqrt(2 / n_components)), phases)


def gated(signal: Signal, t_on: float, t_off: float, ramp: float = 0.01) -> Signal:
    """Switches a signal on at t_on and off at t_off with short raised-cosine ramps."""
    def env(t):
        up = ((t - t_on) / ramp).clamp(0, 1)
        down = ((t_off - t) / ramp).clamp(0, 1)
        return 0.25 * (1 - torch.cos(math.pi * up)) * (1 - torch.cos(math.pi * down))

    return lambda t: env(t) * signal(t)


@dataclass
class Source:
    """A plane-wave source. Angles in radians, constants or functions of time."""

    signal: Signal
    azimuth: float | Callable = 0.0
    elevation: float | Callable = 0.0
    gain: float = 1.0

    def direction(self, t: torch.Tensor) -> torch.Tensor:
        az = self.azimuth(t) if callable(self.azimuth) else torch.full_like(t, self.azimuth)
        el = self.elevation(t) if callable(self.elevation) else torch.full_like(t, self.elevation)
        return unit_vector(az, el)


def square_array(side: float) -> torch.Tensor:
    """Four microphones on a square in z = 0 centred at the origin: front-left, front-right, back-right, back-left."""
    h = side / 2
    return torch.tensor([[h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0], [-h, h, 0.0]], dtype=torch.float64)


def simulate(sources, mics: torch.Tensor, sample_rate: int = 24000, duration: float = 2.0,
             sensor_noise: float = 0.0, speed_of_sound: float = 343.0, seed: int = 0) -> torch.Tensor:
    """Microphone signals [C, T] (float32) plus independent white sensor noise."""
    t = torch.arange(round(duration * sample_rate), dtype=torch.float64) / sample_rate
    pos = mics.to(torch.float64)
    out = torch.zeros(len(pos), len(t), dtype=torch.float64)
    for src in sources:
        u = src.direction(t)
        for m in range(len(pos)):
            out[m] += src.gain * src.signal(t + u @ pos[m] / speed_of_sound)
    if sensor_noise > 0:
        out += sensor_noise * torch.randn(out.shape, generator=torch.Generator().manual_seed(seed + 1), dtype=torch.float64)
    return out.float()


def ideal_foa(sources, sample_rate: int = 24000, duration: float = 2.0) -> torch.Tensor:
    """Ideal SN3D FOA at the origin for the same sources, [4, T] in ACN order (W, Y, Z, X)."""
    t = torch.arange(round(duration * sample_rate), dtype=torch.float64) / sample_rate
    wxyz = torch.zeros(4, len(t), dtype=torch.float64)
    for src in sources:
        s = src.gain * src.signal(t)
        wxyz[0] += s
        wxyz[1:] += src.direction(t).T * s
    return wxyz[[0, 2, 3, 1]].float()
