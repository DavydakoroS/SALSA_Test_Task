"""A-format (omnidirectional microphone array) to first-order Ambisonics, SN3D."""

from __future__ import annotations

import math

import torch

# A horizontal planar array must lie in z = 0 (the FOA origin) within this tolerance, in metres.
_PLANE_Z_TOL = 1e-4
# Accuracy that defines the automatic upper edge of the dipole band.
_MAX_ANGLE_ERROR_DEG = 5.0
_MAX_GAIN_ERROR_DB = 1.0


def unit_vector(azimuth, elevation=0.0) -> torch.Tensor:
    """Unit vector towards a source; azimuth from +x (front) to +y (left), elevation to +z (up). Shape [..., 3]."""
    az, el = torch.broadcast_tensors(torch.as_tensor(azimuth, dtype=torch.float64),
                                     torch.as_tensor(elevation, dtype=torch.float64))
    return torch.stack([torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)], dim=-1)


def array_dims(mics: torch.Tensor) -> int:
    """How many gradient components the array can measure: 3 for a 3-D array, 2 for a planar array in z = 0."""
    if mics.ndim != 2 or mics.shape[1] != 3:
        raise ValueError(f"mics must have shape [C, 3], got {tuple(mics.shape)}")
    pos = mics.detach().to(torch.float64).cpu()
    sv = torch.linalg.svdvals(pos - pos.mean(dim=0))
    rank = int((sv > 1e-6 * sv.max()).sum()) if sv.max() > 0 else 0
    if rank == 3:
        return 3
    if rank == 2 and pos[:, 2].abs().max() <= _PLANE_Z_TOL:
        return 2
    if rank == 2:
        raise ValueError(
            "A planar array must lie in the horizontal plane z = 0, which is where the FOA signals are "
            "estimated. A tilted or raised plane cannot give X, Y and Z at the origin."
        )
    raise ValueError(
        f"Degenerate array ({len(pos)} microphones on a line or at one point): use at least three "
        "non-collinear microphones in the plane z = 0, or four that are not in one plane."
    )


class FoaConverter:
    """Converts omnidirectional microphone recordings to first-order Ambisonics.

    In every STFT bin the pressure around the array is fitted to first order, P(r) = W + r . G,
    by least squares over the microphones. W is the pressure at the origin. For a plane wave from
    direction u the gradient is G = j k W u (k = 2 pi f / c), so the SN3D dipoles are G / (j k).

    The 1/k factor amplifies noise at low frequencies, and the fit fails once the array is not small
    compared to the wavelength. X, Y and Z are therefore produced only between ``min_frequency`` and
    ``max_frequency`` and are zero elsewhere; W is kept at all frequencies. A planar array in z = 0
    cannot measure the vertical gradient, so Z is zero for it.

    Args:
        sample_rate: Sampling rate of the input (Hz).
        speed_of_sound: Speed of sound (m/s).
        n_fft, hop_length: STFT used internally (Hann window, hop n_fft // 4 by default).
        min_frequency: Lower edge of the dipole band (Hz).
        max_frequency: Upper edge of the dipole band (Hz). ``None`` measures it for the given
            array with :meth:`dipole_band`.
    """

    def __init__(self, sample_rate: int = 24000, speed_of_sound: float = 343.0, n_fft: int = 512,
                 hop_length: int | None = None, min_frequency: float = 100.0,
                 max_frequency: float | None = None) -> None:
        self.sample_rate = sample_rate
        self.speed_of_sound = speed_of_sound
        self.n_fft = n_fft
        self.hop_length = hop_length or n_fft // 4
        self.min_frequency = min_frequency
        self.max_frequency = max_frequency

    def convert(self, audio: torch.Tensor, mics: torch.Tensor) -> torch.Tensor:
        """Converts audio from MIC format (A-format) into First-Order Ambisonics (FOA)
        a.k.a. B-format using the SN3D convention

        Params:
            audio - an input multichannel audio [N, C, T] batch
            mics - a [C, 3] tensor of relative microphone (x, y, z) coordinates, in meters

        Returns:
            foa - output [N, 4, T] batch in FOA format, ACN channel order (W, Y, Z, X).
        """
        if audio.ndim != 3 or not audio.is_floating_point():
            raise ValueError(f"audio must be a float tensor [N, C, T], got {audio.dtype} {tuple(audio.shape)}")
        n_batch, n_mics, n_samples = audio.shape
        if mics.shape != (n_mics, 3):
            raise ValueError(f"mics must have shape [{n_mics}, 3] to match audio, got {tuple(mics.shape)}")
        f_lo, f_hi = self.dipole_band(mics)
        fit, n_dims = self._fit(mics, audio.device)

        window = torch.hann_window(self.n_fft, device=audio.device, dtype=audio.dtype)
        spec = torch.stft(audio.reshape(n_batch * n_mics, n_samples), self.n_fft, self.hop_length,
                          window=window, return_complex=True)
        spec = spec.reshape(n_batch, n_mics, *spec.shape[-2:])
        coef = torch.einsum("kc,ncft->nkft", fit.to(spec.dtype), spec)  # W and the gradient

        freqs = torch.fft.rfftfreq(self.n_fft, 1.0 / self.sample_rate).to(audio.device, torch.float64)
        k = 2 * math.pi * freqs / self.speed_of_sound
        in_band = (freqs >= f_lo) & (freqs <= f_hi)
        to_dipole = torch.where(in_band, -1j / k.clamp_min(1e-12), 0j).to(spec.dtype)  # 1 / (j k)

        xyz = torch.zeros(n_batch, 3, *coef.shape[-2:], dtype=spec.dtype, device=audio.device)
        xyz[:, :n_dims] = coef[:, 1:] * to_dipole[:, None]
        acn = torch.stack([coef[:, 0], xyz[:, 1], xyz[:, 2], xyz[:, 0]], dim=1)  # W, Y, Z, X

        foa = torch.istft(acn.reshape(n_batch * 4, *acn.shape[-2:]), self.n_fft, self.hop_length,
                          window=window, length=n_samples)
        return foa.reshape(n_batch, 4, n_samples).to(audio.dtype)

    def dipole_band(self, mics: torch.Tensor) -> tuple[float, float]:
        """Band (Hz) in which X, Y, Z are produced for this array.

        Without ``max_frequency`` the upper edge is the highest frequency, on a 25 Hz grid, below
        which :meth:`accuracy` stays within 5 degrees and 1 dB for every direction.
        """
        nyquist = self.sample_rate / 2
        if self.max_frequency is not None:
            array_dims(mics)
            return self.min_frequency, min(self.max_frequency, nyquist)
        freqs = torch.arange(self.min_frequency, nyquist, 25.0, dtype=torch.float64)
        angle_err, gain_err = self.accuracy(mics, freqs)
        ok = (angle_err <= _MAX_ANGLE_ERROR_DEG) & (gain_err <= _MAX_GAIN_ERROR_DB)
        n_ok = int(torch.cumprod(ok.long(), 0).sum())
        if n_ok == 0:
            raise ValueError("The array is too large for a first-order fit even at min_frequency.")
        return self.min_frequency, float(freqs[n_ok - 1])

    def accuracy(self, mics: torch.Tensor, freqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Worst-case error of the conversion for ideal plane waves, per frequency.

        Plane waves from every 5 degrees of azimuth (and elevations -60..60 for 3-D arrays) go
        through the same fit and 1/(j k) step as :meth:`convert`. Returns the largest direction
        error (degrees) and the largest error of |dipoles| / |W| (dB).
        """
        fit, n_dims = self._fit(mics, torch.device("cpu"))
        pos = mics.detach().to(torch.float64).cpu()[:, :n_dims]
        az = torch.deg2rad(torch.arange(0.0, 360.0, 5.0, dtype=torch.float64))
        el = torch.deg2rad(torch.tensor([-60.0, -30.0, 0.0, 30.0, 60.0] if n_dims == 3 else [0.0],
                                        dtype=torch.float64))
        u = unit_vector(az[:, None], el[None, :]).reshape(-1, 3)[:, :n_dims]
        k = 2 * math.pi * torch.as_tensor(freqs, dtype=torch.float64) / self.speed_of_sound
        pressure = torch.exp(1j * k[:, None, None] * (u @ pos.T))  # plane waves at the mics [F, D, C]
        coef = pressure @ fit.T.to(pressure.dtype)
        est = (coef[..., 1:] / (1j * k[:, None, None] * coef[..., :1])).real  # estimated u
        norm = est.norm(dim=-1).clamp_min(1e-12)
        angle = torch.rad2deg(torch.acos(((est * u).sum(-1) / norm).clamp(-1.0, 1.0)))
        gain_db = (20 * torch.log10(norm)).abs()
        return angle.amax(dim=1), gain_db.amax(dim=1)

    @staticmethod
    def _fit(mics: torch.Tensor, device) -> tuple[torch.Tensor, int]:
        """Least-squares map from microphone signals to [W, gradient]: pinv of [1, x, y(, z)]."""
        n_dims = array_dims(mics)
        pos = mics.to(device=device, dtype=torch.float64)[:, :n_dims]
        design = torch.cat([torch.ones(len(pos), 1, dtype=torch.float64, device=device), pos], dim=1)
        return torch.linalg.pinv(design), n_dims
