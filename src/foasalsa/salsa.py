"""SALSA features for FOA audio (Nguyen et al., IEEE/ACM TASLP 2022, Section II)."""

from __future__ import annotations

import math

import torch

# An EIV is kept only if its directional part is at least this large relative to W.
# Without it, bins with no X, Y, Z (outside the converter band) become random unit vectors.
_MIN_DIRECTION = 0.05


class FoaSalsa:
    """SALSA features: 4 log-power spectrograms (W, X, Y, Z) and 3 EIV channels (x, y, z).

    For each bin between ``fmin_doa`` and ``fmax_doa`` the 4x4 spatial covariance is averaged over
    ``2 * n_hopframes + 1`` frames. Its principal eigenvector v gives the EIV, Re(v_xyz / v_w)
    normalised to unit length. The EIV is set to zero unless the bin passes both tests of the paper:
    W above ``snr_ratio`` times a tracked noise floor, and the largest eigenvalue above
    ``coherence_threshold`` times the second one (a single dominant source).
    Bins above ``fmax_doa`` are averaged in groups of 8, which gives F = 200 at 24 kHz / 512.
    Parameter values are the paper's.
    """

    def __init__(self, sample_rate: int = 24000, n_fft: int = 512, hop_length: int = 300,
                 fmin_doa: float = 50.0, fmax_doa: float = 9000.0, n_hopframes: int = 3,
                 snr_ratio: float = 1.5, coherence_threshold: float = 5.0) -> None:
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_hopframes = n_hopframes
        self.snr_ratio = snr_ratio
        self.coherence_threshold = coherence_threshold
        self.lower_bin = max(1, math.floor(fmin_doa * n_fft / sample_rate))
        self.upper_bin = math.floor(fmax_doa * n_fft / sample_rate)  # exclusive
        self.freq_map = self._frequency_map(n_fft // 2 + 1)

    def compute(self, foa: torch.Tensor) -> torch.Tensor:
        """Computes SALSA features from a batch of FOA-encoded audio

        Params:
            foa - [N, 4, T] FOA batch (SN3D, ACN order W, Y, Z, X)

        Returns:
            features - a [N, 7, F, T] tensor of features: W, X, Y, Z log-power spectrograms (dB)
            and EIV x, y, z. Here T counts STFT frames, 1 + n_samples // hop_length.
        """
        if foa.ndim != 3 or foa.shape[1] != 4 or not foa.is_floating_point():
            raise ValueError(f"foa must be a float tensor [N, 4, T], got {foa.dtype} {tuple(foa.shape)}")
        n_batch, _, n_samples = foa.shape
        wxyz = foa[:, [0, 3, 1, 2]]
        window = torch.hann_window(self.n_fft, device=foa.device, dtype=foa.dtype)
        spec = torch.stft(wxyz.reshape(n_batch * 4, n_samples), self.n_fft, self.hop_length,
                          window=window, pad_mode="reflect", return_complex=True)
        spec = spec.reshape(n_batch, 4, *spec.shape[-2:])  # [N, 4, bins, frames]

        power = torch.einsum("ob,ncbt->ncot", self.freq_map.to(foa.device, foa.dtype), spec.abs() ** 2)
        log_spec = 10 * torch.log10(power.clamp_min(1e-10))

        band = spec[:, :, self.lower_bin:self.upper_bin].permute(0, 2, 3, 1).to(torch.complex128)
        frames = self._pad_frames(band)  # [N, bins, frames + 2p, 4]
        win = frames.unfold(2, 2 * self.n_hopframes + 1, 1)  # [N, bins, frames, 4, 2p + 1]
        cov = win @ win.conj().transpose(-1, -2) / win.shape[-1]
        eigvals, eigvecs = torch.linalg.eigh(cov)  # ascending
        v = eigvecs[..., -1]
        v_w = v[..., :1]
        direction = (v[..., 1:] / torch.where(v_w.abs() > 1e-12, v_w, 1.0)).real
        length = direction.norm(dim=-1)

        keep = (v_w[..., 0].abs() > 1e-12) & (length >= _MIN_DIRECTION)
        keep &= eigvals[..., -1] > self.coherence_threshold * eigvals[..., -2]
        keep &= self._above_noise_floor(frames[..., 0].abs())
        eiv = torch.where(keep[..., None], direction / length.clamp_min(1e-12)[..., None], 0.0)

        eiv_rows = torch.zeros(n_batch, 3, *log_spec.shape[-2:], dtype=foa.dtype, device=foa.device)
        eiv_rows[:, :, self.lower_bin - 1:self.upper_bin - 1] = eiv.permute(0, 3, 1, 2).to(foa.dtype)
        return torch.cat([log_spec, eiv_rows], dim=1)

    def _frequency_map(self, n_bins: int) -> torch.Tensor:
        """[F, n_bins] matrix: drops DC, keeps bins up to fmax_doa, averages higher ones by 8 (no Nyquist)."""
        groups = [[b] for b in range(1, self.upper_bin + 1)]
        groups += [list(range(b, min(b + 8, n_bins - 1))) for b in range(self.upper_bin + 1, n_bins - 1, 8)]
        fmap = torch.zeros(len(groups), n_bins, dtype=torch.float64)
        for row, bins in enumerate(groups):
            fmap[row, bins] = 1.0 / len(bins)
        return fmap

    def _pad_frames(self, x: torch.Tensor) -> torch.Tensor:
        """Reflect-pads n_hopframes frames on both ends of dim 2."""
        n, p = x.shape[2], self.n_hopframes
        idx = torch.arange(-p, n + p, device=x.device).abs()
        idx = torch.where(idx >= n, 2 * (n - 1) - idx, idx).clamp(0, n - 1)
        return x.index_select(2, idx)

    def _above_noise_floor(self, w_mag: torch.Tensor) -> torch.Tensor:
        """Magnitude test (paper Eq. 9) on |W| of the padded frames, returns a [N, bins, frames] mask.

        The noise floor starts at half the level of the first 5 frames, rises by 2 % per frame while
        the signal is above it (0.2 % once that has lasted more than 3 frames) and falls by 2 % otherwise.
        These constants come from the authors' code.
        """
        p = self.n_hopframes
        n_frames = w_mag.shape[-1] - 2 * p
        level = torch.sqrt(sum(w_mag[..., p - j:p - j + n_frames] ** 2 for j in range(3)) / 3)  # last 3 frames
        floor = 0.5 * level[..., :5].mean(dim=-1)
        countdown = torch.full_like(floor, 3)
        mask = torch.zeros_like(level, dtype=torch.bool)
        for t in range(n_frames):
            above = level[..., t] > floor
            countdown = torch.where(above, countdown - 1, 3.0)
            step = torch.where(above, torch.where(countdown < 0, 1.002, 1.02), 0.98)
            floor = (floor * step).clamp_min(1e-6)
            mask[..., t] = level[..., t] > self.snr_ratio * floor
        return mask
