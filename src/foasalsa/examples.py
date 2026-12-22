"""Synthetic examples: python -m foasalsa.examples <output_dir>

Each scene places far-field sources around a horizontal planar array, converts the recording to
FOA with FoaConverter and computes SALSA with FoaSalsa. One PNG per scene and summary.txt with the
numbers quoted in the README are written to <output_dir>.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
import torch
from matplotlib.figure import Figure

from . import FoaConverter, FoaSalsa, scenes

FS = 24000
SALSA = FoaSalsa(sample_rate=FS)
ROWS = SALSA.upper_bin - SALSA.lower_bin  # feature rows with EIVs, 47 Hz .. 8.95 kHz
ROW_HZ = (torch.arange(ROWS) + SALSA.lower_bin) * FS / SALSA.n_fft
SQUARE_2CM = scenes.square_array(0.02)

INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
AZIMUTH_CMAP = matplotlib.colormaps["twilight"].copy()
AZIMUTH_CMAP.set_bad("white")
matplotlib.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
    "ytick.color": INK_2, "axes.titlesize": 10, "axes.titlecolor": INK, "grid.color": GRID,
    "legend.frameon": False,
})


def features(sources, mics=SQUARE_2CM, duration=2.0, converter=None):
    """Record with 40 dB SNR, convert to FOA, compute SALSA. Returns [7, F, frames]."""
    converter = converter or FoaConverter(sample_rate=FS)
    audio = scenes.simulate(sources, mics, FS, duration, sensor_noise=1e-2)[None]
    return SALSA.compute(converter.convert(audio, mics))[0]


def has_eiv(feats):
    return feats[4:, :ROWS].abs().sum(0) > 0


def eiv_azimuth(feats):
    """Azimuth of every EIV in degrees, NaN where the EIV is zero. [ROWS, frames]"""
    az = torch.rad2deg(torch.atan2(feats[5, :ROWS], feats[4, :ROWS]))
    return torch.where(has_eiv(feats), az, float("nan"))


def angle_error(az, truth):
    return ((az - truth + 180) % 360 - 180).abs()


def frame_times(feats):
    return torch.arange(feats.shape[-1]) * SALSA.hop_length / FS


def median_where(values, mask, min_count=1):
    """Median of values[i][mask[i]] for every row i (NaN if too few)."""
    return torch.tensor([float(v[m].median()) if m.sum() >= min_count else float("nan") for v, m in zip(values, mask)])


def draw_maps(fig, ax_spec, ax_eiv, feats, title):
    extent = [0, float(frame_times(feats)[-1]), float(ROW_HZ[0]) / 1000, float(ROW_HZ[-1]) / 1000]
    w_db = feats[0, :ROWS]
    ax_spec.imshow(w_db.numpy(), origin="lower", aspect="auto", extent=extent, cmap="Greys",
                   vmin=float(w_db.max()) - 60, vmax=float(w_db.max()))
    ax_spec.set(title=f"{title}\nW spectrogram (dark = loud)", xlabel="time (s)", ylabel="frequency (kHz)")
    img = ax_eiv.imshow(eiv_azimuth(feats).numpy(), origin="lower", aspect="auto", extent=extent,
                        cmap=AZIMUTH_CMAP, vmin=-180, vmax=180, interpolation="nearest")
    ax_eiv.set(title="EIV azimuth (white = set to zero)", xlabel="time (s)")
    fig.colorbar(img, ax=ax_eiv, ticks=[-180, -90, 0, 90, 180], fraction=0.05).set_label(
        "azimuth (deg): +90 left, -90 right")


def three_panels(title, feats):
    fig = Figure(figsize=(13, 3.6), dpi=110)
    axes = fig.subplots(1, 3)
    draw_maps(fig, axes[0], axes[1], feats, title)
    axes[2].grid(True)
    axes[2].set_axisbelow(True)
    return fig, axes[2]


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path)


def converter_accuracy(out):
    """Where the first-order fit is accurate, for several planar arrays."""
    conv = FoaConverter(sample_rate=FS)
    freqs = torch.arange(100.0, 9000.0, 25.0, dtype=torch.float64)
    r = 0.02 / math.sqrt(3)  # equilateral triangle with 2 cm sides, centred at the origin
    arrays = {
        "square 1 cm": scenes.square_array(0.01),
        "square 2 cm": SQUARE_2CM,
        "triangle 2 cm (3 mics)": torch.tensor([[r, 0, 0], [-r / 2, 0.01, 0], [-r / 2, -0.01, 0]], dtype=torch.float64),
        "square 5 cm": scenes.square_array(0.05),
    }
    fig = Figure(figsize=(10, 4.2), dpi=110)
    ax_a, ax_g = fig.subplots(1, 2)
    lines = ["0. Converter accuracy (plane waves, worst case over directions):"]
    for color, (name, mics) in zip(COLORS, arrays.items()):
        angle, gain = conv.accuracy(mics, freqs)
        edge = conv.dipole_band(mics)[1]
        ax_a.plot(freqs / 1000, angle, color=color, lw=2, label=f"{name}: band edge {edge / 1000:.2f} kHz")
        ax_g.plot(freqs / 1000, gain, color=color, lw=2)
        lines.append(f"  {name:24s} dipole band 100 Hz - {edge:.0f} Hz")
    for ax, limit, label in [(ax_a, 5.0, "worst direction error (deg)"), (ax_g, 1.0, "worst |dipole / W| error (dB)")]:
        ax.axhline(limit, color=INK_2, lw=1, ls="--")
        ax.set(xlabel="frequency (kHz)", ylabel=label, ylim=(0, 4 * limit))
        ax.grid(True)
    ax_a.set_title("Direction error of the converter (dashed: 5 deg limit)")
    ax_g.set_title("Gain error of the dipoles relative to W (dashed: 1 dB limit)")
    fig.legend(*ax_a.get_legend_handles_labels(), loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(out / "00_converter_accuracy.png")
    return lines


def single_source(out):
    """Broadband noise on the left: exact inside the converter band, nothing above it."""
    sig = scenes.noise(100, 9000, n_components=1500, seed=1)
    feats = features([scenes.Source(scenes.gated(sig, 0.3, 2.0), math.radians(90))])
    no_lead_in = has_eiv(features([scenes.Source(sig, math.radians(90))]))  # already playing at t = 0
    edge = FoaConverter(sample_rate=FS).dipole_band(SQUARE_2CM)[1]
    ok, err = has_eiv(feats), angle_error(eiv_azimuth(feats), 90)
    t = frame_times(feats)
    playing, before = t > 0.4, t < 0.3
    share = ok[:, playing].float().mean(1)

    fig, ax = three_panels("1. Noise source on the left (+90 deg), 2 cm square", feats)
    ax.plot(ROW_HZ / 1000, share, color=COLORS[0], lw=2)
    ax.axvline(edge / 1000, color=INK_2, lw=1, ls="--")
    ax.text(edge / 1000 + 0.15, 0.5, "converter\nband edge", color=INK_2)
    ax.set(title="Share of bins with an EIV while the source plays", xlabel="frequency (kHz)", ylim=(0, 1.05))
    save(fig, out / "01_single_source.png")

    in_band = ROW_HZ <= edge
    err_ranges = []
    for lo, hi in [(100, 200), (500, 3000)]:
        rows = (ROW_HZ >= lo) & (ROW_HZ < hi)
        e = err[rows][:, playing][ok[rows][:, playing]]
        err_ranges.append(f"{lo}-{hi} Hz median {e.median():.2f} / max {e.max():.1f} deg")
    return [
        "1. Single source on the left:",
        f"  bins with EIV while playing: {share[in_band].mean():.0%} up to {edge:.0f} Hz, "
        f"{share[ROW_HZ > edge + 100].mean():.0%} above {edge + 100:.0f} Hz",
        "  azimuth error while playing: " + ", ".join(err_ranges),
        f"  background only (first 0.3 s): {ok[in_band][:, before].float().mean():.0%} of in-band bins get an EIV",
        f"  same source already playing at t = 0: {no_lead_in[in_band][:, playing].float().mean():.0%} of in-band bins get an EIV",
    ]


def moving_drone(out):
    """A drone buzz flying from the left, past the front, to the right."""
    duration = 3.0

    def path(t):
        return torch.deg2rad(90.0 - 180.0 * t / duration)

    src = scenes.Source(scenes.gated(scenes.harmonic(170, n_harmonics=14, seed=2), 0.2, duration), path)
    feats = features([src], duration=duration)
    ok, az, t = has_eiv(feats), eiv_azimuth(feats), frame_times(feats)
    track = median_where(az.T, ok.T, min_count=3)
    truth = torch.rad2deg(path(t.double()))
    err = angle_error(track, truth)[t > 0.3]

    fig, ax = three_panels("2. Drone buzz flying left to right, 2 cm square", feats)
    ax.axvspan(0, 0.2, color=GRID)
    ax.text(0.02, -60, "background\nonly", color=INK_2, fontsize=8)
    ax.plot(t, truth, color=INK_2, lw=1.5, ls="--", label="true azimuth")
    ax.plot(t, track, "o", color=COLORS[0], ms=3, label="median EIV azimuth per frame")
    ax.set(title="Tracking the drone", xlabel="time (s)", ylabel="azimuth (deg)", ylim=(-110, 110))
    ax.legend(loc="upper right")
    save(fig, out / "02_moving_drone.png")

    edge = FoaConverter(sample_rate=FS).dipole_band(SQUARE_2CM)[1]
    return [
        "2. Moving drone:",
        f"  per-frame tracking error while audible: median {err.nanmedian():.2f} deg, max {err[~err.isnan()].max():.2f} deg",
        f"  bins below {edge:.0f} Hz with an EIV while audible: {ok[ROW_HZ <= edge][:, t > 0.3].float().mean():.0%}",
    ]


def hum_and_whistle(out):
    """A low hum and a whistle at the same time, on opposite sides."""
    feats = features([
        scenes.Source(scenes.gated(scenes.harmonic(100, n_harmonics=4, seed=3), 0.2, 2.0), math.radians(60)),
        scenes.Source(scenes.gated(scenes.tone(2000, amplitude=0.5), 0.2, 2.0), math.radians(-60)),
    ])
    ok = has_eiv(feats)
    rows = ok.float().mean(1) > 0.3
    profile = torch.where(rows, median_where(eiv_azimuth(feats), ok), float("nan"))

    fig, ax = three_panels("3. Low hum at +60 deg and whistle at -60 deg", feats)
    for value, label in [(60, "hum: +60"), (-60, "whistle: -60")]:
        ax.axhline(value, color=INK_2, lw=1, ls="--")
        ax.text(8.5, value + 8, label, color=INK_2, ha="right")
    ax.plot(ROW_HZ / 1000, profile, "o", color=COLORS[0], ms=5)
    ax.set(title="Median EIV azimuth per frequency row", xlabel="frequency (kHz)", ylabel="azimuth (deg)",
           ylim=(-110, 110), xlim=(0, 9))
    save(fig, out / "03_hum_and_whistle.png")
    return [
        "3. Hum + whistle at the same time:",
        f"  rows below 1 kHz point to {profile[ROW_HZ < 1000].nanmedian():+.1f} deg, "
        f"rows around 2 kHz to {profile[(ROW_HZ > 1500) & (ROW_HZ < 2500)].nanmedian():+.1f} deg",
    ]


def overlapping_noises(out):
    """Two equally loud noises in the same band: the coherence test removes the mixed bins."""
    duration = 2.5
    feats = features([
        scenes.Source(scenes.gated(scenes.noise(100, 2500, seed=4), 0.2, duration), math.radians(90)),
        scenes.Source(scenes.gated(scenes.noise(100, 2500, seed=5), 1.2, duration), math.radians(-90)),
    ], duration=duration)
    t = frame_times(feats)
    share = has_eiv(feats)[(ROW_HZ > 100) & (ROW_HZ < 2500)].float().mean(0)

    fig, ax = three_panels("4. Noise on the left, then a second equal noise on the right", feats)
    ax.plot(t, share, color=COLORS[0], lw=2)
    ax.axvline(1.2, color=INK_2, lw=1, ls="--")
    ax.text(1.25, 0.9, "second source\nstarts", color=INK_2, va="top")
    ax.set(title="Share of bins (0.1-2.5 kHz) with an EIV", xlabel="time (s)", ylim=(0, 1.05))
    save(fig, out / "04_overlapping_noises.png")
    return [
        "4. Two equal noises in the same band:",
        f"  bins with EIV: {share[(t > 0.4) & (t < 1.1)].mean():.0%} with one source, {share[t > 1.4].mean():.0%} with both",
    ]


def array_size(out):
    """The same source with a 2 cm and a 20 cm square, dipole band forced up to 9 kHz."""
    src = [scenes.Source(scenes.gated(scenes.noise(100, 9000, n_components=1500, seed=6), 0.3, 2.0), math.radians(30))]
    unlimited = FoaConverter(sample_rate=FS, max_frequency=9000)
    fig = Figure(figsize=(13, 3.6), dpi=110)
    axes = fig.subplots(1, 3)
    lines = ["5. Array size (dipole band forced to 100 Hz - 9 kHz, source at +30 deg):"]
    for i, side in enumerate([0.02, 0.20]):
        mics = scenes.square_array(side)
        feats = features(src, mics=mics, converter=unlimited)
        az = eiv_azimuth(feats)
        extent = [0, float(frame_times(feats)[-1]), float(ROW_HZ[0]) / 1000, float(ROW_HZ[-1]) / 1000]
        img = axes[i].imshow(az.numpy(), origin="lower", aspect="auto", extent=extent, cmap=AZIMUTH_CMAP,
                             vmin=-180, vmax=180, interpolation="nearest")
        name = f"{side * 100:.0f} cm"
        axes[i].set(title=f"5. {name} square: EIV azimuth (white = zero)", xlabel="time (s)", ylabel="frequency (kHz)")
        err = median_where(angle_error(az, 30), has_eiv(feats))
        axes[2].plot(ROW_HZ / 1000, err, color=COLORS[i], lw=2, label=f"{name} square")
        edge = FoaConverter(sample_rate=FS).dipole_band(mics)[1]
        lines.append(
            f"  {name:5s}: median error {err[ROW_HZ < 500].nanmedian():.1f} deg below 500 Hz, "
            f"{err[(ROW_HZ > 1000) & (ROW_HZ < 3000)].nanmedian():.1f} deg at 1-3 kHz, "
            f"{err[ROW_HZ > 5000].nanmedian():.1f} deg above 5 kHz; automatic band edge {edge:.0f} Hz"
        )
    fig.colorbar(img, ax=axes[1], ticks=[-180, -90, 0, 90, 180], fraction=0.05).set_label("azimuth (deg)")
    axes[2].set(title="Median azimuth error per frequency", xlabel="frequency (kHz)", ylabel="error (deg)",
                yscale="log", ylim=(0.05, 200))
    axes[2].legend(loc="lower right")
    axes[2].grid(True)
    save(fig, out / "05_array_size.png")
    return lines


def planar_elevation(out):
    """A planar array cannot tell a drone above from the same drone below."""
    sig = scenes.gated(scenes.harmonic(170, n_harmonics=14, seed=7), 0.2, 2.0)
    up = [scenes.Source(sig, math.radians(45), math.radians(45))]
    down = [scenes.Source(sig, math.radians(45), math.radians(-45))]
    audio = torch.stack([scenes.simulate(s, SQUARE_2CM, FS, 2.0, sensor_noise=1e-2) for s in (up, down)])
    planar = SALSA.compute(FoaConverter(sample_rate=FS).convert(audio, SQUARE_2CM))  # a batch of two
    ideal = SALSA.compute(scenes.ideal_foa(up, FS, 2.0)[None])[0]
    cases = [("planar array,\ndrone at +45", planar[0], 45), ("planar array,\ndrone at -45", planar[1], -45),
             ("ideal FOA,\ndrone at +45", ideal, 45)]

    fig = Figure(figsize=(6.5, 3.6), dpi=110)
    ax = fig.subplots()
    lines = ["6. Elevation with a planar array (drone at azimuth 45, elevation +45 or -45):"]
    for i, (name, feats, truth) in enumerate(cases):
        ok = has_eiv(feats)
        el = torch.rad2deg(torch.asin(feats[6, :ROWS][ok].clamp(-1, 1)))
        lo, med, hi = (float(q) for q in torch.quantile(el, torch.tensor([0.25, 0.5, 0.75])))
        ax.plot(i, truth, "o", mfc="white", mec=INK_2, ms=9, mew=1.5, label="true elevation" if i == 0 else None)
        ax.errorbar(i, med, yerr=[[med - lo], [hi - med]], fmt="o", color=COLORS[0], ms=6, capsize=4,
                    label="EIV elevation (median, IQR)" if i == 0 else None)
        horizontal = feats[4:6, :ROWS][:, ok].norm(dim=0).mean()
        lines.append(f"  {name.replace(chr(10), ' '):28s}: EIV elevation median {med:+.1f} deg, mean |EIV_xy| {horizontal:.3f}")
    lines.append(f"  max |difference| between the two planar feature tensors: {(planar[0] - planar[1]).abs().max():.1e}")
    ax.set_xticks(range(3), [c[0] for c in cases])
    ax.set(title="6. Planar array: height is lost, Z = 0", ylabel="elevation (deg)", ylim=(-60, 60), xlim=(-0.5, 2.5))
    ax.legend(loc="lower right")
    ax.grid(True)
    save(fig, out / "06_planar_elevation.png")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m foasalsa.examples")
    parser.add_argument("output_dir", type=Path, help="where to write the figures and summary.txt")
    out = parser.parse_args(argv).output_dir
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for scene in (converter_accuracy, single_source, moving_drone, hum_and_whistle,
                  overlapping_noises, array_size, planar_elevation):
        lines = scene(out)
        print("\n".join(lines), flush=True)
        summary += lines
    (out / "summary.txt").write_text("\n".join(summary) + "\n")
    print(f"\nWritten to {out.resolve()}")


if __name__ == "__main__":
    main()
