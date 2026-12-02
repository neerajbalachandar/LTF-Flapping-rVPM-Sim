#!/usr/bin/env python3
"""
Flapping period / frequency from the VIC-3D stereo-DIC CSV frames.

Signal: wing-tip height in every frame, from CURRENT coordinates (Z + W) of the
outer part of each half-wing (VIC-3D: X,Y,Z = reference shape, U,V,W = displacement).

Period is estimated three independent ways (they should agree):
  1. autocorrelation peak (with sub-frame parabolic refinement)
  2. mean spacing of tip-height peaks
  3. dominant FFT frequency

Usage
-----
  python flap_frequency.py <csv_dir>                    # period in frames only
  python flap_frequency.py <csv_dir> --fps 2000         # + frequency in Hz
  python flap_frequency.py <csv_dir> --fps 2000 --every 5 --chord 0.075 --uinf 2.0

  --every N   read every Nth frame (faster; the period is ~500 frames, so N<=10 is safe)
  --last  M   only use frames up to frame number M
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["X", "Y", "Z", "U", "V", "W", "sigma"]


def frame_id(p):
    m = re.search(r"frame_(\d+)", p.stem)
    return int(m.group(1)) if m else None


def read_frame(path):
    d = pd.read_csv(path, skipinitialspace=True)
    d.columns = [str(c).strip().strip('"').strip() for c in d.columns]
    return d[COLS].apply(pd.to_numeric, errors="coerce")


def tip_height_series(files, tip_fraction):
    """Mean current Z of the outer `tip_fraction` of each half-span, per frame [mm]."""
    ref = read_frame(files[0])
    ok = (ref["sigma"] > 0) & np.isfinite(ref[COLS]).all(axis=1)
    x = ref.loc[ok, "X"].to_numpy()
    xc = np.median(x)                                   # span centre (reference)
    half = 0.5 * (x.max() - x.min())
    rows = ref.index[ok].to_numpy()
    left = rows[(x - xc) < -(1 - tip_fraction) * half]
    right = rows[(x - xc) > (1 - tip_fraction) * half]

    zl, zr = [], []
    for i, f in enumerate(files):
        d = ref if i == 0 else read_frame(f)
        z = d["Z"] + d["W"]                             # current height
        v = d["sigma"] > 0
        zl.append(np.nanmedian(z[left][v[left]]) if v[left].any() else np.nan)
        zr.append(np.nanmedian(z[right][v[right]]) if v[right].any() else np.nan)
        if (i + 1) % 200 == 0 or i + 1 == len(files):
            print(f"  read {i + 1}/{len(files)} frames", file=sys.stderr)
    zl, zr = np.array(zl), np.array(zr)
    # fill the odd missing frame by interpolation
    for a in (zl, zr):
        bad = ~np.isfinite(a)
        if bad.any():
            a[bad] = np.interp(np.nonzero(bad)[0], np.nonzero(~bad)[0], a[~bad])
    return zl, zr


def period_autocorr(sig):
    x = sig - sig.mean()
    n = len(x)
    # unbiased: divide each lag by its overlap length, so short records don't
    # pull the peak toward smaller lags
    r = np.correlate(x, x, "full")[n - 1:] / (n - np.arange(n)) / (x @ x / n)
    zc = np.argmax(r < 0)                               # first zero crossing
    if zc == 0:
        return np.nan, 0.0
    L = zc + np.argmax(r[zc:n // 2]) if zc < n // 2 else 0
    if L <= 0 or L + 1 >= len(r):
        return np.nan, 0.0
    a, b, c = r[L - 1], r[L], r[L + 1]                  # parabolic sub-sample refinement
    den = a - 2 * b + c
    return L + (0.5 * (a - c) / den if den != 0 else 0.0), b


def period_peaks(sig, approx):
    from scipy.signal import find_peaks
    rng = np.ptp(sig)
    dist = max(1, int(0.6 * approx)) if np.isfinite(approx) else 1
    pk, _ = find_peaks(sig, distance=dist, prominence=0.3 * rng)
    if len(pk) < 2:
        return np.nan, np.nan, pk
    dp = np.diff(pk)
    return dp.mean(), dp.std(ddof=1) if len(dp) > 1 else 0.0, pk


def period_fft(sig):
    x = (sig - sig.mean()) * np.hanning(len(sig))
    nfft = 16 * len(x)                                  # zero-padding for a finer peak
    spec = np.abs(np.fft.rfft(x, nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0)                  # cycles per sample
    k = np.argmax(spec[1:]) + 1
    return 1.0 / freqs[k]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv_dir", type=Path)
    ap.add_argument("--fps", type=float, default=None, help="camera frame rate [frames/s]")
    ap.add_argument("--every", type=int, default=1, help="use every Nth frame")
    ap.add_argument("--last", type=int, default=None, help="last frame number to use")
    ap.add_argument("--tip-fraction", type=float, default=0.25, help="outer fraction of half-span used")
    ap.add_argument("--chord", type=float, default=0.075, help="reference chord [m] for k")
    ap.add_argument("--uinf", type=float, default=2.0, help="freestream [m/s] for k")
    ap.add_argument("--plot", default="flap_frequency.png")
    a = ap.parse_args()

    files = sorted((p for p in a.csv_dir.glob("frame_*_0.csv") if frame_id(p) is not None), key=frame_id)
    if a.last is not None:
        files = [p for p in files if frame_id(p) <= a.last]
    files = files[::a.every]
    if len(files) < 20:
        sys.exit(f"Need consecutive frames (found {len(files)}); point at the full CSV folder.")
    ids = np.array([frame_id(p) for p in files])
    step = np.median(np.diff(ids))                       # camera frames per sample
    print(f"Using {len(files)} frames ({ids[0]}-{ids[-1]}, every {int(step)})", file=sys.stderr)

    zl, zr = tip_height_series(files, a.tip_fraction)
    sig = 0.5 * (zl + zr)

    P_ac, r_ac = period_autocorr(sig)
    P_pk, P_pk_sd, pk = period_peaks(sig, P_ac)
    P_ff = period_fft(sig)
    est = {"autocorrelation": P_ac * step, "peak spacing": P_pk * step, "FFT": P_ff * step}

    print("\n================ Flapping period ================")
    for name, P in est.items():
        extra = ""
        if name == "peak spacing" and np.isfinite(P):
            extra = f"  (± {P_pk_sd * step:.1f}, {len(pk)} peaks)"
        if name == "autocorrelation":
            extra = f"  (correlation {r_ac:.2f})"
        print(f"  {name:16s}: {P:8.1f} frames{extra}")
    good = [v for v in est.values() if np.isfinite(v)]
    N = float(np.median(good))
    span_frames = ids[-1] - ids[0]
    print(f"\n  Period N = {N:.1f} camera frames  ->  {span_frames / N:.2f} cycles in frames {ids[0]}-{ids[-1]}")
    print(f"  Tip excursion (peak-to-peak): left {np.ptp(zl):.1f} mm, right {np.ptp(zr):.1f} mm")
    if len(good) > 1 and (max(good) - min(good)) / N > 0.05:
        print("  WARNING: the three estimates differ by >5% -- inspect the plot.")

    if a.fps:
        f = a.fps / N
        print(f"\n  Camera {a.fps:g} fps  ->  period {N / a.fps * 1e3:.1f} ms,  f = {f:.3f} Hz")
        print(f"  Reduced frequency k = pi f c / U = {np.pi * f * a.chord / a.uinf:.3f}"
              f"  (c = {a.chord} m, U = {a.uinf} m/s)")
        for vfps in (30, 50, 60):
            print(f"  Video at {vfps} fps (every step saved): one cycle plays {N / vfps:.1f} s, "
                  f"{a.fps / vfps:.0f}x slower than real time")
    else:
        print("\n  f = camera_fps / N  (re-run with --fps <camera frame rate> for Hz)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(ids, zl, lw=1, label="left tip")
        ax.plot(ids, zr, lw=1, label="right tip")
        ax.plot(ids, sig, "k", lw=1.6, label="mean")
        if len(pk):
            ax.plot(ids[pk], sig[pk], "rv", label="peaks")
        ax.set_xlabel("camera frame")
        ax.set_ylabel("tip height Z+W (mm)")
        ax.set_title(f"Flapping period ≈ {N:.0f} frames")
        ax.legend(loc="upper right")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=150)
        print(f"\n  Plot saved: {a.plot}")
    except Exception as e:
        print(f"  (plot skipped: {e})")


if __name__ == "__main__":
    main()
