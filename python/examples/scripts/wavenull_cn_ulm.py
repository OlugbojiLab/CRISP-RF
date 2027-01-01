#!/usr/bin/env python
"""Waveform-level null: does a crust alone make a trough at 16 s?

The real vertical components of the kept events are kept. The radial component
is replaced by the vertical convolved with a crust-only response (Moho Ps,
PpPs and PpSs at 35 km, amplitudes 0.35, 0.10, 0.055 and -0.055) plus the
event's own pre-event noise, resampled by random phase to the full trace. The
whole chain then runs: extended-time deconvolution, distance binning, SRTFISTA,
mask and rebuild.

With ``--mld 0`` the synthetic has no mantle conversion. With ``--mld 0.05``
it has a 5 per cent conversion near 16 s, which is the positive control: a
method that keeps the arrival must show it here.

Needs ``gather_all.npz`` from ``fetch_cn_ulm.py --keep-traces``:

    python wavenull_cn_ulm.py --data data --mld 0 --seed 0
    python wavenull_cn_ulm.py --data data --mld 0.05 --seed 0 --method etmt

Writes ``data/cn_ulm_null.csv`` (one row per run, appended by case).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from crisprf import (
    cosine_lowpass,
    deconvolve,
    fista,
    forward_radon_freq,
    kdiag_mask,
    stack_overlapping_bins,
)

H = [2.8, 14.83, 13.18, 120.0, 0.0]
VP = [5.0, 6.10, 6.50, 6.90, 8.15]
VS = [2.85, 3.53, 3.71, 3.93, 4.52]
Q = -800.0 + (1600.0 / 599.0) * np.arange(600)


def postprocess(stacked, dt, fcut=1.5):
    scale = 2.0 * (1.0 / (2.0 * dt)) / fcut
    out = np.zeros_like(stacked, dtype=float)
    for ib in range(stacked.shape[1]):
        filt, _ = cosine_lowpass(stacked[:, ib], fcut, dt)
        out[:, ib] = scale * np.fft.fftshift(np.real(np.fft.ifft(filt)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--mld", type=float, default=0.0,
                    help="amplitude of an injected mantle conversion (0 or 0.05)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", choices=("etmt", "mtc"), default="etmt")
    ap.add_argument("--penalties", default="0.9,1.1")
    args = ap.parse_args()
    data = Path(args.data)

    g = np.load(data / "gather_all.npz")
    keep = np.where(g["snr"] >= 5.0)[0]
    Z, N = g["Z"][:, keep], g["N"][:, keep]
    dt, dist, slow = float(g["dt"]), g["distance"][keep], g["slowness"][keep]
    edges = g["edges"] if "edges" in g.files else None
    if edges is None:
        edges = np.arange(30.0, 90.001, 1.0)

    h, vp, vs = 35.0, 6.5, 3.71
    def eta(v):
        return np.sqrt(1.0 / v ** 2 - slow ** 2)
    t_ps = h * (eta(vs) - eta(vp))
    t_pp = h * (eta(vs) + eta(vp))
    t_ss = 2.0 * h * eta(vs)
    t_mld = 15.4 + 250.0 * slow ** 2
    freq = np.fft.fftfreq(Z.shape[0], dt)[:, None]
    def phase(t):
        return np.exp(-2j * np.pi * freq * t[None, :])
    response = 0.35 + 0.10 * phase(t_ps) + 0.055 * phase(t_pp) - 0.055 * phase(t_ss)
    if args.mld:
        response = response - args.mld * phase(t_mld)

    radial = np.real(np.fft.ifft(np.fft.fft(Z, axis=0) * response, axis=0))
    rng = np.random.default_rng(args.seed)
    nz = np.count_nonzero(np.abs(N).sum(1))
    amp = np.abs(np.fft.rfft(N, axis=0)) * np.sqrt(Z.shape[0] / nz)
    radial = radial + np.fft.irfft(amp * np.exp(2j * np.pi * rng.random(amp.shape)),
                                   Z.shape[0], axis=0)

    method = "etmt_se" if args.method == "etmt" else "mtc_se"
    kw = dict(window=10.0, overlap=0.75) if method == "etmt_se" else {}
    D = deconvolve(radial, radial, Z, N, dt, method=method, **kw)
    sr, _ = stack_overlapping_bins(D.rad_rf, D.trans_rf, D.var_r, D.var_t,
                                   edges, 8.0, dist)
    good = np.isfinite(sr).all(0)
    X = postprocess(sr[:, good], dt).T
    p = np.interp(edges[:-1], np.sort(dist), slow[np.argsort(dist)])[good]
    time = D.time
    moho = X.mean(0)[(time > 3) & (time < 6)].max()
    k = (time > 6.0125) & (time < 35.0375)
    t, Xc = time[k], X[:, k]

    case = ("5 percent MLD, " + args.method.upper()) if args.mld else "crust-only, no MLD"
    rows = []
    for lam in [float(x) for x in args.penalties.split(",")]:
        F = fista(Xc.T, t[1] - t[0], p, Q, 0, 10, lam, 50, 30, seed=1)
        K, _ = kdiag_mask(F.T, t, Q, H, VP, VS, 4, band=(-10, 300),
                          time_range=(6, 35), amplitude="negative")
        u = forward_radon_freq((F.T * K).T, t[1] - t[0], p, Q, 2, 0, 10,
                               mode="as_run").T.mean(0)
        win = (t > 15.5) & (t < 17.0)
        value = max(-100.0 * min(u[win].min(), 0.0) / moho, 0.0)
        big = max(-100.0 * u.min() / moho, 0.0)
        rows.append((case, args.seed, round(0.0 if value < 0.05 else value, 2),
                     round(0.0 if big < 0.05 else big, 2),
                     round(float(t[int(u.argmin())]), 2), int(dist.size)))
        print(f"{case}, seed {args.seed}, penalty {lam:.1f}: "
              f"15.5-17 s {rows[-1][2]:.2f}%, largest {rows[-1][3]:.2f}% "
              f"at {rows[-1][4]:.2f} s", flush=True)

    path = data / "cn_ulm_null.csv"
    exists = path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if not exists:
            w.writerow(["case", "draw", "window_15_17_percent_moho",
                        "largest_percent_moho", "largest_time_s", "events"])
        w.writerows(rows)
    print("appended", len(rows), "rows to", path)


if __name__ == "__main__":
    main()
