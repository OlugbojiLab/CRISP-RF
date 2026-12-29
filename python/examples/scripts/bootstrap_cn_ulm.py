#!/usr/bin/env python
"""Event bootstrap of the CN.ULM gather: resample the events, not the traces.

Each draw samples the kept events with replacement, re-bins them into the same
60 distance bins, and runs the same sparse recipe at penalties 0.9 and 1.1. The
output is one row per draw: the time and amplitude of the largest trough of the
filtered stack, and the number of non-empty bins and traces.

Run it after ``fetch_cn_ulm.py`` has written ``per_event_snr5_etmt15.npz``:

    python bootstrap_cn_ulm.py --data data --draws 50

The default seed and 50 draws reproduce ``data/cn_ulm_bootstrap.csv``. The
range is conditional on the fixed mask and the 60-bin geometry; it does not
cover the choice of the window or the deconvolution method.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from crisprf import cosine_lowpass, fista, forward_radon_freq, kdiag_mask, stack_overlapping_bins

H = [2.8, 14.83, 13.18, 120.0, 0.0]
VP = [5.0, 6.10, 6.50, 6.90, 8.15]
VS = [2.85, 3.53, 3.71, 3.93, 4.52]
LAMS = (0.9, 1.1)
SEED = 20261228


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
    ap.add_argument("--data", default="data", help="folder holding the per-event file")
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    data = Path(args.data)

    z = np.load(data / "per_event_snr5_etmt15.npz")
    hr, ht, vr, vt = z["hr"], z["ht"], z["vr"], z["vt"]
    dist, p, dt, edges = z["dist"], z["p_bins"], float(z["dt"]), z["edges"]
    time = z["time"]
    n = dist.size
    rng = np.random.default_rng(args.seed)
    k = (time > 6.0125) & (time < 35.0375)
    t = time[k]
    q = -800.0 + (1600.0 / 599.0) * np.arange(600)

    rows = []
    for draw in range(args.draws):
        idx = rng.integers(0, n, n)
        sr, _ = stack_overlapping_bins(hr[:, idx], ht[:, idx], vr[:, idx], vt[:, idx],
                                       edges, 8.0, dist[idx])
        keep = np.isfinite(sr).all(0)
        X = postprocess(sr[:, keep], dt).T[:, k]
        pk = p[keep]
        out = {"draw": draw, "bins": int(keep.sum()), "traces": int(X.shape[0])}
        for lam in LAMS:
            F = fista(X.T, t[1] - t[0], pk, q, 0, 10, lam, 50, 30, seed=1)
            K, _ = kdiag_mask(F.T, t, q, H, VP, VS, 4, band=(-10, 300),
                              time_range=(6, 35), amplitude="negative")
            u = forward_radon_freq((F.T * K).T, t[1] - t[0], pk, q, 2, 0, 10,
                                   mode="as_run").T.mean(0)
            j = int(u.argmin())
            out[f"time{lam:.1f}"] = float(t[j])
            out[f"amp{lam:.1f}"] = float(u[j])
        rows.append(out)
        print(f"draw {draw:2d}: bins {out['bins']:2d}, trough "
              f"{out['time0.9']:.2f} s at 0.9 and {out['time1.1']:.2f} s at 1.1",
              flush=True)

    path = data / "cn_ulm_bootstrap.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["draw", "time_0.9_s", "amp_0.9", "time_1.1_s", "amp_1.1",
                    "bins", "traces"])
        for r in rows:
            w.writerow([r["draw"], r["time0.9"], r["amp0.9"], r["time1.1"],
                        r["amp1.1"], r["bins"], r["traces"]])
    for lam in LAMS:
        v = np.array([r[f"time{lam:.1f}"] for r in rows])
        inside = int(np.sum((v >= 15.5) & (v <= 17.0)))
        print(f"penalty {lam:.1f}: {inside} of {v.size} draws in 15.5-17 s")
    print("wrote", path)


if __name__ == "__main__":
    main()
