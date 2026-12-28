"""Build the Figure 4 synthetic and compare the two sparse Radon solvers.

An extra test, not a figure of the paper.

The input is the synthetic of the paper's Figure 4 and Figure S7, unchanged:
the adjoint Radon transform of the Figure 3 model on the ``get_q_t``
curvatures and intercept times (``gji_fig34``), clean and with the GJI noise
model. Both solvers get the same curvature grid (+-3000, 400 cells), the same
band (0-10 Hz) and, for each case and noise draw, the same diagonal mask built
from that draw's damped least-squares model.

The two penalties are not on the same scale and are never copied across:

* SRTIS ``alpha`` is a threshold fraction, documented at 0.01 (the GJI code);
  the noisy Figure 4 uses 0.10, chosen so the model keeps every published
  arrival and loses the streak the page does not have.
* SRTFISTA ``lam`` is a soft-threshold weight in data units, 0.8 and 1.4 in
  the published global scan.

Measurement definitions (used by the seed table and the figures):

* recovered peak: the largest ``|m|`` of the correct sign within
  tau +- 0.8 s and q +- 80 of the known arrival; the arrival is lost if no
  correct-sign cell lies in that box.
* amplitude ratio: recovered peak / recovered Moho Ps peak, both signed.
* outside energy: share of ``sum(m^2)`` over 0-20 s, ``|q| <= 400``, that lies
  outside the union of the boxes tau +- 1 s and q +- ``dq`` around the six
  known arrivals inside that window.
  ``dq`` is an argument: the curvature point spread of these solvers is about
  90-105 q FWHM, so a +-100 q box sits inside the main lobe and counts the
  tails of true arrivals; +-150 q reaches beyond them.

Array orientation is the package's: data ``(nt, np)``, model ``(nt, nq)``.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
from scipy.signal import detrend

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import gji_fig34 as G  # noqa: E402

from crisprf.mask import kdiag_mask  # noqa: E402
from crisprf.radon import (  # noqa: E402
    _band_edges,
    forward_radon_freq,
    least_squares,
    parabolic_kernel,
)
from crisprf.sparse import fista, srtis  # noqa: E402
from crisprf.synth import gji_noise  # noqa: E402
from crisprf.times import get_q_t  # noqa: E402

CFG = G.PARAMS["fig4"]
DT = CFG["dt"]
TWIN = (0.0, 20.0)
QWIN = (-400.0, 400.0)

SRTIS_ALPHA_DOC = 0.01
SRTIS_ALPHA_FIG4 = CFG["alpha_noisy"]
FISTA_LAM_DOC = 0.8
FISTA_LAM_ALT = 1.4

# Weight grids of the published global scan: seven values on the clean case,
# three on a noise draw. SRTFISTA's random start takes one seed per index.
SRTIS_CLEAN_SCAN = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
FISTA_CLEAN_GRID = (0.05, 0.1, 0.3, 0.8, 1.4, 2.7, 8.0)
FISTA_NOISY_GRID = (0.8, 1.4, 2.7)

DET_DT = 0.8
DET_DQ = 80.0
OUT_DT = 1.0

PHASES = ("Ps", "PpPs", "PpSs")
IFACES = ("ICB", "Moho", "MD")


def truth():
    """Known arrivals of the synthetic, from its own model and amplitudes."""
    H, Vp, Vs = G.FIG4_MODEL["H"], G.FIG4_MODEL["Vp"], G.FIG4_MODEL["Vs"]
    q, tau = get_q_t(H, Vp, Vs)
    amp = G.FIG3_AMP
    rows = []
    for i, iface in enumerate(IFACES):
        for j, phase in enumerate(PHASES):
            t0, q0 = float(tau[i, j]), float(q[i, j])
            rows.append(dict(
                iface=iface, phase=phase, tau=t0, q=q0, amp=float(amp[i, j]),
                inside=(TWIN[0] <= t0 <= TWIN[1]) and (QWIN[0] <= q0 <= QWIN[1]),
            ))
    return rows


def inside_arrivals():
    return [r for r in truth() if r["inside"]]


def gather(case, seed=None):
    """Return ``(t, p, qs, d)`` for ``case`` in {'clean', 'noisy'}.

    The input is the adjoint Radon transform of the Figure 3 model at the
    ``get_q_t`` curvatures, built here from the ``gji_fig34`` model and page
    constants, scaled, then (noisy case only) the GJI noise model for
    ``seed``, detrended and demeaned.
    """
    t = np.arange(CFG["nt"]) * DT
    p = np.linspace(*CFG["p"], CFG["np"])
    qs = np.linspace(-CFG["qabs"], CFG["qabs"], CFG["nq"])
    q, tau = get_q_t(G.FIG4_MODEL["H"], G.FIG4_MODEL["Vp"], G.FIG4_MODEL["Vs"])
    qg = np.linspace(-1000.0, 1000.0, 200)
    M = np.zeros((qg.size, t.size))
    for i in range(3):
        for j in range(3):
            amp = G.FIG3_AMP[i, j]
            if amp == 0:
                continue
            w = amp * np.exp(-((t - tau[i, j]) ** 2) / (2.0 * CFG["sigma"] ** 2))
            idx = int(np.argmax(qg > q[i, j]))
            M[idx - 1: idx + 2, :] = w
    M = M / np.abs(M).max()
    tx = forward_radon_freq(M.T, DT, p, qg, order=2, flow=0.0,
                            fhigh=1.0 / (2.0 * DT), mode="corrected").T
    tx = CFG["scale"] * tx
    if case == "noisy":
        if seed is None:
            raise ValueError("the noisy case needs a seed")
        rng = np.random.default_rng(int(seed))
        tx = gji_noise(tx, DT, CFG["n_bad"], CFG["bs2n"], CFG["s2n"],
                       band=CFG["noise_band"], rng=rng)
    elif case != "clean":
        raise ValueError(f"unknown case {case!r}")
    d = np.array([detrend(row) for row in tx])
    d = d - d.mean(axis=1, keepdims=True)
    return t, p, qs, d.T


def setup(d, p, qs, t):
    """Damped least-squares model and the mask, shared by both solvers."""
    nfft = 2 * 2 ** int(np.ceil(np.log2(d.shape[0])))
    kernel = parabolic_kernel(p, qs, nfft, DT)
    ilow, ihigh = _band_edges(nfft, DT, CFG["fmin"], CFG["fmax"])
    _, m0 = least_squares(kernel, np.fft.fft(d, nfft, axis=0), d.shape[0],
                          ilow, ihigh, mu=CFG["mu"])
    mask, qref = kdiag_mask(
        m0.T, t, qs, G.PAPER_MASK_MODEL["H"], G.PAPER_MASK_MODEL["Vp"],
        G.PAPER_MASK_MODEL["Vs"], G.PAPER_MASK_MODEL["target"],
        band=CFG["mask_band"],
    )
    return m0, mask.T, qref


def run_srtis(d, p, qs, mask, alpha, maxiter=CFG["maxiter"]):
    """Run SRTIS; returns ``(model, seconds)``."""
    t0 = time.perf_counter()
    R = srtis(d, DT, p, qs, mu=CFG["mu"], alpha=alpha, tstep=CFG["tstep"],
              maxiter=maxiter, Kmask=mask, fmin=CFG["fmin"], fmax=CFG["fmax"])
    return R.mk1, time.perf_counter() - t0


def fista_index(case, lam):
    """Position of ``lam`` in the scan grid of ``case``."""
    grid = FISTA_NOISY_GRID if case == "noisy" else FISTA_CLEAN_GRID
    return list(grid).index(lam)


def fista_seed(case, seed, index):
    """Start seed of SRTFISTA's random vector, one seed per weight index.

    The clean case uses ``100 + index``; a noise draw uses
    ``1000 * seed + index``. The Lipschitz estimate moves by about 5e-5
    between start seeds, so this only makes a rerun identical.
    """
    return 100 + index if seed is None else 1000 * int(seed) + index


def run_fista(d, p, qs, lam, seed):
    t0 = time.perf_counter()
    m = fista(d, DT, p, qs, flow=CFG["fmin"], fhigh=CFG["fmax"], lam=lam,
              mu=CFG["mu"], maxiter=CFG["maxiter"], seed=seed)
    return m, time.perf_counter() - t0


def forward_model(m, p, qs):
    """Rebuild the receiver functions from a ``(nt, nq)`` model."""
    return forward_radon_freq(m, DT, p, qs, order=2, flow=CFG["fmin"],
                              fhigh=CFG["fmax"], mode="corrected")


def _box(t, qs, tau0, q0, dt_half, dq_half):
    return ((t >= tau0 - dt_half) & (t <= tau0 + dt_half),
            (qs >= q0 - dq_half) & (qs <= q0 + dq_half))


def outside_energy(m, t, qs, dq):
    """Share of model energy outside the six inside-arrival boxes (tau 1 s, q dq)."""
    tm = (t >= TWIN[0]) & (t <= TWIN[1])
    qm = (qs >= QWIN[0]) & (qs <= QWIN[1])
    disp = m[np.ix_(tm, qm)]
    tot = float((disp ** 2).sum())
    if tot == 0:
        return float("nan")
    tt, qq = np.meshgrid(t, qs, indexing="ij")
    union = np.zeros_like(m, bool)
    for r in inside_arrivals():
        union |= ((tt >= r["tau"] - OUT_DT) & (tt <= r["tau"] + OUT_DT) &
                  (qq >= r["q"] - dq) & (qq <= r["q"] + dq))
    return float((disp[~union[np.ix_(tm, qm)]] ** 2).sum() / tot)


def measure(m, t, qs, dq=100.0):
    """Arrival recovery, amplitude ratio and outside energy for one model."""
    tm = (t >= TWIN[0]) & (t <= TWIN[1])
    qm = (qs >= QWIN[0]) & (qs <= QWIN[1])
    disp = m[np.ix_(tm, qm)]
    peak = float(np.abs(disp).max()) or 1.0

    moho = next(r for r in inside_arrivals()
                if r["iface"] == "Moho" and r["phase"] == "Ps")
    mbox = m[np.ix_(*_box(t, qs, moho["tau"], moho["q"], DET_DT, DET_DQ))]
    moho_amp = float(mbox.ravel()[np.argmax(np.abs(mbox))])

    arrivals = []
    for r in inside_arrivals():
        sgn = np.sign(r["amp"])
        b = _box(t, qs, r["tau"], r["q"], DET_DT, DET_DQ)
        x = m[np.ix_(*b)] * sgn
        found = x.size > 0 and bool(np.any(x > 0))
        a_h = tau_h = q_h = np.nan
        if found:
            i, j = np.unravel_index(np.argmax(x), x.shape)
            a_h = float(m[np.ix_(*b)][i, j])
            tau_h = float(t[b[0]][i])
            q_h = float(qs[b[1]][j])
        arrivals.append(dict(
            iface=r["iface"], phase=r["phase"], amp_true=r["amp"],
            found=found, amp_hat=a_h, tau_hat=tau_h, q_hat=q_h,
            dtau=tau_h - r["tau"], dq=q_h - r["q"],
            ratio_hat=a_h / moho_amp if moho_amp else np.nan,
        ))
    return dict(
        peak=peak, moho_amp=moho_amp, arrivals=arrivals,
        n_found=int(sum(a["found"] for a in arrivals)),
        outside_q100=outside_energy(m, t, qs, 100.0),
        outside_q150=outside_energy(m, t, qs, 150.0),
        md_moho=next(a["ratio_hat"] for a in arrivals
                     if a["iface"] == "MD" and a["phase"] == "Ps"),
    )
