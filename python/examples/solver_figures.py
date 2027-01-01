"""Build the two solver-comparison figures used by the user guide.

An extra test, not a figure of the paper.

Each page has three rows: both solvers at their documented settings (top), the
filtered stacks on one axis (middle), and the setting each figure uses
(bottom). Every Radon panel is scaled to its own peak/3 on the published
colour bar, and the known arrivals are marked. The headline numbers are the
ten-draw medians read from ``data/solver_seeds.csv``.

Usage::

    python solver_figures.py            # compute the models, write docs/*.png
    python solver_figures.py --cache X  # reuse X (a .npz of models) if it exists
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib  # noqa: E402
import solver_compare as C  # noqa: E402

matplotlib.use("Agg")
import gji_fig34 as G  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

DOCS = os.path.abspath(os.path.join(HERE, "..", "..", "docs"))
POS = (0.10, 0.30, 0.85)
NEG = (0.85, 0.15, 0.10)

# Text placement for the six known arrivals, in points from the marker.
# Chosen so that no label touches its marker, another label, or an axis.
LABEL_OFFSET = {
    ("ICB", "Ps"): (14, -18, "left"),
    ("Moho", "Ps"): (18, 12, "left"),
    ("ICB", "PpPs"): (18, -10, "left"),
    ("ICB", "PpSs"): (18, 8, "left"),
    ("Moho", "PpPs"): (-18, -14, "right"),
    ("MD", "Ps"): (-20, 10, "right"),
}


def medians():
    """Ten-draw medians and ranges of the outside energy, from the CSV."""
    path = os.path.join(HERE, "data", "solver_seeds.csv")
    rows = [r for r in csv.DictReader(open(path)) if r["case"] == "noisy"]
    out = {}
    for solver, weight in (("srtis", C.SRTIS_ALPHA_DOC), ("srtis", C.SRTIS_ALPHA_FIG4),
                           ("fista", C.FISTA_LAM_DOC), ("fista", C.FISTA_LAM_ALT)):
        v = [r for r in rows if r["solver"] == solver and float(r["weight"]) == weight]
        out[(solver, weight)] = {
            h: (float(np.median([float(r[f"outside_q{h}"]) for r in v])),
                float(min(float(r[f"outside_q{h}"]) for r in v)),
                float(max(float(r[f"outside_q{h}"]) for r in v)))
            for h in (100, 150)
        }
    return out


def clean_value(solver, weight):
    """Outside energy of the clean case at ``weight``, from the CSV."""
    path = os.path.join(HERE, "data", "solver_seeds.csv")
    rows = [r for r in csv.DictReader(open(path))
            if r["case"] == "clean" and r["solver"] == solver
            and float(r["weight"]) == weight]
    r = rows[0]
    return f"{float(r['outside_q100']):.3f} / {float(r['outside_q150']):.3f}"


def models(cache=None):
    """Radon models and filtered stacks for both pages."""
    if cache and os.path.exists(cache):
        return dict(np.load(cache))
    specs = {
        "clean": (("srtis_doc", "srtis", C.SRTIS_ALPHA_DOC),
                  ("srtis_alt", "srtis", 0.003),
                  ("fista_doc", "fista", C.FISTA_LAM_DOC),
                  ("fista_alt", "fista", C.FISTA_LAM_ALT)),
        "noisy": (("srtis_doc", "srtis", C.SRTIS_ALPHA_DOC),
                  ("srtis_alt", "srtis", C.SRTIS_ALPHA_FIG4),
                  ("fista_doc", "fista", C.FISTA_LAM_DOC),
                  ("fista_alt", "fista", C.FISTA_LAM_ALT)),
    }
    out = {}
    for case, seed in (("clean", None), ("noisy", 10)):
        t, p, qs, d = C.gather(case, seed)
        _, mask, qref = C.setup(d, p, qs, t)
        out[f"{case}_t"] = t
        out[f"{case}_qs"] = qs
        out[f"{case}_qref"] = qref
        out[f"{case}_raw_stack"] = d.mean(axis=1)
        for key, solver, w in specs[case]:
            if solver == "srtis":
                m, _ = C.run_srtis(d, p, qs, mask, w)
            else:
                m, _ = C.run_fista(d, p, qs, w,
                                   C.fista_seed(case, seed, C.fista_index(case, w)))
            out[f"{case}_{key}_m"] = m
            out[f"{case}_{key}_stack"] = C.forward_model(m * mask, p, qs).mean(axis=1)
    if cache:
        np.savez_compressed(cache, **out)
    return out


def _radon(ax, t, qs, m, qref):
    tm = (t >= C.TWIN[0]) & (t <= C.TWIN[1])
    qm = (qs >= C.QWIN[0]) & (qs <= C.QWIN[1])
    peak = float(np.abs(m[np.ix_(tm, qm)]).max()) or 1.0
    im = ax.pcolormesh(t, qs, (m / peak).T, shading="auto", cmap=G.page_cmap(),
                       vmin=-G.RANGE_FRAC, vmax=G.RANGE_FRAC, rasterized=True)
    ax.axhline(0, color="k", lw=0.7)
    ax.plot(t, qref, "r-", lw=1.1)
    ax.plot(t, qref - 50, "r--", lw=0.9)
    ax.plot(t, qref + 50, "r--", lw=0.9)
    for r in C.inside_arrivals():
        mk = "o" if r["amp"] > 0 else "s"
        ax.plot(r["tau"], r["q"], marker=mk, ms=7, mfc="none", mec="k", mew=1.4)
        dx, dy, ha = LABEL_OFFSET[(r["iface"], r["phase"])]
        ax.annotate(r["iface"] + " " + r["phase"], (r["tau"], r["q"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=6.5,
                    ha=ha, va="center", color="k",
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="0.25",
                                    shrinkA=0, shrinkB=3),
                    bbox=dict(boxstyle="square,pad=0.10", fc="white", ec="none",
                              alpha=0.92))
    ax.set_xlim(*C.TWIN)
    ax.set_ylim(*C.QWIN)
    ax.set_xticks(np.arange(0, 21, 5))
    ax.text(0.02, 0.02, f"peak {peak:.3f}, range peak/3", transform=ax.transAxes,
            fontsize=6, va="bottom",
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8))
    return im, peak


def _bar(fig, im, cax):
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks(G.CBAR_TICKS)
    cb.set_ticklabels(G.CBAR_LABELS)
    cb.ax.tick_params(labelsize=6)
    cb.set_label("Radon amplitude / peak", fontsize=6, labelpad=2)


def page(d, case, path, top, bottom, note, headline):
    t, qs, qref = d[f"{case}_t"], d[f"{case}_qs"], d[f"{case}_qref"]
    raw = d[f"{case}_raw_stack"]
    scale = float(np.abs(raw).max()) or 1.0
    fig = plt.figure(figsize=(10.6, 9.1))
    gs = fig.add_gridspec(3, 2, height_ratios=[3.0, 1.25, 3.0],
                          left=0.075, right=0.90, top=0.855, bottom=0.07,
                          hspace=0.40, wspace=0.20)
    for row, specs in ((0, top), (2, bottom)):
        for col, (key, name, sub) in enumerate(specs):
            ax = fig.add_subplot(gs[row, col])
            im, _ = _radon(ax, t, qs, d[f"{case}_{key}_m"], qref)
            ax.set_title(f"{name}, {sub}", fontsize=9)
            if row == 0 or col == 0:
                ax.set_ylabel(r"Curvature, q [s/(s/km)$^2$]")
            if row == 2:
                ax.set_xlabel(r"Intercept time, $\tau$ (s)")
        a0 = fig.axes[-2].get_position()
        a1 = fig.axes[-1].get_position()
        cax = fig.add_axes([0.915, a0.y0, 0.011, a1.y1 - a0.y0])
        _bar(fig, im, cax)
    axs = fig.add_subplot(gs[1, :])
    axs.axhline(0, color="k", lw=0.6)
    axs.plot(t, raw / scale, color="0.6", lw=0.9, label="raw input stack")
    axs.plot(t, d[f"{case}_srtis_doc_stack"] / scale, color=POS, lw=1.3, label="SRTIS")
    axs.plot(t, d[f"{case}_fista_doc_stack"] / scale, color=NEG, lw=1.3, ls="--",
             label="SRTFISTA")
    for r in C.inside_arrivals():
        axs.axvline(r["tau"], color="0.4", lw=0.5, ls=":")
    axs.set_xlim(*C.TWIN)
    axs.set_ylim(-1.15, 1.15)
    axs.set_ylabel("stack / raw peak", fontsize=7)
    axs.set_xlabel("Time, t (s)", fontsize=7)
    axs.tick_params(labelsize=6)
    axs.legend(fontsize=6, ncol=3, loc="lower left", frameon=False)
    axs.set_title("Filtered stacks (masked model), one scale; dotted lines = known tau",
                  fontsize=8)
    fig.suptitle(f"SRTIS and SRTFISTA on the GJI synthetic, {case} case\n{note}\n{headline}",
                 fontsize=8.6)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    cache = None
    if len(sys.argv) == 3 and sys.argv[1] == "--cache":
        cache = sys.argv[2]
    os.makedirs(DOCS, exist_ok=True)
    d = models(cache)
    med = medians()

    def cell(solver, weight):
        a, b = med[(solver, weight)][100][0], med[(solver, weight)][150][0]
        return f"{a:.3f} / {b:.3f}"

    top = [("srtis_doc", "SRTIS", f"documented alpha {C.SRTIS_ALPHA_DOC:g}"),
           ("fista_doc", "SRTFISTA", f"documented lambda {C.FISTA_LAM_DOC:g}")]
    page(d, "clean", os.path.join(DOCS, "solvers_clean.png"), top,
         [("srtis_alt", "SRTIS", "alpha 0.003, lowest outside energy in the clean scan"),
          ("fista_alt", "SRTFISTA", "lambda 1.4, best scanned")],
         "no noise (the S7 input). Circles = positive arrivals, squares = negative; "
         "red = mask band; six arrivals inside 0-20 s, |q| <= 400",
         "documented settings, one seed, outside energy at q +-100 / +-150: "
         f"SRTIS {clean_value('srtis', C.SRTIS_ALPHA_DOC)}, "
         f"SRTFISTA {clean_value('fista', C.FISTA_LAM_DOC)}")
    page(d, "noisy", os.path.join(DOCS, "solvers_noisy.png"), top,
         [("srtis_alt", "SRTIS", f"alpha {C.SRTIS_ALPHA_FIG4:.2f}, used in our Figure 4"),
          ("fista_alt", "SRTFISTA", "lambda 1.4, best scanned")],
         "Fig. 4 noise, seed 10; ten-draw medians are in the CSV. Circles = positive "
         "arrivals, squares = negative; red = mask band",
         "outside energy at q +-100 / +-150, medians over 10 draws:\n"
         f"SRTIS 0.01 {cell('srtis', 0.01)}; SRTFISTA 0.8 {cell('fista', 0.8)}; "
         f"SRTIS 0.10 {cell('srtis', C.SRTIS_ALPHA_FIG4)}; "
         f"SRTFISTA 1.4 {cell('fista', C.FISTA_LAM_ALT)}")
    print("wrote", os.path.join(DOCS, "solvers_clean.png"),
          os.path.join(DOCS, "solvers_noisy.png"))


if __name__ == "__main__":
    main()
