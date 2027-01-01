"""Ten-noise-draw table for SRTIS and SRTFISTA, and the clean weight scan.

An extra test, not a figure of the paper.

Writes ``data/solver_seeds.csv`` with one row per run:

``case, seed, solver, weight, outside_q100, outside_q150, n_found, lost,
md_moho, runtime_s``

* the noisy case is repeated for noise seeds 1-10, with both solvers at the
  documented setting and at the setting the figure uses;
* the clean case scans each penalty over its own range (SRTIS 0.001-1.0,
  SRTFISTA 0.05-8.0), one run per weight.

``n_found`` counts the six known arrivals recovered (of 6; 60 over ten
draws), ``lost`` names the ones not recovered, ``md_moho`` is the ratio of
the recovered model peaks of the MD Ps and the Moho Ps (true -0.58), and the
two outside columns are the share of model energy more than 1 s or 100/150
curvature units from every known arrival. Definitions are in
``solver_compare``.
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import solver_compare as C  # noqa: E402

SEEDS = list(range(1, 11))

SRTIS_NOISY = (C.SRTIS_ALPHA_DOC, C.SRTIS_ALPHA_FIG4)
FISTA_NOISY = (C.FISTA_LAM_DOC, C.FISTA_LAM_ALT)
SRTIS_CLEAN_SCAN = C.SRTIS_CLEAN_SCAN
FISTA_CLEAN_SCAN = C.FISTA_CLEAN_GRID

COLS = ["case", "seed", "solver", "weight", "outside_q100", "outside_q150",
        "n_found", "lost", "md_moho", "runtime_s"]


def _lost(met):
    """Names of the known arrivals not recovered, semicolon separated."""
    return ";".join(f"{a['iface']} {a['phase']}"
                    for a in met["arrivals"] if not a["found"])


def _fista_index(case, lam):
    return C.fista_index(case, lam)


def one_noisy(task):
    """One task = (solver, seed): build the data and mask once, run two weights."""
    solver, seed = task
    t, p, qs, d = C.gather("noisy", seed)
    _, mask, _ = C.setup(d, p, qs, t)
    rows = []
    weights = SRTIS_NOISY if solver == "srtis" else FISTA_NOISY
    for w in weights:
        if solver == "srtis":
            m, sec = C.run_srtis(d, p, qs, mask, w)
        else:
            m, sec = C.run_fista(d, p, qs, w, C.fista_seed("noisy", seed, _fista_index("noisy", w)))
        met = C.measure(m, t, qs)
        rows.append(dict(case="noisy", seed=seed, solver=solver, weight=w,
                         outside_q100=met["outside_q100"],
                         outside_q150=met["outside_q150"],
                         n_found=met["n_found"], lost=_lost(met),
                         md_moho=met["md_moho"],
                         runtime_s=round(sec, 1)))
    return rows


def one_clean(task):
    """One task = (solver, weight) on the clean case."""
    solver, w = task
    t, p, qs, d = C.gather("clean")
    _, mask, _ = C.setup(d, p, qs, t)
    if solver == "srtis":
        m, sec = C.run_srtis(d, p, qs, mask, w)
    else:
        m, sec = C.run_fista(d, p, qs, w, C.fista_seed("clean", None, _fista_index("clean", w)))
    met = C.measure(m, t, qs)
    return [dict(case="clean", seed="", solver=solver, weight=w,
                 outside_q100=met["outside_q100"],
                 outside_q150=met["outside_q150"],
                 n_found=met["n_found"], lost=_lost(met),
                 md_moho=met["md_moho"],
                 runtime_s=round(sec, 1))]


def main():
    tasks = [("clean", ("srtis", w)) for w in SRTIS_CLEAN_SCAN]
    tasks += [("noisy", ("srtis", s)) for s in SEEDS]
    tasks += [("clean", ("fista", w)) for w in FISTA_CLEAN_SCAN]
    tasks += [("noisy", ("fista", s)) for s in SEEDS]
    from multiprocessing import Pool

    with Pool(4) as pool:
        chunks = pool.map(_dispatch, tasks)
    rows = [r for chunk in chunks for r in chunk]
    order = {"srtis": 0, "fista": 1}
    rows.sort(key=lambda r: (r["case"] != "noisy", str(r["seed"]).zfill(2),
                             order[r["solver"]], r["weight"]))
    path = os.path.join(HERE, "data", "solver_seeds.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in COLS})
    print("wrote", path, len(rows), "rows")
    noisy = [r for r in rows if r["case"] == "noisy"]
    for solver in ("srtis", "fista"):
        for wt in (SRTIS_NOISY if solver == "srtis" else FISTA_NOISY):
            v = [r for r in noisy if r["solver"] == solver and r["weight"] == wt]
            q150 = np.array([r["outside_q150"] for r in v], float)
            lost = {}
            for r in v:
                for name in filter(None, r["lost"].split(";")):
                    lost[name] = lost.get(name, 0) + 1
            detail = ", ".join(f"{k} {lost[k]}/10" for k in sorted(lost))
            print(f"{solver:6} {wt:5g}  q100 median {np.median([r['outside_q100'] for r in v]):.3f}"
                  f"  q150 median {np.median(q150):.3f} [{q150.min():.3f},{q150.max():.3f}]"
                  f"  found {sum(r['n_found'] for r in v)}/60"
                  f"  lost {detail or 'none'}")


def _dispatch(task):
    case, spec = task
    return one_noisy(spec) if case == "noisy" else one_clean(spec)


if __name__ == "__main__":
    main()
