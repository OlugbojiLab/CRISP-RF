"""Golden tests for the sparse solvers and the lambda scan.

Tolerances come from ``golden_manifest.csv``: ``m0`` at ``rtol=1e-10``, the
iterated models at relative L2 ``1e-6``, the SRTIS diagnostics at ``1e-6`` on
iterations 1..29, and the FISTA Lipschitz/step/threshold at ``1e-8``.
"""

import numpy as np
from conftest import load, relmax

from crisprf import (
    fista,
    fista_trace,
    lambda_scan,
    shrink_tdsrt,
    shrink_tdsrt_mask,
    srtis,
    srtis_trace,
)


def _rel_l2(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _params(g):
    P = g["P"][0, 0]
    return {
        "qs": P["qs"].ravel(),
        "fmin": float(P["fmin"].ravel()[0]),
        "fmax": float(P["fmax"].ravel()[0]),
        "mu": float(P["mu"].ravel()[0]),
        "alpha": float(P["alpha"].ravel()[0]),
        "tstep": float(P["tstep"].ravel()[0]),
        "maxiter": int(P["maxiter"].ravel()[0]),
    }


def test_shrink_tdsrt_golden():
    g = load("shrink_tdsrt.mat")
    Mk, mk = shrink_tdsrt(
        g["mkm1"], g["dmkm1"], int(g["kstep"].ravel()[0]), int(g["Ktot"].ravel()[0]),
        float(g["alpha"].ravel()[0]), float(g["stepsz"].ravel()[0]),
        int(g["nfft"].ravel()[0]),
    )
    assert relmax(Mk, g["Mk"]) < 1e-12
    assert relmax(mk, g["mk"]) < 1e-12
    assert np.array_equal(mk != 0, g["mk"] != 0)


def test_shrink_tdsrt_mask_golden():
    g = load("shrink_tdsrt_mask.mat")
    Mk, mk = shrink_tdsrt_mask(
        g["mkm1"], g["dmkm1"], int(g["kstep"].ravel()[0]), int(g["Ktot"].ravel()[0]),
        float(g["alpha"].ravel()[0]), float(g["stepsz"].ravel()[0]),
        int(g["nfft"].ravel()[0]), g["mask"].astype(bool),
    )
    assert relmax(Mk, g["Mk"]) < 1e-12
    assert relmax(mk, g["mk"]) < 1e-12
    assert np.array_equal(mk != 0, g["mk"] != 0)


def test_srtis_trace_synth70_golden():
    g = load("synth70_srtisTrace.mat")
    P = _params(g)
    R, T = srtis_trace(
        g["d"], float(g["dt"].item()), g["rayP"].ravel(), P.pop("qs").ravel(),
        Kmask=g["Kmask"].astype(bool), keep=g["keep"].ravel().tolist(), **P,
    )
    G = g["T"][0, 0]
    assert relmax(R.m0, g["m0"]) < 1e-10
    assert _rel_l2(R.mk1, g["mk1"]) < 1e-6
    assert _rel_l2(R.dfilt, g["dfilt"]) < 1e-6
    assert _rel_l2(R.mmask, g["mmask"]) < 1e-6
    assert abs(T.res0 - float(G["res0"].ravel()[0])) < 1e-9
    assert abs(T.l10 - float(G["l10"].ravel()[0])) < 1e-9
    assert abs(T.nnz0 - float(G["nnz0"].ravel()[0])) < 1e-12
    for name, key in (("res", "res"), ("l1", "l1"), ("nnz", "nnz"), ("thr", "thr")):
        got = getattr(T, name)
        want = G[key].ravel()
        assert np.array_equal(np.isnan(got), np.isnan(want))
        mask = ~np.isnan(want)
        assert np.max(np.abs(got[mask] - want[mask])) / np.max(np.abs(want[mask])) < 1e-6
    assert np.all(T.mk[1] == 0)
    assert relmax(T.mk[29], G["mk"].ravel()[1]) < 1e-6
    assert relmax(T.dpred0, G["dpred0"]) < 1e-6
    assert relmax(T.dpred, G["dpred"]) < 1e-6


def test_srtis_kmbl_golden():
    g = load("kmbl_srtis.mat")
    P = _params(g)
    R = srtis(
        g["d"], float(g["dt"].item()), g["rayP"].ravel(), P.pop("qs").ravel(),
        Kmask=g["Kmask"].astype(bool), **P,
    )
    assert relmax(R.m0, g["m0"]) < 1e-10
    assert _rel_l2(R.mk1, g["mk1"]) < 1e-6
    assert _rel_l2(R.dfilt, g["dfilt"]) < 1e-6
    assert _rel_l2(R.mmask, g["mmask"]) < 1e-6


def test_fista_trace_synth70_golden():
    g = load("synth70_fistaTrace_lam08.mat")
    m, T = fista_trace(
        g["d"], float(g["dt"].item()), g["rayP"].ravel(), g["q"].ravel(),
        float(g["flow"].ravel()[0]), float(g["fhigh"].ravel()[0]),
        float(g["lam"].ravel()[0]), float(g["mu"].ravel()[0]),
        int(g["maxiter"].ravel()[0]), keep=g["keep"].ravel().tolist(), b0=g["b0"],
    )
    G = g["T"][0, 0]
    assert relmax(m, g["m"]) < 1e-6
    assert relmax(T.m0, G["m0"]) < 1e-10
    assert abs(T.lip / float(G["Lip"].ravel()[0]) - 1.0) < 1e-8
    assert abs(T.step / float(G["step"].ravel()[0]) - 1.0) < 1e-8
    assert abs(T.thr / float(G["thr"].ravel()[0]) - 1.0) < 1e-8
    assert abs(T.res0 - float(G["res0"].ravel()[0])) < 1e-9
    fields = (("res", "res"), ("obj", "obj"), ("nnz", "nnz"), ("l1", "l1"), ("edge", "edge"))
    for name, key in fields:
        got = getattr(T, name)
        want = G[key].ravel()
        assert np.max(np.abs(got - want)) / np.max(np.abs(want)) < 1e-6
    for j, step in enumerate(g["keep"].ravel()):
        assert relmax(T.mk[int(step)], G["mk"].ravel()[j]) < 1e-6
    assert relmax(T.dpred0, G["dpred0"]) < 1e-6
    assert relmax(T.dpred, G["dpred"]) < 1e-6


def test_fista_lambda_14_golden():
    g = load("synth70_sparse_inverse_radon_fista_lam14.mat")
    m = fista(
        g["d"], float(g["dt"].item()), g["rayP"].ravel(), g["q"].ravel(),
        float(g["flow"].ravel()[0]), float(g["fhigh"].ravel()[0]),
        float(g["lam"].ravel()[0]), float(g["mu"].ravel()[0]),
        int(g["maxiter"].ravel()[0]), b0=g["b0"],
    )
    assert relmax(m, g["m"]) < 1e-6


def test_fista_seeded_start_reproduces_the_stored_vector():
    g = load("synth70_fistaTrace_lam08.mat")
    m, _ = fista_trace(
        g["d"], float(g["dt"].item()), g["rayP"].ravel(), g["q"].ravel(),
        0.0, 10.0, float(g["lam"].ravel()[0]), float(g["mu"].ravel()[0]),
        int(g["maxiter"].ravel()[0]), seed=int(g["seed"].ravel()[0]),
    )
    assert relmax(m, g["m"]) < 1e-6


def test_lambda_scan_golden():
    g = load("synth70_lambdaScan.mat")
    S = g["S"][0, 0]
    model = g["results"][0, 2]
    out = lambda_scan(
        [model], float(g["dt"].item()), g["rayP"].ravel(), 6.025,
        float(g["tPub"].ravel()[0]), float(g["win"].ravel()[0]),
        qs=g["qs"].ravel(), lambdas=[float(g["results"][0, 0].item())],
        mode="as_run",
    )
    assert relmax(out.stack[0], S["stack"].ravel()) < 1e-8
    assert abs(out.a[0] / float(S["a"].ravel()[0]) - 1.0) < 1e-8
    assert out.tk[0] == float(S["tk"].ravel()[0])
    assert bool(out.dom[0]) == bool(S["dom"].ravel()[0])
    assert out.nnz[0] == float(S["nnz"].ravel()[0])
    assert abs(out.amax[0] / float(S["amax"].ravel()[0]) - 1.0) < 1e-8


def test_lambda_scan_t0_is_an_argument():
    g = load("synth70_lambdaScan.mat")
    model = g["results"][0, 2]
    args = ([model], float(g["dt"].item()), g["rayP"].ravel())
    a = lambda_scan(*args, 6.025, 7.8, 0.5, qs=g["qs"].ravel())
    b = lambda_scan(*args, 6.050, 7.8, 0.5, qs=g["qs"].ravel())
    assert not np.allclose(a.stack[0], b.stack[0])


def test_synth70_filtered_stack_trough_golden():
    """The stack a user reads: the MATLAB filtered gather gives 7.35 s.

    This uses the golden ``dfilt`` (the solver's own output), so it tests the
    migration and stacking, not the solver. It passes on every supported
    NumPy; NumPy 2.1.3 on Python 3.14 predates that support, reuses large
    arrays taken as temporaries, and gives wrong results, which is why
    ``pyproject.toml`` requires NumPy 2.3.2 there.
    """
    from crisprf import migrate_and_stack_rf

    g = load("synth70_srtisTrace.mat")
    t = g["t"].ravel()
    stack, _ = migrate_and_stack_rf(
        g["dfilt"].T, t, g["rayP"].ravel(),
        [20.0, 50.0, 0.0], [6.3, 8.1, 7.9], [3.6, 4.5, 4.275], 2,
    )
    win = (t > 7.0) & (t < 9.0)
    trough = float(t[win][np.argmin(stack[win])])
    assert abs(trough - 7.35) <= 0.05


def test_synth70_pws_trough_golden():
    """The final panel a user reads: the PWS trough is 7.375 s.

    Uses the golden ``d`` and ``dfilt``, so it tests the migration and the
    phase-weighted stack, not the solver. The test passes on every supported
    NumPy; NumPy 2.1.3 on Python 3.14 is not supported (see
    ``pyproject.toml``).
    """
    from crisprf import mig_pws

    g = load("synth70_srtisTrace.mat")
    t = g["t"].ravel()
    pws, _, _ = mig_pws(
        g["d"].T, g["dfilt"].T, t, g["rayP"].ravel(),
        [20.0, 50.0, 0.0], [6.3, 8.1, 7.9], [3.6, 4.5, 4.275], 2,
    )
    win = (t > 7.0) & (t < 9.0)
    trough = float(t[win][np.argmin(pws[win])])
    assert abs(trough - 7.375) <= 0.05


def test_starting_model_matches_fista_trace_m0():
    """The mask's starting model is the one the solvers start from."""
    from crisprf.sparse import starting_model

    rng = np.random.default_rng(0)
    d = rng.standard_normal((120, 12))
    dt = 0.025
    p = np.linspace(0.04, 0.08, 12)
    qs = np.linspace(-800.0, 800.0, 80)
    m = starting_model(d, dt, p, qs, 0.0, 10.0, 50.0, 2)
    _, trace = fista_trace(d, dt, p, qs, 0.0, 10.0, 0.8, 50.0, 10, seed=1)
    assert relmax(m, trace.m0) < 1e-12
