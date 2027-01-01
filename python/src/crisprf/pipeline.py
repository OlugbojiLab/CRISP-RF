"""The whole CRISP-RF chain, as small functions and as one run.

The MATLAB workflow is ``runEntireWrkflow.m``: ``a0_setupparameters`` then
``a1_preprocess`` (SAC to gather), ``b1_runMTC`` (binned receiver functions),
``b2_plotMTC`` (wiggle plot) and ``b3_runCRISPRF`` (sparse Radon filter, mask,
rebuild, stack). This module keeps the same order:

``preprocess_events``
    SAC files or an ObsPy ``Stream`` to a :class:`crisprf.Gather`.
``receiver_functions``
    A gather to binned receiver functions, with :func:`crisprf.deconvolve`.
``filter_rf``
    Receiver functions through SRTIS or SRTFISTA, the diagonal mask, the
    rebuild and the stacks. Every intermediate is returned.
``run``
    The chain above from a configuration dictionary or YAML file, writing the
    receiver-function file, the filtered file, figures and a parameter record.

Defaults are the values of ``a0_setupparameters.m`` and are all in
:data:`DEFAULTS`. A :class:`crisprf.presets.Preset` may supply the mask, the
solver, the deconvolution and the settings around them; when the preset leaves
one open, the function raises instead of guessing, and the caller must pass it.
The order is always: the caller's value, then the preset, then the default.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

import numpy as np

from .bins import make_bins
from .decon import DeconResult, deconvolve
from .io import load_rf, save_rf
from .mask import kdiag_mask
from .migrate import mig_pws, migrate_and_stack_rf
from .preprocess import Gather, gather_from_stream, read_allcomp, read_sac
from .presets import Preset, get_preset
from .radon import forward_radon_freq
from .sparse import _lam_from_frac, fista, srtis, starting_model
from .times import travel_times_appx

__all__ = [
    "DEFAULTS",
    "FilterResult",
    "RunResult",
    "filter_rf",
    "preprocess_events",
    "receiver_functions",
    "run",
]

#: Every default, with the line of ``a0_setupparameters.m`` it comes from.
DEFAULTS = {
    "before_p": 120.0,  # beforeP
    "after_p": 300.0,  # afterP
    "fband": (0.05, 0.0),  # fband (accepted, not used by snr)
    "baz_range": (0.0, 360.0),  # bazrnge
    "dist_range": (30.0, 90.0),  # distrnge
    "snr_range": (2.0, 100.0),  # snrrnge
    "include_noise": 10.0,  # the CN.GGN run value; a0 uses Pwindow below
    "nsewin": 90.0,  # nsewin
    "timedur": 120.0,  # timedur
    "timeshift": 0.0,  # timeshft
    "pvel": 7.5,  # pvel
    "svel": 7.5 / 1.7,  # svel
    "fcut": 1.5,  # Fcut
    "binmin": 30.0,  # binmin
    "binmax": 80.0,  # binmax
    "bindelta": 1.0,  # bindelta
    "binwidth": 5.0,  # binwidth
    "taper_nw": 2.5,  # P
    "taper_k": 2,  # K
    "qmin": -3000.0,  # qmin
    "qmax": 3000.0,  # qmax
    "nq": 400,  # nq
    "fmin": 0.0,  # fmin
    "fmax": 10.0,  # fmax
    "mu": 50.0,  # mu
    "alpha": 0.01,  # alpha
    "tstep": 0.5,  # tstep
    "maxiter": 30,  # maxiter
    "order": 2,  # parabolic moveout
    "H": (31.0, 34.0, 0.0),  # H
    "Vp": (6.4, 8.1, 8.0),  # Vp
    "Vs": (3.85, 4.5, 4.3),  # Vs
    "target": 2,  # interface index, 1-based
    "twin": (0.0, 20.0),  # twin
    "qwin": (-400.0, 400.0),  # qwin
    "decon": "mtc",  # b1_runMTC calls MTCRF
    "solver": "srtis",  # b3_runCRISPRF calls sparse_inverse_radon_data
    "mask_band": (-50.0, 50.0),  # KdiagMask GJI form
    "mask_amplitude": None,  # KdiagMask has no amplitude test
    "mask_time_range": None,  # KdiagMask has no time window
    "overlap": 0.75,  # deconvolve default, used by every etmt call
    "rebuild_mode": "corrected",  # a preset of a published run sets "as_run"
    "filter_twin": (0.0, 20.0),  # twin, the b3 cut
}

_SOLVERS = ("srtis", "srtfista")


class _Unset:
    """Marks an argument the caller did not give, where ``None`` has a meaning."""

    def __repr__(self) -> str:
        return "<preset or default>"


_UNSET = _Unset()

#: Keys a config may give in ``params`` that are not in :data:`DEFAULTS`.
#: ``lam``, ``lam_frac``, ``decon_window``, ``decon_method`` and
#: ``filter_solver`` are the five the guide documents; ``detrend`` and
#: ``seed`` are the two settings the CN.ULM recipe needs and that the old run
#: had no key for. ``station`` picks the penalty a preset records for a station.
_EXTRA_PARAM_KEYS = (
    "lam",
    "lam_frac",
    "decon_window",
    "decon_method",
    "filter_solver",
    "detrend",
    "seed",
    "station",
)

#: ``params`` keys of :data:`DEFAULTS` that reach the waveform preprocessing.
_PREPROCESS_DEFAULTS = (
    "before_p",
    "after_p",
    "include_noise",
    "nsewin",
    "timedur",
    "timeshift",
    "baz_range",
    "dist_range",
    "snr_range",
    "pvel",
    "svel",
)


@dataclass
class FilterResult:
    """Every intermediate of :func:`filter_rf`.

    Attributes
    ----------
    t : ndarray, shape (nt,)
        Time axis of the (cut) receiver functions, s.
    qs : ndarray, shape (nq,)
        Curvatures, s/(s/km)^2.
    m0 : ndarray or None
        Starting damped least-squares model, ``(nt, nq)``, for SRTIS; ``None``
        for SRTFISTA, whose mask reads the sparse model. Compute it with
        :func:`crisprf.sparse.starting_model` if you need it.
    model : ndarray, shape (nt, nq)
        Model the solver returned before the mask.
    mask : ndarray of bool, shape (nq, nt)
        Diagonal band mask, in the orientation ``kdiag_mask`` returns.
    masked_model : ndarray, shape (nt, nq)
        ``model`` times the mask.
    rebuilt : ndarray, shape (nwaves, nt)
        Receiver functions rebuilt from the masked model.
    stack : ndarray, shape (nt,)
        Moveout-corrected stack of the input receiver functions.
    filtered_stack : ndarray, shape (nt,)
        Moveout-corrected stack of the rebuilt receiver functions.
    pws : ndarray, shape (nt,)
        Phase-weighted stack of the input and rebuilt gathers.
    params : dict
        Every parameter used, including the preset name and its sources.
    """

    t: np.ndarray
    qs: np.ndarray
    m0: np.ndarray | None
    model: np.ndarray
    mask: np.ndarray
    masked_model: np.ndarray
    rebuilt: np.ndarray
    stack: np.ndarray
    filtered_stack: np.ndarray
    pws: np.ndarray
    params: dict = field(default_factory=dict)


@dataclass
class RunResult:
    """Paths and records written by :func:`run`."""

    output_dir: str
    rf_path: str
    filtered_path: str
    figures: dict
    params_path: str
    rejected: list = field(default_factory=list)
    failures: list = field(default_factory=list)
    decon: DeconResult | None = None
    filtered: FilterResult | None = None
    radon_path: str = ""


def _preset(preset):
    if preset is None:
        return None
    if isinstance(preset, Preset):
        return preset
    if isinstance(preset, str):
        return get_preset(preset)
    raise TypeError("preset must be None, a Preset or a preset name")


def _open_value(preset, name, explicit, default):
    """Resolve one choice: explicit, else the preset, else the a0 default.

    A preset that does not know the study's value leaves the choice open; that
    raises instead of falling back to a default. A preset that records the step
    as "not used" falls back to the default.
    """
    if explicit is not None:
        return explicit
    if preset is not None:
        if preset.is_open(name):
            raise ValueError(
                f"preset {preset.name!r} leaves {name} open; pass {name}= explicitly"
            )
        value = getattr(preset, name)
        if value is not None:
            return value
    return default


def _preset_lam(preset, station):
    """The preset's penalty: one value, or the one chosen for ``station``."""
    table = preset.lam_by_station or {}
    if station is not None:
        if station not in table:
            raise ValueError(
                f"preset {preset.name!r} records no penalty for station "
                f"{station!r}; it has {sorted(table)}. Pass lam= explicitly"
            )
        return table[station]
    if preset.lam is None and table:
        grid = preset.lam_grid
        trial = f" from {len(grid)} values, {grid[0]} to {grid[-1]}" if grid else ""
        raise ValueError(
            f"preset {preset.name!r} leaves lam open: the study chose a penalty for "
            f"each station{trial}. Pass lam=, or station= one of {sorted(table)}"
        )
    return preset.lam


def _preset_params(preset):
    """The preset's values under their :data:`DEFAULTS` names, known ones only."""
    if preset is None:
        return {}
    out = {}
    if preset.model is not None:
        out.update(preset.model)
    for field_name, keys in _PRESET_KEYS.items():
        value = getattr(preset, field_name)
        if value is not None:
            out.update(zip(keys, value if len(keys) > 1 else (value,), strict=True))
    return out


def _require_closed(preset, user, fields):
    """Raise when ``preset`` leaves one of ``fields`` open and ``user`` is silent."""
    if preset is None:
        return
    for name in fields:
        keys = ("H", "Vp", "Vs", "target") if name == "model" else _PRESET_KEYS[name]
        if preset.is_open(name) and not all(key in user for key in keys):
            raise ValueError(
                f"preset {preset.name!r} leaves {name} open; give "
                f"{', '.join(keys)} in params"
            )


#: Preset fields and the :data:`DEFAULTS` or extra ``params`` keys they set.
_PRESET_KEYS = {
    "q_grid": ("qmin", "qmax", "nq"),
    "radon_band_hz": ("fmin", "fmax"),
    "mu": ("mu",),
    "maxiter": ("maxiter",),
    "t_window": ("filter_twin",),
    "detrend": ("detrend",),
    "rebuild_mode": ("rebuild_mode",),
    "seed": ("seed",),
    "snr_range": ("snr_range",),
    "bin_range": ("binmin", "binmax", "bindelta"),
}


def _model_arrays(model):
    """``(H, Vp, Vs, target)`` from a dict, a 3-sequence, or ``None``.

    ``H``, ``Vp`` and ``Vs`` must have the same length and ``target`` must name
    one of the interfaces; otherwise the error says so.
    """
    if model is None:
        H = np.asarray(DEFAULTS["H"], dtype=float)
        Vp = np.asarray(DEFAULTS["Vp"], dtype=float)
        Vs = np.asarray(DEFAULTS["Vs"], dtype=float)
        target = int(DEFAULTS["target"])
    elif isinstance(model, dict):
        H = np.asarray(model["H"], dtype=float)
        Vp = np.asarray(model["Vp"], dtype=float)
        Vs = np.asarray(model["Vs"], dtype=float)
        target = int(model.get("target", DEFAULTS["target"]))
    else:
        seq = list(model)
        if len(seq) == 4 and np.isscalar(seq[3]):
            H = np.asarray(seq[0], dtype=float)
            Vp = np.asarray(seq[1], dtype=float)
            Vs = np.asarray(seq[2], dtype=float)
            target = int(seq[3])
        elif len(seq) == 3:
            H = np.asarray(seq[0], dtype=float)
            Vp = np.asarray(seq[1], dtype=float)
            Vs = np.asarray(seq[2], dtype=float)
            target = int(DEFAULTS["target"])
        else:
            raise ValueError(
                "model must be a dict with H, Vp, Vs (and target) or a 3- or 4-sequence"
            )
    H, Vp, Vs = H.ravel(), Vp.ravel(), Vs.ravel()
    if not (H.size == Vp.size == Vs.size):
        raise ValueError(
            "H, Vp and Vs must have the same length; got "
            f"{H.size}, {Vp.size}, {Vs.size}"
        )
    if not 1 <= target <= H.size:
        raise ValueError(
            f"target {target} is not an interface of a {H.size}-layer model "
            "(1-based, counting from the top)"
        )
    return H, Vp, Vs, target


def _figure_model(crust):
    """The predicted-phase model for the RF figure, or ``None``.

    ``crust`` takes the same forms as ``model`` in
    :func:`crisprf.plot.gather_figure`: a dict with ``H``, ``Vp`` and ``Vs``
    (and an optional ``target``) or a 3- or 4-sequence. Its target defaults to
    the first interface, the Moho, which is the conversion the published
    gather panel predicts. Without a crust the figure draws no lines: there is
    no default earth model.
    """
    if crust is None:
        return None
    if isinstance(crust, str):
        crust = json.loads(crust)
    if isinstance(crust, dict):
        if not {"H", "Vp", "Vs"} <= set(crust):
            raise ValueError("crust needs H, Vp and Vs")
        model = {
            "H": list(crust["H"]),
            "Vp": list(crust["Vp"]),
            "Vs": list(crust["Vs"]),
            "target": int(crust.get("target", 1)),
        }
    else:
        seq = list(crust)
        if len(seq) == 4:
            target = int(seq[3])
        elif len(seq) == 3:
            target = 1
        else:
            raise ValueError(
                "crust must be a dict with H, Vp, Vs (and target) or a 3- or 4-sequence"
            )
        model = {
            "H": list(seq[0]),
            "Vp": list(seq[1]),
            "Vs": list(seq[2]),
            "target": target,
        }
    if not (len(model["H"]) == len(model["Vp"]) == len(model["Vs"])):
        raise ValueError("crust needs H, Vp and Vs of the same length")
    return model


def preprocess_events(source, *, preset=None, **kwargs):
    """SAC files, a Stream or an ``_allComp.mat`` file to a :class:`Gather`.

    ``source`` may be a folder or SAC file (read with :func:`read_sac`), an
    ObsPy ``Stream``, a list of Streams, an existing :class:`Gather`, or a lab
    ``_allComp.mat`` path (read with :func:`read_allcomp`).

    Returns
    -------
    Gather
        The kept events.
    list of dict
        Rejected events with their reasons (empty for a Gather or an
        ``_allComp`` file, which have already been through QC).
    """
    preset = _preset(preset)
    if isinstance(source, Gather):
        return source, []
    if isinstance(source, (str, Path)) and str(source).endswith(".mat"):
        return read_allcomp(source), []
    opts = {k: kwargs[k] for k in kwargs if k in DEFAULTS or k in _PREPROCESS_KEYS}
    if "before_p" not in opts:
        opts["before_p"] = DEFAULTS["before_p"]
    if "after_p" not in opts:
        opts["after_p"] = DEFAULTS["after_p"]
    return gather_from_stream(source, **opts)


_PREPROCESS_KEYS = (
    "include_noise",
    "nsewin",
    "timedur",
    "timeshift",
    "filt",
    "rotation",
    "baz_range",
    "dist_range",
    "snr_range",
    "pvel",
    "svel",
    "detrend",
    "resample_method",
)


def _decon_settings(
    preset, method=None, fcut=None, window=None, overlap=None, p=None, k=None,
    binmin=None, binmax=None, bindelta=None, binwidth=None,
):
    """Every deconvolution setting, resolved: caller, then preset, then default."""
    method = _open_value(preset, "decon", method, DEFAULTS["decon"])
    fcut = _open_value(preset, "band_hz", fcut, DEFAULTS["fcut"])
    if str(method).startswith("etmt"):
        window = _open_value(preset, "decon_window_s", window, None)
        overlap = _open_value(preset, "decon_overlap", overlap, DEFAULTS["overlap"])
    elif overlap is None:
        overlap = DEFAULTS["overlap"]
    if method == "mtc_p4_k3":
        # The method is named by its tapers, so they hold unless the caller
        # says otherwise; a preset or a default would silently turn it into mtc.
        p = 4.0 if p is None else p
        k = 3 if k is None else k
    p = _open_value(preset, "taper_nw", p, DEFAULTS["taper_nw"])
    k = _open_value(preset, "taper_k", k, DEFAULTS["taper_k"])
    bins = (binmin, binmax, bindelta)
    if any(value is None for value in bins):
        known = _open_value(preset, "bin_range", None,
                            (DEFAULTS["binmin"], DEFAULTS["binmax"], DEFAULTS["bindelta"]))
        bins = tuple(known[i] if v is None else v for i, v in enumerate(bins))
    binwidth = _open_value(preset, "bin_width_deg", binwidth, DEFAULTS["binwidth"])
    return {
        "method": method, "fcut": fcut, "window": window, "overlap": overlap,
        "taper_nw": p, "taper_k": k, "binmin": bins[0], "binmax": bins[1],
        "bindelta": bins[2], "binwidth": binwidth,
    }


def receiver_functions(
    gather: Gather,
    *,
    preset=None,
    method: str | None = None,
    fcut: float | None = None,
    window: float | None = None,
    overlap: float | None = None,
    p: float | None = None,
    k: int | None = None,
    binmin: float | None = None,
    binmax: float | None = None,
    bindelta: float | None = None,
    binwidth: float | None = None,
) -> DeconResult:
    """Binned receiver functions from a gather (``b1_runMTC``).

    Each setting is the caller's value, else the preset's, else the default. A
    setting the preset leaves open raises. An extended-time method needs
    ``window`` from the caller or ``preset.decon_window_s``. The method
    ``mtc_p4_k3`` keeps its own tapers unless ``p`` or ``k`` is given.
    """
    use = _decon_settings(
        _preset(preset), method=method, fcut=fcut, window=window, overlap=overlap,
        p=p, k=k, binmin=binmin, binmax=binmax, bindelta=bindelta, binwidth=binwidth,
    )
    table = make_bins(gather.distance, gather.slowness, use["binmin"], use["binmax"],
                      use["bindelta"], use["binwidth"])
    return deconvolve(
        *gather.decon_inputs(),
        method=use["method"],
        fcut=use["fcut"],
        p=use["taper_nw"],
        k=use["taper_k"],
        window=use["window"],
        overlap=use["overlap"],
        binedge=table.distance_edges,
        deltabin=use["binwidth"],
        dist=gather.distance,
        rayp=gather.slowness,
    )


def _cut(t, t_window):
    """Cut a time axis as ``b3_runCRISPRF`` does: first sample after each edge."""
    if t_window is None:
        return np.arange(t.size)
    lo, hi = float(t_window[0]), float(t_window[1])
    start = np.flatnonzero(t > lo)
    end = np.flatnonzero(t > hi)
    i0 = int(start[0]) if start.size else 0
    i1 = int(end[0]) if end.size else t.size - 1
    if i1 < i0:
        raise ValueError(f"t_window {t_window} holds no sample")
    return np.arange(i0, i1 + 1)


def filter_rf(
    d,
    t,
    rayp,
    model=None,
    *,
    preset=None,
    solver: str | None = None,
    qs=None,
    qmin: float | None = None,
    qmax: float | None = None,
    nq: int | None = None,
    fmin: float | None = None,
    fmax: float | None = None,
    mu: float | None = None,
    alpha: float | None = None,
    tstep: float | None = None,
    maxiter: int | None = None,
    lam: float | None = None,
    lam_frac: float | None = None,
    mask_band: tuple[float, float] | None = None,
    mask_amplitude: str | None = None,
    mask_time_range: tuple[float, float] | None = None,
    order: int = 2,
    rebuild_mode: str | None = None,
    t_window=_UNSET,
    detrend: bool | None = None,
    stack: bool = True,
    seed: int | None = None,
    station: str | None = None,
) -> FilterResult:
    """Sparse Radon filtering of receiver functions (``b3_runCRISPRF``).

    The steps are the reference's: cut the time window, detrend every trace,
    solve for the Radon model (SRTIS or SRTFISTA), build the diagonal mask,
    apply it, rebuild the receiver functions, and stack with and without the
    phase weighting. Every intermediate is returned.

    Parameters
    ----------
    d : ndarray, shape (nwaves, nt) or (nt, nwaves)
        Receiver functions, one trace per ray parameter. The notebook layout
        ``(nwaves, nt)`` is detected from ``t`` and transposed internally.
    t : ndarray, shape (nt,)
        Time axis, s.
    rayp : ndarray, shape (nwaves,)
        Ray parameter per trace, s/km.
    model : dict or sequence, optional
        Velocity model for the mask: ``{"H": ..., "Vp": ..., "Vs": ...,
        "target": ...}`` or ``(H, Vp, Vs[, target])``. Defaults to the
        preset's model, and without a preset to ``a0``'s.
    preset : Preset or str, optional
        Supplies every setting below that the caller does not give: the mask
        and its reference model, the curvature grid, the time window, the
        solver and its settings, the rebuild mode and the seed. A setting the
        preset leaves open raises unless given explicitly.
    solver : {"srtis", "srtfista"}, optional
        Overrides the preset.
    qs, qmin, qmax, nq
        Curvature grid. ``qs`` overrides the three bounds.
    fmin, fmax, mu, alpha, tstep, maxiter, order
        Solver parameters, defaulting to the preset and then to ``a0``.
    lam : float
        SRTFISTA penalty; required (from ``lam``, ``station`` or the preset).
    station : str, optional
        Use the penalty the preset records for this station, for example
        ``preset="mosaic", station="MY.KOM"``.
    lam_frac : float, optional
        SRTFISTA penalty as a fraction of the data,
        ``lam = lam_frac * max|A^T d|`` on the cut, detrended data and the
        solver's own grid, band and FFT length. Overrides a preset's ``lam``
        and cannot be given together with ``lam``. SRTIS is refused, not
        ignored. The resolved ``lam`` and the fraction are recorded in
        ``params``.
    mask_band, mask_amplitude, mask_time_range
        Passed to :func:`crisprf.mask.kdiag_mask`. With an amplitude test the
        sign is read from the model the solver returns for SRTFISTA, and from
        the starting least-squares model for SRTIS, which needs the mask inside
        its last iteration.
    rebuild_mode : {"as_run", "corrected"}
        Mode of :func:`crisprf.radon.forward_radon_freq` for the SRTFISTA
        rebuild; SRTIS uses the rebuild made by its own solver, as the
        notebook does.
    t_window : (float, float), optional
        Time cut made before the inversion. ``None`` keeps every sample, which
        is what the AU.KMBL notebook uses. Without this argument the preset's
        window is used, and without a preset every sample.
    detrend : bool, optional
        Detrend each trace before solving. Defaults to the preset's choice, and
        without a preset to ``True``.
    stack : bool
        Compute the stacks. Turning it off leaves them empty.
    seed : int, optional
        Seed for the SRTFISTA power iteration. Defaults to the preset's.

    Returns
    -------
    FilterResult
        See :class:`FilterResult`.
    """
    preset = _preset(preset)
    solver = _open_value(preset, "solver", solver, DEFAULTS["solver"])
    if solver not in _SOLVERS:
        raise ValueError(f"solver must be one of {_SOLVERS}, got {solver!r}")
    mask_band = _open_value(preset, "mask_band", mask_band, DEFAULTS["mask_band"])
    mask_amplitude = _open_value(preset, "mask_amplitude", mask_amplitude, None)
    mask_time_range = _open_value(preset, "mask_time_range", mask_time_range, None)
    if lam is not None and lam_frac is not None:
        raise ValueError(
            f"give either lam or lam_frac, not both (lam={lam!r}, "
            f"lam_frac={lam_frac!r})"
        )
    if solver == "srtis" and lam_frac is not None:
        raise ValueError(
            "lam_frac applies to SRTFISTA only; solver is 'srtis'. Use alpha= "
            "for SRTIS, or solver='srtfista'"
        )
    if station is not None and (preset is None or lam is not None or lam_frac is not None):
        raise ValueError("station= picks a preset's penalty; give a preset, and no lam")
    if solver == "srtfista" and lam is None and lam_frac is None and preset is not None:
        lam = _preset_lam(preset, station)
    if solver == "srtfista" and lam is None and lam_frac is None:
        raise ValueError(
            "SRTFISTA needs lam; pass lam= or lam_frac=, or use a preset that records lam"
        )
    rebuild_mode = _open_value(preset, "rebuild_mode", rebuild_mode, DEFAULTS["rebuild_mode"])
    if rebuild_mode not in ("as_run", "corrected"):
        raise ValueError("rebuild_mode must be 'as_run' or 'corrected'")
    H, Vp, Vs, target = _model_arrays(_open_value(preset, "model", model, None))
    if isinstance(t_window, _Unset):
        t_window = _open_value(preset, "t_window", None, None)
    detrend = bool(_open_value(preset, "detrend", detrend, True))
    if seed is None and preset is not None:
        seed = preset.seed

    t = np.asarray(t, dtype=float).ravel()
    d = np.asarray(d, dtype=float)
    if d.ndim != 2:
        raise ValueError("d must be 2-D")
    if d.shape[1] != t.size:
        if d.shape[0] == t.size:
            d = d.T
        else:
            raise ValueError(f"d {d.shape} does not match t of {t.size} samples")
    rayp = np.asarray(rayp, dtype=float).ravel()
    if rayp.size != d.shape[0]:
        raise ValueError(f"rayp has {rayp.size} values for {d.shape[0]} traces")
    if not np.all(np.isfinite(d)):
        raise ValueError("d contains NaN or inf; drop empty bins before filtering")

    idx = _cut(t, t_window)
    t_cut = t[idx]
    d_cut = d[:, idx].copy()
    if detrend:
        from .preprocess import detrend_traces

        d_cut = detrend_traces(d_cut.T).T

    if qs is None:
        if qmin is None or qmax is None or nq is None:
            grid = _open_value(preset, "q_grid", None,
                               (DEFAULTS["qmin"], DEFAULTS["qmax"], DEFAULTS["nq"]))
            qmin = grid[0] if qmin is None else qmin
            qmax = grid[1] if qmax is None else qmax
            nq = grid[2] if nq is None else nq
        qs = np.linspace(float(qmin), float(qmax), int(nq))
    else:
        qs = np.asarray(qs, dtype=float).ravel()

    band = None if preset is None else preset.radon_band_hz
    band = (DEFAULTS["fmin"], DEFAULTS["fmax"]) if band is None else band
    fmin = band[0] if fmin is None else fmin
    fmax = band[1] if fmax is None else fmax
    if mu is None:
        mu = DEFAULTS["mu"] if preset is None or preset.mu is None else preset.mu
    if maxiter is None and preset is not None:
        maxiter = preset.maxiter
    alpha = DEFAULTS["alpha"] if alpha is None else alpha
    tstep = DEFAULTS["tstep"] if tstep is None else tstep
    maxiter = DEFAULTS["maxiter"] if maxiter is None else maxiter

    # The sparse solvers threshold an absolute amplitude, so the input scale
    # matters. Report the Moho amplitude of the input (the peak of its mean
    # stack within 1.5 s of the predicted Ps) instead of rescaling the data.
    t_ps = travel_times_appx(Vp, Vs, H, rayp, 1, option=1)[0]
    t_ps_med = float(np.median(t_ps))
    moho_lo, moho_hi = t_ps_med - 1.5, t_ps_med + 1.5
    moho_win = (t_cut >= moho_lo) & (t_cut <= moho_hi)
    if np.any(moho_win):
        mean_stack = np.mean(d_cut, axis=0)
        input_moho_amplitude = float(np.max(np.abs(mean_stack[moho_win])))
    else:
        input_moho_amplitude = float("nan")
    if np.any(moho_win):
        print(
            "filter_rf: input Moho amplitude "
            f"{input_moho_amplitude:.4g} (max |mean stack| in "
            f"{moho_lo:.2f}-{moho_hi:.2f} s around the predicted Ps of the first "
            f"interface (Moho) at {t_ps_med:.2f} s); "
            "SRTIS/SRTFISTA thresholds are absolute, so this scale sets the result"
        )
    else:
        print(
            f"filter_rf: the inverted window starts at {t_cut[0]:.2f} s, after the "
            "first interface's Ps, so no Moho amplitude is reported; "
            "SRTIS/SRTFISTA thresholds are absolute, so the input scale sets the result"
        )

    nt = t_cut.size
    dtc = float(t_cut[1] - t_cut[0])

    def build_mask(source):
        return kdiag_mask(
            source, t_cut, qs, H, Vp, Vs, target,
            band=mask_band, time_range=mask_time_range, amplitude=mask_amplitude,
        )[0]

    signed = mask_amplitude in ("positive", "negative")
    if solver == "srtis":
        # SRTIS applies the mask inside its last iteration, before the sparse
        # model exists, so an amplitude test reads the starting model.
        if signed:
            source = starting_model(d_cut.T, dtc, rayp, qs, fmin, fmax, mu, order).T
        else:
            source = np.zeros((qs.size, nt))
        Kmask = build_mask(source)
        Kt = Kmask.T
        res = srtis(
            d_cut.T, dtc, rayp, qs,
            fmin=fmin, fmax=fmax, mu=mu, alpha=alpha, tstep=tstep,
            maxiter=maxiter, Kmask=Kt, order=order,
        )
        m0 = res.m0
        model_out = res.mk1
        rebuilt_nt = res.dfilt if res.dfilt is not None else forward_radon_freq(
            model_out * Kt, dtc, rayp, qs,
            order, fmin, fmax, mode=rebuild_mode,
        )
    else:
        if lam_frac is not None:
            lam = _lam_from_frac(
                d_cut.T, dtc, rayp, qs, fmin, fmax, lam_frac=lam_frac,
                order=order,
            )
        model_out = fista(
            d_cut.T, dtc, rayp, qs, fmin, fmax,
            float(lam), mu, maxiter, order=order, seed=seed,
        )
        # The sign test reads the sparse model, as the Mosaic study's script does.
        Kmask = build_mask(model_out.T)
        Kt = Kmask.T
        m0 = None
        rebuilt_nt = forward_radon_freq(
            model_out * Kt, dtc, rayp, qs,
            order, fmin, fmax, mode=rebuild_mode,
        )

    rebuilt = np.asarray(rebuilt_nt).T
    masked_model = model_out * Kt
    if stack:
        raw_stack, _ = migrate_and_stack_rf(d_cut, t_cut, rayp, H, Vp, Vs, target)
        filt_stack, _ = migrate_and_stack_rf(rebuilt, t_cut, rayp, H, Vp, Vs, target)
        pws, _, _ = mig_pws(d_cut, rebuilt, t_cut, rayp, H, Vp, Vs, target)
    else:
        raw_stack = np.zeros(nt)
        filt_stack = np.zeros(nt)
        pws = np.zeros(nt)

    params = {
        "preset": preset.name if preset is not None else None,
        "preset_sources": dict(preset.sources) if preset is not None else {},
        "solver": solver,
        "station": station,
        "lam": lam,
        "lam_frac": lam_frac,
        "qs": {"qmin": float(qs[0]), "qmax": float(qs[-1]), "nq": int(qs.size)},
        "fmin": fmin,
        "fmax": fmax,
        "mu": mu,
        "alpha": alpha,
        "tstep": tstep,
        "maxiter": maxiter,
        "order": order,
        "mask_band": list(mask_band),
        "mask_amplitude": mask_amplitude,
        "mask_time_range": list(mask_time_range) if mask_time_range is not None else None,
        "model": {"H": H.tolist(), "Vp": Vp.tolist(), "Vs": Vs.tolist(), "target": target},
        "rebuild_mode": rebuild_mode,
        "t_window": list(t_window) if t_window is not None else None,
        "detrend": detrend,
        "seed": seed,
        "input_moho_amplitude": input_moho_amplitude,
        "input_moho_window": [moho_lo, moho_hi],
    }
    return FilterResult(
        t=t_cut,
        qs=qs,
        m0=m0,
        model=model_out,
        mask=Kmask,
        masked_model=masked_model,
        rebuilt=rebuilt,
        stack=raw_stack,
        filtered_stack=filt_stack,
        pws=pws,
        params=params,
    )


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _jsonable(getattr(value, f.name)) for f in fields(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)                       # times, paths and the like


def _load_config(config):
    if isinstance(config, dict):
        return dict(config)
    path = Path(config)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "YAML configs need PyYAML; install the 'yaml' extra or use a .json config"
            ) from exc
        return yaml.safe_load(text)
    return json.loads(text)


def _source_gather(cfg, params, user):
    source = cfg.get("source", {}) or {}
    for key in ("sac_dir", "gather_file", "rf_file", "public"):
        if key in cfg and key not in source:
            source[key] = cfg[key]
    # Explicit params win, then a legacy key of ``source``, then the default.
    pre = {k: source[k] for k in _PREPROCESS_KEYS if k in source}
    for key in _PREPROCESS_DEFAULTS:
        if key in user:
            pre[key] = user[key]
        elif key in source:
            pre[key] = source[key]
        else:
            pre[key] = params[key]
    if "sac_dir" in source:
        return "gather", gather_from_stream(read_sac(source["sac_dir"]), **pre)
    if "gather_file" in source:
        return "gather", (read_allcomp(source["gather_file"]), [])
    if "rf_file" in source:
        return "rf", load_rf(source["rf_file"])
    if "public" in source:
        from .fetch import (
            fetch_events,
            fetch_station,
            fetch_station_events,
            open_client,
        )

        pub = source["public"]
        wave_client = open_client(pub.get("wave_service", "EARTHSCOPE"))
        event_client = open_client(pub.get("event_service", "USGS"))
        station = fetch_station(
            wave_client, pub["network"], pub["station"], channel=pub.get("channel", "BHZ")
        )
        events = fetch_events(
            event_client,
            station,
            pub["starttime"],
            pub["endtime"],
            minmagnitude=pub.get("minmagnitude", 5.0),
            maxmagnitude=pub.get("maxmagnitude", 9.0),
            minradius=pub.get("minradius", 30.0),
            maxradius=pub.get("maxradius", 90.0),
        )
        if pub.get("max_events") is not None:
            events = events[: int(pub["max_events"])]
        records, failures = fetch_station_events(
            wave_client, station, events, pub["cache_dir"],
            arrival_rule=pub.get("arrival_rule", "second"),
            before_s=pub.get("before_s", 120.0),
            after_s=pub.get("after_s", 300.0),
        )
        streams = [r["stream"] for r in records]
        if not streams:
            reasons = sorted({str(f["reason"]) for f in failures})
            raise RuntimeError(
                "no public waveforms were fetched: " + ("; ".join(reasons) or "no events found")
            )
        gather, rejected = gather_from_stream(streams, **pre)
        return "gather", (gather, rejected, failures)
    raise ValueError(
        "config needs one of source.sac_dir, source.gather_file, source.rf_file, source.public"
    )


def _model_from_params(user, params):
    """The mask model from ``params``, validated, as a filter_rf ``model`` dict.

    ``H``, ``Vp`` and ``Vs`` must be given together, because a mask built from
    a user thickness with default velocities is not a model anyone chose. The
    three must have equal length and ``target`` must name one of them.
    """
    given = [key for key in ("H", "Vp", "Vs") if key in user]
    if given and len(given) != 3:
        missing = [key for key in ("H", "Vp", "Vs") if key not in user]
        raise ValueError(
            f"params must give H, Vp and Vs together; missing {missing}"
        )
    H = np.asarray(params["H"], dtype=float).ravel()
    Vp = np.asarray(params["Vp"], dtype=float).ravel()
    Vs = np.asarray(params["Vs"], dtype=float).ravel()
    if not (H.size == Vp.size == Vs.size):
        raise ValueError(
            "H, Vp and Vs must have the same length; got "
            f"{H.size}, {Vp.size}, {Vs.size}"
        )
    target = int(params["target"])
    if target != H.size - 1:
        raise ValueError(
            f"target {target} is not the deepest interface of a {H.size}-layer model, "
            f"which is {H.size - 1} (1-based, counting from the top)"
        )
    return {"H": H.tolist(), "Vp": Vp.tolist(), "Vs": Vs.tolist(), "target": target}


def run(config, crust=None) -> RunResult:
    """Run the whole chain from a configuration.

    ``config`` is a dict or a YAML/JSON file. Keys:

    ``preset``
        Optional preset name (``"gji2023"``, ``"mosaic"``, ...).
    ``source``
        One of ``sac_dir`` (folder of SAC files), ``gather_file`` (lab
        ``_allComp.mat``), ``rf_file`` (lab ``_RF.mat``) or ``public`` (a dict
        with ``network``, ``station``, ``starttime``, ``endtime``,
        ``cache_dir``, and optional magnitude and distance bounds).
    ``params``
        Overrides of :data:`DEFAULTS` for the preprocessing, deconvolution and
        filter stages, plus ``lam``, ``lam_frac``, ``decon_window``,
        ``decon_method``, ``filter_solver``, ``detrend`` and ``seed``. An
        unknown key raises instead of being ignored. ``H``, ``Vp``, ``Vs`` and
        ``target`` set the mask model; give ``H``, ``Vp`` and ``Vs`` together and
        with equal length. The order is ``params``, then the preset, then
        :data:`DEFAULTS`; a setting the preset leaves open raises. ``station``
        picks the penalty the preset records for that station.
    ``crust``
        Optional velocity model for the predicted-phase lines in the
        receiver-function figure, in the form ``{"H": [...], "Vp": [...],
        "Vs": [...], "target": ...}`` or ``(H, Vp, Vs[, target])``; ``target``
        defaults to 1, the Moho. Without it the figure draws no predicted
        lines. The command line overrides it with ``--crust``.
    ``output_dir``
        Folder for the outputs; created if missing.
    ``name``
        Prefix for the output files; ``"station"`` by default.

    The ``crust`` argument overrides the config key; a JSON string is accepted,
    so the command line can pass one.

    Writes ``<name>_RF.mat`` (receiver functions), ``<name>_RF_filtered.mat``
    (filtered receiver functions), ``<name>_radon.npz`` (the Radon model,
    ``m0``, the mask, ``tau``, ``q`` and the raw, filtered and phase-weighted
    stacks), ``<name>_params.json`` (every parameter, the preset sources and
    the rejected events) and the figures ``<name>_waveforms.png``,
    ``<name>_rf.png``, ``<name>_radon.png`` and ``<name>_stack.png``. Returns
    the paths in a :class:`RunResult`.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)

    cfg = _load_config(config)
    preset = _preset(cfg.get("preset"))
    user = dict(cfg.get("params", {}) or {})
    unknown = sorted(
        key for key in user
        if key not in DEFAULTS and key not in _EXTRA_PARAM_KEYS
    )
    if unknown:
        valid = sorted(DEFAULTS) + list(_EXTRA_PARAM_KEYS)
        raise ValueError(
            f"unknown parameter key(s) {unknown} in params; valid keys: {valid}"
        )
    _require_closed(
        preset, user,
        ("model", "q_grid", "t_window", "detrend", "rebuild_mode"),
    )
    params = dict(DEFAULTS, detrend=True, seed=None)
    params.update(_preset_params(preset))
    params.update(user)
    model = _model_from_params(user, params)
    params.update({key: model[key] for key in ("H", "Vp", "Vs", "target")})
    out = Path(cfg.get("output_dir", "crisprf_out"))
    out.mkdir(parents=True, exist_ok=True)
    name = str(cfg.get("name", "station"))
    figure_model = _figure_model(crust if crust is not None else cfg.get("crust"))

    if "rf_file" not in cfg and "rf_file" not in (cfg.get("source") or {}):
        _require_closed(preset, user, ("snr_range", "bin_range"))
    kind, loaded = _source_gather(cfg, params, user)
    decon_record = None
    rejected = []
    failures = []
    gather = None
    if kind == "rf":
        decon = loaded
    else:
        if len(loaded) == 3:
            gather, rejected, failures = loaded
        else:
            gather, rejected = loaded
        decon = receiver_functions(
            gather,
            preset=preset,
            method=user.get("decon_method", user.get("decon")),
            fcut=user.get("fcut"),
            window=user.get("decon_window"),
            overlap=user.get("overlap"),
            p=user.get("taper_nw"),
            k=user.get("taper_k"),
            binmin=params["binmin"],
            binmax=params["binmax"],
            bindelta=params["bindelta"],
            binwidth=user.get("binwidth"),
        )
        decon_record = _decon_settings(
            preset,
            method=user.get("decon_method", user.get("decon")),
            fcut=user.get("fcut"), window=user.get("decon_window"),
            overlap=user.get("overlap"), p=user.get("taper_nw"),
            k=user.get("taper_k"), binmin=params["binmin"],
            binmax=params["binmax"], bindelta=params["bindelta"],
            binwidth=user.get("binwidth"),
        )

    rf_path = out / f"{name}_RF.mat"
    save_rf(rf_path, decon, meta={"name": name, "preset": preset.name if preset else None})

    finite = np.all(np.isfinite(decon.rad_rf), axis=0)
    if not np.any(finite):
        raise RuntimeError("every receiver-function bin is empty; nothing to filter")
    n_dropped = int(np.count_nonzero(~finite))
    filtered = filter_rf(
        decon.rad_rf[:, finite].T,
        decon.time,
        decon.bin[finite, 1],
        model=model,
        preset=preset,
        solver=user.get("filter_solver", user.get("solver")),
        qmin=params["qmin"],
        qmax=params["qmax"],
        nq=params["nq"],
        fmin=params["fmin"],
        fmax=params["fmax"],
        mu=params["mu"],
        alpha=params["alpha"],
        tstep=params["tstep"],
        maxiter=params["maxiter"],
        lam=user.get("lam"),
        lam_frac=user.get("lam_frac"),
        mask_band=user.get("mask_band"),
        mask_amplitude=user.get("mask_amplitude"),
        mask_time_range=user.get("mask_time_range"),
        order=params["order"],
        rebuild_mode=params["rebuild_mode"],
        t_window=params["filter_twin"],
        detrend=params["detrend"],
        seed=params["seed"],
        station=user.get("station"),
    )

    filtered_decon = DeconResult(
        time=filtered.t,
        rad_rf=filtered.rebuilt.T,
        trans_rf=np.zeros_like(filtered.rebuilt.T),
        var_r=np.zeros_like(filtered.rebuilt.T),
        var_t=np.zeros_like(filtered.rebuilt.T),
        bin=decon.bin[finite],
        domain="time",
    )
    filtered_path = out / f"{name}_RF_filtered.mat"
    save_rf(
        filtered_path,
        filtered_decon,
        meta={"name": name, "preset": preset.name if preset else None},
    )

    radon_path = out / f"{name}_radon.npz"
    np.savez(
        radon_path,
        model=filtered.model,
        m0=filtered.m0 if filtered.m0 is not None else np.array([], dtype=float),
        mask=filtered.mask,
        tau=filtered.t,
        q=filtered.qs,
        stack=filtered.stack,
        filtered_stack=filtered.filtered_stack,
        pws=filtered.pws,
    )

    figures = {}
    import matplotlib.pyplot as plt

    from . import plot

    if gather is not None:
        fig, _ = plot.waveform_section(
            gather.time, gather.distance, [gather.Z, gather.R, gather.T],
            ptime=gather.ptime, title=f"{name} waveforms",
        )
        figures["waveforms"] = str(out / f"{name}_waveforms.png")
        fig.savefig(figures["waveforms"], dpi=120)
        plt.close(fig)

    # The predicted lines need a crust from the user; without one the figure
    # draws the gather and stack only (there is no default earth model).
    fig, _ = plot.gather_figure(
        decon.time, decon.bin[:, 1], decon.rad_rf.T,
        model=figure_model, distance=decon.bin[:, 0],
        t_window=params["twin"], title=f"{name} receiver functions",
    )
    figures["rf"] = str(out / f"{name}_rf.png")
    fig.savefig(figures["rf"], dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    plot.radon_image(filtered.t, filtered.qs, filtered.model, ax=axes[0], mask=filtered.mask.T,
                     t_window=params["twin"], q_window=params["qwin"],
                     title=f"{filtered.params['solver'].upper()} model")
    plot.radon_image(
        filtered.t, filtered.qs, filtered.masked_model, ax=axes[1],
        mask=filtered.mask.T, t_window=params["twin"], q_window=params["qwin"],
        title="masked model",
    )
    figures["radon"] = str(out / f"{name}_radon.png")
    fig.savefig(figures["radon"], dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(6.5, 5.6), constrained_layout=True)
    plot.stack_panel(filtered.t, filtered.filtered_stack, ax=axes[0], t_window=params["twin"],
                     xlabel="Intercept time (s)", title="Moveout-corrected stack")
    plot.stack_panel(filtered.t, filtered.pws, ax=axes[1], t_window=params["twin"],
                     xlabel="Intercept time (s)",
                     title="Moveout-corrected, phase-weighted stack")
    figures["stack"] = str(out / f"{name}_stack.png")
    fig.savefig(figures["stack"], dpi=120)
    plt.close(fig)

    record = {
        "name": name,
        "source_kind": kind,
        "preset": preset.name if preset is not None else None,
        "preset_paper": preset.paper if preset is not None else None,
        "preset_sources": dict(preset.sources) if preset is not None else {},
        "source": {k: v for k, v in (cfg.get("source", {}) or {}).items() if k != "public"},
        "defaults": _jsonable(params),
        "deconvolution": _jsonable(decon_record),
        "filter": _jsonable(filtered.params),
        "figure": {"crust": _jsonable(figure_model)},
        "rejected": _jsonable(rejected),
        "empty_bins_dropped": n_dropped,
        "failures": _jsonable(failures),
        "outputs": {
            "rf": str(rf_path),
            "filtered": str(filtered_path),
            "radon": str(radon_path),
            "figures": figures,
        },
    }
    params_path = out / f"{name}_params.json"
    params_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    return RunResult(
        output_dir=str(out),
        rf_path=str(rf_path),
        filtered_path=str(filtered_path),
        figures=figures,
        params_path=str(params_path),
        rejected=rejected,
        failures=failures,
        decon=decon,
        filtered=filtered,
        radon_path=str(radon_path),
    )
