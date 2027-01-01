"""Read and write the lab ``_RF.mat`` receiver-function files.

The MATLAB workflow saves one file per station in ``b1_runMTC.m``::

    save(MTCfile, 'time', 'bin', 'radRF', 'transRF', 'varR', 'varT')

``time`` is ``1 x nt``, ``bin`` is ``nbins x 2`` (distance in degrees, ray
parameter in s/km), and ``radRF``/``transRF`` are ``nt x nbins``. ``varR`` and
``varT`` keep one variance per single trace, ``nt x nwaves``, so they are not
the same width as the stacked receiver functions.

:func:`save_rf` writes that layout with ``scipy.io.savemat`` (MATLAB v5), which
the MATLAB reference and the notebooks can both read. :func:`load_rf` returns a
:class:`crisprf.decon.DeconResult`; files that hold only ``time``, ``radRF`` and
``bin`` (the station gathers in ``examples/data``) load with zero
transverse and variance arrays.
"""

from __future__ import annotations

import numpy as np
import scipy.io as sio

from .decon import DeconResult

__all__ = ["load_rf", "save_rf"]

_FIELDS = ("time", "bin", "radRF", "transRF", "varR", "varT")


def save_rf(path, result: DeconResult, meta: dict | None = None) -> None:
    """Write ``result`` in the lab ``_RF.mat`` layout.

    Parameters
    ----------
    path : str or path-like
        Output ``.mat`` file.
    result : DeconResult
        A stacked result (``domain="time"``). A frequency-domain single-event
        result has no ``bin`` and cannot be written in this layout.
    meta : dict, optional
        Scalar metadata (for example the station, method and parameters).
        Values must be numbers or short strings; they are stored beside the six
        standard fields.

    Raises
    ------
    ValueError
        If ``result`` has no bin table or its arrays are not 2-D.
    """
    if result.bin is None:
        raise ValueError("save_rf needs a stacked result with a bin table")
    time = np.asarray(result.time, dtype=float).reshape(1, -1)
    binvals = np.asarray(result.bin, dtype=float)
    rad = np.asarray(result.rad_rf, dtype=float)
    trans = np.asarray(result.trans_rf, dtype=float)
    var_r = np.asarray(result.var_r, dtype=float)
    var_t = np.asarray(result.var_t, dtype=float)
    if rad.ndim != 2 or trans.ndim != 2 or binvals.ndim != 2:
        raise ValueError("rad_rf, trans_rf and bin must be 2-D")
    payload = {
        "time": time,
        "bin": binvals,
        "radRF": rad,
        "transRF": trans,
        "varR": var_r,
        "varT": var_t,
    }
    if meta:
        clean = {str(k): v for k, v in meta.items() if v is not None}
        if clean:
            payload["meta"] = clean
    sio.savemat(str(path), payload)


def load_rf(path) -> DeconResult:
    """Read a lab ``_RF.mat`` file into a :class:`DeconResult`.

    Missing ``transRF``, ``varR`` or ``varT`` (as in the station gathers of
    ``examples/data``) become zeros with the shape of ``radRF``; ``time`` is flattened
    to ``(nt,)``. The result is marked ``domain="time"``.
    """
    d = sio.loadmat(str(path))
    if "time" not in d or "radRF" not in d or "bin" not in d:
        raise ValueError(f"{path} is not a lab _RF.mat file: needs time, radRF and bin")
    time = np.asarray(d["time"], dtype=float).ravel()
    rad = np.asarray(d["radRF"], dtype=float)
    if rad.shape[0] != time.size and rad.shape[1] == time.size:
        rad = rad.T
    binvals = np.asarray(d["bin"], dtype=float)
    trans = np.asarray(d["transRF"], dtype=float) if "transRF" in d else np.zeros_like(rad)
    var_r = np.asarray(d["varR"], dtype=float) if "varR" in d else np.zeros_like(rad)
    var_t = np.asarray(d["varT"], dtype=float) if "varT" in d else np.zeros_like(rad)
    if trans.shape != rad.shape:
        trans = np.zeros_like(rad)
    if var_r.ndim == 1:
        var_r = var_r.reshape(1, -1)
    if var_t.ndim == 1:
        var_t = var_t.reshape(1, -1)
    return DeconResult(
        time=time,
        rad_rf=rad,
        trans_rf=trans,
        var_r=var_r,
        var_t=var_t,
        bin=binvals,
        domain="time",
    )
