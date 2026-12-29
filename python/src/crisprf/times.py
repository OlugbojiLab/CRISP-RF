"""Moveout curves, travel times and the time-to-depth conversion.

MATLAB references: ``get_q_t.m`` and ``travelTimesAppx.m`` (lab code, translated);
``calculateArrivalTimes.m`` and ``raypToEpiDist.m`` (third-party wrappers, replaced
by ObsPy and by a pure table interpolation); the time-to-depth conversion is
inline in the depth-panel analysis script (no standalone MATLAB function).

Units
-----
``q`` is in s/(s/km)^2, ``tau`` in s, ``p`` in s/km, depths in km, velocities in
km/s. ``q`` and ``tau`` are returned as ``(nInterface, 3)`` matrices with columns
``[Ps, PpPs, PpSs]``, as in the MATLAB.

No function here carries a hard-coded time axis. The MATLAB ``lambdaScan`` does
(``t = 6.025 + (0:nt-1)*dt``), which is wrong for a station whose axis starts
elsewhere; the Python callers pass ``t0`` and ``dt``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

__all__ = [
    "DepthConversion",
    "calculate_arrival_times",
    "depth_conversion",
    "get_q_t",
    "rayp_to_epi_dist",
    "travel_times_appx",
]


def travel_times_appx(Vp, Vs, H, rayP, Hi: int, option: int = 1):
    """Travel times of ``Ps``, ``PpPs`` and ``PpSs`` from interface ``Hi``.

    Parameters
    ----------
    Vp, Vs, H : sequence
        Velocities (km/s) and layer thickness (km); the last ``H`` is 0 for the
        half-space. Interfaces are counted from the top, the first interface
        being the bottom of layer 1.
    rayP : array_like
        Ray parameters, s/km.
    Hi : int
        Interface index counting from the top, **1-based** as in the MATLAB.
    option : {1, 2}, optional
        1 is the Shi et al. (2020) parabolic approximation, 2 the exact Zhu &
        Kanamori (2000) solution. Default 1.

    Returns
    -------
    tPs, tPps, tPss : ndarray
        Travel times at each ray parameter, s.
    """
    Vp = np.asarray(Vp, dtype=float)
    Vs = np.asarray(Vs, dtype=float)
    H = np.asarray(H, dtype=float)
    rayP = np.atleast_1d(np.asarray(rayP, dtype=float))

    n_layers = H.size - 1
    if not 1 <= Hi <= n_layers:
        raise ValueError(
            f"Hi={Hi} is outside 1..{n_layers}; the model has {n_layers} interface(s) "
            "(H has one entry per layer plus the half-space)"
        )

    if option == 1:
        tPs0 = np.cumsum(H * (1.0 / Vs - 1.0 / Vp))
        tPps0 = np.cumsum(H * (1.0 / Vs + 1.0 / Vp))
        tPss0 = np.cumsum(2.0 * H / Vs)
        a_ps = 0.5 * np.cumsum(H * (Vp - Vs))
        a_pps = 0.5 * np.cumsum(H * (Vs + Vp))
        a_pss = np.cumsum(H * Vs)
        p2 = rayP**2
        tPs_all = tPs0[None, :] + p2[:, None] * a_ps[None, :]
        tPps_all = tPps0[None, :] - p2[:, None] * a_pps[None, :]
        tPss_all = tPss0[None, :] - p2[:, None] * a_pss[None, :]
    elif option == 2:
        tPs_all = np.empty((rayP.size, H.size))
        tPps_all = np.empty((rayP.size, H.size))
        tPss_all = np.empty((rayP.size, H.size))
        for i, p in enumerate(rayP):
            eta_s = np.sqrt(1.0 / Vs**2 - p**2)
            eta_p = np.sqrt(1.0 / Vp**2 - p**2)
            tPs_all[i] = np.cumsum(H * (eta_s - eta_p))
            tPps_all[i] = np.cumsum(H * (eta_s + eta_p))
            tPss_all[i] = np.cumsum(2.0 * H * eta_s)
    else:
        raise ValueError(f"option must be 1 or 2, not {option!r}")

    return tPs_all[:, Hi - 1], tPps_all[:, Hi - 1], tPss_all[:, Hi - 1]


def get_q_t(H, Vp, Vs):
    """Moveout curvature ``q`` and intercept time ``tau`` per interface.

    ``q`` is the leading coefficient of a degree-2 fit of ``t(p) - t(0)`` against
    ``p`` over ``p = 0 .. 0.08`` s/km (Shi approximation), and ``tau`` is the
    ``p = 0`` travel time.

    Parameters
    ----------
    H, Vp, Vs : sequence
        Layer thickness (km) and velocities (km/s); the last ``H`` is 0.

    Returns
    -------
    q : ndarray, shape (nInterface, 3)
        Curvature in s/(s/km)^2, columns ``[Ps, PpPs, PpSs]``.
    tau : ndarray, shape (nInterface, 3)
        Intercept time in s.
    """
    Vp = np.asarray(Vp, dtype=float)
    Vs = np.asarray(Vs, dtype=float)
    H = np.asarray(H, dtype=float)
    rayP = np.linspace(0.0, 0.08, 9)

    n_layers = H.size - 1
    q = np.zeros((n_layers, 3))
    tau = np.zeros((n_layers, 3))
    for i in range(1, n_layers + 1):
        tPs, tPps, tPss = travel_times_appx(Vp, Vs, H, rayP, i, 1)
        for j, t in enumerate((tPs, tPps, tPss)):
            q[i - 1, j] = np.polyfit(rayP, t - t[0], 2)[0]
            tau[i - 1, j] = t[0]
    return q, tau


@lru_cache(maxsize=8)
def _taup_model(model_name: str):
    """Load and cache an ObsPy TauP model (imported lazily)."""
    from obspy.taup import TauPyModel

    return TauPyModel(model=model_name)


def calculate_arrival_times(
    phase_names, distances, event_depth: float, model_name: str, relative: bool = True
):
    """Absolute travel times of named phases, and delays relative to the first.

    Replaces the MATLAB ``calculateArrivalTimes``/``Matlab_TauP`` pair (Java
    TauP) with ``obspy.taup``. As in the MATLAB, the first phase is the
    reference: its column is set to zero and every later column is
    ``t(phase) - t(first)``.

    Parameters
    ----------
    phase_names : sequence of str
        TauP phase names, e.g. ``["P", "S"]``. The first is the reference.
    distances : array_like
        Epicentral distances in degrees.
    event_depth : float
        Source depth in km.
    model_name : str
        TauP model name, e.g. ``"ak135"`` or ``"prem"``.
    relative : bool, optional
        ``True`` (default) reproduces the MATLAB: the first phase's column is set
        to zero and the others are delays relative to it. ``False`` returns the
        absolute travel times, which is what the published-table check uses.

    Returns
    -------
    ndarray, shape (len(distances), len(phase_names))
        Column 0 is zero; the others are delays in s.
    """
    distances = np.atleast_1d(np.asarray(distances, dtype=float))
    phase_names = list(phase_names)
    if not phase_names:
        raise ValueError("phase_names must not be empty")

    model = _taup_model(model_name)
    t = np.zeros((distances.size, len(phase_names)))
    for j, phase in enumerate(phase_names):
        for i, dist in enumerate(distances):
            arrivals = model.get_travel_times(
                source_depth_in_km=event_depth,
                distance_in_degree=float(dist),
                phase_list=[phase],
            )
            if not arrivals:
                raise ValueError(
                    f"no {phase!r} arrival at {dist} deg for depth {event_depth} km "
                    f"in {model_name}"
                )
            t[i, j] = arrivals[0].time

    if relative:
        for j in range(1, len(phase_names)):
            t[:, j] = t[:, j] - t[:, 0]
        t[:, 0] = 0.0
    return t


def rayp_to_epi_dist(value, direction: bool, data):
    """Convert between ray parameter and epicentral distance by nearest lookup.

    Replaces the MATLAB ``raypToEpiDist``, which loads a fixed station table from
    a lab path. Here the table is an argument, so the function carries no host
    path and can be tested with a known table. Duplicates are removed on the
    axis being interpolated, keeping the first occurrence, as MATLAB ``unique``
    does.

    Parameters
    ----------
    value : float or array_like
        The value to convert.
    direction : bool
        ``True`` converts epicentral distance to ray parameter; ``False`` the
        reverse.
    data : array_like, shape (n, 2)
        Table with column 0 the epicentral distance (degrees) and column 1 the
        ray parameter (s/km).

    Returns
    -------
    epi_dist, ray_p : ndarray
        The input value on one side and the nearest-neighbour lookup on the
        other. ``epi_dist`` is ``value`` when ``direction`` is True.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError("data must be an (n, 2) array of [epiDist, rayP]")
    value = np.atleast_1d(np.asarray(value, dtype=float))

    if direction:
        x, y = data[:, 0], data[:, 1]
    else:
        x, y = data[:, 1], data[:, 0]
    xu, idx = np.unique(x, return_index=True)
    yu = y[idx]

    j = np.searchsorted(xu, value)
    j = np.clip(j, 1, xu.size - 1)
    left = xu[j - 1]
    right = xu[j]
    nearest = np.where(np.abs(value - left) <= np.abs(right - value), left, right)
    out = yu[np.searchsorted(xu, nearest)]

    if direction:
        return value, out
    return out, value


@dataclass(frozen=True)
class DepthConversion:
    """Linear time-to-depth conversion below a crust of thickness ``h_crust``.

    ``depth(t) = h_crust + (t - t_moho) / rate`` and its inverse, with
    ``rate = eta(Vs_mantle) - eta(Vp_mantle)`` and
    ``eta(v) = sqrt(1/v^2 - <p^2>)``.
    """

    p2: float
    h_crust: float
    t_moho: float
    rate: float

    def depth(self, t):
        """Depth (km) for Ps delay time(s) ``t`` (s)."""
        return self.h_crust + (np.asarray(t, dtype=float) - self.t_moho) / self.rate

    def time(self, z):
        """Ps delay time (s) for depth(s) ``z`` (km)."""
        return self.t_moho + (np.asarray(z, dtype=float) - self.h_crust) * self.rate


def depth_conversion(ray_p, h_crust: float, vp, vs) -> DepthConversion:
    """Build the inline time-to-depth conversion used by the depth panels.

    Parameters
    ----------
    ray_p : array_like
        Ray parameters of the gather, s/km; ``<p^2>`` is their mean square.
    h_crust : float
        Crustal thickness, km.
    vp, vs : sequence of two floats
        ``[crust, mantle]`` velocities in km/s.

    Returns
    -------
    DepthConversion
    """
    p2 = float(np.mean(np.asarray(ray_p, dtype=float) ** 2))
    vp = np.asarray(vp, dtype=float)
    vs = np.asarray(vs, dtype=float)
    if vp.size != 2 or vs.size != 2:
        raise ValueError("vp and vs must each hold [crust, mantle]")

    def eta(v):
        return np.sqrt(1.0 / v**2 - p2)

    t_moho = h_crust * (eta(vs[0]) - eta(vp[0]))
    rate = eta(vs[1]) - eta(vp[1])
    return DepthConversion(p2=p2, h_crust=h_crust, t_moho=t_moho, rate=rate)
