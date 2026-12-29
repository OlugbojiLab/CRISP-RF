"""Distance and slowness bins used by the receiver-function stacking.

The stacking bins by epicentral distance and carry the ray parameter at each bin
edge. ``MTCRF_ET.m`` builds

- ``binedge = binmin : bindelta : binmax`` and ``nbins = len(binedge) - 1``;
- ``xbin = binedge[0:nbins]`` (the left edges) and
  ``ybin = interp1(unique(dist), slowness_at_unique_dist, xbin, 'linear', 'extrap')``,
  so the slowness "edges" are interpolated, not a separate grid.

The event count per bin uses the stacking window of ``stackwithovlpRFs.m``:
bin ``i`` (0-based) keeps events with distance in
``[binedge[i+1] - deltabin/2, binedge[i+1] + deltabin/2]``, that is the right
edge is the centre. Stacking itself lives in the deconvolution task; this
module only reports edges and counts.

Units: distance in epicentral degrees, slowness in s/km, ``bindelta`` and
``binwidth`` in degrees.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "BinTable",
    "distance_edges",
    "bin_counts",
    "slowness_at_edges",
    "make_bins",
]


def distance_edges(binmin: float, binmax: float, bindelta: float) -> np.ndarray:
    """Bin edges ``binmin : bindelta : binmax`` inclusive of ``binmax``.

    MATLAB ``a:b:c`` includes ``c`` when ``(c-a)/b`` is an integer. Raises
    ``ValueError`` when ``bindelta <= 0`` or ``binmax < binmin``.
    """
    if bindelta <= 0:
        raise ValueError("bindelta must be positive")
    if binmax < binmin:
        raise ValueError("binmax must be >= binmin")
    n = int(np.floor((binmax - binmin) / bindelta + 1e-9))
    return binmin + bindelta * np.arange(n + 1, dtype=float)


def bin_counts(distance: np.ndarray, edges: np.ndarray, binwidth: float) -> np.ndarray:
    """Number of events in each bin's stacking window.

    Bin ``i`` is centred on ``edges[i+1]`` with half-width ``binwidth/2``, the
    convention of ``stackwithovlpRFs.m``.
    """
    distance = np.asarray(distance, dtype=float).ravel()
    edges = np.asarray(edges, dtype=float).ravel()
    half = 0.5 * float(binwidth)
    counts = np.zeros(edges.size - 1, dtype=int)
    for i in range(edges.size - 1):
        centre = edges[i + 1]
        counts[i] = int(np.count_nonzero((distance >= centre - half) & (distance <= centre + half)))
    return counts


def slowness_at_edges(
    distance: np.ndarray, slowness: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """Slowness interpolated to the left edges, as ``MTCRF_ET`` does.

    Duplicate distances are collapsed to their first slowness (MATLAB
    ``unique``), then a linear interpolation with end extrapolation is taken
    at ``edges[:-1]``.
    """
    distance = np.asarray(distance, dtype=float).ravel()
    slowness = np.asarray(slowness, dtype=float).ravel()
    edges = np.asarray(edges, dtype=float).ravel()
    if distance.size != slowness.size:
        raise ValueError("distance and slowness must have the same length")
    order = np.argsort(distance, kind="stable")
    d_sorted = distance[order]
    s_sorted = slowness[order]
    _, first = np.unique(d_sorted, return_index=True)
    xu = d_sorted[first]
    yu = s_sorted[first]
    x = edges[:-1]
    if xu.size == 1:
        return np.full(x.size, yu[0])
    out = np.interp(x, xu, yu)
    # MATLAB 'extrap' extends the end slopes; np.interp clamps.
    low = x < xu[0]
    high = x > xu[-1]
    if low.any():
        slope = (yu[1] - yu[0]) / (xu[1] - xu[0])
        out[low] = yu[0] + slope * (x[low] - xu[0])
    if high.any():
        slope = (yu[-1] - yu[-2]) / (xu[-1] - xu[-2])
        out[high] = yu[-1] + slope * (x[high] - xu[-1])
    return out


@dataclass
class BinTable:
    """Bin edges, their slowness, and the event count per bin."""

    distance_edges: np.ndarray
    slowness_edges: np.ndarray
    counts: np.ndarray
    binwidth: float

    @property
    def nbins(self) -> int:
        return int(self.distance_edges.size - 1)

    @property
    def distance_centers(self) -> np.ndarray:
        """Bin centres used by the stacking: the right edges."""
        return self.distance_edges[1:].copy()


def make_bins(
    distance: np.ndarray,
    slowness: np.ndarray,
    binmin: float,
    binmax: float,
    bindelta: float,
    binwidth: float,
) -> BinTable:
    """Build the stacking bin table from one station's events."""
    edges = distance_edges(binmin, binmax, bindelta)
    return BinTable(
        distance_edges=edges,
        slowness_edges=slowness_at_edges(distance, slowness, edges),
        counts=bin_counts(distance, edges, binwidth),
        binwidth=float(binwidth),
    )
