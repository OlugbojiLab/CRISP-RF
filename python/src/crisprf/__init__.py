"""CRISP-RF: sparse Radon filtering of Ps receiver functions.

Python port of the MATLAB reference implementation. The public API is small and
grows one stage at a time. The Radon operators live in :mod:`crisprf.radon`
(forward, adjoint, normal, least squares, time-domain forward) and the sparse
solvers in :mod:`crisprf.sparse` (SRTIS, SRTFISTA, the shrink steps and the
lambda scan).
"""

import platform as _platform

import numpy as _np

from ._version import __version__
from .bins import BinTable, bin_counts, distance_edges, make_bins, slowness_at_edges
from .decon import (
    DeconResult,
    cosine_lowpass,
    deconvolve,
    slepian_tapers,
    stack_overlapping_bins,
)
from .fetch import (
    Arrival,
    Event,
    Station,
    event_arrival,
    fetch_events,
    fetch_station,
    fetch_station_events,
    fetch_waveforms,
    fetch_waveforms_bulk,
    open_client,
    select_arrival,
)
from .io import load_rf, save_rf
from .mask import kdiag_mask
from .migrate import mig_pws, migrate_and_stack_rf, pws_stack
from .pipeline import (
    DEFAULTS,
    FilterResult,
    RunResult,
    filter_rf,
    preprocess_events,
    receiver_functions,
    run,
)
from .plot import (
    gather_figure,
    radon_image,
    stack_panel,
    waveform_section,
    wiggle_plot,
)
from .preprocess import (
    Gather,
    detrend_traces,
    gather_from_stream,
    highpass,
    read_allcomp,
    read_sac,
    resample,
    resample_trace,
    rotate_lqt,
    rotate_psv,
    rotate_zne_to_zrt,
    select,
    shift_window,
    snr,
    write_allcomp,
)
from .presets import PRESETS, Preset, get_preset
from .radon import (
    ParabolicKernel,
    adjoint,
    forward,
    forward_radon_freq,
    forward_radon_freq_umd,
    least_squares,
    normal,
    parabolic_kernel,
)
from .sparse import (
    FistaTrace,
    LambdaScanResult,
    SrtisResult,
    SrtisTrace,
    fista,
    fista_trace,
    lambda_scan,
    pick_trough_by_penalty,
    shrink_tdsrt,
    shrink_tdsrt_mask,
    srtfista,
    srtis,
    srtis_trace,
)
from .synth import gauss, gji_noise, synth_rf
from .times import (
    DepthConversion,
    calculate_arrival_times,
    depth_conversion,
    get_q_t,
    rayp_to_epi_dist,
    travel_times_appx,
)

# NumPy 2.1.3 on Python 3.14 reuses a large array taken as a temporary, so
# ``b = ones(n) + 0.0; c = b * 2.0`` changes ``b`` to 2.0. The fault needs an
# array over 256 kB; 200,000 float64 values are 1.6 MB.
_NUMPY_CHECK_SIZE = 200_000


def _numpy_overwrite_fault(n: int = _NUMPY_CHECK_SIZE) -> bool:
    """True when this NumPy reuses a large array used as a temporary.

    The test is the one in ``elide.py``: after ``b = ones(n) + 0.0`` and
    ``c = b * 2.0``, ``b`` must still be 1.0, ``c`` must be 2.0 and ``b + c``
    must be 3.0. NumPy 2.1.3 on Python 3.14 gives 2.0, 2.0 and 4.0 for arrays
    over 256 kB; small arrays do not show the fault.
    """
    b = _np.ones(n) + 0.0
    c = b * 2.0
    d = b + c
    return bool(b[0] != 1.0 or c[0] != 2.0 or d[0] != 3.0)


def _check_numpy() -> None:
    """Run the large-array overwrite test once, at import.

    Raises
    ------
    ImportError
        With the NumPy and Python versions and the install command when the
        large-array overwrite test fails.
    """
    if _NUMPY_CHECK_SIZE * _np.dtype(float).itemsize <= 256 * 1024:
        raise RuntimeError("the NumPy overwrite check needs an array over 256 kB")
    if _numpy_overwrite_fault():
        raise ImportError(
            f"crisprf cannot use NumPy {_np.__version__} on Python "
            f"{_platform.python_version()}: this NumPy reuses large arrays "
            "taken as temporaries and returns wrong results for arrays over "
            "256 kB; install NumPy >= 2.3.2 and SciPy >= 1.16.1 with "
            "\"pip install -U 'numpy>=2.3.2' 'scipy>=1.16.1'\"."
        )


_check_numpy()

__all__ = [
    "__version__",
    "PRESETS",
    "Arrival",
    "BinTable",
    "DEFAULTS",
    "DeconResult",
    "DepthConversion",
    "Event",
    "FilterResult",
    "FistaTrace",
    "Gather",
    "LambdaScanResult",
    "ParabolicKernel",
    "Preset",
    "RunResult",
    "SrtisResult",
    "SrtisTrace",
    "Station",
    "adjoint",
    "bin_counts",
    "calculate_arrival_times",
    "cosine_lowpass",
    "deconvolve",
    "depth_conversion",
    "detrend_traces",
    "distance_edges",
    "event_arrival",
    "fetch_events",
    "fetch_station",
    "fetch_station_events",
    "fetch_waveforms",
    "fetch_waveforms_bulk",
    "filter_rf",
    "fista",
    "fista_trace",
    "forward",
    "forward_radon_freq",
    "forward_radon_freq_umd",
    "gather_figure",
    "gather_from_stream",
    "gauss",
    "get_preset",
    "get_q_t",
    "gji_noise",
    "highpass",
    "kdiag_mask",
    "lambda_scan",
    "pick_trough_by_penalty",
    "least_squares",
    "load_rf",
    "make_bins",
    "mig_pws",
    "migrate_and_stack_rf",
    "normal",
    "open_client",
    "parabolic_kernel",
    "pws_stack",
    "preprocess_events",
    "radon_image",
    "rayp_to_epi_dist",
    "read_allcomp",
    "read_sac",
    "receiver_functions",
    "resample",
    "resample_trace",
    "rotate_lqt",
    "rotate_psv",
    "rotate_zne_to_zrt",
    "run",
    "save_rf",
    "select",
    "select_arrival",
    "shift_window",
    "shrink_tdsrt",
    "shrink_tdsrt_mask",
    "slepian_tapers",
    "slowness_at_edges",
    "snr",
    "srtfista",
    "srtis",
    "srtis_trace",
    "stack_overlapping_bins",
    "stack_panel",
    "synth_rf",
    "travel_times_appx",
    "waveform_section",
    "wiggle_plot",
    "write_allcomp",
]
