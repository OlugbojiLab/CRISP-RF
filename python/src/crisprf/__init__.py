"""CRISP-RF: sparse Radon filtering of Ps receiver functions.

Python port of the MATLAB reference implementation. The public API is small and
grows one stage at a time. The Radon operators live in :mod:`crisprf.radon`
(forward, adjoint, normal, least squares, time-domain forward) and the sparse
solvers in :mod:`crisprf.sparse` (SRTIS, SRTFISTA, the shrink steps and the
lambda scan).
"""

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
    fetch_waveforms,
    fetch_waveforms_bulk,
    open_client,
    select_arrival,
)
from .mask import kdiag_mask
from .migrate import mig_pws, migrate_and_stack_rf, pws_stack
from .plot import radon_image, stack_panel, wiggle_plot
from .preprocess import (
    Gather,
    detrend_traces,
    highpass,
    read_allcomp,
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

__all__ = [
    "__version__",
    "PRESETS",
    "Arrival",
    "BinTable",
    "DeconResult",
    "DepthConversion",
    "Event",
    "FistaTrace",
    "Gather",
    "LambdaScanResult",
    "ParabolicKernel",
    "Preset",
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
    "fetch_waveforms",
    "fetch_waveforms_bulk",
    "fista",
    "fista_trace",
    "forward",
    "forward_radon_freq",
    "forward_radon_freq_umd",
    "gauss",
    "get_preset",
    "get_q_t",
    "gji_noise",
    "highpass",
    "kdiag_mask",
    "lambda_scan",
    "least_squares",
    "make_bins",
    "mig_pws",
    "migrate_and_stack_rf",
    "normal",
    "open_client",
    "parabolic_kernel",
    "pws_stack",
    "radon_image",
    "rayp_to_epi_dist",
    "read_allcomp",
    "resample",
    "resample_trace",
    "rotate_lqt",
    "rotate_psv",
    "rotate_zne_to_zrt",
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
    "wiggle_plot",
    "write_allcomp",
]
