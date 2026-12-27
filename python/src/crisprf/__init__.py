"""CRISP-RF: sparse Radon filtering of Ps receiver functions.

Python port of the MATLAB reference implementation. The public API is small and
grows one stage at a time. The Radon operators live in :mod:`crisprf.radon`
(forward, adjoint, normal, least squares, time-domain forward) and the sparse
solvers in :mod:`crisprf.sparse` (SRTIS, SRTFISTA, the shrink steps and the
lambda scan).
"""

from ._version import __version__
from .mask import kdiag_mask
from .migrate import mig_pws, migrate_and_stack_rf, pws_stack
from .plot import radon_image, stack_panel, wiggle_plot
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
    "DepthConversion",
    "FistaTrace",
    "LambdaScanResult",
    "ParabolicKernel",
    "Preset",
    "SrtisResult",
    "SrtisTrace",
    "adjoint",
    "calculate_arrival_times",
    "depth_conversion",
    "fista",
    "fista_trace",
    "forward",
    "forward_radon_freq",
    "forward_radon_freq_umd",
    "gauss",
    "get_preset",
    "get_q_t",
    "gji_noise",
    "kdiag_mask",
    "lambda_scan",
    "least_squares",
    "mig_pws",
    "migrate_and_stack_rf",
    "normal",
    "parabolic_kernel",
    "pws_stack",
    "radon_image",
    "rayp_to_epi_dist",
    "shrink_tdsrt",
    "shrink_tdsrt_mask",
    "srtfista",
    "srtis",
    "srtis_trace",
    "stack_panel",
    "synth_rf",
    "travel_times_appx",
    "wiggle_plot",
]
