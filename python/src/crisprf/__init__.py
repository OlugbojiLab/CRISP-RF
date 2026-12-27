"""CRISP-RF: sparse Radon filtering of Ps receiver functions.

Python port of the MATLAB reference implementation. The public API is small and
grows one stage at a time; the Radon operator and the sparse solvers arrive in a
later stage and are present here only as documented placeholders.
"""

from .mask import kdiag_mask
from .migrate import mig_pws, migrate_and_stack_rf, pws_stack
from .presets import PRESETS, Preset, get_preset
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
    "PRESETS",
    "DepthConversion",
    "Preset",
    "calculate_arrival_times",
    "depth_conversion",
    "gauss",
    "get_preset",
    "get_q_t",
    "gji_noise",
    "kdiag_mask",
    "mig_pws",
    "migrate_and_stack_rf",
    "pws_stack",
    "rayp_to_epi_dist",
    "synth_rf",
    "travel_times_appx",
]

__version__ = "0.1.0.dev0"
