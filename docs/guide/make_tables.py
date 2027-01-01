"""Write the two reference tables of the user guide, and check them against the code.

python docs/guide/make_tables.py
"""

import importlib
from pathlib import Path

from crisprf.pipeline import DEFAULTS

HERE = Path(__file__).resolve().parent

# option: (unit, meaning). The defaults are read from crisprf.pipeline.DEFAULTS.
OPTIONS = {
    "before_p": ("s", "waveform kept before the P arrival"),
    "after_p": ("s", "waveform kept after P"),
    "fband": ("Hz", "accepted for compatibility; not used"),
    "baz_range": ("deg", "back-azimuth range of the events"),
    "dist_range": ("deg", "epicentral-distance range of the events"),
    "snr_range": ("", "signal-to-noise range of the events"),
    "include_noise": (
        "s",
        "pre-event length of the cut record, before the predicted P",
    ),
    "nsewin": ("s", "noise window before the cut"),
    "timedur": ("s", "signal window after the cut"),
    "timeshift": ("s", "shift of the signal window"),
    "pvel": ("km/s", "P velocity for the rotations"),
    "svel": ("km/s", "S velocity for the rotations (pvel/1.7)"),
    "fcut": (
        "Hz",
        "corner of the cosine low-pass filter applied to the receiver functions",
    ),
    "binmin": ("deg", "first distance-bin edge"),
    "binmax": ("deg", "last distance-bin edge"),
    "bindelta": ("deg", "spacing of the bin centers"),
    "binwidth": ("deg", "full width of the stacking bin"),
    "taper_nw": ("", "multitaper time-bandwidth product"),
    "taper_k": ("", "number of tapers"),
    "qmin": ("s/(s/km)$^2$", "lowest curvature of the Radon model"),
    "qmax": ("s/(s/km)$^2$", "highest curvature of the Radon model"),
    "nq": ("", "number of curvature samples"),
    "fmin": ("Hz", "lowest frequency in the Radon operator"),
    "fmax": ("Hz", "highest frequency in the Radon operator"),
    "mu": ("", "damping of the least-squares starting model"),
    "alpha": ("", "SRTIS sparsity penalty"),
    "tstep": ("", "SRTIS step size"),
    "maxiter": ("", "solver iterations"),
    "order": ("", "moveout order (2 is parabolic)"),
    "H": ("km", "mask model layer thicknesses"),
    "Vp": ("km/s", "mask model P velocities"),
    "Vs": ("km/s", "mask model S velocities"),
    "target": (
        "",
        "interface (counted from 1) whose Ps curve centers the mask; it must be the deepest interface of the model",
    ),
    "twin": ("s", "figure time window"),
    "qwin": ("s/(s/km)$^2$", "figure curvature window"),
    "decon": ("", "deconvolution method"),
    "solver": ("", "sparse Radon solver, srtis or srtfista"),
    "mask_band": ("s/(s/km)$^2$", "masking-filter limits about the reference curve"),
    "mask_amplitude": (
        "",
        "polarity kept by the masking filter: positive, negative or None (both)",
    ),
    "mask_time_range": (
        "s",
        "time range of the masking filter; None is the whole trace",
    ),
    "overlap": ("", "overlap of the extended-time windows"),
    "rebuild_mode": (
        "",
        "inverse-FFT convention used to rebuild the receiver functions; as_run reproduces the published runs",
    ),
    "filter_twin": ("s", "time window that is inverted"),
}

# public function: what it does
FUNCTIONS = {
    "bins.distance_edges": "Bin edges binmin : bindelta : binmax, inclusive of the last edge",
    "bins.bin_counts": "Number of events in each bin's stacking window",
    "bins.slowness_at_edges": "Slowness interpolated to the left bin edges",
    "bins.make_bins": "Build one station's bin table from distance and slowness",
    "decon.deconvolve": "Deconvolve a Ps receiver function with one named method",
    "decon.slepian_tapers": "Unit-energy Slepian tapers for the multitaper spectra",
    "decon.cosine_lowpass": "Cosine-squared low-pass in the frequency domain",
    "decon.stack_overlapping_bins": "Coherence-weighted stack into overlapping distance bins",
    "fetch.open_client": "ObsPy FDSN client for a public service, with no credentials",
    "fetch.fetch_station": "Station metadata from the FDSN station service",
    "fetch.fetch_events": "Catalogue events in a distance annulus around a station",
    "fetch.event_arrival": "TauP arrivals of P, PKP or Pdiff at a station",
    "fetch.select_arrival": "The arrival the reference selection keeps",
    "fetch.fetch_waveforms": "Three-component waveforms in a window you choose; one channel family and one location code",
    "fetch.fetch_waveforms_bulk": "Bulk waveform fetch from a list of requests",
    "mask.kdiag_mask": "Diagonal curvature mask around a reference conversion curve",
    "radon.parabolic_kernel": "Row-addressable parabolic Radon kernel",
    "radon.forward": "Forward Radon transform of a frequency-domain model",
    "radon.adjoint": "Matched adjoint, the frequency-domain delay-sum",
    "radon.normal": "Normal operator $A^H A$",
    "radon.least_squares": "Damped least-squares Radon inverse",
    "radon.forward_radon_freq": "Time-domain forward transform that rebuilds receiver functions",
    "sparse.srtis": "SRTIS sparse Radon inversion",
    "sparse.srtis_trace": "Instrumented SRTIS with per-iteration diagnostics",
    "sparse.fista": "SRTFISTA accelerated sparse Radon inversion",
    "sparse.fista_trace": "Instrumented SRTFISTA with per-iteration diagnostics",
    "sparse.shrink_tdsrt": "Unmasked SRTIS shrink step",
    "sparse.shrink_tdsrt_mask": "Masked SRTIS shrink step",
    "sparse.pick_trough_by_penalty": "Mask, rebuild, stack and pick a trough over a list of models (also lambda_scan)",
    "migrate.migrate_and_stack_rf": "Moveout-correct every trace to zero slowness, then stack",
    "migrate.pws_stack": "Phase-weighted stack",
    "migrate.mig_pws": "Moveout-correct raw and filtered receiver functions, then phase-weight",
    "synth.synth_rf": "Ray-theory Ps receiver functions with exact moveout",
    "synth.gji_noise": "Band-limited noise following the noise model of the method paper",
    "synth.gauss": "Gaussian band-pass weight",
    "times.get_q_t": "Moveout curvature and intercept time per interface",
    "times.travel_times_appx": "Ps, PpPs and PpSs travel times from one interface",
    "times.calculate_arrival_times": "Absolute and relative travel times from ObsPy TauP",
    "times.rayp_to_epi_dist": "Convert between ray parameter and epicentral distance",
    "times.depth_conversion": "Linear time-to-depth conversion below a crust",
    "preprocess.detrend_traces": "Remove a best-fit line and the mean",
    "preprocess.resample": "Resample a samples-by-events block",
    "preprocess.highpass": "Zero-phase high-pass filter",
    "preprocess.snr": "Signal-to-noise ratio of one trace",
    "preprocess.shift_window": "Cut the noise and signal windows around the P time",
    "preprocess.rotate_zne_to_zrt": "Rotate north and east to radial and transverse",
    "preprocess.rotate_psv": "Rotate Z-R to P-SV at each event's slowness",
    "preprocess.rotate_lqt": "Rotate Z-R to L-Q by the P incidence angle",
    "preprocess.select": "Indices kept by the back-azimuth, distance and SNR selection",
    "preprocess.read_allcomp": "Read a lab three-component gather",
    "preprocess.write_allcomp": "Write a lab three-component gather",
    "plot.wiggle_plot": "Receiver-function gather by ray parameter, blue positive up",
    "plot.gather_figure": "Gather and stack in the layout of the method paper, with predicted-phase lines",
    "plot.radon_image": "Radon image on intercept time and curvature, with the mask outline",
    "plot.stack_panel": "Stack panel with positive blue and negative red",
    "presets.get_preset": "One paper's recorded parameter choices and their evidence",
}


def tex(text):
    for a, b in (
        ("_", r"\_"),
        ("%", r"\%"),
        ("&", r"\&"),
        ("s/(s/km)$^2$", r"s\,(s/km)$^{-2}$"),
    ):
        text = text.replace(a, b)
    return text


def value(v):
    if isinstance(v, tuple):
        return "[" + ", ".join(value(x) for x in v) + "]"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def check():
    """Raise if an option or a function is missing from a table or from the code."""
    if set(OPTIONS) != set(DEFAULTS):
        raise ValueError(
            f"options differ from DEFAULTS: {set(OPTIONS) ^ set(DEFAULTS)}"
        )
    for name in FUNCTIONS:
        module, function = name.split(".")
        getattr(importlib.import_module(f"crisprf.{module}"), function)


def main():
    check()
    rows = [
        rf"\code{{{tex(k)}}} & \code{{{tex(value(DEFAULTS[k]))}}} & {tex(u)} & {tex(m)}\\"
        for k, (u, m) in OPTIONS.items()
    ]
    (HERE / "options.tex").write_text("\n".join(rows) + "\n")
    rows, last = [], None
    for name, text in FUNCTIONS.items():
        module = name.split(".")[0]
        if last not in (None, module):
            rows.append(r"\addlinespace")
        rows.append(rf"\code{{{tex(name)}}} & {tex(text)}\\")
        last = module
    (HERE / "functions.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
