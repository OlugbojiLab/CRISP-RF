"""Per-paper parameter presets for CRISP-RF.

The papers do not all use the same mask, deconvolution, solver or frequency
band, and the differences are part of the published result. This table
*records* each paper's choice; it does not harmonise them. Every value carries
its evidence in ``Preset.sources``: a paper figure or section, or a MATLAB file
and its sha256 prefix. A value that is not established is ``None`` and its
source entry says so; nothing here is a guess.

Mask bounds are the half-widths of the diagonal band in ``q`` around the
reference conversion curve, ``qps_q + (lower, upper)``. The GJI band is
``(-50, 50)``; the band of the Mosaic study is ``(-10, 300)``. The BSSA mask is the
crustal variant: a band of the same half-width around the Moho conversion curve
for Moho depths 25 to 55 km, with the direct branch kept positive.

Deconvolution fields
--------------------
``decon`` names the routine that made the paper's receiver functions, using the
method names of :mod:`crisprf.decon`. ``etmt`` is the undamped published
extended-time core (it has no noise term); the damped alternative is
``etmt_damped``, and no paper preset uses it yet. ``decon_window_s`` is the
extended-time taper window length (standard ``mtc`` has no sliding window),
``decon_overlap`` the window overlap fraction, ``taper_nw`` the time-bandwidth
product ``P`` and ``taper_k`` the number of tapers ``K``. ``bin_width_deg`` is
the width of the distance window used when stacking into bins (``deltabin`` in
``stackwithovlpRFs``), not the bin spacing, which is 1 degree unless a source
says otherwise.

The evidence for the Mosaic study differs between regions, so its ``decon`` entry
is also given per region in ``decon_by_region``.

Settings of the filter step
---------------------------
``model`` is the reference velocity model behind the mask curve and ``q_grid``
the curvature axis ``(qmin, qmax, nq)``. ``t_window`` is the time cut made
**before** the inversion. ``detrend`` says whether a straight line was removed
from each trace first. ``rebuild_mode`` names the routine that turned the
masked model back into traces. ``lam_by_station`` holds a penalty per station
when the study chose one for each.

Open values
-----------
``None`` has two meanings, and the source note says which. "Not used" means the
study had no such step. "Not established" means we do not know: the value is
open, :meth:`Preset.is_open` is true, and the pipeline raises an error instead
of using a default, so the caller must choose.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["PRESETS", "Preset", "get_preset"]

_FIELDS = (
    "mask_band",
    "mask_amplitude",
    "mask_time_range",
    "solver",
    "band_hz",
    "lam",
    "decon",
    "decon_window_s",
    "decon_overlap",
    "taper_nw",
    "taper_k",
    "bin_width_deg",
    "decon_by_region",
    "model",
    "q_grid",
    "radon_band_hz",
    "mu",
    "maxiter",
    "t_window",
    "detrend",
    "rebuild_mode",
    "seed",
    "snr_range",
    "bin_range",
    "lam_grid",
    "lam_by_station",
)

_LATER_FIELDS = (
    "model",
    "q_grid",
    "radon_band_hz",
    "mu",
    "maxiter",
    "t_window",
    "detrend",
    "rebuild_mode",
    "seed",
    "snr_range",
    "bin_range",
    "lam_grid",
    "lam_by_station",
)


def _open_notes(reason: str, **known: str) -> dict[str, str]:
    """Source notes for the filter-step fields a paper leaves open."""
    notes = {name: f"not established: {reason}" for name in _LATER_FIELDS}
    notes["lam_by_station"] = "not recorded: no table of penalties per station"
    notes["lam_grid"] = "not recorded: no list of trial penalties"
    notes.update(known)
    return notes


_KDIAG_GJI = (
    "KdiagMask.m, gji_kmbl copy (sha256 34545493...): band qps_q +- 50. The paper "
    "(GJI 2023 Fig. 4) does not state the half-width; the value is the code's"
)
_KDIAG2_MOSAIC = (
    "KdiagMask2.m, the copy the Mosaic study ran (sha256 3983cbbe...): band qps_q - 10 to "
    "qps_q + 300, with the lower edge clipped at 0. Measured from its own centre "
    "line, qps_q + 145, this is the same band as +-155"
)
_MOSAIC_CALL = "call_srt_fista.m, the copy the Mosaic study ran (sha256 f8b1d951...)"
_MOSAIC_RANGES = "setup_srt_fista_test.m, the copy the Mosaic study ran (sha256 8e4e8833...)"
_MOSAIC_MASKING = "b4_fista_results_allsave.m, the copy the Mosaic study ran (sha256 73d8c5df...)"
_GJI_SETUP = "a0_setupparameters.m, the GJI copy in matlab/workflow"
_KDIAG_MOHO_BSSA = (
    "KdiagMohoMask.m, library copy (sha256 2410ecb1...): Moho depth 25:1:55 km, "
    "Vp [6.3 8.1], Vs [3.6 4.5]; the direct Ps branch keeps qD - 50 to qD + 50 "
    "with the lower edge clipped at 0, and the first and second multiples are "
    "masked on their own curves. Time support is set by the 25-55 km depth "
    "range, not a fixed window"
)


@dataclass(frozen=True)
class Preset:
    """One paper's recorded parameter choices.

    Attributes
    ----------
    name : str
        Short key, e.g. ``"gji2023"``.
    paper : str
        Full citation key for the paper.
    mask_band : tuple[float, float] or None
        ``(lower, upper)`` offsets added to the reference curve ``qps_q``. The
        lower edge is clipped at zero by :func:`crisprf.mask.kdiag_mask`.
    mask_amplitude : str or None
        ``"positive"``, ``"negative"`` or ``"both"``; ``None`` leaves the mask
        amplitude-blind.
    mask_time_range : tuple[float, float] or None
        ``(t_start, t_end)`` in seconds; cells outside are masked.
    solver : str or None
        ``"srtis"`` or ``"srtfista"``.
    band_hz : float or None
        Low-pass corner in Hz.
    lam : float or None
        Sparsity weight, when a single value is stated.
    decon : str or None
        Deconvolution method name, e.g. ``"mtc"`` or ``"etmt"``.
    decon_window_s : float or None
        Extended-time taper window length, s.
    decon_overlap : float or None
        Extended-time window overlap fraction.
    taper_nw : float or None
        Multitaper time-bandwidth product ``P``.
    taper_k : int or None
        Number of multitaper tapers ``K``.
    bin_width_deg : float or None
        Width of the distance window used when stacking into bins, degrees.
    decon_by_region : dict[str, str or None] or None
        Per-region deconvolution method, when one paper used more than one.
    model : dict or None
        Reference model of the mask: ``H``, ``Vp``, ``Vs`` and ``target``.
    q_grid : tuple[float, float, int] or None
        Curvature axis, ``(qmin, qmax, nq)``.
    radon_band_hz : tuple[float, float] or None
        Lowest and highest frequency of the Radon operator, Hz.
    mu : float or None
        Damping of the starting least-squares model.
    maxiter : int or None
        Solver iterations.
    t_window : tuple[float, float] or None
        Time cut made before the inversion, s.
    detrend : bool or None
        Whether a straight line is removed from each trace before the inversion.
    rebuild_mode : str or None
        ``"as_run"`` or ``"corrected"``, see
        :func:`crisprf.radon.forward_radon_freq`.
    seed : int or None
        Seed of the SRTFISTA power iteration.
    snr_range : tuple[float, float] or None
        Signal-to-noise range of the events kept.
    bin_range : tuple[float, float, float] or None
        First edge, last edge and spacing of the distance bins, degrees.
    lam_grid : tuple[float, ...] or None
        Trial penalties, when the study chose one from a list.
    lam_by_station : dict[str, float] or None
        The chosen penalty for each station we can document.
    sources : dict[str, str]
        Evidence for every field above, keyed by field name.
    """

    name: str
    paper: str
    mask_band: tuple[float, float] | None
    mask_amplitude: str | None
    mask_time_range: tuple[float, float] | None
    solver: str | None
    band_hz: float | None
    lam: float | None
    decon: str | None = None
    decon_window_s: float | None = None
    decon_overlap: float | None = None
    taper_nw: float | None = None
    taper_k: int | None = None
    bin_width_deg: float | None = None
    decon_by_region: dict[str, str | None] | None = None
    model: dict | None = None
    q_grid: tuple[float, float, int] | None = None
    radon_band_hz: tuple[float, float] | None = None
    mu: float | None = None
    maxiter: int | None = None
    t_window: tuple[float, float] | None = None
    detrend: bool | None = None
    rebuild_mode: str | None = None
    seed: int | None = None
    snr_range: tuple[float, float] | None = None
    bin_range: tuple[float, float, float] | None = None
    lam_grid: tuple[float, ...] | None = None
    lam_by_station: dict[str, float] | None = None
    sources: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        missing = [f for f in _FIELDS if f not in self.sources]
        if missing:
            raise ValueError(
                f"preset {self.name!r} has no source for {missing}; every value "
                "needs its evidence, and an unestablished value needs a note"
            )

    def is_open(self, name: str) -> bool:
        """True when the study's value of ``name`` is not known.

        A value that is ``None`` because the study had no such step is not
        open; its source note says "not used".
        """
        return getattr(self, name) is None and "not used" not in self.sources[name]


PRESETS: dict[str, Preset] = {
    "gji2023": Preset(
        name="gji2023",
        paper="Olugboji, Zhang, Carr, Ekmekci & Cetin 2024, GJI 236(2) 748-763, "
        "doi:10.1093/gji/ggad447 (online 2023-11-15)",
        mask_band=(-50.0, 50.0),
        mask_amplitude=None,
        mask_time_range=None,
        solver="srtis",
        band_hz=2.0,
        lam=None,
        decon="mtc",
        decon_window_s=None,
        decon_overlap=None,
        taper_nw=2.5,
        taper_k=2,
        bin_width_deg=5.0,
        decon_by_region=None,
        model={"H": (31.0, 34.0, 0.0), "Vp": (6.4, 8.1, 8.0),
               "Vs": (3.85, 4.5, 4.3), "target": 2},
        q_grid=(-3000.0, 3000.0, 400),
        radon_band_hz=(0.0, 10.0),
        mu=50.0,
        maxiter=30,
        t_window=(0.0, 20.0),
        detrend=True,
        rebuild_mode=None,
        seed=None,
        snr_range=(2.0, 100.0),
        bin_range=(30.0, 80.0, 1.0),
        lam_grid=None,
        lam_by_station=None,
        sources={
            "mask_band": _KDIAG_GJI,
            "mask_amplitude": "not used by KdiagMask; the GJI examples use the plain "
            "band mask (Fig. 4, Figs S7-S8)",
            "mask_time_range": "not used by KdiagMask; the whole window is kept",
            "solver": "GJI 2023 Fig. 4 and Text S1: SRTIS, 30 iterations from the "
            "damped least-squares model",
            "band_hz": "GJI 2023 Figs 6-8: 2.0 Hz low-pass cosine; Fig. 9 uses 0.6 Hz "
            "for the X-discontinuity",
            "lam": "not used: SRTIS takes alpha (0.01 in a0_setupparameters.m), not "
            "lambda, and the paper states no lambda for these examples",
            "decon": "moving-window migration multi-taper correlation, MTCRF "
            "(Park & Levin); the repo script b1_runMTC.m line 25 calls MTCRF with "
            "P 2.5, K 2. The KMBL gather of Fig. 7 was made the same way, with a "
            "2 Hz low-pass and bins from 40 to 80 degrees, every 0.5 degrees, 8 "
            "degrees wide: a re-run of its 340 events with P 2.5, K 2 gives "
            "variances that correlate at 0.9985 with the saved ones, and P 4, K 3 "
            "gives 0.70",
            "decon_window_s": "not used by standard MTCRF: the multitaper runs on the "
            "whole trace, with no sliding window",
            "decon_overlap": "not used by standard MTCRF: no sliding window",
            "taper_nw": "MTCRF hard-codes P = 2.5 in the repo copy, and the KMBL "
            "gather agrees with it (see decon)",
            "taper_k": "MTCRF hard-codes K = 2 in the repo copy, and the KMBL "
            "gather agrees with it (see decon)",
            "bin_width_deg": "repo a0_setupparameters.m binparams 30:1:80 w5, i.e. "
            "1-degree bin spacing and a 5-degree stacking window; the KMBL gather of "
            "Fig. 7 used 8 degrees",
            "decon_by_region": "not used: one deconvolution for every GJI example",
            "model": _GJI_SETUP + ": H [31 34 0], Vp [6.4 8.1 8.0], Vs [3.85 4.5 "
            "4.3], target 2",
            "q_grid": _GJI_SETUP + ": qs = linspace(-3000, 3000, 400)",
            "radon_band_hz": _GJI_SETUP + ": fmin 0, fmax 10",
            "mu": _GJI_SETUP + ": mu 50",
            "maxiter": "GJI 2023 Text S1 and " + _GJI_SETUP + ": 30",
            "t_window": _GJI_SETUP + ": twin [0 20], the cut in b3_runCRISPRF.m. "
            "The saved KMBL gather of Fig. 7 covers 1 to 26 s and was inverted "
            "whole; pass t_window=None for it",
            "detrend": "b3_runCRISPRF.m removes a line and the mean from each trace",
            "rebuild_mode": "not used: SRTIS returns its own rebuilt traces",
            "seed": "not used: SRTIS has no random start",
            "snr_range": _GJI_SETUP + ": snrrnge [2 100]",
            "bin_range": _GJI_SETUP + ": binparams 30:1:80. The KMBL gather of "
            "Fig. 7 used 40:0.5:80",
            "lam_grid": "not used: SRTIS takes alpha, not lambda",
            "lam_by_station": "not used: SRTIS takes alpha, not lambda",
        },
    ),
    "bssa2024": Preset(
        name="bssa2024",
        paper="Zhang & Olugboji 2024, BSSA",
        mask_band=(-50.0, 50.0),
        mask_amplitude="positive",
        mask_time_range=None,
        solver=None,
        band_hz=1.0,
        lam=None,
        decon="etmt",
        decon_window_s=10.0,
        decon_overlap=0.75,
        taper_nw=2.5,
        taper_k=2,
        bin_width_deg=1.0,
        decon_by_region=None,
        sources={
            "mask_band": _KDIAG_MOHO_BSSA,
            "mask_amplitude": "the direct Ps branch of KdiagMohoMask zeroes the "
            "negative cells ('only positive'); the multiples are masked separately",
            "mask_time_range": "not used as a fixed window: the 25-55 km Moho "
            "depth range sets the time support of the mask",
            "solver": "not established: the paper does not name the solver for the "
            "synthetic examples",
            "band_hz": "1.0 Hz cosine low-pass in the deconvolution: the text states "
            "it and the saved products carry no power above 1.02 Hz",
            "lam": "not established: no value recorded",
            "decon": "extended-time multitaper: an exact re-run of the saved HENM "
            "product matches at 2e-11 relative; the WCN product cannot be re-run "
            "and is inferred from its variance scale, cutoff and bin coverage",
            "decon_window_s": "10 s: the exact HENM re-run needs 10 s; 20 s differs "
            "by 0.26 relative. The re-run has 102 events and the paper reports 192",
            "decon_overlap": "0.75: the exact HENM re-run uses 0.75",
            "taper_nw": "P = 2.5 in the exact HENM re-run",
            "taper_k": "K = 2 in the exact HENM re-run",
            "bin_width_deg": "1 degree shown for HENM by its empty-bin pattern; 8 "
            "degrees inferred for WCN from full bin coverage, not shown by a match",
            "decon_by_region": "not used: one configuration for both stations",
            **_open_notes("the paper and its saved products do not record it"),
        },
    ),
    "jgr2024": Preset(
        name="jgr2024",
        paper="Carr & Olugboji 2024, JGR (US SRTFISTA taxonomy)",
        mask_band=None,
        mask_amplitude=None,
        mask_time_range=None,
        solver="srtfista",
        band_hz=1.5,
        lam=None,
        decon="etmt",
        decon_window_s=10.0,
        decon_overlap=None,
        taper_nw=None,
        taper_k=None,
        bin_width_deg=None,
        decon_by_region=None,
        sources={
            "mask_band": "not established: JGR 2024 Fig. 4 records the mask variant as "
            "unconfirmed",
            "mask_amplitude": "not established: same as mask_band",
            "mask_time_range": "not established: same as mask_band",
            "solver": "JGR 2024 Fig. 4: SRTFISTA",
            "band_hz": "JGR 2024 Figs 3-4: 1.5 Hz",
            "lam": "not established: no single value recorded",
            "decon": "the text states extended-time multitaper cross-correlation, and "
            "the deposited library holds MTCRF_ET, but no deposited file calls it; "
            "the figures load saved receiver functions, so the caller is not "
            "recovered",
            "decon_window_s": "10 s, strongly supported: the paper used the same US receiver "
            "functions as the Mosaic study, and their saved variances fit 10 s, not 20 s",
            "decon_overlap": "not established: no deposited caller",
            "taper_nw": "not established: no deposited caller",
            "taper_k": "not established: no deposited caller",
            "bin_width_deg": "not established: no deposited caller",
            "decon_by_region": "not used: a single US data set",
            **_open_notes("no deposited caller records it"),
        },
    ),
    "g3_2025": Preset(
        name="g3_2025",
        paper="Legre & Olugboji 2025, G3 (Africa SRTFISTA)",
        mask_band=None,
        mask_amplitude=None,
        mask_time_range=None,
        solver="srtfista",
        band_hz=1.5,
        lam=None,
        decon="etmt",
        decon_window_s=None,
        decon_overlap=0.75,
        taper_nw=2.5,
        taper_k=2,
        bin_width_deg=8.0,
        decon_by_region=None,
        sources={
            "mask_band": "not established: G3 2025 Fig. 2 is an ADAMA crust mask, "
            "site-specific, and its bounds are not recorded",
            "mask_amplitude": "not established: same as mask_band",
            "mask_time_range": "not established: same as mask_band",
            "solver": "G3 2025 Fig. 2: SRTFISTA",
            "band_hz": "G3 2025 Fig. 2: 1.5 Hz",
            "lam": "not established: no value recorded",
            "decon": "both script copies call MTCRF_ET; the paper names extended "
            "multi-taper correlation",
            "decon_window_s": "not established: 10 s in the newer script pair and "
            "20 s in the 2024 copy, and neither reproduces the saved products; the "
            "paper does not state the window",
            "decon_overlap": "0.75 in both script copies",
            "taper_nw": "P = 2.5 in a0_setupparameters.m",
            "taper_k": "K = 2 in a0_setupparameters.m",
            "bin_width_deg": "binparams 30:1:90 w8 in the newer script (8-degree "
            "stacking window on 1-degree bins); the 2024 copy uses w7; the paper's "
            "'1-degree bins' is the bin spacing",
            "decon_by_region": "not used: one configuration per script pair",
            **_open_notes("not yet read from the study's scripts"),
        },
    ),
    "tecto2025": Preset(
        name="tecto2025",
        paper="Carr, Olugboji, Park & Karato 2025, Tectonophysics",
        mask_band=None,
        mask_amplitude=None,
        mask_time_range=None,
        solver=None,
        band_hz=0.5,
        lam=None,
        decon="etmt",
        decon_window_s=None,
        decon_overlap=None,
        taper_nw=None,
        taper_k=None,
        bin_width_deg=3.0,
        decon_by_region=None,
        sources={
            "mask_band": "not established: the Tectonophysics 2025 code was available "
            "on request only, with no mask parameters recorded",
            "mask_amplitude": "not established: same as mask_band",
            "mask_time_range": "not established: same as mask_band",
            "solver": "not established: the figures do not name a solver",
            "band_hz": "Tectonophysics 2025 Figs 2, S3-S5: 0.5 Hz (Fig. S4 compares "
            "0.1, 0.5 and 1 Hz)",
            "lam": "not established: no value recorded",
            "decon": "the text states extended-time multitaper cross-correlation; no "
            "code was deposited",
            "decon_window_s": "not established: no code deposited",
            "decon_overlap": "not established: no code deposited",
            "taper_nw": "not established: no code deposited",
            "taper_k": "not established: no code deposited",
            "bin_width_deg": "the text states 3-degree bins",
            "decon_by_region": "not used: one configuration",
            **_open_notes("no code deposited"),
        },
    ),
    "mosaic": Preset(
        name="mosaic",
        paper="Olugboji, T., Legre, J.-J., Carr, S. A. B., Sudholz, Z. J. & "
        "Waszek, L. The Mosaic Architecture of Continental Lithosphere. In review "
        "at Nature Communications",
        mask_band=(-10.0, 300.0),
        mask_amplitude="negative",
        mask_time_range=(6.0, 35.0),
        solver="srtfista",
        band_hz=1.5,
        lam=None,
        decon="etmt",
        decon_window_s=10.0,
        decon_overlap=0.75,
        taper_nw=2.5,
        taper_k=2,
        bin_width_deg=8.0,
        decon_by_region={
            "africa": "etmt",
            "asia": "etmt",
            "europe": "etmt",
            "north_america": "etmt",
            "oceania": "etmt",
            "south_america": "etmt",
        },
        model={"H": (2.8, 14.83, 13.18, 120.0, 0.0),
               "Vp": (5.0, 6.10, 6.50, 6.90, 8.15),
               "Vs": (2.85, 3.53, 3.71, 3.93, 4.52), "target": 4},
        q_grid=(-800.0, 800.0, 600),
        radon_band_hz=(0.0, 10.0),
        mu=50.0,
        maxiter=30,
        t_window=(6.0, 35.0),
        detrend=False,
        rebuild_mode="as_run",
        seed=1,
        snr_range=(5.0, 12000.0),
        bin_range=(30.0, 90.0, 1.0),
        lam_grid=tuple(round(0.8 + 0.1 * i, 1) for i in range(20)),
        lam_by_station={"AU.KMBL": 0.8, "MY.KOM": 0.9, "AU.PSA00": 0.9,
                        "TM.SRDT": 1.0},
        sources={
            "mask_band": _KDIAG2_MOSAIC + "; the mask of Mosaic Fig. 1",
            "mask_amplitude": _MOSAIC_MASKING + ": 'negative'. The sign is read from "
            "the sparse model, not from the starting model",
            "mask_time_range": _MOSAIC_MASKING + ": [6 35] s",
            "solver": "Mosaic Fig. 1: SRTFISTA; " + _MOSAIC_CALL,
            "band_hz": "Mosaic Fig. 1: 1.5 Hz",
            "lam": "not established as one value: a penalty was chosen for each "
            "station, by eye, from the list in lam_grid. Those we can document are "
            "in lam_by_station",
            "decon": "the study's script calls MTCRF_ET on every continent and run "
            "date read; the per-region entry is in decon_by_region",
            "decon_window_s": "10 s: exact re-runs for Asia, Europe, Oceania and South "
            "America; strongly supported for North America (US and Alaska) and inferred "
            "for Africa from the size of the saved variances. The paper does not state it",
            "decon_overlap": "0.75 in the study's calls",
            "taper_nw": "P = 2.5 in the study's calls",
            "taper_k": "K = 2 in the study's calls",
            "bin_width_deg": "the study's binparams 30:1:90 w8",
            "decon_by_region": "exact re-runs confirm MTCRF_ET for Asia, Europe, Oceania "
            "and South America; both Africa scripts call it, without an exact re-run; for "
            "North America (US and Alaska) the saved variances rule out standard MTCRF",
            "model": _MOSAIC_CALL + ": one fixed reference model for every station, "
            "H [2.8 14.83 13.18 120 0], Vp [5 6.1 6.5 6.9 8.15], Vs [2.85 3.53 3.71 "
            "3.93 4.52]. Target 4 is in " + _MOSAIC_MASKING,
            "q_grid": _MOSAIC_RANGES + " (-800 to 800) and " + _MOSAIC_CALL + " (600 cells)",
            "radon_band_hz": _MOSAIC_RANGES + ": 0 to 10 Hz",
            "mu": _MOSAIC_CALL + ": 50",
            "maxiter": _MOSAIC_RANGES + ": 30",
            "t_window": _MOSAIC_RANGES + ": the traces are cut to 6 to 35 s before the "
            "inversion, so the Moho pulse is not in the model",
            "detrend": _MOSAIC_CALL + ": no line is removed before the inversion",
            "rebuild_mode": "as_run: the traces were rebuilt with the older forward "
            "routine, which has an indexing slip in the inverse FFT when the band "
            "starts at 0 Hz",
            "seed": "any fixed value: the original drew an unseeded random vector to "
            "start the power iteration. The start changes the step length slightly, "
            "not the picked times",
            "snr_range": _MOSAIC_CALL + ": [5 12000]",
            "bin_range": _MOSAIC_CALL + ": binparams 30:1:90",
            "lam_grid": _MOSAIC_RANGES + " (0.8 to 2.7) and " + _MOSAIC_CALL + " (20 "
            "values)",
            "lam_by_station": "the penalty of each station used as an example in the "
            "Supplementary Information",
        },
    ),
}


def get_preset(name: str) -> Preset:
    """Return the preset named ``name``.

    Raises
    ------
    KeyError
        If ``name`` is not one of :data:`PRESETS`; the message lists the valid
        names.
    """
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError(f"unknown preset {name!r}; valid names: {sorted(PRESETS)}") from None
