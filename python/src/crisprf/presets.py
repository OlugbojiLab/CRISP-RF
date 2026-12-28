"""Per-paper parameter presets for CRISP-RF.

The papers do not all use the same mask, deconvolution, solver or frequency
band, and the differences are part of the published result. This table
*records* each paper's choice; it does not harmonise them. Every value carries
its evidence in ``Preset.sources``: a paper figure or section, or a MATLAB file
and its sha256 prefix. A value that is not established is ``None`` and its
source entry says so; nothing here is a guess.

Mask bounds are the half-widths of the diagonal band in ``q`` around the
reference conversion curve, ``qps_q + (lower, upper)``. The GJI band is
``(-50, 50)``; the Mosaic as-run band is ``(-10, 300)``. The BSSA mask is the
crustal variant: a band of the same half-width around the Moho conversion curve
for Moho depths 25 to 55 km, with the direct branch kept positive.

Deconvolution fields
--------------------
``decon`` names the routine that made the paper's receiver functions, using the
method names of :mod:`crisprf.decon`. ``etmt`` is the undamped as-run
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
)

_KDIAG_GJI = (
    "KdiagMask.m, gji_kmbl copy (sha256 34545493...): band qps_q +- 50. The paper "
    "(GJI 2023 Fig. 4) does not state the half-width; the value is the code's"
)
_KDIAG2_ASRUN = (
    "KdiagMask2.m, as-run copy (sha256 3983cbbe...): band qps_q - 10 to "
    "qps_q + 300"
)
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
    sources: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        missing = [f for f in _FIELDS if f not in self.sources]
        if missing:
            raise ValueError(
                f"preset {self.name!r} has no source for {missing}; every value "
                "needs its evidence, and an unestablished value needs a note"
            )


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
        sources={
            "mask_band": _KDIAG_GJI,
            "mask_amplitude": "not used by KdiagMask; the GJI examples use the plain "
            "band mask (Fig. 4, Figs S7-S8)",
            "mask_time_range": "not used by KdiagMask; the whole window is kept",
            "solver": "GJI 2023 Fig. 4 and Text S1: SRTIS, 30 iterations from the "
            "damped least-squares model",
            "band_hz": "GJI 2023 Figs 6-8: 2.0 Hz low-pass cosine; Fig. 9 uses 0.6 Hz "
            "for the X-discontinuity",
            "lam": "not established: the paper states no lambda for the SRTIS examples",
            "decon": "moving-window migration multi-taper correlation, MTCRF "
            "(Park & Levin); the repo driver b1_runMTC.m line 25 calls MTCRF with "
            "P 2.5, K 2. The KMBL figure used the P 4, K 3 copy, recorded here as "
            "method mtc_kmbl",
            "decon_window_s": "not used by standard MTCRF: the multitaper runs on the "
            "whole trace, with no sliding window",
            "decon_overlap": "not used by standard MTCRF: no sliding window",
            "taper_nw": "MTCRF hard-codes P = 2.5 in the repo copy; the KMBL figure "
            "used the P 4 copy (mtc_kmbl)",
            "taper_k": "MTCRF hard-codes K = 2 in the repo copy; the KMBL figure "
            "used the K 3 copy (mtc_kmbl)",
            "bin_width_deg": "repo a0_setupparameters.m binparams 30:1:80 w5, i.e. "
            "1-degree bin spacing and a 5-degree stacking window",
            "decon_by_region": "not used: one deconvolution for every GJI example; "
            "the KMBL variant is a named method, not a region",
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
            "decon": "both driver copies call MTCRF_ET; the paper names extended "
            "multi-taper correlation",
            "decon_window_s": "not established: 10 s in the newer driver pair and "
            "20 s in the 2024 copy, and neither reproduces the saved products; the "
            "paper does not state the window",
            "decon_overlap": "0.75 in both driver copies",
            "taper_nw": "P = 2.5 in a0_setupparameters.m",
            "taper_k": "K = 2 in a0_setupparameters.m",
            "bin_width_deg": "binparams 30:1:90 w8 in the newer driver (8-degree "
            "stacking window on 1-degree bins); the 2024 copy uses w7; the paper's "
            "'1-degree bins' is the bin spacing",
            "decon_by_region": "not used: one configuration per driver pair",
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
        },
    ),
    "mosaic": Preset(
        name="mosaic",
        paper="Mosaic study (in review), global CRISP-RF denoising",
        mask_band=(-10.0, 300.0),
        mask_amplitude=None,
        mask_time_range=None,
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
        sources={
            "mask_band": _KDIAG2_ASRUN + "; Mosaic Fig. 1 uses this as-run mask",
            "mask_amplitude": "not established: the as-run amplitude_option is not "
            "recorded; the goldens cover 'both' and 'negative' separately",
            "mask_time_range": "not established: [6, 35] s appears only in the 70-km "
            "synthetic golden, not in the Mosaic station run",
            "solver": "Mosaic Fig. 1: SRTFISTA",
            "band_hz": "Mosaic Fig. 1: 1.5 Hz",
            "lam": "not established: a hand-picked lambda per station, not stored per "
            "station",
            "decon": "the as-run driver calls MTCRF_ET on every continent and run "
            "date read; the per-region entry is in decon_by_region",
            "decon_window_s": "10 s: exact re-runs for Asia, Europe, Oceania and South "
            "America; strongly supported for North America (US and Alaska) and inferred "
            "for Africa from the size of the saved variances. The paper does not state it",
            "decon_overlap": "0.75 in the as-run calls",
            "taper_nw": "P = 2.5 in the as-run calls",
            "taper_k": "K = 2 in the as-run calls",
            "bin_width_deg": "as-run binparams 30:1:90 w8",
            "decon_by_region": "exact re-runs confirm MTCRF_ET for Asia, Europe, Oceania "
            "and South America; both Africa drivers call it, without an exact re-run; for "
            "North America (US and Alaska) the saved variances rule out standard MTCRF",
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
