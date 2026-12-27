"""Per-paper parameter presets for CRISP-RF.

The papers do not all use the same mask, solver or frequency band, and the
differences are part of the published result. This table *records* each paper's
choice; it does not harmonise them. Every value carries its evidence in
``Preset.sources``: a paper figure or section, or a MATLAB file and its sha256
prefix. A value that is not established is ``None`` and its source entry says
so; nothing here is a guess.

Mask bounds are the half-widths of the diagonal band in ``q`` around the
reference conversion curve, ``qps_q + (lower, upper)``. The GJI band is
``(-50, 50)``; the Mosaic as-run band is ``(-10, 300)``.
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
)

_KDIAG_GJI = (
    "KdiagMask.m, gji_kmbl copy (sha256 34545493...): band qps_q +- 50. The paper "
    "(GJI 2023 Fig. 4) does not state the half-width; the value is the code's"
)
_KDIAG2_ASRUN = (
    "KdiagMask2.m, as-run copy (sha256 3983cbbe...): band qps_q - 10 to "
    "qps_q + 300"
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
        },
    ),
    "bssa2024": Preset(
        name="bssa2024",
        paper="Zhang & Olugboji 2024, BSSA",
        mask_band=None,
        mask_amplitude=None,
        mask_time_range=None,
        solver=None,
        band_hz=None,
        lam=None,
        sources={
            "mask_band": "not established: BSSA 2024 Fig. 3 is a crustal variant of "
            "KdiagMask (passes PmS/PPmS/PSmS only) and its bounds are not recorded",
            "mask_amplitude": "not established: no as-run call recorded",
            "mask_time_range": "not established: no as-run call recorded",
            "solver": "not established: the paper does not name the solver for the "
            "synthetic examples",
            "band_hz": "not established: 1.0 Hz appears only in the station examples "
            "(Figs 6-7), not in the synthetic examples (Figs 1-5)",
            "lam": "not established: no value recorded",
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
        sources={
            "mask_band": "not established: JGR 2024 Fig. 4 records the mask variant as "
            "unconfirmed",
            "mask_amplitude": "not established: same as mask_band",
            "mask_time_range": "not established: same as mask_band",
            "solver": "JGR 2024 Fig. 4: SRTFISTA",
            "band_hz": "JGR 2024 Figs 3-4: 1.5 Hz",
            "lam": "not established: no single value recorded",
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
        sources={
            "mask_band": "not established: G3 2025 Fig. 2 is an ADAMA crust mask, "
            "site-specific, and its bounds are not recorded",
            "mask_amplitude": "not established: same as mask_band",
            "mask_time_range": "not established: same as mask_band",
            "solver": "G3 2025 Fig. 2: SRTFISTA",
            "band_hz": "G3 2025 Fig. 2: 1.5 Hz",
            "lam": "not established: no value recorded",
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
        sources={
            "mask_band": "not established: the Tectonophysics 2025 code was available "
            "on request only, with no mask parameters recorded",
            "mask_amplitude": "not established: same as mask_band",
            "mask_time_range": "not established: same as mask_band",
            "solver": "not established: the figures do not name a solver",
            "band_hz": "Tectonophysics 2025 Figs 2, S3-S5: 0.5 Hz (Fig. S4 compares "
            "0.1, 0.5 and 1 Hz)",
            "lam": "not established: no value recorded",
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
