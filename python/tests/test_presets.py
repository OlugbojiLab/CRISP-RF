"""Tests for the preset table.

Every value must carry its evidence, and a value that is not established must be
``None`` with a note. The mask bands and the deconvolution fields must agree
with the saved evidence: driver blocks first, then exact re-runs.
"""

import pytest

from crisprf import PRESETS, get_preset

FIELDS = (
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


def test_every_preset_has_every_source():
    for name, preset in PRESETS.items():
        assert preset.name == name
        for field in FIELDS:
            assert field in preset.sources, f"{name} has no source for {field}"
            assert preset.sources[field].strip()


def test_unestablished_values_are_none_with_a_note():
    for preset in PRESETS.values():
        for field in FIELDS:
            if getattr(preset, field) is None:
                note = preset.sources[field].lower()
                assert (
                    "not established" in note
                    or "not used" in note
                    or "not recorded" in note
                ), f"{preset.name}.{field} is None but its note says {note!r}"


def test_known_bands():
    assert get_preset("gji2023").mask_band == (-50.0, 50.0)
    assert get_preset("mosaic").mask_band == (-10.0, 300.0)
    bssa = get_preset("bssa2024")
    assert bssa.mask_band == (-50.0, 50.0)
    assert bssa.mask_amplitude == "positive"
    assert "25:1:55" in bssa.sources["mask_band"]


def test_deconvolution_entries():
    gji = get_preset("gji2023")
    assert gji.decon == "mtc"
    assert (gji.taper_nw, gji.taper_k) == (2.5, 2)
    assert gji.decon_window_s is None  # standard MTCRF has no sliding window

    bssa = get_preset("bssa2024")
    assert bssa.decon == "etmt"
    assert bssa.decon_window_s == 10.0
    assert bssa.decon_overlap == 0.75
    assert (bssa.taper_nw, bssa.taper_k) == (2.5, 2)
    assert bssa.bin_width_deg == 1.0


def test_mosaic_is_split_by_region():
    by_region = get_preset("mosaic").decon_by_region
    assert by_region is not None
    for region in ("africa", "asia", "europe", "oceania", "south_america"):
        assert by_region[region] == "etmt"
    assert by_region["north_america"] == "etmt"
    assert get_preset("mosaic").decon_window_s == 10.0


def test_mosaic_records_every_filter_setting():
    p = get_preset("mosaic")
    assert p.model == {"H": (2.8, 14.83, 13.18, 120.0, 0.0),
                       "Vp": (5.0, 6.10, 6.50, 6.90, 8.15),
                       "Vs": (2.85, 3.53, 3.71, 3.93, 4.52), "target": 4}
    assert p.q_grid == (-800.0, 800.0, 600)
    assert p.t_window == p.mask_time_range == (6.0, 35.0)
    assert p.mask_amplitude == "negative"
    assert p.detrend is False
    assert p.rebuild_mode == "as_run"
    assert p.snr_range == (5.0, 12000.0)
    assert p.bin_range == (30.0, 90.0, 1.0)
    assert (len(p.lam_grid), p.lam_grid[0], p.lam_grid[-1]) == (20, 0.8, 2.7)
    assert p.lam_by_station == {"AU.KMBL": 0.8, "MY.KOM": 0.9, "AU.PSA00": 0.9,
                                "TM.SRDT": 1.0}
    assert "Waszek" in p.paper
    assert [f for f in FIELDS if p.is_open(f)] == ["lam"]


def test_unknown_preset_lists_names():
    with pytest.raises(KeyError) as exc:
        get_preset("nope")
    assert "gji2023" in str(exc.value)
