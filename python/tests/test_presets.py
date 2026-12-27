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


def test_unknown_preset_lists_names():
    with pytest.raises(KeyError) as exc:
        get_preset("nope")
    assert "gji2023" in str(exc.value)
