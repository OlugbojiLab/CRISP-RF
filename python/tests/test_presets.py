"""Tests for the preset table.

Every value must carry its evidence, and a value that is not established must be
``None`` with a note. The mask bands must agree with the goldens.
"""

import pytest

from crisprf import PRESETS, get_preset

FIELDS = ("mask_band", "mask_amplitude", "mask_time_range", "solver", "band_hz", "lam")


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
                assert "not established" in preset.sources[field] or "not used" in \
                    preset.sources[field] or "not recorded" in preset.sources[field]


def test_known_bands():
    assert get_preset("gji2023").mask_band == (-50.0, 50.0)
    assert get_preset("mosaic").mask_band == (-10.0, 300.0)


def test_unknown_preset_lists_names():
    with pytest.raises(KeyError) as exc:
        get_preset("nope")
    assert "gji2023" in str(exc.value)
