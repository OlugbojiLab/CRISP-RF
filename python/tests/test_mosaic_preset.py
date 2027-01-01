"""The Mosaic preset returns the numbers printed in the Supplementary Information.

The three gathers reach 35 s. ``filter_rf(preset="mosaic", station=...)`` takes
every setting from the preset, so these tests fail if any of them changes: the
cut before the inversion, the reference model, the curvature grid, the mask and
its sign test, the penalty per station or the rebuild.
"""

from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio

from crisprf import filter_rf, get_preset
from crisprf.pipeline import _decon_settings

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"

# station, file, arrival time in the paper (s), nonzero cells of the model (%)
PAPER = [
    ("MY.KOM", "kom_mosaic_gather.mat", 7.35, 3.60),
    ("AU.PSA00", "psa00_mosaic_gather.mat", 7.28, 4.46),
    ("TM.SRDT", "srdt_mosaic_gather.mat", 7.31, None),
]


def gather(name):
    g = sio.loadmat(DATA / name)
    return g["radRF"].astype(float).T, g["time"].ravel(), g["bin"][:, 1]


def trough(t, stack, near=7.33, half=1.0):
    w = np.abs(t - near) <= half
    return float(t[w][np.argmin(stack[w])])


@pytest.mark.parametrize("station,name,time,nonzero", PAPER)
def test_preset_gives_the_paper_times(station, name, time, nonzero):
    d, t, rayp = gather(name)
    r = filter_rf(d, t, rayp, preset="mosaic", station=station, stack=False)
    got = trough(r.t, r.rebuilt.mean(axis=0))
    share = 100.0 * np.count_nonzero(r.model) / r.model.size
    print(f"{station}: {got:.3f} s (paper {time} s), nonzero {share:.2f}%")
    assert abs(got - time) <= 0.0051, f"{station}: {got:.3f} s, paper {time} s"
    if nonzero is not None:
        assert abs(share - nonzero) <= 0.0051, f"{station}: {share:.3f}%"

    p = r.params
    assert p["rebuild_mode"] == "as_run"
    assert p["detrend"] is False
    assert p["t_window"] == [6.0, 35.0]
    assert p["qs"] == {"qmin": -800.0, "qmax": 800.0, "nq": 600}
    assert p["mask_amplitude"] == "negative"
    assert p["model"]["target"] == 4
    assert p["lam"] == get_preset("mosaic").lam_by_station[station]


def test_a_missing_penalty_raises_and_names_the_stations():
    d, t, rayp = gather("kom_mosaic_gather.mat")
    with pytest.raises(ValueError, match=r"leaves lam open.*20 values.*MY\.KOM"):
        filter_rf(d, t, rayp, preset="mosaic")
    with pytest.raises(ValueError, match="no penalty for station 'XX.NONE'"):
        filter_rf(d, t, rayp, preset="mosaic", station="XX.NONE")
    with pytest.raises(ValueError, match="give a preset, and no lam"):
        filter_rf(d, t, rayp, preset="mosaic", station="MY.KOM", lam=0.9)


@pytest.mark.parametrize(
    "missing,name",
    [("model", "model"), ("qs", "q_grid"), ("t_window", "t_window"),
     ("detrend", "detrend"), ("rebuild_mode", "rebuild_mode"),
     ("mask_amplitude", "mask_amplitude"), ("mask_time_range", "mask_time_range")],
)
def test_an_open_setting_raises(missing, name):
    """A paper that leaves a setting open never falls back to a default."""
    d, t, rayp = gather("kom_mosaic_gather.mat")
    kw = dict(
        model={"H": [31.0, 34.0, 0.0], "Vp": [6.4, 8.1, 8.0], "Vs": [3.85, 4.5, 4.3],
               "target": 2},
        qs=np.linspace(-800.0, 800.0, 50), mask_band=(-10.0, 300.0),
        mask_amplitude="both", mask_time_range=(6.0, 35.0), t_window=None,
        detrend=False, rebuild_mode="corrected", lam=0.9, seed=1,
    )
    del kw[missing]
    with pytest.raises(ValueError, match=f"leaves {name} open"):
        filter_rf(d, t, rayp, preset="jgr2024", **kw)


def test_the_band_is_the_155_band_about_its_centre():
    """-10 to +300 about q_ref keeps the cells of +-155 about q_ref + 145."""
    from crisprf import kdiag_mask

    p = get_preset("mosaic")
    m = p.model
    t = np.arange(6.05, 35.0, 0.05)
    qs = np.linspace(*p.q_grid)
    K, q_ref = kdiag_mask(np.zeros((qs.size, t.size)), t, qs, m["H"], m["Vp"],
                          m["Vs"], m["target"], band=p.mask_band)
    centre = q_ref + 145.0
    same = (np.abs(qs[:, None] - centre[None, :]) <= 155.0) & (qs[:, None] >= 0.0)
    assert np.array_equal(K, same)


def test_deconvolution_settings_come_from_the_preset():
    use = _decon_settings(get_preset("mosaic"))
    assert use == {"method": "etmt", "fcut": 1.5, "window": 10.0, "overlap": 0.75,
                   "taper_nw": 2.5, "taper_k": 2, "binmin": 30.0, "binmax": 90.0,
                   "bindelta": 1.0, "binwidth": 8.0}


def test_the_p4_k3_method_keeps_its_tapers():
    """Through the pipeline the method must not turn back into plain ``mtc``."""
    for preset in (None, get_preset("gji2023")):
        use = _decon_settings(preset, method="mtc_p4_k3")
        assert (use["taper_nw"], use["taper_k"]) == (4.0, 3)
    assert _decon_settings(None, method="mtc_p4_k3", p=3.0)["taper_nw"] == 3.0
    plain = _decon_settings(None, method="mtc")
    assert (plain["taper_nw"], plain["taper_k"]) == (2.5, 2)
