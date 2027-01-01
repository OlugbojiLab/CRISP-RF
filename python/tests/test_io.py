"""Round-trip tests for the lab ``_RF.mat`` layout."""

import numpy as np
import pytest
from conftest import EXAMPLES

from crisprf import DeconResult, load_rf, save_rf


def test_load_repository_gathers():
    for name in ("kmbl_gji_fig7_gather.mat", "psa00_mosaic_gather.mat", "kom_mosaic_gather.mat"):
        res = load_rf(EXAMPLES / name)
        assert res.domain == "time"
        assert res.bin is not None and res.bin.shape[1] == 2
        assert res.rad_rf.shape[1] == res.bin.shape[0]
        assert res.time.size == res.rad_rf.shape[0]
        assert np.all(np.isfinite(res.rad_rf))
        # the missing fields load as zeros with the radRF shape
        assert res.trans_rf.shape == res.rad_rf.shape
        assert not np.any(res.trans_rf)
        assert not np.any(res.var_r)


def test_save_load_roundtrip(tmp_path):
    src = load_rf(EXAMPLES / "kmbl_gji_fig7_gather.mat")
    nwaves = src.rad_rf.shape[1]
    result = DeconResult(
        time=src.time,
        rad_rf=src.rad_rf,
        trans_rf=src.rad_rf * 0.5,
        var_r=np.full((src.time.size, nwaves), 1.5),
        var_t=np.full((src.time.size, nwaves), 2.5),
        bin=src.bin,
        domain="time",
    )
    path = tmp_path / "roundtrip_RF.mat"
    save_rf(path, result, meta={"station": "AU.KMBL", "method": "mtc"})
    back = load_rf(path)
    np.testing.assert_array_equal(back.time, result.time)
    np.testing.assert_array_equal(back.bin, result.bin)
    np.testing.assert_array_equal(back.rad_rf, result.rad_rf)
    np.testing.assert_array_equal(back.trans_rf, result.trans_rf)
    np.testing.assert_array_equal(back.var_r, result.var_r)
    np.testing.assert_array_equal(back.var_t, result.var_t)


def test_save_rf_needs_a_bin_table(tmp_path):
    result = DeconResult(
        time=np.arange(5.0),
        rad_rf=np.zeros((5, 2)),
        trans_rf=np.zeros((5, 2)),
        var_r=np.zeros((5, 2)),
        var_t=np.zeros((5, 2)),
        bin=None,
        domain="frequency",
    )
    with pytest.raises(ValueError, match="bin table"):
        save_rf(tmp_path / "bad.mat", result)


def test_load_rejects_a_non_rf_file(tmp_path):
    path = tmp_path / "other.mat"
    np.save(path.with_suffix(".npy"), np.zeros(3))
    import scipy.io as sio

    sio.savemat(path, {"x": np.zeros(3)})
    with pytest.raises(ValueError, match="not a lab _RF.mat"):
        load_rf(path)
