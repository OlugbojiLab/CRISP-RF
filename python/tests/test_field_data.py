"""Field data that is not tidy: sensor azimuths, sample rates, start times, caches.

Every record below holds one pulse on Z and half of it on R, so the gather must
give R/Z = 0.5 and the P pulse at the P time.
"""

import json

import numpy as np
import pytest
from obspy import Stream, Trace, UTCDateTime
from obspy.core.inventory import Channel, Inventory, Network
from obspy.core.inventory import Station as ObsStation
from obspy.core.util.attribdict import AttribDict

from crisprf import fetch, kdiag_mask
from crisprf import preprocess as pp
from crisprf.pipeline import _jsonable

START = UTCDateTime("2020-01-01T00:00:00")
BAZ = 30.0
BEFORE, AFTER = 60.0, 100.0


def _pulse(t):
    return np.exp(-(((t - BEFORE) / 0.5) ** 2))


def _record(az=(0.0, 90.0), codes=("N", "E"), dt=0.025, late=(0.0, 0.0, 0.0), day=0,
            cmpaz=True):
    """Three components on sensors at azimuths ``az``; ``late`` delays each start, s."""
    radial = np.deg2rad(BAZ + 180.0)
    stream = Stream()
    for k, (code, shift) in enumerate(zip(("Z", *codes), late, strict=True)):
        t = np.arange(round(170.0 / dt)) * dt + shift
        y = _pulse(t) + 1e-3 * np.sin(7.0 * t) * (t < BEFORE - 5)      # a little noise before P
        if code != "Z":
            y = y * 0.5 * np.cos(np.deg2rad(az[k - 1]) - radial)
        tr = Trace(data=y)
        tr.stats.channel = "BH" + code
        tr.stats.delta = dt
        tr.stats.starttime = START + 86400 * day + shift
        tr.stats.sac = AttribDict(t0=BEFORE, gcarc=60.0 + day, baz=BAZ, user0=0.06 * 6371.0)
        if code != "Z" and cmpaz:
            tr.stats.sac.cmpaz = az[k - 1]
        stream.append(tr)
    return stream


def _gather(*streams):
    return pp.gather_from_stream(
        list(streams), before_p=BEFORE, after_p=AFTER, include_noise=10.0, nsewin=40.0,
        timedur=80.0, filt=False, snr_range=(0.0, 1e9),
    )


def _check(gather, n=1):
    assert gather.nevents == n
    for k in range(n):
        j = int(np.argmax(gather.Z[:, k]))
        assert gather.R[j, k] / gather.Z[j, k] == pytest.approx(0.5, abs=0.005)
        assert np.abs(gather.T[:, k]).max() < 0.01
        assert j * gather.dt == pytest.approx(10.0, abs=0.03)       # include_noise


@pytest.mark.parametrize(
    "az", [(0.0, 90.0), (358.0, 88.0), (300.0, 30.0), (90.0, 0.0), (20.0, 290.0)]
)
def test_rotation_follows_the_sensor_azimuths(az):
    gather, rejected = _gather(_record(az=az, codes=("1", "2")))
    assert rejected == []
    _check(gather)


def test_horizontals_that_are_not_orthogonal_are_rejected():
    gather, rejected = _gather(_record(az=(0.0, 60.0)))
    assert gather.nevents == 0 and "90 degrees apart" in rejected[0]["reason"]
    for pair in ((0.0, 60.0), (90.0, 0.0), (0.0, 180.0), (10.0, 10.0)):
        with pytest.raises(ValueError, match="right-handed"):
            pp.rotate_zne_to_zrt(np.ones(4), np.ones(4), pair, 0.0)
    pp.rotate_zne_to_zrt(np.ones(4), np.ones(4), (2.0, 89.0), 0.0)     # within 5 degrees


def test_numbered_channels_need_an_azimuth():
    gather, rejected = _gather(_record(codes=("1", "2"), cmpaz=False))
    assert gather.nevents == 0 and "CMPAZ" in rejected[0]["reason"]
    gather, rejected = _gather(_record(codes=("N", "E"), cmpaz=False))
    assert rejected == []
    _check(gather)


def test_events_with_different_sample_rates_share_one_interval():
    gather, rejected = _gather(_record(dt=0.025), _record(dt=0.05, day=1), _record(dt=0.01, day=2))
    assert rejected == []
    assert gather.dt == pytest.approx(0.01)
    _check(gather, 3)


@pytest.mark.parametrize("late", [(0.0, 2.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.51, 0.013)])
def test_components_are_aligned_on_absolute_time(late):
    stream = _record(late=late)
    stream[0].stats.sac.t0 = BEFORE - late[0]
    for tr in stream:                                 # start 5 s earlier, so all cover the window
        tr.data = np.concatenate([np.zeros(200), tr.data])
        tr.stats.starttime -= 5.0
    stream[0].stats.sac.t0 += 5.0
    gather, rejected = _gather(stream)
    assert rejected == []
    _check(gather)


def test_a_component_that_misses_the_window_is_rejected():
    gather, rejected = _gather(_record(late=(0.0, 30.0, 0.0)))
    assert gather.nevents == 0 and "component N does not cover" in rejected[0]["reason"]


class _Client:
    """A data centre with one station whose sensors point to 300 and 30 degrees."""

    base_url = "test"

    def __init__(self, azimuth=True):
        self.azimuth = azimuth
        self.downloads = 0

    def get_waveforms(self, net, sta, loc, channel, start, end):
        self.downloads += 1
        stream = _record(az=(300.0, 30.0), codes=("1", "2"), cmpaz=False)
        for tr in stream:
            tr.stats.network, tr.stats.station, tr.stats.location = net, sta, "00"
            tr.stats.starttime = start
        return stream

    def get_stations(self, network, station, location, channel, level):
        assert level == "channel"
        if not self.azimuth:
            raise RuntimeError("service unavailable")
        chans = [Channel(c, "00", 0, 0, 0, 0, azimuth=a, start_date=UTCDateTime("2000-01-01"))
                 for c, a in (("BHZ", 0.0), ("BH1", 300.0), ("BH2", 30.0))]
        return Inventory([Network(network, [ObsStation(station, 0, 0, 0, channels=chans)])], "t")


EVENT = fetch.Event(UTCDateTime("2020-01-01"), 0.0, 60.0, 30.0, 6.0, event_id="ev")


def _fetch(client, folder, station="AAA", **kw):
    sta = fetch.Station("XX", station, 0.0, 0.0, None, None)
    kw = dict(arrival_rule="first", before_s=BEFORE, after_s=AFTER, channels=("BH?",)) | kw
    return fetch.fetch_station_events(client, sta, [EVENT], folder, **kw)


def test_the_azimuth_is_fetched_and_survives_the_cache(tmp_path):
    for client in (_Client(), _Client()):
        records, failures = _fetch(client, tmp_path)
        assert failures == []
        az = {tr.stats.channel: tr.stats.sac.cmpaz for tr in records[0]["stream"]
              if tr.stats.channel != "BHZ"}
        assert az == {"BH1": 300.0, "BH2": 30.0}
        for tr in records[0]["stream"]:
            tr.stats.sac.baz = BAZ
        gather, rejected = _gather(records[0]["stream"])
        assert rejected == []
        _check(gather)
    assert client.downloads == 0                      # the second client read the cache


def test_without_station_metadata_numbered_channels_fail(tmp_path):
    with pytest.warns(RuntimeWarning, match="no sensor azimuths"):
        records, failures = _fetch(_Client(azimuth=False), tmp_path)
    assert records == [] and "BH1, BH2" in failures[0]["reason"]


def test_stations_and_windows_do_not_share_a_cache(tmp_path):
    client = _Client()
    a = _fetch(client, tmp_path)[0][0]
    b = _fetch(client, tmp_path, station="BBB")[0][0]
    c = _fetch(client, tmp_path, after_s=AFTER + 20)[0][0]
    assert client.downloads == 3
    assert len({a["cache"], b["cache"], c["cache"]}) == 3
    assert b["stream"][0].stats.station == "BBB"


def test_a_failed_event_can_be_written_to_the_run_record():
    record = _jsonable([{"event": EVENT, "reason": "no TauP arrival", "n": np.int64(3)}])
    back = json.loads(json.dumps(record))
    assert back[0]["event"]["time"].startswith("2020-01-01")
    assert back[0]["event"]["event_id"] == "ev" and back[0]["n"] == 3


def test_an_error_in_one_event_is_a_failure_not_a_crash(tmp_path, monkeypatch):
    def broken(*a, **k):
        raise ValueError("bad event")

    monkeypatch.setattr(fetch, "event_arrival", broken)
    records, failures = _fetch(_Client(), tmp_path)
    assert records == [] and "bad event" in failures[0]["reason"]


def test_the_mask_needs_the_deepest_interface():
    H = [2.8, 14.83, 13.18, 120.0, 0.0]
    Vp, Vs = [5, 6.1, 6.5, 6.9, 8.15], [2.85, 3.53, 3.71, 3.93, 4.52]
    t, q = 6 + 0.1 * np.arange(200), np.linspace(-800, 800, 200)
    kept = kdiag_mask(np.zeros((200, 200)), t, q, H, Vp, Vs, 4)[0].mean()
    assert 0.0 < kept < 0.1
    for target in (0, 1, 2, 3, 5):
        with pytest.raises(ValueError, match="deepest interface"):
            kdiag_mask(np.zeros((200, 200)), t, q, H, Vp, Vs, target)
