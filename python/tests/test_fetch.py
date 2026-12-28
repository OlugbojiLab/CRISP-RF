"""Tests for the FDSN fetch layer.

The offline tests use ObsPy's bundled ak135 model and geodesy only. The
network tests hit a public FDSN service and are skipped unless
``CRISPRF_NETWORK=1``; run one by hand with ``CRISPRF_NETWORK=1 pytest -k network``.
"""

import os

import pytest

from crisprf import fetch

NETWORK = os.environ.get("CRISPRF_NETWORK", "") == "1"
network = pytest.mark.skipif(not NETWORK, reason="set CRISPRF_NETWORK=1 to run network tests")


def test_event_negative_depth_clamped():
    e = fetch.Event(time=None, latitude=0, longitude=0, depth_km=-5, magnitude=6)
    assert e.depth_km == 0.0


def test_arrival_geometry_and_slowness_units():
    from obspy import UTCDateTime

    # Event due east of the station at the same latitude: back azimuth ~270.
    ev = fetch.Event(UTCDateTime("2020-01-01T00:00:00"), 0.0, 10.0, 30.0, 6.0)
    sta = fetch.Station("XX", "TST", 0.0, 0.0, None, None)
    arr = fetch.event_arrival(ev, sta)
    assert arr, "ak135 should return a P arrival at about 10 degrees"
    a = arr[0]
    assert a.distance_deg == pytest.approx(10.0, abs=0.2)
    # SAC back azimuth is the station-to-event direction: the event is east.
    assert a.back_azimuth == pytest.approx(90.0, abs=1.0)
    # P at 10 degrees is about 0.12 s/km
    assert 0.09 < a.ray_param_s_per_km < 0.15


def test_select_arrival_rule():
    from obspy import UTCDateTime

    ev = fetch.Event(UTCDateTime("2020-01-01T00:00:00"), 0.0, 30.0, 50.0, 6.0)
    sta = fetch.Station("XX", "TST", 0.0, 0.0, None, None)
    arr = fetch.event_arrival(ev, sta, phases=("P", "PKP", "Pdiff"))
    chosen = fetch.select_arrival(arr)
    assert chosen is (arr[1] if len(arr) > 1 else arr[0])
    assert fetch.select_arrival([]) is None


def test_no_credentials_in_client_call():
    """The module never passes user, password, email or a key to a client."""
    src = open(fetch.__file__, encoding="utf-8").read()
    for banned in ("user=", "password=", "email=", "api_key", "apikey", "token="):
        assert banned not in src


@network
def test_network_kmbl_events():
    """One hand-run network check: AU.KMBL, five events from a public centre."""
    from obspy import UTCDateTime

    wave_client = fetch.open_client("EARTHSCOPE")
    event_client = fetch.open_client(fetch.DEFAULT_EVENT_SERVICE)
    sta = fetch.fetch_station(wave_client, "AU", "KMBL", channel="BHZ")
    assert sta.latitude < 0  # southern hemisphere
    events = fetch.fetch_events(
        event_client,
        sta,
        UTCDateTime("2015-01-01"),
        UTCDateTime("2015-03-01"),
        minmagnitude=6.0,
        maxmagnitude=9.0,
        minradius=30,
        maxradius=90,
    )
    assert len(events) >= 5
    picked = events[:5]
    st = None
    for ev in picked:
        arr = fetch.event_arrival(ev, sta)
        p = fetch.select_arrival(arr)
        if p is None:
            continue
        got = fetch.fetch_waveforms(wave_client, "AU", "KMBL", p.time, channels=("BH?",))
        if got is not None and len(got):
            st = got if st is None else st + got
    assert st is not None and len(st) >= 1
