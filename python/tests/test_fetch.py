"""Tests for the FDSN fetch layer.

The offline tests use ObsPy's bundled ak135 model and geodesy only. The
network tests hit a public FDSN service and are skipped unless
``CRISPRF_NETWORK=1``; run one by hand with ``CRISPRF_NETWORK=1 pytest -k network``.
"""

import os
from pathlib import Path

import numpy as np
import pytest
from obspy import Stream, Trace, UTCDateTime
from obspy.core.event import Catalog, Magnitude, Origin
from obspy.core.event import Event as ObspyEvent
from obspy.core.inventory import Inventory, Network
from obspy.core.inventory import Station as ObsStation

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


# ---------------------------------------------------------------------------
# Offline tests with a fake FDSN client (no network)
# ---------------------------------------------------------------------------
def _trace(comp, start=None, npts=200, dt=0.05, value=1.0, net="XX", sta="TST", loc="00"):
    tr = Trace(data=np.ones(npts) * value)
    tr.stats.network = net
    tr.stats.station = sta
    tr.stats.location = loc
    tr.stats.channel = comp
    tr.stats.starttime = start or UTCDateTime("2020-01-01T00:02:00")
    tr.stats.delta = dt
    return tr


def _three(start=None):
    return Stream([_trace("BHZ", start), _trace("BHN", start), _trace("BHE", start)])


class FakeClient:
    """Minimal FDSN client: canned responses and a call log."""

    def __init__(self, waveforms=None, events=None, inventory=None):
        self.waveforms = waveforms or {}
        self.events = events
        self.inventory = inventory
        self.calls = []
        self.requests = []

    def get_waveforms(self, network, station, location, channel, start, end):
        self.calls.append(channel)
        self.requests.append((location, channel))
        got = self.waveforms.get(channel)
        if isinstance(got, Exception):
            raise got
        if got is None:
            raise Exception(f"no data for {channel}")
        return got.copy()

    def get_stations(self, **kwargs):
        return self.inventory

    def get_events(self, **kwargs):
        return self.events


def _station_inventory():
    inv = Inventory([Network("XX")])
    inv[0].stations.append(ObsStation("TST", 10.0, 20.0, 0.0, 0.0))
    return inv


def _catalog():
    cat = Catalog([ObspyEvent()])
    ev = cat[0]
    ev.origins.append(
        Origin(
            time=UTCDateTime("2020-01-01T00:00:00"),
            latitude=10.0,
            longitude=30.0,
            depth=30000.0,
        )
    )
    ev.magnitudes.append(Magnitude(mag=6.0, magnitude_type="Mww"))
    return cat


def test_fetch_station_fake_client():
    client = FakeClient(inventory=_station_inventory())
    sta = fetch.fetch_station(client, "XX", "TST")
    assert sta.network == "XX" and sta.station == "TST"
    assert sta.latitude == pytest.approx(10.0)
    assert sta.longitude == pytest.approx(20.0)


def test_fetch_events_fake_client():
    client = FakeClient(events=_catalog())
    sta = fetch.Station("XX", "TST", 0.0, 0.0, None, None)
    events = fetch.fetch_events(
        client, sta, UTCDateTime("2020-01-01"), UTCDateTime("2020-02-01"),
        minmagnitude=5.0, maxmagnitude=9.0, minradius=30.0, maxradius=90.0,
    )
    assert len(events) == 1
    ev = events[0]
    assert ev.depth_km == pytest.approx(30.0)
    assert ev.magnitude == pytest.approx(6.0)
    assert ev.latitude == pytest.approx(10.0)


def test_fetch_waveforms_takes_the_first_complete_family():
    both = Stream([_trace("BHZ"), _trace("BHN"), _trace("BHE")])
    hh = Stream([_trace("HHZ"), _trace("HHN"), _trace("HHE")])
    client = FakeClient({"BH?": both, "HH?": hh})
    st = fetch.fetch_waveforms(client, "XX", "TST", UTCDateTime("2020-01-01T00:02:00"))
    assert st is not None and len(st) == 3
    assert sorted(tr.stats.channel for tr in st) == ["BHE", "BHN", "BHZ"]
    assert client.calls == ["BH?"], "the second family must not be added"


def test_fetch_waveforms_falls_back_to_hh_when_bh_is_incomplete():
    bh = Stream([_trace("BHZ"), _trace("BHN")])
    hh = Stream([_trace("HHZ"), _trace("HHN"), _trace("HHE")])
    client = FakeClient({"BH?": bh, "HH?": hh})
    st = fetch.fetch_waveforms(client, "XX", "TST", UTCDateTime("2020-01-01T00:02:00"))
    assert st is not None and len(st) == 3
    assert sorted(tr.stats.channel for tr in st) == ["HHE", "HHN", "HHZ"]
    assert client.calls == ["BH?", "HH?"]


def test_fetch_waveforms_reports_a_server_error():
    hh = Stream([_trace("HHZ"), _trace("HHN"), _trace("HHE")])
    client = FakeClient({"BH?": RuntimeError("server down"), "HH?": hh})
    st = fetch.fetch_waveforms(client, "XX", "TST", UTCDateTime("2020-01-01T00:02:00"))
    assert st is not None and len(st) == 3
    assert client.calls == ["BH?", "HH?"]


def test_fetch_waveforms_all_fail_warns_and_returns_none():
    client = FakeClient({"BH?": RuntimeError("down"), "HH?": RuntimeError("down")})
    with pytest.warns(RuntimeWarning, match="no three-component family"):
        st = fetch.fetch_waveforms(client, "XX", "TST", UTCDateTime("2020-01-01T00:02:00"))
    assert st is None


def test_fetch_waveforms_handles_1_and_2_channels():
    st12 = Stream([_trace("BHZ"), _trace("BH1"), _trace("BH2")])
    client = FakeClient({"BH?": st12})
    st = fetch.fetch_waveforms(client, "XX", "TST", UTCDateTime("2020-01-01T00:02:00"))
    assert st is not None and len(st) == 3
    assert sorted(tr.stats.channel for tr in st) == ["BH1", "BH2", "BHZ"]


def test_fetch_waveforms_gap_splits_a_component_and_is_rejected():
    split = Stream([_trace("BHZ"), _trace("BHZ", start=UTCDateTime("2020-01-01T00:02:10")),
                    _trace("BHN"), _trace("BHE")])
    hh = Stream([_trace("HHZ"), _trace("HHN"), _trace("HHE")])
    client = FakeClient({"BH?": split, "HH?": hh})
    st = fetch.fetch_waveforms(client, "XX", "TST", UTCDateTime("2020-01-01T00:02:00"))
    assert sorted(tr.stats.channel for tr in st) == ["HHE", "HHN", "HHZ"]


def test_fetch_waveforms_returns_one_location_when_two_are_present():
    """Locations 00 and 10 in one family must not be mixed or doubled."""
    both = Stream([
        _trace("BHZ", loc="00"), _trace("BHN", loc="00"), _trace("BHE", loc="00"),
        _trace("BHZ", loc="10"), _trace("BHN", loc="10"), _trace("BHE", loc="10"),
    ])
    client = FakeClient({"BH?": both})
    st = fetch.fetch_waveforms(
        client, "XX", "TST", UTCDateTime("2020-01-01T00:02:00"), location="*",
    )
    assert st is not None and len(st) == 3
    assert {tr.stats.location for tr in st} == {"00"}
    assert sorted(tr.stats.channel for tr in st) == ["BHE", "BHN", "BHZ"]
    assert client.requests == [("*", "BH?")]


def test_fetch_waveforms_skips_an_incomplete_location():
    mixed = Stream([
        _trace("BHZ", loc="00"), _trace("BHN", loc="00"),
        _trace("BHZ", loc="10"), _trace("BHN", loc="10"), _trace("BHE", loc="10"),
    ])
    client = FakeClient({"BH?": mixed})
    st = fetch.fetch_waveforms(
        client, "XX", "TST", UTCDateTime("2020-01-01T00:02:00"), location="*",
    )
    assert st is not None and len(st) == 3
    assert {tr.stats.location for tr in st} == {"10"}


def test_fetch_waveforms_passes_a_single_location_code():
    hh = Stream([_trace("HHZ", loc="00"), _trace("HHN", loc="00"), _trace("HHE", loc="00")])
    client = FakeClient({"HH?": hh})
    st = fetch.fetch_waveforms(
        client, "XX", "TST", UTCDateTime("2020-01-01T00:02:00"),
        channels=("HH?",), location="00",
    )
    assert st is not None and len(st) == 3
    assert client.requests == [("00", "HH?")]


def test_fetch_station_events_writes_a_cache_and_resumes(tmp_path):
    ev = fetch.Event(
        time=UTCDateTime("2020-01-01T00:00:00"), latitude=10.0, longitude=30.0,
        depth_km=30.0, magnitude=6.0, event_id="ev1",
    )
    sta = fetch.Station("XX", "TST", 0.0, 0.0, None, None)
    client = FakeClient({"BH?": _three()})
    records, failures = fetch.fetch_station_events(
        client, sta, [ev], tmp_path, max_workers=3, arrival_rule="first",
    )
    assert failures == [] and len(records) == 1
    folders = [p.parent for p in tmp_path.rglob("meta.json")]
    assert len(folders) == 1
    folder = folders[0]
    assert len(list(folder.glob("*.SAC"))) == 3
    assert (folder / "meta.json").is_file()
    assert records[0]["arrival"].phase

    # A second call must read the cache and not touch the network.
    offline = FakeClient({})
    records2, failures2 = fetch.fetch_station_events(
        offline, sta, [ev], tmp_path, max_workers=3, arrival_rule="first",
    )
    assert failures2 == [] and len(records2) == 1
    assert offline.calls == []


def test_fetch_station_events_keeps_one_location_and_resumes(tmp_path):
    ev = fetch.Event(
        time=UTCDateTime("2020-01-01T00:00:00"), latitude=10.0, longitude=30.0,
        depth_km=30.0, magnitude=6.0, event_id="evloc",
    )
    sta = fetch.Station("XX", "TST", 0.0, 0.0, None, None)
    mixed = Stream([
        _trace("BHZ", loc="00"), _trace("BHN", loc="00"), _trace("BHE", loc="00"),
        _trace("BHZ", loc="10"), _trace("BHN", loc="10"), _trace("BHE", loc="10"),
    ])
    client = FakeClient({"BH?": mixed})
    records, failures = fetch.fetch_station_events(
        client, sta, [ev], tmp_path, max_workers=3, arrival_rule="first",
    )
    assert failures == [] and len(records) == 1
    stream = records[0]["stream"]
    assert len(stream) == 3
    assert {tr.stats.location for tr in stream} == {"00"}
    folder = Path(records[0]["cache"])
    assert len(list(folder.glob("*.SAC"))) == 3
    meta = (folder / "meta.json").read_text(encoding="utf-8")
    assert '"location": "00"' in meta

    offline = FakeClient({})
    records2, failures2 = fetch.fetch_station_events(
        offline, sta, [ev], tmp_path, max_workers=3, arrival_rule="first",
    )
    assert failures2 == [] and len(records2) == 1
    assert {tr.stats.location for tr in records2[0]["stream"]} == {"00"}
    assert offline.calls == []


def test_fetch_station_events_does_not_mix_bh_and_hh(tmp_path):
    ev = fetch.Event(
        time=UTCDateTime("2020-01-01T00:00:00"), latitude=10.0, longitude=30.0,
        depth_km=30.0, magnitude=6.0, event_id="evbh",
    )
    sta = fetch.Station("XX", "TST", 0.0, 0.0, None, None)
    bh = Stream([_trace("BHZ"), _trace("BHN"), _trace("BHE")])
    hh = Stream([_trace("HHZ"), _trace("HHN"), _trace("HHE")])
    client = FakeClient({"BH?": bh, "HH?": hh})
    records, failures = fetch.fetch_station_events(
        client, sta, [ev], tmp_path, max_workers=3, arrival_rule="first",
    )
    assert failures == [] and len(records) == 1
    assert client.calls == ["BH?"]
    assert sorted(tr.stats.channel for tr in records[0]["stream"]) == ["BHE", "BHN", "BHZ"]


def test_fetch_station_events_reports_a_failure(tmp_path):
    ev = fetch.Event(
        time=UTCDateTime("2020-01-01T00:00:00"), latitude=10.0, longitude=30.0,
        depth_km=30.0, magnitude=6.0, event_id="ev2",
    )
    sta = fetch.Station("XX", "TST", 0.0, 0.0, None, None)
    client = FakeClient({})
    with pytest.warns(RuntimeWarning):
        records, failures = fetch.fetch_station_events(
            client, sta, [ev], tmp_path, max_workers=3, arrival_rule="first",
        )
    assert records == []
    assert len(failures) == 1 and "three-component" in failures[0]["reason"]


def test_second_arrival_rule_is_identical_inside_30_90_degrees():
    """The lab rule never changes the pick in the 30-90 degree band."""
    from obspy.taup import TauPyModel

    model = TauPyModel(model="ak135")
    for depth in (0.0, 300.0, 600.0):
        for dist in (30.0, 60.0, 90.0):
            arrivals = model.get_travel_times(
                source_depth_in_km=depth, distance_in_degree=dist,
                phase_list=["P", "PKP", "Pdiff"],
            )
            assert len(arrivals) == 1
            assert fetch.select_arrival(arrivals, rule="second") is arrivals[0]
            assert fetch.select_arrival(arrivals, rule="first") is arrivals[0]


def test_second_arrival_rule_differs_beyond_140_degrees():
    from obspy.taup import TauPyModel

    model = TauPyModel(model="ak135")
    arrivals = model.get_travel_times(
        source_depth_in_km=0.0, distance_in_degree=150.0,
        phase_list=["P", "PKP", "Pdiff"],
    )
    assert len(arrivals) >= 2
    first = fetch.select_arrival(arrivals, rule="first")
    second = fetch.select_arrival(arrivals, rule="second")
    assert first.phase.name == "Pdiff" and second.phase.name == "PKP"
    assert second.time - first.time > 100.0


def test_select_arrival_rejects_an_unknown_rule():
    with pytest.raises(ValueError, match="rule must be"):
        fetch.select_arrival([], rule="middle")
