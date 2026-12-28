"""Fetch events and three-component waveforms from a public FDSN service.

This replaces ``irisFetch`` (Java) with ObsPy. ``obspy`` is imported inside
the functions, so the package keeps working without it; the ``fetch`` extra
installs it. No API key, e-mail address or user name is sent: the client is
created with its short service code and nothing else.

The event search mirrors ``getEqData.m`` (magnitude range, a distance annulus
around the station, the station's operating window) and the arrival selection
mirrors ``matchEvents.m`` (TauP at the event depth, back azimuth and ray
parameter from the arrival, negative depths set to zero).

Units: distance in epicentral degrees, depth in km, slowness in s/km,
magnitudes in the catalogue's preferred magnitude.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "Event",
    "Station",
    "Arrival",
    "open_client",
    "fetch_station",
    "fetch_events",
    "event_arrival",
    "select_arrival",
    "fetch_waveforms",
    "fetch_waveforms_bulk",
]

DEFAULT_SERVICE = "EARTHSCOPE"
DEFAULT_EVENT_SERVICE = "USGS"


@dataclass
class Event:
    """A catalogue event, the fields ``matchEvents`` reads."""

    time: object  # obspy.UTCDateTime
    latitude: float
    longitude: float
    depth_km: float
    magnitude: float
    event_id: str = ""

    def __post_init__(self) -> None:
        self.latitude = float(self.latitude)
        self.longitude = float(self.longitude)
        self.depth_km = float(self.depth_km)
        self.magnitude = float(self.magnitude)
        if self.depth_km < 0:
            self.depth_km = 0.0


@dataclass
class Station:
    """Station metadata needed to build the event search."""

    network: str
    station: str
    latitude: float
    longitude: float
    start_time: object
    end_time: object


@dataclass
class Arrival:
    """One predicted phase arrival at the station."""

    phase: str
    time: object  # obspy.UTCDateTime
    distance_deg: float
    back_azimuth: float
    ray_param_s_per_km: float
    travel_time: float


def open_client(service: str = DEFAULT_SERVICE):
    """Return an ObsPy FDSN client for a public service (no credentials).

    Waveforms come from ``EARTHSCOPE`` (``IRIS`` is the old name and no longer
    advertises an event service). Events come from ``USGS`` by default; pass
    another event service code (``ISC``, ``EMSC``) to :func:`fetch_events`.
    """
    from obspy.clients.fdsn import Client

    return Client(service)


def fetch_station(client, network: str, station: str, channel: str = "BHZ", location: str = "*"):
    """Return the station's metadata from the FDSN station service."""
    inv = client.get_stations(network=network, station=station, location=location, channel=channel)
    net = inv[0]
    sta = net[0]
    return Station(net.code, sta.code, sta.latitude, sta.longitude, sta.start_date, sta.end_date)


def fetch_events(
    client,
    station: Station,
    starttime,
    endtime,
    minmagnitude: float = 5.0,
    maxmagnitude: float = 9.0,
    minradius: float = 15.0,
    maxradius: float = 179.0,
    catalog: str | None = None,
):
    """Catalogue events in a distance annulus around the station.

    Mirrors ``getEqData``: ``minradius``/``maxradius`` are epicentral degrees,
    and the time window is the station's operating window unless the caller
    passes its own. Returns a list of :class:`Event`.
    """
    kwargs = dict(
        starttime=starttime,
        endtime=endtime,
        latitude=station.latitude,
        longitude=station.longitude,
        minradius=minradius,
        maxradius=maxradius,
        minmagnitude=minmagnitude,
        maxmagnitude=maxmagnitude,
    )
    if catalog:
        kwargs["catalog"] = catalog
    cat = client.get_events(**kwargs)
    events = []
    for ev in cat:
        origin = ev.preferred_origin() or (ev.origins[0] if ev.origins else None)
        mag = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
        if origin is None or origin.time is None:
            continue
        if origin.latitude is None or origin.longitude is None:
            continue
        depth = 0.0 if origin.depth is None else origin.depth / 1000.0
        events.append(
            Event(
                time=origin.time,
                latitude=origin.latitude,
                longitude=origin.longitude,
                depth_km=depth,
                magnitude=float(mag.mag) if mag is not None and mag.mag is not None else np.nan,
                event_id=str(ev.resource_id.id),
            )
        )
    return events


def event_arrival(
    event: Event,
    station: Station,
    model: str = "ak135",
    phases=("P", "PKP", "Pdiff"),
):
    """TauP arrivals for one event at one station.

    Returns a list of :class:`Arrival` sorted by travel time. Ray parameter is
    converted from TauP's s/radian to s/km by dividing by the Earth radius
    (6371.0 km), the same conversion ``sac2matv3`` applies to ``USER0``.
    """
    from obspy.geodetics import gps2dist_azimuth, kilometers2degrees
    from obspy.taup import TauPyModel

    dist_m, _, baz = gps2dist_azimuth(
        event.latitude, event.longitude, station.latitude, station.longitude
    )
    dist_deg = kilometers2degrees(dist_m / 1000.0)
    taup = TauPyModel(model=model)
    arrivals = taup.get_travel_times(
        source_depth_in_km=event.depth_km, distance_in_degree=dist_deg, phase_list=list(phases)
    )
    out = []
    for a in arrivals:
        out.append(
            Arrival(
                phase=a.name,
                time=event.time + float(a.time),
                distance_deg=float(dist_deg),
                back_azimuth=float(np.mod(baz, 360.0)),
                ray_param_s_per_km=float(a.ray_param) / 6371.0,
                travel_time=float(a.time),
            )
        )
    return out


def select_arrival(arrivals):
    """The arrival ``matchEvents`` keeps: the second if more than one, else first.

    The reference takes ``taupOutput(2)`` when two or more arrivals are
    returned and ``taupOutput(1)`` otherwise.
    """
    if not arrivals:
        return None
    return arrivals[1] if len(arrivals) > 1 else arrivals[0]


def fetch_waveforms(
    client,
    network: str,
    station: str,
    event_time,
    before_s: float = 120.0,
    after_s: float = 300.0,
    channels=("BH?", "HH?"),
    location: str = "*",
):
    """Three-component waveforms around an event origin time.

    The window is ``event_time - before_s`` to ``event_time + after_s``; the
    default matches ``getSACv2``'s 2 minutes before and 5 minutes after the P
    arrival, with the P travel time already added by the caller. Returns an
    ObsPy ``Stream`` with one trace per component, detrended later by
    :mod:`crisprf.preprocess`.
    """
    st = None
    for channel in channels:
        try:
            got = client.get_waveforms(
                network, station, location, channel, event_time - before_s, event_time + after_s
            )
        except Exception:
            got = None
        if got is not None and len(got):
            st = got if st is None else st + got
    return st


def fetch_waveforms_bulk(client, requests):
    """Bulk waveform fetch; ``requests`` is a list of ObsPy ``BulkWaveformRequest``."""
    return client.get_waveforms_bulk(requests)
