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

import warnings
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
    "fetch_azimuths",
    "cache_folder",
    "fetch_station_events",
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


def select_arrival(arrivals, rule: str = "second"):
    """Choose one TauP arrival, by the lab rule or by the first arrival.

    ``rule="second"`` is the rule in ``matchEvents.m``: it keeps
    ``taupOutput(2)`` when two or more arrivals are returned and
    ``taupOutput(1)`` otherwise. ``rule="first"`` always keeps the earliest
    arrival.

    Measured with ObsPy ak135 on 2026-12-28, over distances 30 to 90 degrees
    and depths 0 to 600 km (50 km steps), with the default phase list
    ``("P", "PKP", "Pdiff")``: TauP returns **one** arrival in all 403 cells, so
    both rules pick the same first P and the difference is zero. Beyond about
    100 degrees the list returns Pdiff and PKP; there ``second`` picks PKP,
    130.6 to 151.2 s later than Pdiff with a slowness 0.0009 to 0.0211 s/km
    smaller. Between 0 and 30 degrees two P branches can appear (a triplication)
    and the second is up to 22 s later. The published examples use the first
    arrival's time (``matchEvents`` computes ``arrivalT`` from
    ``taupOutput(1).time``) and take only the metadata from the second arrival;
    inside 30-90 degrees the two coincide.

    Raises
    ------
    ValueError
        For an unknown ``rule``.
    """
    if rule not in ("second", "first"):
        raise ValueError(f"rule must be 'second' or 'first', got {rule!r}")
    if not arrivals:
        return None
    if rule == "first":
        return arrivals[0]
    return arrivals[1] if len(arrivals) > 1 else arrivals[0]


def _channel_component(tr):
    """``"Z"``, ``"N"``, ``"E"`` or ``None`` from the channel code."""
    channel = str(getattr(tr.stats, "channel", "") or "")
    last = channel[-1:].upper()
    if last == "Z":
        return "Z"
    if last in ("N", "1"):
        return "N"
    if last in ("E", "2"):
        return "E"
    return None


def _complete_family(stream):
    """First location with a complete Z/N/E set, as ``(location, Stream)``.

    Traces are grouped by location code. Only one location is returned: the
    first, in response order, that has exactly one trace for each of Z, N and
    E (N and E may be channel 1 and 2). A second trace for a component at that
    location, as a gap produces, makes the location incomplete. ``(None,
    None)`` means no location qualifies. This is the only place a complete
    three-component set is chosen; :func:`fetch_waveforms` and the cache
    reader both call it.
    """
    from obspy import Stream

    groups = {}
    order = []
    for tr in stream:
        loc = str(getattr(tr.stats, "location", "") or "")
        if loc not in groups:
            groups[loc] = {}
            order.append(loc)
        comp = _channel_component(tr)
        if comp is not None:
            groups[loc].setdefault(comp, []).append(tr)
    for loc in order:
        by_comp = groups[loc]
        if not all(c in by_comp for c in ("Z", "N", "E")):
            continue
        if any(len(by_comp[c]) > 1 for c in ("Z", "N", "E")):
            continue
        return loc, Stream([by_comp["Z"][0], by_comp["N"][0], by_comp["E"][0]])
    return None, None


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
    """Three-component waveforms in a window you choose.

    The window is ``event_time - before_s`` to ``event_time + after_s``.
    ``event_time`` is whatever time should sit at the centre: pass the **P
    arrival time** to centre on P, or the origin time to centre on the origin.
    The defaults are 120 s before and 300 s after, the lengths of
    ``getSACv2``'s 2 and 5 minute windows, which that function applies around
    the **origin time**, not the P arrival.

    Each channel family in ``channels`` is tried in order, and the first that
    returns a complete Z/N/E set (or Z/1/2) is returned. A station that serves
    both BH and HH therefore gives three traces, not six. Only one location
    code is returned: when a response holds several, for example 00 and 10,
    the first location in that response with a complete Z/N/E set is used and
    the other locations are ignored. Families that fail or are incomplete are
    reported in a ``RuntimeWarning``; ``None`` is returned only when no family
    gives three components.
    """
    errors = []
    for channel in channels:
        try:
            got = client.get_waveforms(
                network, station, location, channel, event_time - before_s, event_time + after_s
            )
        except Exception as exc:
            errors.append(f"{channel}: {exc}")
            continue
        if got is None or not len(got):
            errors.append(f"{channel}: no traces")
            continue
        _, trip = _complete_family(got)
        if trip is not None:
            return trip
        by_location = {}
        for tr in got:
            loc = str(getattr(tr.stats, "location", "") or "")
            by_location.setdefault(loc, []).append(str(getattr(tr.stats, "channel", "?")))
        detail = "; ".join(
            f"location {loc!r}: {sorted(names)}" for loc, names in by_location.items()
        )
        errors.append(f"{channel}: {detail or 'no components'}")
    warnings.warn(
        f"{network}.{station}: no three-component family; tried "
        + "; ".join(errors),
        RuntimeWarning,
        stacklevel=2,
    )
    return None


def fetch_azimuths(client, station: Station, channels=("BH?", "HH?"), location: str = "*"):
    """Sensor azimuths of the horizontal channels, from the station service.

    Returns a list of ``(location, channel, start, end, azimuth)``, one row per
    channel epoch. :func:`fetch_station_events` writes the azimuth of each
    record into its SAC header (``CMPAZ``), where the rotation reads it.
    """
    inventory = client.get_stations(
        network=station.network, station=station.station, location=location,
        channel=",".join(channels), level="channel",
    )
    rows = []
    for net in inventory:
        for sta in net:
            for cha in sta:
                if cha.azimuth is not None:
                    rows.append((cha.location_code or "", cha.code, cha.start_date,
                                 cha.end_date, float(cha.azimuth)))
    return rows


def _azimuth_of(tr, rows):
    """Azimuth of the channel epoch that holds the middle of ``tr``, or ``None``."""
    middle = tr.stats.starttime + 0.5 * (tr.stats.endtime - tr.stats.starttime)
    for loc, code, start, end, azimuth in rows:
        if (
            loc == (tr.stats.location or "") and code == tr.stats.channel
            and (start is None or start <= middle) and (end is None or middle <= end)
        ):
            return azimuth
    return None


def _set_azimuths(stream, rows):
    """Write ``CMPAZ`` into the headers; the numbered channels without one."""
    from obspy.core.util.attribdict import AttribDict

    unknown = []
    for tr in stream:
        if _channel_component(tr) == "Z":
            continue
        azimuth = _azimuth_of(tr, rows)
        if azimuth is not None:
            if not hasattr(tr.stats, "sac"):
                tr.stats.sac = AttribDict()
            tr.stats.sac["cmpaz"] = azimuth
        elif tr.stats.channel[-1:] in ("1", "2"):
            unknown.append(tr.stats.channel)
    return unknown


def cache_folder(cache_dir, station: Station, **request):
    """Folder that holds the cached events of one station and one request.

    It is ``cache_dir/<network>.<station>/<hash>``, where the hash is made from
    the request (window, phases, channels and so on). Another station, or the
    same station with another window, therefore never reads these files. The
    request is written to ``request.json`` in that folder.
    """
    import hashlib
    import json
    from pathlib import Path

    text = json.dumps(request, sort_keys=True, default=str)
    digest = hashlib.sha256(text.encode()).hexdigest()[:10]
    folder = Path(cache_dir) / f"{station.network}.{station.station}" / digest
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "request.json").write_text(text, encoding="utf-8")
    return folder


def fetch_waveforms_bulk(client, requests):
    """Bulk waveform fetch; ``requests`` is a list of ObsPy ``BulkWaveformRequest``."""
    return client.get_waveforms_bulk(requests)


def _cache_key(event):
    def clean(value, limit):
        text = "".join(c if c.isalnum() or c in "-._" else "_" for c in str(value))
        return text[:limit]

    event_id = clean(str(event.event_id or "").strip(), 48)
    when = clean(event.time, 40)
    return (f"{event_id}_{when}" if event_id else when) or "event"


def _write_sac_cache(folder, stream, arrival, t0: float, label: str = ""):
    """Write one SAC file per component plus a small ``meta.json``."""
    import json
    from pathlib import Path

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for tr in stream:
        comp = _channel_component(tr) or str(getattr(tr.stats, "channel", "X"))[-1]
        for name, value in (
            ("gcarc", arrival.distance_deg),
            ("baz", arrival.back_azimuth),
            ("user0", arrival.ray_param_s_per_km * 6371.0),
            ("t0", float(t0)),
        ):
            try:
                tr.stats.sac[name] = float(value)
            except AttributeError:
                from obspy.core.util.attribdict import AttribDict

                tr.stats.sac = AttribDict()
                tr.stats.sac[name] = float(value)
        try:
            tr.stats.sac.kevnm = str(label)[:16]
        except AttributeError:
            pass
        tr.write(str(folder / f"{comp}.SAC"), format="SAC")
    meta = {
        "phase": arrival.phase,
        "time": str(arrival.time),
        "label": str(label),
        "location": str(getattr(stream[0].stats, "location", "") or ""),
        "channel": str(getattr(stream[0].stats, "channel", "") or ""),
        "distance_deg": arrival.distance_deg,
        "back_azimuth": arrival.back_azimuth,
        "ray_param_s_per_km": arrival.ray_param_s_per_km,
        "travel_time": arrival.travel_time,
    }
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _read_sac_cache(folder):
    """Read a cached event, or ``None`` when the cache is incomplete."""
    import json
    from pathlib import Path

    from obspy import Stream, read

    folder = Path(folder)
    meta_path = folder / "meta.json"
    if not meta_path.is_file():
        return None
    files = sorted(folder.glob("*.SAC"))
    if len(files) < 3:
        return None
    st = Stream()
    for f in files:
        st += read(str(f), format="SAC")
    _, trip = _complete_family(st)
    if trip is None:
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return trip, meta


def fetch_station_events(
    client,
    station: Station,
    events,
    cache_dir,
    *,
    model: str = "ak135",
    phases=("P", "PKP", "Pdiff"),
    arrival_rule: str = "second",
    before_s: float = 120.0,
    after_s: float = 300.0,
    channels=("BH?", "HH?"),
    location: str = "*",
    max_workers: int = 3,
):
    """Download the waveforms for a list of events around their P arrival.

    For each event the TauP arrivals are computed, one arrival is chosen with
    :func:`select_arrival`, and the three-component waveform window is fetched
    around that arrival. At most ``max_workers`` requests run at once, and
    ``max_workers`` is capped at 3. Every event is cached on disk under
    ``cache_dir/<network>.<station>/<request>/<event>/`` (:func:`cache_folder`) as
    one SAC file per component plus ``meta.json``; a cached event is read back
    instead of downloaded, so an interrupted run can be resumed. As in
    :func:`fetch_waveforms`, one channel family and one location code are kept per
    event, so a station with both BH and HH, or with
    locations 00 and 10, yields three traces from one family and one location.
    The chosen location is recorded in ``meta.json``. The azimuths of the
    horizontal sensors come from the station service and go into the SAC
    headers. Channels 1 and 2 without an azimuth are reported as a failure.

    Parameters
    ----------
    client : ObsPy FDSN client
        Waveform client, from :func:`open_client`.
    station : Station
        Station metadata.
    events : sequence of Event
        Catalogue events.
    cache_dir : str or path-like
        Folder for the per-event cache.
    model, phases, arrival_rule
        Passed to :func:`event_arrival` and :func:`select_arrival`.
    before_s, after_s, channels, location
        Passed to :func:`fetch_waveforms`; the window is centred on the chosen
        P arrival.
    max_workers : int
        Parallel waveform requests, capped at 3.

    Returns
    -------
    records : list of dict
        One row per event with a usable three-component stream: ``event``,
        ``arrival``, ``stream`` and ``cache`` (the event's folder).
    failures : list of dict
        One row per event that could not be fetched: ``event`` and ``reason``.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cache_dir = cache_folder(
        cache_dir, station, service=str(getattr(client, "base_url", "")), model=model,
        phases=list(phases), arrival_rule=arrival_rule, before_s=float(before_s),
        after_s=float(after_s), channels=list(channels), location=location,
    )
    workers = max(1, min(3, int(max_workers)))

    records = {}
    failures = []
    pending = []
    for event in events:
        key = _cache_key(event)
        folder = cache_dir / key
        cached = _read_sac_cache(folder)
        if cached is not None:
            stream, meta = cached
            from obspy import UTCDateTime

            arrival = Arrival(
                phase=meta["phase"],
                time=UTCDateTime(meta["time"]) if meta.get("time") else None,
                distance_deg=float(meta["distance_deg"]),
                back_azimuth=float(meta["back_azimuth"]),
                ray_param_s_per_km=float(meta["ray_param_s_per_km"]),
                travel_time=float(meta["travel_time"]),
            )
            records[key] = {
                "event": event,
                "arrival": arrival,
                "stream": stream,
                "cache": str(folder),
            }
        else:
            pending.append((key, event, folder))

    def work(key, event, folder):
        arrivals = event_arrival(event, station, model=model, phases=phases)
        chosen = select_arrival(arrivals, rule=arrival_rule)
        if chosen is None:
            return key, event, None, None, "no TauP arrival"
        stream = fetch_waveforms(
            client, station.network, station.station, chosen.time,
            before_s=before_s, after_s=after_s, channels=channels, location=location,
        )
        if stream is None:
            return key, event, None, None, "no three-component waveforms"
        unknown = _set_azimuths(stream, azimuths)
        if unknown:
            return key, event, None, None, (
                "no sensor azimuth in the station metadata for " + ", ".join(unknown)
            )
        _write_sac_cache(folder, stream, chosen, before_s, str(event.event_id or event.time))
        return key, event, chosen, stream, None

    azimuths = []
    if pending:
        try:
            azimuths = fetch_azimuths(client, station, channels, location)
        except Exception as exc:
            warnings.warn(
                f"{station.network}.{station.station}: no sensor azimuths ({exc}); channels N "
                "and E are taken as 0 and 90 degrees, and channels 1 and 2 are not used",
                RuntimeWarning,
                stacklevel=2,
            )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(work, *job): job for job in pending}
            for fut in as_completed(futures):
                try:
                    key, event, chosen, stream, reason = fut.result()
                except Exception as exc:          # one bad event must not stop the run
                    key, event, _ = futures[fut]
                    chosen = stream = None
                    reason = f"{type(exc).__name__}: {exc}"
                if reason is not None:
                    failures.append({"event": event, "reason": reason})
                else:
                    records[key] = {
                        "event": event,
                        "arrival": chosen,
                        "stream": stream,
                        "cache": str(cache_dir / key),
                    }

    order = [_cache_key(e) for e in events]
    out = [records[k] for k in order if k in records]
    return out, failures
