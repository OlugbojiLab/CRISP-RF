#!/usr/bin/env python
"""Download the public CN.ULM event set and build the receiver-function gather.

One run does the whole chain, in about 45 minutes on a laptop:

1. build the catalogue: USGS (PDE-derived), 1994-12-07 to 2023-12-31,
   magnitude 5.5 to 10, epicentral distance 30 to 90 degrees;
2. download the three-component records from EarthScope, 300 s before and
   after the first iasp91 P, HH? then BH?, three requests in parallel;
3. preprocess every event with ``gather_from_stream`` (detrend, rotate to
   Z-R-T, 0.03 Hz high-pass, P at t = 0);
4. deconvolve every event with the extended-time multitaper core (10 s window,
   0.75 overlap), stack into 8-degree bins every 1 degree from 30 to 90,
   low-pass at 1.5 Hz, and keep the events with SNR >= 5;
5. write the binned gather, the per-event receiver functions (for the
   bootstrap), ten raw records for the notebook, and the event list.

Usage:
    python fetch_cn_ulm.py --out data --cache cache_cn_ulm
    python fetch_cn_ulm.py --catalogue-only

The cache holds one SAC folder per event, so an interrupted run resumes.
Requires the ``fetch`` extra (ObsPy).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from obspy import Stream, UTCDateTime, read
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees

from crisprf import cosine_lowpass, deconvolve, gather_from_stream, stack_overlapping_bins
from crisprf.bins import bin_counts, distance_edges
from crisprf.fetch import Event, Station, _cache_key, fetch_station_events

NET, STA, LAT, LON = "CN", "ULM", 50.2503, -95.875
T_START, T_END = "1994-12-07", "2023-12-31"
MINMAG, MAXMAG = 5.5, 10.0
MINDEG, MAXDEG = 30.0, 90.0
BINMIN, BINMAX, BINDELTA, BINWIDTH = 30.0, 90.0, 1.0, 8.0
SNR_KEEP = 5.0
FCUT = 1.5
DT, NS = 0.025, 24000
# Ten events used for the raw-record figure: magnitude 6.0-6.8, SNR > 10,
# a short impulsive P, distances spread from 34 to 81 degrees.
# Rule: among the events with M 6.0-6.8 and SNR > 10, keep the ten with the
# largest f3, the share of the vertical energy from -2 to 30 s that falls in
# the 3 s window -0.5 to 2.5 s around the catalogue P. This favours a short P
# and does not select on distance; the ten that result span 35 to 81 degrees.
RAW_EVENT_IDS = [
    "quakeml:earthquake.usgs.gov/fdsnws/event/1/query?eventid=us6000kcnb&format=quakeml",
    "quakeml:earthquake.usgs.gov/fdsnws/event/1/query?eventid=us10001ldx&format=quakeml",
    "quakeml:earthquake.usgs.gov/fdsnws/event/1/query?eventid=us6000f0qr&format=quakeml",
    "quakeml:earthquake.usgs.gov/fdsnws/event/1/query?eventid=us7000ghm5&format=quakeml",
    "quakeml:earthquake.usgs.gov/fdsnws/event/1/query?eventid=usp000hd4k&format=quakeml",
    "quakeml:earthquake.usgs.gov/fdsnws/event/1/query?eventid=usb000s5x1&format=quakeml",
    "quakeml:earthquake.usgs.gov/fdsnws/event/1/query?eventid=usb000ruu6&format=quakeml",
    "quakeml:earthquake.usgs.gov/fdsnws/event/1/query?eventid=usp000jkdy&format=quakeml",
    "quakeml:earthquake.usgs.gov/fdsnws/event/1/query?eventid=us6000a4yi&format=quakeml",
    "quakeml:earthquake.usgs.gov/fdsnws/event/1/query?eventid=usp000gc72&format=quakeml",
]


def build_catalogue(out: Path) -> list[Event]:
    client = Client("USGS", timeout=120)
    events: list[Event] = []
    chunks = [(1994, 2000), (2000, 2005), (2005, 2010), (2010, 2015),
              (2015, 2020), (2020, 2024)]
    for y0, y1 in chunks:
        start = UTCDateTime(T_START) if y0 == 1994 else UTCDateTime(f"{y0}-01-01")
        end = UTCDateTime(f"{y1}-01-01") if y1 < 2024 else UTCDateTime(T_END)
        for ev in client.get_events(starttime=start, endtime=end,
                                    minmagnitude=MINMAG, maxmagnitude=MAXMAG):
            origin = ev.preferred_origin() or (ev.origins[0] if ev.origins else None)
            mag = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
            if origin is None or origin.time is None or origin.latitude is None or mag is None:
                continue
            metres, _, _ = gps2dist_azimuth(LAT, LON, origin.latitude, origin.longitude)
            deg = kilometers2degrees(metres / 1000.0)
            if not (MINDEG <= deg <= MAXDEG):
                continue
            events.append(Event(time=origin.time, latitude=origin.latitude,
                                longitude=origin.longitude,
                                depth_km=(origin.depth or 0.0) / 1000.0,
                                magnitude=float(mag.mag),
                                event_id=str(ev.resource_id.id)))
    events.sort(key=lambda e: e.time)
    np.savez(out / "catalogue.npz",
             time=np.array([str(e.time) for e in events]),
             lat=np.array([e.latitude for e in events]),
             lon=np.array([e.longitude for e in events]),
             depth=np.array([e.depth_km for e in events]),
             mag=np.array([e.magnitude for e in events]),
             event_id=np.array([e.event_id for e in events]))
    print(f"catalogue: {len(events)} events in the distance and magnitude range", flush=True)
    return events


def load_catalogue(path: Path) -> list[Event]:
    z = np.load(path)
    return [Event(time=UTCDateTime(str(t)), latitude=float(la), longitude=float(lo),
                  depth_km=float(d), magnitude=float(m), event_id=str(eid))
            for t, la, lo, d, m, eid in zip(z["time"], z["lat"], z["lon"],
                                            z["depth"], z["mag"], z["event_id"],
                                            strict=False)]


def download(events: list[Event], cache: Path) -> None:
    station = Station(NET, STA, LAT, LON, UTCDateTime(T_START), UTCDateTime(T_END))
    client = Client("EARTHSCOPE", timeout=120)
    for y0, y1 in [(1994, 2000), (2000, 2005), (2005, 2010), (2010, 2015),
                   (2015, 2020), (2020, 2024)]:
        chunk = [e for e in events if y0 <= e.time.year < y1]
        t0 = time.time()
        records, failures = fetch_station_events(
            client, station, chunk, str(cache), model="iasp91", phases=("P",),
            arrival_rule="first", before_s=300.0, after_s=300.0,
            channels=("HH?", "BH?"), max_workers=3)
        minutes = (time.time() - t0) / 60
        print(f"download {y0}-{y1}: {len(records)} records, {len(failures)} failures, "
              f"{minutes:.1f} min", flush=True)


def regularise(stream: Stream) -> Stream:
    """Resample to 40 sps and 600 s, as the reference preprocessing does."""
    out = Stream()
    for tr in stream:
        y = np.asarray(tr.data, dtype=float)
        t_old = np.arange(y.size) * tr.stats.delta
        t_new = np.arange(NS) * DT
        z = np.interp(t_new, t_old, y, left=0.0, right=0.0)
        tr2 = tr.copy()
        tr2.data = z
        tr2.stats.delta = DT
        tr2.stats.npts = NS
        out += tr2
    return out


def preprocess(cache: Path, catalogue: dict[str, tuple[str, float]], lead: float = 10.0) -> dict:
    cols = {k: [] for k in ("R", "T", "Z", "N")}
    dist, slow, baz, snr, mag, when, eid = [], [], [], [], [], [], []
    folders = sorted((p.parent for p in cache.rglob("meta.json")), key=lambda p: p.name)
    t0 = time.time()
    for n, folder in enumerate(folders):
        stream = Stream()
        for f in sorted(folder.iterdir()):
            if f.suffix.upper() == ".SAC":
                stream += read(str(f), format="SAC")
        if len(stream) != 3:
            continue
        try:
            g, rejected = gather_from_stream(
                [regularise(stream)], before_p=300.0, after_p=300.0,
                include_noise=lead, nsewin=80.0, timedur=120.0, filt=True,
                rotation="zrt", dist_range=(MINDEG, MAXDEG), snr_range=(0.0, 1e9))
        except Exception:
            continue
        if g.nevents != 1:
            continue
        for k in cols:
            cols[k].append(getattr(g, k)[:, 0])
        dist.append(g.distance[0])
        slow.append(g.slowness[0])
        baz.append(g.back_azimuth[0])
        snr.append(float(g.snr[0]) if g.snr is not None else np.nan)
        meta = catalogue.get(folder.name)
        if meta is None:
            when.append("")
            mag.append(np.nan)
            eid.append("")
        else:
            when.append(meta[0])
            mag.append(meta[1])
            eid.append(meta[2])
        if (n + 1) % 200 == 0:
            print(f"preprocess {n + 1}/{len(folders)} kept {len(dist)}, "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
    return {k: np.column_stack(v) for k, v in cols.items()} | {
        "dt": np.array(DT), "distance": np.array(dist), "slowness": np.array(slow),
        "back_azimuth": np.array(baz), "snr": np.array(snr),
        "magnitude": np.array(mag), "time": np.array(when), "event_id": np.array(eid)}


def p_at_edges(dist, slow):
    edges = distance_edges(BINMIN, BINMAX, BINDELTA)
    xu, iu = np.unique(np.asarray(dist, float), return_index=True)
    yu = np.asarray(slow, float)[iu]
    x = edges[:-1]
    out = np.interp(x, xu, yu)
    low, high = x < xu[0], x > xu[-1]
    if low.any():
        out[low] = yu[0] + (yu[1] - yu[0]) / (xu[1] - xu[0]) * (x[low] - xu[0])
    if high.any():
        out[high] = yu[-1] + (yu[-1] - yu[-2]) / (xu[-1] - xu[-2]) * (x[high] - xu[-1])
    return out


def postprocess(stacked_r, dt, fcut):
    scale = 2.0 * (1.0 / (2.0 * dt)) / fcut
    out = np.zeros_like(stacked_r, dtype=float)
    for ib in range(stacked_r.shape[1]):
        filt, _ = cosine_lowpass(stacked_r[:, ib], fcut, dt)
        out[:, ib] = scale * np.fft.fftshift(np.real(np.fft.ifft(filt)))
    return out


def build(g: dict, out: Path, lead: float = 10.0) -> None:
    edges = distance_edges(BINMIN, BINMAX, BINDELTA)
    R, T, Z, N = g["R"], g["T"], g["Z"], g["N"]
    dt, dist, slow, snr = float(g["dt"]), g["distance"], g["slowness"], g["snr"]
    mag, when, eid = g["magnitude"], g["time"], g["event_id"]
    pfixed = p_at_edges(dist, slow)

    i2 = np.where(snr >= 2)[0]
    D = deconvolve(R[:, i2], T[:, i2], Z[:, i2], N[:, i2], dt,
                   method="etmt_se", window=10.0, overlap=0.75)
    print(f"per-event receiver functions: {D.rad_rf.shape[1]} events", flush=True)

    sel = np.where(snr[i2] >= SNR_KEEP)[0]
    sr, st = stack_overlapping_bins(D.rad_rf[:, sel], D.trans_rf[:, sel],
                                    D.var_r[:, sel], D.var_t[:, sel], edges, BINWIDTH,
                                    dist[i2][sel])
    keep = np.isfinite(sr).all(0)
    X = postprocess(sr[:, keep], dt, FCUT).T
    p = pfixed[keep]
    counts = bin_counts(dist[i2][sel], edges, BINWIDTH)
    np.savez(out / "cn_ulm_binned_gather.npz", t=D.time, X=X, p=p,
             dist=dist[i2][sel], snr=snr[i2][sel], magnitude=mag[i2][sel],
             time=when[i2][sel], event_id=eid[i2][sel], counts=counts,
             fcut=np.array(FCUT), edges=edges)
    np.savez(out / "cn_ulm_per_event.npz", time=D.time,
             hr=D.rad_rf[:, sel], ht=D.trans_rf[:, sel], vr=D.var_r[:, sel],
             vt=D.var_t[:, sel], dist=dist[i2][sel], slow=slow[i2][sel],
             snr=snr[i2][sel], magnitude=mag[i2][sel], event_time=when[i2][sel],
             event_id=eid[i2][sel], p_bins=p, edges=edges, dt=np.array(dt))
    print(f"binned gather: {X.shape[0]} traces, {counts.size} bins, "
          f"{sel.size} events kept", flush=True)

    index = {str(e): i for i, e in enumerate(eid)}
    pick = [index[e] for e in RAW_EVENT_IDS if e in index]
    if len(pick) < 8:
        raise SystemExit(f"only {len(pick)} of the ten raw events are in the gather")
    # The record axis, not the lag axis of a receiver function. The cut starts
    # include_noise (``lead``, 10 s by default) before P, so P is at 0. The arrays are the padded
    # deconvolution input (8192 samples); the notebook draws -10 to 30 s.
    tax = -lead + dt * np.arange(Z.shape[0])
    np.savez(out / "cn_ulm_raw.npz",
             Z=Z[:, pick].astype("float32"), R=R[:, pick].astype("float32"),
             T=T[:, pick].astype("float32"), N=N[:, pick].astype("float32"),
             t=tax.astype("float32"), dt=np.array(dt),
             distance=dist[pick].astype("float32"), slowness=slow[pick].astype("float32"),
             back_azimuth=g["back_azimuth"][pick].astype("float32"),
             snr=snr[pick].astype("float32"), magnitude=mag[pick].astype("float32"),
             event_time=when[pick], event_id=eid[pick])

    with open(out / "cn_ulm_events.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["network", "station", "data_centre", "role", "event_id", "time",
                    "latitude", "longitude", "depth_km", "magnitude",
                    "distance_deg", "slowness_s_per_km", "snr"])
        cat = np.load(out / "catalogue.npz")
        meta = {str(e): i for i, e in enumerate(cat["event_id"])}
        for i in pick:
            k = meta.get(str(eid[i]))
            if k is None:
                continue
            w.writerow([NET, STA, "EarthScope", "raw record", eid[i], cat["time"][k],
                        cat["lat"][k], cat["lon"][k], cat["depth"][k], cat["mag"][k],
                        dist[i], slow[i], snr[i]])
        for i in i2[sel]:
            k = meta.get(str(eid[i]))
            if k is None:
                continue
            w.writerow([NET, STA, "EarthScope", "binned gather", eid[i], cat["time"][k],
                        cat["lat"][k], cat["lon"][k], cat["depth"][k], cat["mag"][k],
                        dist[i], "", snr[i]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data", help="folder for the output files")
    ap.add_argument("--cache", default="cache_cn_ulm", help="SAC cache folder")
    ap.add_argument("--catalogue-only", action="store_true",
                    help="build the catalogue and stop")
    ap.add_argument("--skip-download", action="store_true",
                    help="use the existing cache")
    ap.add_argument("--lead", type=float, default=10.0,
                    help="start of the signal window, seconds before P")
    ap.add_argument("--keep-traces", action="store_true",
                    help="also write gather_all.npz (about 0.8 GB) for wavenull_cn_ulm.py")
    args = ap.parse_args()
    out, cache = Path(args.out), Path(args.cache)
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    cat_path = out / "catalogue.npz"
    events = load_catalogue(cat_path) if cat_path.exists() else build_catalogue(out)
    if args.catalogue_only:
        return
    if not args.skip_download:
        download(events, cache)
    cat = np.load(cat_path)
    catalogue = {_cache_key(Event(time=UTCDateTime(str(t)), latitude=float(la),
                                  longitude=float(lo), depth_km=float(d),
                                  magnitude=float(m), event_id=str(eid))):
                 (str(t), float(m), str(eid))
                 for t, la, lo, d, m, eid in zip(cat["time"], cat["lat"], cat["lon"],
                                                 cat["depth"], cat["mag"], cat["event_id"],
                                                 strict=False)}
    g = preprocess(cache, catalogue, args.lead)
    if args.keep_traces:
        np.savez(out / "gather_all.npz", **g, edges=distance_edges(BINMIN, BINMAX, BINDELTA))
        print("wrote gather_all.npz", flush=True)
    build(g, out, args.lead)
    with open(out / "fetch_cn_ulm.json", "w") as fh:
        json.dump({"events_preprocessed": int(g["distance"].size),
                   "snr_ge5": int(np.sum(g["snr"] >= SNR_KEEP)),
                   "cache": str(cache)}, fh, indent=1)
    print("wrote the gather, the per-event functions and the event list to", out, flush=True)


if __name__ == "__main__":
    main()
