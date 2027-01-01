"""Take the CRUST1.0 columns below the 676 stations of the Mosaic study.

CRUST1.0 (Laske, Masters, Ma and Pasyanos, 2013) is a global crustal model on a
1-degree grid. Get it once with

    curl -O https://igppweb.ucsd.edu/~gabi/crust1/crust1.0.tar.gz
    mkdir crust1 && tar -xzf crust1.0.tar.gz -C crust1

and run this script from ``python/examples``:

    python scripts/make_station_crust.py crust1

It writes ``data/mosaic_station_crust.npz``, which notebooks 04 and 05 read:
the station names, the thickness of the eight layers above the Moho (water, ice,
three of sediment, three of crystalline crust) in km, and Vp and Vs in km/s of
these layers and of the mantle below.
"""
import csv
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


def cell(lat, lon):
    """Row and column of the 1-degree cell, counted from 90 N and 180 W.

    A station on a cell boundary takes the cell to its south and west.
    """
    row = int(np.floor(90 - lat))
    col = int(np.ceil(lon + 180)) - 1
    return min(max(row, 0), 179), col % 360


def main(folder):
    grid = {name: np.loadtxt(Path(folder) / f"crust1.{name}").reshape(180, 360, 9)
            for name in ("bnds", "vp", "vs")}
    with open(DATA / "mosaic_stations.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    at = [cell(float(r["Lat"]), float(r["Lon"])) for r in rows]
    bnds, vp, vs = (np.array([grid[k][i, j] for i, j in at]) for k in ("bnds", "vp", "vs"))
    np.savez_compressed(DATA / "mosaic_station_crust.npz",
                        station=np.array([r["Station"] for r in rows]),
                        thickness=np.round(bnds[:, :8] - bnds[:, 1:], 2), vp=vp, vs=vs)
    print(f"{len(rows)} stations written to {DATA / 'mosaic_station_crust.npz'}")


if __name__ == "__main__":
    main(sys.argv[1])
