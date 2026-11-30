"""Cut the Jezero HiRISE DTM mosaic into tiles the cloud session and rpp.ibr.orbital_horizon can read (1.1.0).

Run on the PC (the RPP conda environment has rasterio; GDAL's Python bindings work too):

    python D:\\code\\RPP\\scripts\\dev\\orbital_horizon\\cut_dtm_tiles.py
    python cut_dtm_tiles.py --dtm D:\\rover_blocks\\dem\\m2020_trn\\JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif
                            --out D:\\rover_blocks\\dem\\m2020_trn_tiles --near-km 3 --far-km 40 --far-post 8

What it writes (``--out``):

    L0_<row>_<col>.npz   the native 1 m posts over the traverse's box plus ``--near-km`` (heights float32, NaN no data)
    L1_<row>_<col>.npz   ``--far-post`` m posts (block averages of the 1 m posts) over the box plus ``--far-km`` - the
                         crater rim 20-40 km away
    index.json           {"sphere_m", "crs", "levels": [{"post_m", "tiles": [{"file", "x0", "y0", "dx", "dy", "shape",
                         "nodata_share", "bytes"}]}]}  (x0, y0: the map corner of pixel (0, 0); dy < 0, rows north
                         to south), read by rpp.ibr.orbital_horizon.DemTiles

Every tile is at most ``--tile`` px square (8192: 268 MB as float32 before compression), so each file is under the
400 MB the cloud transfer takes.  The traverse's box comes from M20_waypoints.json through latitude and longitude:
the waypoints' easting / northing are of a projection centered on the landing latitude, the DTM's at latitude 0.

The DTM's map coordinates are checked against x = R lambda, y = R phi on its own sphere (printed); a tile whose
``nodata_share`` is high lies outside the HiRISE coverage - the MOLA blend there is coarse, and the far rim may need
a CTX model.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

DTM = r"D:\rover_blocks\dem\m2020_trn\JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif"
OUT = r"D:\rover_blocks\dem\m2020_trn_tiles"
WAYPOINTS = Path(__file__).resolve().parents[3] / "src" / "rpp" / "data" / "M20_waypoints.json"


def traverse_box(waypoints: Path):
    d = json.loads(Path(waypoints).read_text(encoding="utf-8"))
    lat = np.array([f["properties"]["lat"] for f in d["features"]], float)
    lon = np.array([f["properties"]["lon"] for f in d["features"]], float)
    return float(lat.min()), float(lat.max()), float(lon.min()), float(lon.max()), len(lat)


class Reader:
    """rasterio, else GDAL: the raster's transform (x0, dx, y0, dy), size, nodata, CRS text and a window reader."""

    def __init__(self, path: str):
        try:
            import rasterio
            from rasterio.windows import Window
            self._r = rasterio.open(path)
            t = self._r.transform
            self.x0, self.dx, self.y0, self.dy = t.c, t.a, t.f, t.e
            self.nx, self.ny = self._r.width, self._r.height
            self.nodata = self._r.nodata
            self.crs = self._r.crs.to_wkt() if self._r.crs else ""
            self.crs_dict = self._r.crs.to_dict() if self._r.crs else {}

            def read(c0, r0, w, h):
                return self._r.read(1, window=Window(c0, r0, w, h)).astype(np.float32)
            self.read = read
            self.lib = "rasterio"
        except ImportError:
            from osgeo import gdal
            self._d = gdal.Open(path)
            g = self._d.GetGeoTransform()
            self.x0, self.dx, self.y0, self.dy = g[0], g[1], g[3], g[5]
            self.nx, self.ny = self._d.RasterXSize, self._d.RasterYSize
            b = self._d.GetRasterBand(1)
            self.nodata = b.GetNoDataValue()
            self.crs = self._d.GetProjection()
            self.crs_dict = {}

            def read(c0, r0, w, h):
                return b.ReadAsArray(c0, r0, w, h).astype(np.float32)
            self.read = read
            self.lib = "gdal"


def sphere_radius(rd: Reader) -> float:
    d = rd.crs_dict or {}
    for k in ("R", "a"):
        if k in d:
            return float(d[k])
    import re
    m = re.search(r'SPHEROID\["[^"]*",\s*([0-9.]+)', rd.crs) or re.search(r'ELLIPSOID\["[^"]*",\s*([0-9.]+)', rd.crs)
    return float(m.group(1)) if m else 3396190.0


def cut_level(rd: Reader, out: Path, tag: str, box_xy, post: int, tile: int, R: float):
    """The tiles of one level: the raster's pixels inside ``box_xy`` (x_min, x_max, y_min, y_max map m), block
    averaged by ``post`` (an integer number of native posts)."""
    xmn, xmx, ymn, ymx = box_xy
    c0 = max(0, int(math.floor((xmn - rd.x0) / rd.dx)))
    c1 = min(rd.nx, int(math.ceil((xmx - rd.x0) / rd.dx)))
    r0 = max(0, int(math.floor((ymx - rd.y0) / rd.dy)))          # dy < 0: the north edge is the first row
    r1 = min(rd.ny, int(math.ceil((ymn - rd.y0) / rd.dy)))
    c1 = c0 + (c1 - c0) // post * post
    r1 = r0 + (r1 - r0) // post * post
    step = tile * post                                           # native pixels per tile side
    tiles = []
    for i, rr in enumerate(range(r0, r1, step)):
        for j, cc in enumerate(range(c0, c1, step)):
            h_ = min(step, r1 - rr)
            w_ = min(step, c1 - cc)
            if post == 1:
                a = rd.read(cc, rr, w_, h_)
                if rd.nodata is not None:
                    a[a == rd.nodata] = np.nan
                a[a < -1e30] = np.nan
            else:                                                # block averages, read in strips to keep memory low
                a = np.full((h_ // post, w_ // post), np.nan, np.float32)
                strip = post * 512
                for s0 in range(0, h_, strip):
                    sh = min(strip, h_ - s0)
                    b = rd.read(cc, rr + s0, w_, sh)
                    if rd.nodata is not None:
                        b[b == rd.nodata] = np.nan
                    b[b < -1e30] = np.nan
                    b = b[: sh // post * post, : w_ // post * post].reshape(sh // post, post, w_ // post, post)
                    with np.errstate(all="ignore"):
                        a[s0 // post: s0 // post + sh // post] = np.nanmean(b, axis=(1, 3))
            name = f"{tag}_{i:02d}_{j:02d}.npz"
            f = out / name
            np.savez_compressed(f, h=a)
            tiles.append({"file": name, "x0": rd.x0 + cc * rd.dx, "y0": rd.y0 + rr * rd.dy, "dx": rd.dx * post,
                          "dy": rd.dy * post, "shape": list(a.shape), "nodata_share": round(float(np.isnan(a).mean()), 4),
                          "bytes": f.stat().st_size})
            print(f"  {name}: {a.shape[1]} x {a.shape[0]} px, {f.stat().st_size / 1e6:.0f} MB, "
                  f"no data {100 * tiles[-1]['nodata_share']:.1f} %", flush=True)
            if f.stat().st_size >= 400e6:
                print(f"  WARNING: {name} is over 400 MB - run again with a smaller --tile", flush=True)
    return {"post_m": abs(rd.dx) * post, "tiles": tiles}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dtm", default=DTM)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--waypoints", default=str(WAYPOINTS))
    ap.add_argument("--near-km", type=float, default=3.0, help="1 m posts this far around the traverse (3)")
    ap.add_argument("--far-km", type=float, default=40.0, help="coarse posts this far around the traverse (40: the rim)")
    ap.add_argument("--far-post", type=int, default=8, help="native posts per coarse post (8 -> 8 m)")
    ap.add_argument("--tile", type=int, default=8192, help="tile side in px (8192: 268 MB before compression)")
    a = ap.parse_args(argv)
    rd = Reader(a.dtm)
    R = sphere_radius(rd)
    la0, la1, lo0, lo1, n = traverse_box(Path(a.waypoints))
    print(f"DTM {a.dtm} ({rd.lib}): {rd.nx} x {rd.ny} px, post {rd.dx:.3f} m, sphere {R:.0f} m")
    print(f"  map x = R lon: {rd.x0:.1f} m at the west edge = lon {math.degrees(rd.x0 / R):.5f} deg; "
          f"north edge lat {math.degrees(rd.y0 / R):.5f} deg")
    print(f"traverse ({n} waypoints): lat {la0:.5f} .. {la1:.5f}, lon {lo0:.5f} .. {lo1:.5f}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    x = lambda lon: R * math.radians(lon)
    y = lambda lat: R * math.radians(lat)
    levels = []
    for tag, km, post in (("L0", a.near_km, 1), ("L1", a.far_km, a.far_post)):
        m = km * 1000.0
        box = (x(lo0) - m, x(lo1) + m, y(la0) - m, y(la1) + m)
        print(f"{tag}: {abs(rd.dx) * post:.0f} m posts, {km:g} km around the traverse")
        levels.append(cut_level(rd, out, tag, box, post, a.tile, R))
    idx = {"sphere_m": R, "crs": rd.crs, "source": str(a.dtm), "levels": levels,
           "traverse_box_deg": [la0, la1, lo0, lo1],
           "note": "heights above the areoid (m); x = R lon, y = R lat (deg -> rad); rows north to south (dy < 0)"}
    (out / "index.json").write_text(json.dumps(idx, indent=1), encoding="utf-8")
    tot = sum(t["bytes"] for L in levels for t in L["tiles"])
    print(f"done: {out}\\index.json, {sum(len(L['tiles']) for L in levels)} tiles, {tot / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
