"""rover_photogrammetry.ibr.orbital_horizon - the horizon a station should see, cast through the orbital terrain model (1.1.0).

Christian, 30 Nov 2026: "for the rpv processing, try using the hirise dtm to project a long distance range map from a
station perspective. Blend this with the local stereo range reconstruction to fill in long distant holes."

Why: the sky rules and the learned sky model decide from the pictures alone where the land ends.  On hazy land 300 m
to several km away (Belva, Taylorfjellet: layered hills fading into the sky) they fail, and a clipped hilltop or a
painted-over valley is the most visible error left in the panoramas.  The orbital terrain knows where the land is.

**The data** (on the PC since Oct 2026, ``D:\\rover_blocks\\dem\\m2020_trn``): USGS's HiRISE elevation mosaic for the
Mars 2020 landing (DOI 10.5066/P9REJ9JN), ``JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_
blend40.tif``: 1 m posts, heights above the areoid (the geoid), an equirectangular projection centered at latitude 0
and longitude 0 on the sphere of 3,396,190 m (x = R lambda, y = R phi).  ``scripts/dev/orbital_horizon/
cut_dtm_tiles.py`` cuts it on the PC into tiles under 400 MB (1 m near the traverse, 8 m to the crater rim) with an
index :class:`DemTiles` reads - no GDAL needed here.  Where the mosaic has only the MOLA blend (beyond the HiRISE
coverage) the rim is coarse; a CTX model is the remedy there (the tiles' ``nodata_share`` says where it matters).

**Projection trap**: the waypoints' easting and northing are of a projection centered on the landing latitude; the
DTM's is centered at latitude 0.  Everything here goes through latitude and longitude (:func:`latlon_to_dem`).

**Placing the mast** (:func:`pivot_latlon`): the waypoint of the station's site and drive (``M20_waypoints.json``:
lat, lon, height above the areoid, roll, pitch, yaw of the rover nav frame), plus the mast pivot's position on the
rover (rover nav frame: x forward, y right, z down) turned by roll, pitch and yaw into north-east-down.  The block is
tied to the map by the station's own north / east / up vectors (``station.json``).

**The cast** (:func:`cast`): from the pivot, one ray every 0.05 deg of azimuth (7,200 rays); each steps outward
along its great circle with the step growing with range (geometric, 30 m to 40 km by default: ~2,800 steps, 20 M
DTM lookups).  At each step the elevation angle of the ground is exact on the local sphere (radius R of the areoid
under the station; observer at R + h0, ground at R + h at central angle gamma = s / R):

    e = atan2((R + h) cos(gamma) - (R + h0), (R + h) sin(gamma))

so the drop from Mars' curvature is in it (small at 10 km, about 0.2 deg at 20-30 km - several panorama pixels).  The
running maximum is the horizon; every ridge that sets a new maximum is kept with its range - the nested hazy ridges.

**Correcting the placement** (:func:`fit_placement`): heading, two tilts and a height offset, fitted to the
panorama's horizon where it is not in doubt (the edges of the measured surface, sharp crests against clear sky):
linearized, iteratively reweighted least squares on

    e_obs(a) - e_cast(a) = -dpsi e_cast'(a) + t_n cos(a) + t_e sin(a) - dh cos(e) / r(a)

**The boundary prior** (:func:`band`): a pixel clearly below the predicted horizon is land and never sky; clearly
above, sky; the band between is left to the image model.  Its half width is ``k sigma(a)`` with
sigma^2 = (sigma_pos / r(a))^2 + sigma_fit^2: a 1 m position error is 0.19 deg at 300 m but 0.02 deg at 3 km - the
prior is strongest exactly where the rules fail.  Within ``near_m`` (100 m) the 1 m DTM misses rocks; the skyline
there comes from the measured surface, so those azimuths get no prior (``r < near_m``).

Extras: :func:`far_ranges` (the true distance of the far field per azimuth, for the full 3D model's far surface),
:func:`skyline_check` (the largest gap between a finished panorama's skyline and the orbital one; clipped hilltops
flagged).
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

log = logging.getLogger(__name__)
PathLike = Union[str, Path]

MARS_SPHERE_M = 3396190.0             # the DTM's projection sphere (IAU 2000)
AZ_STEP_DEG = 0.05
S0_M, S1_M, N_STEPS = 30.0, 40000.0, 2800
NEAR_M = 100.0                        # within this the measured surface sets the skyline (the DTM misses rocks)
SIGMA_POS_M = 1.0                     # the waypoint's position error (to be checked; Christian: "on the order of a meter")
SIGMA_FIT_DEG = 0.02
BAND_K = 3.0
PIVOT_RNAV_M = (0.820, 0.553, -1.978)  # the Navcam pivot in the rover nav frame (x forward, y right, z down)
RIDGE_MIN_DEG = 0.01                  # a new maximum must beat the previous one by this to start a ridge
AREOID_RADIUS_M = 3394513.0           # 1.2.1: radius - elev_geoid along the traverse is 3,394,499 to 3,394,514 m; the 96 waypoints
#                                       from sol 1690 on hold -9999 for ``radius``, which put the rover kilometers away
TERRAIN_FOLDERS = ("msr_trn_tiles", "m2020_trn_tiles")   # under <root>/dem, in the order of DemStack (the first with a height gives it)
DEM_ROOTS_FALLBACK = (r"D:\rover_blocks\dem",)


# ------------------------------------------------------------------------------------------- the terrain model
@dataclass
class DemLevel:
    """One resolution of the terrain: tiles (heights float32, NaN = no data) with their pixel-to-map transforms."""
    post_m: float
    tiles: List[Dict[str, Any]] = field(default_factory=list)   # {"x0","y0" (map m of the corner of pixel 0,0), "dx","dy", "h", "shape"}

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Bilinear heights at map (x, y) (m, the DTM's equirectangular projection); NaN outside every tile."""
        out = np.full(np.shape(x), np.nan)
        for t in self.tiles:
            h = t["h"]() if callable(t["h"]) else t["h"]
            c = (x - t["x0"]) / t["dx"] - 0.5
            r = (y - t["y0"]) / t["dy"] - 0.5
            ny, nx = h.shape
            k = np.isnan(out) & (c >= 0) & (r >= 0) & (c <= nx - 1.001) & (r <= ny - 1.001)
            if not k.any():
                continue
            c0, r0 = np.floor(c[k]).astype(np.int64), np.floor(r[k]).astype(np.int64)
            fc, fr = c[k] - c0, r[k] - r0
            v = (h[r0, c0] * (1 - fc) * (1 - fr) + h[r0, c0 + 1] * fc * (1 - fr) + h[r0 + 1, c0] * (1 - fc) * fr
                 + h[r0 + 1, c0 + 1] * fc * fr)
            out[k] = v
        return out


class DemTiles:
    """The tiles of ``cut_dtm_tiles.py``: ``index.json`` {"sphere_m", "levels": [{"post_m", "tiles": [{"file", "x0",
    "y0", "dx", "dy", "shape"}]}]} beside ``.npz`` files (array ``h``, float32, NaN no data).  Levels are tried finest
    first; tiles load on first use."""

    def __init__(self, index: PathLike):
        self.index = Path(index)
        rec = json.loads(self.index.read_text(encoding="utf-8"))
        self.sphere_m = float(rec.get("sphere_m", MARS_SPHERE_M))
        self.levels: List[DemLevel] = []
        for lv in sorted(rec["levels"], key=lambda q: q["post_m"]):
            L = DemLevel(float(lv["post_m"]))
            for t in lv["tiles"]:
                f = self.index.parent / t["file"]
                L.tiles.append(dict(t, h=_lazy(f)))
            self.levels.append(L)

    def sample(self, x: np.ndarray, y: np.ndarray, min_post_m: float = 0.0) -> np.ndarray:
        out = np.full(np.shape(x), np.nan)
        for L in self.levels:
            if L.post_m < min_post_m and L is not self.levels[-1]:
                continue
            k = np.isnan(out)
            if not k.any():
                break
            out[k] = L.sample(x[k], y[k])
        return out


def terrain(root: Optional[PathLike] = None, folders: Sequence[str] = TERRAIN_FOLDERS) -> Optional["DemStack"]:
    """1.2.1: the terrain of the landing site as one model: the tiles of ``folders`` under ``<root>/dem``, else under
    ``RPP_SCAPES``'s ``dem``, else D:\\rover_blocks\\dem.  None where there are none (the horizon is then not checked).  Kept for
    the process: the tiles are read once."""
    from .. import env as rpp_env
    sc = (rpp_env.get("RPP_SCAPES") or "").strip()
    roots = ([Path(root) / "dem"] if root else []) + ([Path(sc) / "dem"] if sc else []) + [Path(x) for x in DEM_ROOTS_FALLBACK]
    for d in roots:
        found = [d / n / "index.json" for n in folders if (d / n / "index.json").is_file()]
        if found:
            key = tuple(map(str, found))
            if key not in _TERRAIN:
                _TERRAIN.clear()
                _TERRAIN[key] = DemStack([DemTiles(f) for f in found])
                _TERRAIN[key].name = ", ".join(f"{f.parent.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}" for f in found)
            return _TERRAIN[key]
    return None


_TERRAIN: Dict[Any, "DemStack"] = {}


class DemStack:
    """1.1.1 (Christian, 5 Dec 2026: "look into using the msr dtm to improve the horizon location and a range map from
    a given location"): several terrain models as one - the first that has a height at a place gives it.  The Mars
    Sample Return HiRISE mosaic (USGS, DOI 10.5066/P13CPYYU; ``D:\\rover_blocks\\dem\\msr_trn``, longitude 77.058 to
    77.381, latitude 18.136 to 18.588: the crater rim and the land west of it - every station from about sol 1000 on)
    goes before the Mars 2020 landing mosaic (the crater floor and the delta), whose far field there is only its MOLA
    blend.  Both are 1 m posts on the same sphere and projection; each is cut by ``cut_dtm_tiles.py`` into its own
    folder."""

    name = ""

    def __init__(self, dems: Sequence[Any]):
        self.dems = [d for d in dems if d is not None]
        if not self.dems:
            raise ValueError("no terrain model")
        self.sphere_m = float(getattr(self.dems[0], "sphere_m", MARS_SPHERE_M))

    def sample(self, x: np.ndarray, y: np.ndarray, min_post_m: float = 0.0) -> np.ndarray:
        x, y = np.asarray(x, float), np.asarray(y, float)
        out = np.full(x.shape, np.nan)
        for d in self.dems:
            k = np.isnan(out)
            if not k.any():
                break
            out[k] = d.sample(x[k], y[k], min_post_m) if min_post_m else d.sample(x[k], y[k])
        return out


def range_map(dem, lat: float, lon: float, h0: float, el_deg: Sequence[float], radius_m: Optional[float] = None,
              az_step_deg: float = 0.25, s: Optional[np.ndarray] = None, chunk: int = 360) -> Dict[str, Any]:
    """1.1.1: the range (m) of the orbital terrain from (lat, lon, h0), per azimuth (deg clockwise from north) and
    elevation ``el_deg`` (deg, any order): along each azimuth's ray over the ground the terrain's elevation angle
    rises to new maxima; a direction of elevation e meets the ground at the first step whose angle reaches e (NaN
    above the horizon: sky; and where the model has no terrain).  The same sphere and steps as :func:`cast`, so the
    horizon of the map (the highest elevation with a range) is ``cast``'s.  {"az_deg", "el_deg", "range_m" (elevations
    x azimuths), "horizon_el_deg"}."""
    R = float(radius_m or getattr(dem, "sphere_m", MARS_SPHERE_M))
    s = steps() if s is None else np.asarray(s, float)
    az = np.arange(0.0, 360.0, az_step_deg)
    el = np.radians(np.asarray(el_deg, float))
    out = np.full((len(el), len(az)), np.nan, np.float32)
    hz = np.full(len(az), np.nan)
    gam = s / R
    cg, sg = np.cos(gam)[None, :], np.sin(gam)[None, :]
    sph = getattr(dem, "sphere_m", MARS_SPHERE_M)
    for i0 in range(0, len(az), chunk):
        a = np.radians(az[i0:i0 + chunk])[:, None]
        la, lo = destination(lat, lon, a, s[None, :], R)
        x, y = latlon_to_dem(la, lo, sph)
        h = dem.sample(x.ravel(), y.ravel()).reshape(x.shape)
        e = np.arctan2((R + h) * cg - (R + h0), (R + h) * sg)
        has = np.isfinite(e)
        cm = np.maximum.accumulate(np.where(has, e, -np.pi / 2), axis=1)       # non-decreasing along the ray
        for j in range(cm.shape[0]):
            if not has[j].any():
                continue
            k = np.searchsorted(cm[j], el, side="left")                         # the first step at or above each elevation
            ok = k < len(s)
            out[ok, i0 + j] = s[np.minimum(k, len(s) - 1)][ok]
            hz[i0 + j] = np.degrees(cm[j, -1])
    return {"az_deg": az, "el_deg": np.degrees(el), "range_m": out, "horizon_el_deg": hz,
            "observer": {"lat": lat, "lon": lon, "h": h0, "radius_m": R}}


def _lazy(f: Path):
    cache: Dict[str, np.ndarray] = {}

    def get():
        if "h" not in cache:
            cache["h"] = np.load(f)["h"].astype(np.float32)
        return cache["h"]
    return get


class ArrayDem:
    """A terrain model from one array (tests, a small cut): heights ``h`` (rows north to south as a GeoTIFF), the map
    corner (x0, y0) of pixel (0, 0) and the post (dx, -dy)."""

    def __init__(self, h: np.ndarray, x0: float, y0: float, post_m: float, sphere_m: float = MARS_SPHERE_M):
        self.sphere_m = float(sphere_m)
        self.levels = [DemLevel(post_m, [{"h": np.asarray(h, np.float32), "x0": x0, "y0": y0, "dx": post_m, "dy": -post_m}])]

    def sample(self, x, y, min_post_m: float = 0.0):
        return self.levels[0].sample(np.asarray(x, float), np.asarray(y, float))


def latlon_to_dem(lat_deg, lon_deg, sphere_m: float = MARS_SPHERE_M):
    """Planetocentric latitude / east longitude (deg) -> the DTM's map (x, y) in m (equirectangular, latitude of true
    scale 0, central meridian 0).  Never use the waypoints' easting / northing: their projection is centered on the
    landing latitude."""
    return sphere_m * np.radians(lon_deg), sphere_m * np.radians(lat_deg)


def destination(lat_deg: float, lon_deg: float, az_rad: np.ndarray, s_m: np.ndarray, radius_m: float):
    """(lat, lon) deg at arc distance ``s_m`` along the great circle leaving (lat, lon) at azimuth ``az_rad`` (clockwise
    from north); broadcasts az (n, 1) against s (1, m)."""
    p1, l1 = math.radians(lat_deg), math.radians(lon_deg)
    g = np.asarray(s_m, float) / radius_m
    sp = math.sin(p1) * np.cos(g) + math.cos(p1) * np.sin(g) * np.cos(az_rad)
    p2 = np.arcsin(np.clip(sp, -1, 1))
    l2 = l1 + np.arctan2(np.sin(az_rad) * np.sin(g) * math.cos(p1), np.cos(g) - math.sin(p1) * sp)
    return np.degrees(p2), np.degrees(l2)


# ------------------------------------------------------------------------------------------- placing the mast
def waypoint(site: int, drive: int, path: Optional[PathLike] = None) -> Dict[str, Any]:
    """The properties of the waypoint of (site, drive) in ``M20_waypoints.json`` (the package's by default)."""
    if path is None:
        import rover_photogrammetry
        path = Path(rover_photogrammetry.__file__).parent / "data" / "M20_waypoints.json"
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    for f in d["features"]:
        p = f["properties"]
        if int(p.get("site", -1)) == int(site) and int(p.get("drive", -1)) == int(drive):
            return p
    raise KeyError(f"no waypoint for site {site} drive {drive}")


def rnav_to_ned(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """The rotation rover nav frame (x forward, y right, z down) -> north-east-down: Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = (math.radians(v) for v in (roll_deg, pitch_deg, yaw_deg))
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def areoid_radius(wp: Dict[str, Any]) -> float:
    """1.2.1: the areoid's radius (m) under a waypoint: its ``radius`` less its height, or :data:`AREOID_RADIUS_M` when it
    has none (missing, 0 or the table's -9999)."""
    try:
        r = float(wp.get("radius") or 0.0)
    except (TypeError, ValueError):
        r = 0.0
    return r - float(wp["elev_geoid"]) if r > 1e6 else AREOID_RADIUS_M


def pivot_latlon(wp: Dict[str, Any], pivot_rnav: Sequence[float] = PIVOT_RNAV_M) -> Dict[str, float]:
    """The mast pivot on the map: {"lat", "lon" (deg), "h" (m above the areoid), "radius" (m, the areoid under it)}
    from a waypoint's properties and the pivot's place on the rover."""
    ned = rnav_to_ned(float(wp.get("roll", 0)), float(wp.get("pitch", 0)), float(wp.get("yaw", 0))) @ np.asarray(pivot_rnav, float)
    R = areoid_radius(wp)
    lat = float(wp["lat"]) + math.degrees(ned[0] / R)
    lon = float(wp["lon"]) + math.degrees(ned[1] / (R * math.cos(math.radians(float(wp["lat"])))))
    return {"lat": lat, "lon": lon, "h": float(wp["elev_geoid"]) - float(ned[2]), "radius": R}


# ------------------------------------------------------------------------------------------- the cast
def steps(s0: float = S0_M, s1: float = S1_M, n: int = N_STEPS) -> np.ndarray:
    """Ranges growing geometrically from ``s0`` to ``s1`` (the step grows with the range)."""
    return np.geomspace(s0, s1, n)


def cast(dem, lat: float, lon: float, h0: float, radius_m: Optional[float] = None, az_step_deg: float = AZ_STEP_DEG,
         s: Optional[np.ndarray] = None, chunk: int = 600, keep_ridges: int = 8) -> Dict[str, Any]:
    """The orbital horizon from (lat, lon, h0): per azimuth (deg clockwise from north, 0 .. 360 - step) the horizon's
    elevation angle (deg) and range (m), and up to ``keep_ridges`` nested ridges (each a new maximum along the ray,
    near to far: ``ridge_el``, ``ridge_r``, NaN where fewer).  ``known_m`` (1.2.1): how far out the terrain is known without a
    gap - beyond it higher land may stand, so the horizon is only a floor there.  ``radius_m``: the local areoid radius
    (:func:`areoid_radius` of the waypoint; default the DTM's sphere)."""
    R = float(radius_m or getattr(dem, "sphere_m", MARS_SPHERE_M))
    s = steps() if s is None else np.asarray(s, float)
    az = np.arange(0.0, 360.0, az_step_deg)
    n = len(az)
    el = np.full(n, np.nan)
    rng = np.full(n, np.nan)
    known = np.zeros(n)
    rel = np.full((n, keep_ridges), np.nan)
    rr = np.full((n, keep_ridges), np.nan)
    gam = s / R
    cg, sg = np.cos(gam)[None, :], np.sin(gam)[None, :]
    lookups = 0
    sph = getattr(dem, "sphere_m", MARS_SPHERE_M)
    for i0 in range(0, n, chunk):
        a = np.radians(az[i0:i0 + chunk])[:, None]
        la, lo = destination(lat, lon, a, s[None, :], R)
        x, y = latlon_to_dem(la, lo, sph)
        h = dem.sample(x.ravel(), y.ravel()).reshape(x.shape)
        lookups += h.size
        gap = ~np.isfinite(h)
        first = np.argmax(gap, axis=1)                                 # 0 as well where there is no gap
        known[i0:i0 + chunk] = np.where(gap.any(axis=1), np.where(first > 0, s[np.maximum(first - 1, 0)], 0.0), s[-1])
        e = np.arctan2((R + h) * cg - (R + h0), (R + h) * sg)          # NaN where there is no terrain
        e = np.where(np.isfinite(e), e, -np.pi / 2)
        cm = np.maximum.accumulate(e, axis=1)
        k = np.argmax(e, axis=1)
        el[i0:i0 + chunk] = np.degrees(cm[:, -1])
        rng[i0:i0 + chunk] = s[k]
        # nested ridges: the end of every run of new maxima (rising by more than RIDGE_MIN_DEG)
        prev = np.concatenate([np.full((len(a), 1), -np.pi / 2), cm[:, :-1]], axis=1)
        new = e > prev
        nxt_new = np.concatenate([new[:, 1:], np.zeros((len(a), 1), bool)], axis=1)
        end = new & ~nxt_new & (e > -np.pi / 2 + 1e-9)
        for j in range(len(a)):
            idx = np.flatnonzero(end[j])
            if len(idx) == 0:
                continue
            ev = e[j, idx]
            keep = [idx[0]]                                          # each ridge must beat the last kept one clearly
            for q, v in zip(idx[1:], ev[1:]):
                if v > e[j, keep[-1]] + np.radians(RIDGE_MIN_DEG):
                    keep.append(q)
            keep = keep[-keep_ridges:]
            rel[i0 + j, :len(keep)] = np.degrees(e[j, keep])
            rr[i0 + j, :len(keep)] = s[keep]
        valid = np.isfinite(h).any(axis=1)
        el[i0:i0 + chunk][~valid] = np.nan
        rng[i0:i0 + chunk][~valid] = np.nan
    return {"az_deg": az, "el_deg": el, "range_m": rng, "known_m": known, "ridge_el_deg": rel, "ridge_range_m": rr,
            "observer": {"lat": lat, "lon": lon, "h": h0, "radius_m": R}, "lookups": int(lookups),
            "steps": {"s0": float(s[0]), "s1": float(s[-1]), "n": int(len(s))}}


# ------------------------------------------------------------------------------------------- the land beyond the terrain files
FAR_LAND_FILE = "far_land.json"
_FAR_LAND: Dict[str, List[Dict[str, Any]]] = {}


def see(lat: float, lon: float, h: float, radius_m: float, lat2: np.ndarray, lon2: np.ndarray, h2: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(azimuth deg from north, elevation deg, arc distance m) of the places (lat2, lon2, h2) seen from (lat, lon, h)."""
    p1, p2 = math.radians(lat), np.radians(np.asarray(lat2, float))
    d = np.radians(np.asarray(lon2, float)) - math.radians(lon)
    az = np.degrees(np.arctan2(np.sin(d) * np.cos(p2), math.cos(p1) * np.sin(p2) - math.sin(p1) * np.cos(p2) * np.cos(d))) % 360.0
    g = 2 * np.arcsin(np.sqrt(np.clip(np.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(d / 2) ** 2, 0, 1)))
    R, z = float(radius_m), np.asarray(h2, float)
    el = np.degrees(np.arctan2((R + z) * np.cos(g) - (R + h), (R + z) * np.sin(g)))
    return az, el, g * R


def far_land(path: Optional[PathLike] = None) -> List[Dict[str, Any]]:
    """The crests of ``data/far_land.json`` (read once); none without the file."""
    f = Path(path) if path else Path(__file__).resolve().parents[1] / "data" / FAR_LAND_FILE
    if str(f) not in _FAR_LAND:
        try:
            _FAR_LAND[str(f)] = list(json.loads(f.read_text(encoding="utf-8")).get("crests", []))
        except (OSError, ValueError):
            _FAR_LAND[str(f)] = []
    return _FAR_LAND[str(f)]


def far_land_stamp(path: Optional[PathLike] = None) -> str:
    """The crests in 12 characters: a station's line is found again when one of them changes."""
    import hashlib
    return hashlib.sha1(json.dumps(far_land(path), sort_keys=True).encode()).hexdigest()[:12]


def with_far_land(hz: Dict[str, Any], path: Optional[PathLike] = None) -> Dict[str, Any]:
    """1.2.1: the horizon ``hz`` of :func:`cast` with the land that stands beyond the end of the terrain files, as far as the rover's
    own pictures have shown it (``data/far_land.json``: crests of the crater's far rim and of the hills behind the near rim, placed
    by what stations up to 13 km apart see of them; they agree within about 0.03 deg).  Where a crest is known, nothing higher
    stands behind it: ``known_m`` is infinite there.  ``hz`` itself without the file."""
    crests = far_land(path)
    if not crests:
        return hz
    ob, az = hz["observer"], np.asarray(hz["az_deg"], float)
    el, rng, known = (np.array(hz[k], float) for k in ("el_deg", "range_m", "known_m"))
    for crest in crests:
        if "within_km" in crest:                                 # a crest that a hill hides from farther off (one that no file has)
            at = np.asarray([crest["seen_from"]], float)
            if see(ob["lat"], ob["lon"], ob["h"], ob["radius_m"], at[:, 0], at[:, 1], 0 * at[:, 0])[2][0] > 1000.0 * float(crest["within_km"]):
                continue
        q = np.asarray(crest["points"], float)
        a, e, s = see(ob["lat"], ob["lon"], ob["h"], ob["radius_m"], q[:, 0], q[:, 1], q[:, 2])
        for i in range(len(a) - 1):                              # from each point to the next: they are a quarter of a degree apart
            step = (a[i + 1] - a[i] + 180.0) % 360.0 - 180.0
            if not 0 < abs(step) < FAR_LAND_GAP_DEG:
                continue
            w = ((az - a[i] + 180.0) % 360.0 - 180.0) / step
            k = (w >= 0) & (w <= 1)
            d = s[i] + w * (s[i + 1] - s[i])
            k &= ~(known > d)                                    # the terrain files reach beyond it
            v = e[i] + w * (e[i + 1] - e[i])
            up = k & ~(el >= v)
            el, rng = np.where(up, v, el), np.where(up, d, rng)
            known = np.where(k, np.inf, known)
    return dict(hz, el_deg=el, range_m=rng, known_m=known)


def curvature_drop_deg(s_m: float, radius_m: float = MARS_SPHERE_M) -> float:
    """The elevation-angle drop of level ground at arc distance ``s_m`` from the sphere's curvature (about s / 2R)."""
    g = s_m / radius_m
    return -math.degrees(math.atan2(math.cos(g) - 1.0, math.sin(g)))


# ------------------------------------------------------------------------------------------- the placement fit
def fit_placement(hz: Dict[str, Any], obs_az_deg: np.ndarray, obs_el_deg: np.ndarray, weights: Optional[np.ndarray] = None,
                  iterations: int = 6, huber_deg: float = 0.05, search_deg: float = 2.0,
                  search_step_deg: float = 0.02) -> Dict[str, Any]:
    """Heading (deg, positive clockwise: the cast turned by it), north and east tilts (deg) and a height offset (m)
    that best bring the cast horizon onto the observed one (``obs_*``: the panorama's sure horizon, azimuth in the
    cast's frame); returns them with the residuals' rms before and after (deg) and the corrected horizon."""
    az, el, r = hz["az_deg"], hz["el_deg"], hz["range_m"]
    ok = np.isfinite(el) & np.isfinite(r)
    a_obs = np.asarray(obs_az_deg, float) % 360
    e_obs = np.asarray(obs_el_deg, float)
    w0 = np.ones_like(e_obs) if weights is None else np.asarray(weights, float)
    period = 360.0

    def interp(q, v):
        return np.interp(q % period, az[ok], v[ok], period=period)
    res0 = e_obs - interp(a_obs, el)
    ar = np.radians(a_obs)

    def linear_part(dpsi):
        """(t_n, t_e, dh, robust cost) for a fixed heading: the three linear terms by reweighted least squares."""
        e0 = interp(a_obs - dpsi, el)
        rq = interp(a_obs - dpsi, r)
        J = np.stack([np.cos(ar), np.sin(ar), -np.degrees(np.cos(np.radians(e0)) / rq)], 1)
        y = e_obs - e0
        w = w0.copy()
        for _ in range(3):
            A = J * w[:, None]
            x, *_ = np.linalg.lstsq(A.T @ J, A.T @ y, rcond=None)
            res = y - J @ x
            aw = np.abs(res)
            w = w0 * np.where(aw <= huber_deg, 1.0, huber_deg / np.maximum(aw, 1e-12))
        cost = float(np.sum(w0 * np.where(aw <= huber_deg, 0.5 * aw ** 2, huber_deg * (aw - 0.5 * huber_deg))))
        return x, cost
    # the heading by a search (the horizon's ridges make the cost rough in heading), then Gauss-Newton from the best
    grid = np.arange(-search_deg, search_deg + 1e-9, search_step_deg)
    costs = [linear_part(g)[1] for g in grid]
    g0 = float(grid[int(np.argmin(costs))])
    fine = np.arange(g0 - search_step_deg, g0 + search_step_deg + 1e-9, search_step_deg / 10)
    costs = [linear_part(g)[1] for g in fine]
    g0 = float(fine[int(np.argmin(costs))])
    x, _ = linear_part(g0)
    p = np.array([g0, x[0], x[1], x[2]])                         # dpsi deg, t_n deg, t_e deg, dh m
    w = w0.copy()
    for _ in range(iterations):
        q = a_obs - p[0]
        e0 = interp(q, el)
        de = (interp(q + 0.05, el) - interp(q - 0.05, el)) / 0.1
        rq = interp(q, r)
        ar = np.radians(a_obs)
        pred = e0 + p[1] * np.cos(ar) + p[2] * np.sin(ar) - np.degrees(p[3] * np.cos(np.radians(e0)) / rq)
        res = e_obs - pred
        J = np.stack([-de, np.cos(ar), np.sin(ar), -np.degrees(np.cos(np.radians(e0)) / rq)], 1)
        aw = np.abs(res)
        w = w0 * np.where(aw <= huber_deg, 1.0, huber_deg / np.maximum(aw, 1e-12))
        A = J * w[:, None]
        dp, *_ = np.linalg.lstsq(A.T @ J, A.T @ res, rcond=None)
        p = p + dp
        if np.all(np.abs(dp) < [1e-5, 1e-5, 1e-5, 1e-4]):
            break
    if linear_part(p[0])[1] > linear_part(g0)[1]:                 # Gauss-Newton walked off a ridge: keep the search's
        x, _ = linear_part(g0)
        p = np.array([g0, x[0], x[1], x[2]])
    q = a_obs - p[0]
    e0 = interp(q, el)
    rq = interp(q, r)
    ar = np.radians(a_obs)
    res = e_obs - (e0 + p[1] * np.cos(ar) + p[2] * np.sin(ar) - np.degrees(p[3] * np.cos(np.radians(e0)) / rq))
    return {"heading_deg": float(p[0]), "tilt_north_deg": float(p[1]), "tilt_east_deg": float(p[2]), "dh_m": float(p[3]),
            "rms_before_deg": float(np.sqrt(np.average(res0 ** 2, weights=w0))),
            "rms_after_deg": float(np.sqrt(np.average(res ** 2, weights=w0))), "n": int(len(e_obs))}


def corrected(hz: Dict[str, Any], fit: Dict[str, Any]) -> Dict[str, Any]:
    """The cast horizon with a placement fit applied (heading, tilts, height offset)."""
    az, el, r = hz["az_deg"], hz["el_deg"], hz["range_m"]
    ok = np.isfinite(el)
    q = az - fit["heading_deg"]
    e0 = np.interp(q % 360, az[ok], el[ok], period=360)
    r0 = np.interp(q % 360, az[ok], r[ok], period=360)
    ar = np.radians(az)
    e = e0 + fit["tilt_north_deg"] * np.cos(ar) + fit["tilt_east_deg"] * np.sin(ar) - np.degrees(fit["dh_m"] * np.cos(np.radians(e0)) / r0)
    return dict(hz, el_deg=e, range_m=r0, fit=fit)


# 1.2.1 (22 Dec 2026, tested on 32 live pictures): the horizon seated on a picture's skyline that may be wrong in places
# (hills painted over, slabs of sky left standing).  fit_placement above expects a sure skyline; here each direction has a
# Cauchy weight, the correction is held small by priors, and land ABOVE the terrain counts a tenth: the terrain files end 5 to 16
# km out, so there the terrain can only be too low.
FAR_LAND_GAP_DEG = 1.5                # points of a crest seen farther apart than this are not joined
SEAT_SCALE_DEG = 0.12                 # a direction this far off counts half
SEAT_SIGMA = {"heading_deg": 0.7, "tilt_deg": 0.15, "dh_m": 0.7}
SEAT_SEARCH_DEG = 4.0
SEAT_ABOVE_DEG, SEAT_ABOVE_WEIGHT = 0.6, 0.1
SEAT_FAR_M = 150.0                    # nearer land is not in the terrain (rocks, ledges)
SEAT_MAX_HEADING_DEG = 3.0             # the first days' headings are 2.2 deg off (Sol0009 and Sol0011_Z34 agree to 0.1 deg); later ones at most 1.4
SEAT_MIN_FAR_DEG = 60.0               # of azimuth with far land and a skyline
SEAT_AGREE_DEG, SEAT_MIN_AGREE = 0.3, 0.45  # within the first over at least this share of the far land (land beyond the files stands higher)


def seat(hz: Dict[str, Any], az_deg: Sequence[float], el_deg: Sequence[float], weight: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """The cast horizon ``hz`` moved by the small heading, tilt and height that fit it best to a picture's skyline (elevation
    ``el_deg`` at ``az_deg``, evenly spaced; NaN: unknown).  {"ok", "why" (when not), "fit" {"heading_deg", "tilt_north_deg",
    "tilt_east_deg", "dh_m"}, "el_deg", "range_m", "known_m" (the seated horizon at ``az_deg``), "far_deg", "median_abs_deg",
    "agree_deg" (of azimuth within SEAT_AGREE_DEG)}.
    Not ok: too little far land to seat it on, a heading of more than SEAT_MAX_HEADING_DEG, or no agreement."""
    a = np.asarray(az_deg, float) % 360
    line = np.asarray(el_deg, float)
    w0 = np.ones_like(line) if weight is None else np.asarray(weight, float)
    ok = np.isfinite(hz["el_deg"]) & np.isfinite(hz["range_m"])
    out: Dict[str, Any] = {"ok": False, "fit": None, "far_deg": 0.0, "median_abs_deg": None}
    if ok.sum() < 10:
        return dict(out, why="no terrain around the station")

    def at(q, k):
        v = np.asarray(hz[k], float) if k in hz else np.full(len(ok), np.nan)
        return np.interp(q % 360, hz["az_deg"][ok], v[ok], period=360)
    seen = np.isfinite(line)
    y0 = np.where(seen, line, 0.0)
    use = w0 * seen * (at(a, "range_m") > SEAT_FAR_M)
    out["far_deg"] = round(float((use > 0).mean() * 360), 1)
    if out["far_deg"] < SEAT_MIN_FAR_DEG:
        return dict(out, why=f"far land with a skyline over {out['far_deg']:.0f} deg only")
    ar = np.radians(a)
    P = np.array([1 / SEAT_SIGMA["tilt_deg"], 1 / SEAT_SIGMA["tilt_deg"], 1 / SEAT_SIGMA["dh_m"]]) ** 2
    n_eff = len(a) / 128.0                                     # neighboring directions are not independent: about 128 are
    best = None
    for g in np.arange(-SEAT_SEARCH_DEG, SEAT_SEARCH_DEG + 1e-9, 0.05):
        e0, rng = at(a - g, "el_deg"), at(a - g, "range_m")
        J, y, x = np.stack([np.cos(ar), np.sin(ar), -np.degrees(1 / rng)], 1), y0 - e0, np.zeros(3)
        for _ in range(12):
            res = y - J @ x
            w = use / (1 + (res / SEAT_SCALE_DEG) ** 2)
            w = np.where(res > SEAT_ABOVE_DEG, w * SEAT_ABOVE_WEIGHT, w)
            x = np.linalg.solve((J * w[:, None]).T @ J / SEAT_SCALE_DEG ** 2 / n_eff + np.diag(P), (J * w[:, None]).T @ y / SEAT_SCALE_DEG ** 2 / n_eff)
        res = y - J @ x
        cost = float((use * np.log1p((res / SEAT_SCALE_DEG) ** 2)).sum() / n_eff + (x ** 2 * P).sum() / 2 + (g / SEAT_SIGMA["heading_deg"]) ** 2 / 2)
        if best is None or cost < best[0]:
            best = (cost, g, x, e0 + J @ x, rng)
    _, g, x, e, rng = best
    out.update(fit={"heading_deg": round(float(g), 3), "tilt_north_deg": round(float(x[0]), 4), "tilt_east_deg": round(float(x[1]), 4), "dh_m": round(float(x[2]), 3)},
               el_deg=e, range_m=rng, known_m=at(a - g, "known_m"),
               median_abs_deg=round(float(np.median(np.abs((y0 - e)[use > 0]))), 3),
               agree_deg=round(float(((np.abs(y0 - e) < SEAT_AGREE_DEG) & (use > 0)).mean() * 360), 1))
    if abs(g) > SEAT_MAX_HEADING_DEG:
        return dict(out, why=f"the best heading correction is {g:+.2f} deg")
    if out["agree_deg"] < SEAT_MIN_AGREE * out["far_deg"]:
        return dict(out, why=f"the terrain and the skyline agree over {out['agree_deg']:.0f} of {out['far_deg']:.0f} deg only (median {out['median_abs_deg']:.2f} deg apart)")
    return dict(out, ok=True)


# ------------------------------------------------------------------------------------------- the prior
def sigma_deg(range_m: np.ndarray, sigma_pos_m: float = SIGMA_POS_M, sigma_fit_deg: float = SIGMA_FIT_DEG) -> np.ndarray:
    """The horizon's uncertainty per azimuth (deg): sqrt((sigma_pos / r)^2 + sigma_fit^2)."""
    return np.sqrt(np.degrees(sigma_pos_m / np.maximum(np.asarray(range_m, float), 1.0)) ** 2 + sigma_fit_deg ** 2)


def band(hz: Dict[str, Any], width: int, height: int, azimuth0_deg: float = 0.0, k: float = BAND_K,
         near_m: float = NEAR_M, sigma_pos_m: float = SIGMA_POS_M, sigma_fit_deg: float = SIGMA_FIT_DEG) -> np.ndarray:
    """The prior for an equirectangular picture (row 0 the zenith, the left edge of column 0 at ``azimuth0_deg``,
    azimuth growing to the right): uint8 (height, width) - 0 no prior, 1 land (clearly below), 2 sky (clearly above),
    3 the band left to the image model.  Azimuths whose horizon is nearer than ``near_m`` get no prior."""
    az, el, r = hz["az_deg"], hz["el_deg"], hz["range_m"]
    ok = np.isfinite(el) & np.isfinite(r)
    out = np.zeros((height, width), np.uint8)
    if not ok.any():
        return out
    ca = (azimuth0_deg + (np.arange(width) + 0.5) * 360.0 / width) % 360
    e = np.interp(ca, az[ok], el[ok], period=360)
    rc = np.interp(ca, az[ok], r[ok], period=360)
    sg = k * sigma_deg(rc, sigma_pos_m, sigma_fit_deg)
    row_el = 90.0 - (np.arange(height) + 0.5) * 180.0 / height
    E = row_el[:, None]
    lo, hi = (e - sg)[None, :], (e + sg)[None, :]
    out[E < lo] = 1
    out[E > hi] = 2
    out[(E >= lo) & (E <= hi)] = 3
    out[:, rc < near_m] = 0
    return out


def far_ranges(hz: Dict[str, Any], min_m: float = NEAR_M) -> Dict[str, Any]:
    """The far field's true distance per azimuth (the horizon's range; the nearest ridge beyond ``min_m`` too) - for
    the full 3D model's far surface in place of one sphere."""
    rr = hz["ridge_range_m"]
    first = np.where(rr >= min_m, rr, np.nan)
    with np.errstate(all="ignore"):
        nearest = np.nanmin(first, axis=1)
    return {"az_deg": hz["az_deg"], "horizon_m": hz["range_m"], "nearest_ridge_m": nearest}


def skyline_check(hz: Dict[str, Any], pano_az_deg: np.ndarray, pano_el_deg: np.ndarray, clip_deg: float = 0.15,
                  min_span_deg: float = 1.0, near_m: float = NEAR_M) -> Dict[str, Any]:
    """A finished panorama's skyline (elevation per azimuth, NaN unknown) against the orbital one: the largest gaps
    and the azimuth spans where the panorama's land stops more than ``clip_deg`` below the orbital horizon over at
    least ``min_span_deg`` (a clipped hilltop, a valley painted as sky).  Near azimuths (< ``near_m``) are skipped."""
    az, el, r = hz["az_deg"], hz["el_deg"], hz["range_m"]
    ok = np.isfinite(el) & np.isfinite(r)
    pa = np.asarray(pano_az_deg, float) % 360
    pe = np.asarray(pano_el_deg, float)
    e = np.interp(pa, az[ok], el[ok], period=360)
    rc = np.interp(pa, az[ok], r[ok], period=360)
    use = np.isfinite(pe) & (rc >= near_m)
    gap = np.where(use, pe - e, np.nan)                         # negative: the panorama's land is lower than the terrain's
    o = np.argsort(pa)
    pa, g = pa[o], gap[o]
    low = np.nan_to_num(g, nan=0.0) < -clip_deg
    spans = []
    i = 0
    while i < len(low):
        if low[i]:
            j = i
            while j + 1 < len(low) and low[j + 1]:
                j += 1
            if pa[j] - pa[i] >= min_span_deg:
                spans.append({"from_deg": float(pa[i]), "to_deg": float(pa[j]), "worst_deg": float(np.nanmin(g[i:j + 1]))})
            i = j + 1
        else:
            i += 1
    fin = np.isfinite(g)
    return {"max_above_deg": float(np.nanmax(g)) if fin.any() else None,
            "max_below_deg": float(-np.nanmin(g)) if fin.any() else None,
            "rms_deg": float(np.sqrt(np.nanmean(g ** 2))) if fin.any() else None,
            "clipped": spans, "flag": bool(spans)}


def save(hz: Dict[str, Any], path: PathLike) -> Path:
    """``<path>.npz`` (the arrays) and ``<path>.json`` (the rest)."""
    p = Path(path)
    arrays = {k: v for k, v in hz.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(p.with_suffix(".npz"), **arrays)
    rest = {k: v for k, v in hz.items() if not isinstance(v, np.ndarray)}
    p.with_suffix(".json").write_text(json.dumps(rest, indent=1, default=float), encoding="utf-8")
    return p.with_suffix(".npz")


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m rover_photogrammetry.ibr.orbital_horizon",
                                 description="Cast the orbital horizon of a rover stop through the DTM tiles.")
    ap.add_argument("--tiles", required=True, nargs="+", help="index.json of cut_dtm_tiles.py; several: the first with a height gives it")
    ap.add_argument("--site", type=int, required=True)
    ap.add_argument("--drive", type=int, required=True)
    ap.add_argument("--out", required=True, help="output stem (.npz and .json)")
    ap.add_argument("--waypoints", default=None)
    ap.add_argument("--az-step", type=float, default=AZ_STEP_DEG)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    wp = waypoint(a.site, a.drive, a.waypoints)
    pv = pivot_latlon(wp)
    dem = DemStack([DemTiles(x) for x in a.tiles])
    hz = cast(dem, pv["lat"], pv["lon"], pv["h"], pv["radius"], az_step_deg=a.az_step)
    hz["waypoint"] = {k: wp.get(k) for k in ("RMC", "site", "drive", "sol", "lat", "lon", "elev_geoid", "roll", "pitch", "yaw")}
    f = save(hz, a.out)
    print(f"{f}: horizon {np.nanmin(hz['el_deg']):.2f} .. {np.nanmax(hz['el_deg']):.2f} deg, ranges to "
          f"{np.nanmax(hz['range_m']) / 1000:.1f} km, {hz['lookups'] / 1e6:.1f} M lookups")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
