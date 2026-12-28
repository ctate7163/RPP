"""
``mars2020_stations.json``: the viewer's station list with each station's waypoint, block and product versions.

Christian, 15 Dec 2026 (14:35-14:51): "add the waypoint info now ... Call it mars2020_stations.json instead of
panos.json ... Include also the date and version number on which the 3d products were generated ... and include the
block name from which the 3d model was made ... Remove [the old name's] lines" - and "reads like it has one line.
please add returns for each line".  1.1.5.dev24: :func:`rover_photogrammetry.ibr.web.publish` writes it at every publish (the one-off script of
15 Dec, ``make_mars2020_stations_v3.py``, did it once).  ``panos.json`` is still written beside it, the same list,
for one release (pages and links that read it keep working).

Each station entry gets, from its output folder and the mission's waypoint table:

``waypoint``
    the waypoint the station stands on (site, drive, RMC, sol, lon, lat, elevation, radius, easting, northing, the
    rover's roll / pitch / yaw / tilt, odometry, note); ``match`` is "exact" or "nearest drive"
``station``
    {"key": "S011D0108", "site", "drive"}
``block``
    the aligned block the 3D model was made from (its folder name; the dense cloud's workspace and terrain source)
``products``
    when and with which RPP the station's products were made: the entry's ``rendered`` and ``rpp``, and each step's
    (mesh, ods, ...) version, finish time and code key from the station's ``step_*.json``

A station whose folder, waypoint or block is not found gets what is found and a ``missing`` list.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..ondisk import VERSION_KEY      # the pre-1.0 spelling of "rpp" (rover_photogrammetry.ondisk keeps it)

STATIONS_FILE = "mars2020_stations.json"
WP_KEYS = ("RMC", "site", "drive", "sol", "lon", "lat", "elev_geoid", "radius", "easting", "northing",
           "roll", "pitch", "yaw", "tilt", "dist_total_m", "final", "Note")
LEGACY_KEYS = (VERSION_KEY,)          # kept in panos.json for one release, never here
BLOCK_RE = re.compile(r"(mars2020_sol_\d+_\w+)")
FIELDS = {"waypoint": "the mission waypoint (M20_waypoints): lon / lat in degrees east / north (planetocentric), "
                      "elev_geoid and radius in meters, easting / northing in the mission map frame, rover roll / "
                      "pitch / yaw / tilt in degrees; match: exact, or the site's nearest drive",
          "station": "the station's site and drive",
          "block": "the aligned block the 3D model was made from",
          "products": "rendered_utc and rpp_version: when and with which RPP the station's 3D products were made; "
                      "steps: each step's own version, finish time and code key"}


def _load(p: Path) -> Optional[Dict[str, Any]]:
    try:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def station_site_drive(folder: Path, entry: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    """(site, drive) from the folder's station.json (also with_rover/), else an S011D0108 in the entry."""
    for f in (folder / "station.json", folder / "with_rover" / "station.json"):
        st = _load(f) or {}
        if st.get("site") is not None and st.get("drive") is not None:
            try:
                return int(st["site"]), int(st["drive"])
            except (TypeError, ValueError):
                pass
        for k in ("key", "label", "station"):
            m = re.search(r"S(\d{3})D(\d{4})", str(st.get(k) or ""))
            if m:
                return int(m.group(1)), int(m.group(2))
    m = re.search(r"S(\d{3})D(\d{4})", json.dumps({k: entry.get(k) for k in ("id", "title", "map", "variants")}))
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def waypoint_of(wp: Optional[Dict[str, Any]], site: int, drive: int) -> Optional[Dict[str, Any]]:
    """The waypoint fields of (site, drive) - the last exact one, else the site's nearest drive - or None."""
    if not wp:
        return None
    from ..waypoints.table import _int, _props, waypoint_for_site_drive
    f = waypoint_for_site_drive(wp, site, drive)
    if not f:
        return None
    p = _props(f)
    out = {k: p[k] for k in WP_KEYS if k in p}
    exact = _int(p, "site") == site and _int(p, "drive") == drive
    out["match"] = "exact" if exact else "nearest drive"
    if not exact:
        out["station_drive"] = int(drive)
    return out


def block_of(folder: Path) -> Dict[str, Any]:
    """The block folder's name and the dense workspace, from the station's step and dense records."""
    out: Dict[str, Any] = {}
    for sub in (folder, folder / "with_rover"):
        for name in ("step_mesh.json", "step_ods.json", "step_dense.json"):
            argv = (_load(sub / name) or {}).get("argv") or []
            hit = next((BLOCK_RE.search(str(a)) for a in argv if BLOCK_RE.search(str(a))), None)
            if hit:
                out["name"] = hit.group(1)
                break
        if "name" in out:
            break
    dw = _load(folder / "dense_workspace.json") or {}
    m = BLOCK_RE.search(str(dw.get("points") or ""))
    if m and "name" not in out:
        out["name"] = m.group(1)
    if dw.get("block_workspace"):
        out["dense_workspace"] = dw["block_workspace"]
    if dw.get("terrain"):
        out["terrain_from"] = dw["terrain"]
    return out


def products_of(entry: Dict[str, Any], folder: Path) -> Dict[str, Any]:
    out = {"rendered_utc": entry.get("rendered"), "published": entry.get("published"), "rpp_version": entry.get("rpp"),
           "panorama_rpp_version": entry.get("panorama_rpp")}
    steps: Dict[str, Any] = {}
    for sub, tag in ((folder, ""), (folder / "with_rover", "with_rover/")):
        for p in (sorted(sub.glob("step_*.json")) if sub.is_dir() else []):
            r = _load(p) or {}
            if r.get("rpp") or r.get("finished"):
                steps[tag + p.stem[5:]] = {k: v for k, v in (("rpp_version", r.get("rpp")), ("finished", r.get("finished")),
                                                             ("code", r.get("code"))) if v is not None}
    if steps:
        out["steps"] = steps
        vs = sorted({s["rpp_version"] for s in steps.values() if s.get("rpp_version")})
        if vs:
            out["rpp_versions_of_steps"] = vs
    return {k: v for k, v in out.items() if v is not None}


def enrich(entry: Dict[str, Any], folder: Optional[Path], wp: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """``entry`` (changed in place) with waypoint, station, block, products and missing.  ``folder`` None: the station
    is listed from an earlier publish and has no folder here - what it carries already is kept."""
    if folder is None or not Path(folder).is_dir():
        return entry
    folder = Path(folder)
    missing: List[str] = []
    site, drive = station_site_drive(folder, entry)
    if site is not None:
        entry["station"] = {"key": f"S{site:03d}D{drive:04d}", "site": site, "drive": drive}
        w = waypoint_of(wp, site, drive)
        if w:
            entry["waypoint"] = w
        else:
            entry.pop("waypoint", None)
            missing.append("waypoint")
    else:
        missing.append("station.json")
    b = block_of(folder)
    if b.get("name"):
        entry["block"] = b
    else:
        entry.pop("block", None)
        missing.append("block")
    entry["products"] = products_of(entry, folder)
    if missing:
        entry["missing"] = missing
    else:
        entry.pop("missing", None)
    return entry


def stations_doc(doc: Dict[str, Any], wp: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The stations file's document: ``doc`` (publish's list) without the legacy keys, the welcome entry carrying the
    facts of the station it shows, and a ``stations_file`` header saying what the fields are."""
    out = json.loads(json.dumps(doc))
    by_id = {e.get("id"): e for e in out.get("panos", [])}
    for e in out.get("panos", []):
        for k in LEGACY_KEYS:
            e.pop(k, None)
        src = by_id.get(e.get("welcome_of"))
        if src and src is not e:
            e.update({k: src[k] for k in ("waypoint", "station", "block", "products") if k in src})
    head: Dict[str, Any] = {"name": STATIONS_FILE, "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "fields": FIELDS}
    if wp:
        head["waypoints"] = {"name": wp.get("name"), "features": len(wp.get("features", []))}
    out["stations_file"] = head
    return out


_SHORT_LIST = re.compile(r"\[\s*((?:-?[\d.eE+-]+|\"[^\"\n]{0,40}\"|true|false|null)"
                         r"(?:,\s*(?:-?[\d.eE+-]+|\"[^\"\n]{0,40}\"|true|false|null))*)\s*\]")


def dumps(doc: Dict[str, Any]) -> str:
    """Indented, one field a line; a list of plain numbers or short strings stays on one line (a pose, a point)."""
    text = json.dumps(doc, indent=1)
    text = _SHORT_LIST.sub(lambda m: "[" + re.sub(r"\s*\n\s*", " ", m.group(1)) + "]", text)
    json.loads(text)                                          # still the same JSON
    return text + "\n"


def write(web_dir: Path, doc: Dict[str, Any], wp: Optional[Dict[str, Any]] = None) -> Path:
    out = Path(web_dir) / STATIONS_FILE
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(dumps(stations_doc(doc, wp)), encoding="utf-8")
    tmp.replace(out)
    return out


def write_index(web_dir: Path, doc: Dict[str, Any], wp: Optional[Dict[str, Any]] = None) -> Path:
    """Every writer of the viewer's list goes through here: ``panos.json`` (as before, for one release) and
    ``mars2020_stations.json`` beside it, so the two never disagree (the Hugging Face addresses, a station taken
    down).  Returns the stations file."""
    web = Path(web_dir)
    (web / "panos.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return write(web, doc, wp)
