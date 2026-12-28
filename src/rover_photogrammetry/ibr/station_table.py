"""
rover_photogrammetry.ibr.station_table - one table of every station: its frames, how it was made, its checks and its known issues.

Christian, 28 Nov 2026: "Make and maintain a spreadsheet of every station, its primary images, context images,
quality, known issues, etc."  The table is made from the stations' own records (``station.json``, ``ods.json``,
``step_ods.json``, the model check, ``with_rover/rover_fit.json``) and the notes kept in
``rover_photogrammetry/data/station_notes.json`` (known issues, by station; edited by hand).  The finishing pass writes it after every
station (``stations.csv`` and, with openpyxl, ``stations.xlsx`` in the stations' root), so it is as current as the
products.

    python -m rover_photogrammetry.ibr.station_table D:\\rover_blocks_f3\\single_sites
"""
from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

PathLike = Union[str, Path]
NOTES_FILE = Path(__file__).resolve().parents[1] / "data" / "station_notes.json"
COLUMNS = ["station", "site_drive", "block", "cameras", "sols", "primary_sol", "primary_frames", "primary_sequences",
           "primary_lmst", "primary_minutes", "primary_sun_elevation_deg", "primary_pairs", "primary_full_res",
           "primary_azimuth_deg", "pivot_rms_mm", "pivot_rule", "mast_tilt_deg", "primary_health",
           "other_sol_frames", "context_frames", "context_sols", "context_lmst", "context_sun_angle_deg",
           "context_distance_m", "context_health", "fill_only_frames", "targets_seen", "targets_rms_px",
           "panorama_made", "panorama_rpp", "frame_moved_mm",
           "frame_moved_deg", "terrain_level", "shell_level", "sky_level", "holes_pct", "curtains_pct", "check_flags",
           "rover_placement", "rover_shift_mm", "fiducials_label_mm", "fiducials_fit_mm", "rover_frames_flagged",
           "model_checked", "quality", "known_issues"]


def _read(f: Path) -> Dict[str, Any]:
    try:
        return json.loads(Path(f).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _sol(name: str) -> Optional[int]:
    return int(name[4:8]) if len(name) > 8 and name[4:8].isdigit() else None


def _seq(name: str) -> str:
    m = re.search(r"(NCAM|ZCAM|FHAZ|RHAZ)\d{5}", name)
    return m.group(0) if m else ""


FRAME_COLUMNS = ["station", "role", "frame", "sol", "lmst", "sun_elevation_deg", "sequence", "resolution", "temperature_c",
                 "distance_m", "sun_angle_from_primary_deg", "rover_residual_px"]
PRIMARY_MAX_MINUTES = 120.0        # the primary frames are one set at one time of day: longer is named
CONTEXT_MAX_SUN_DEG = 25.0         # a context frame lit from a direction further than this from the primary set's is named
CONTEXT_MAX_M = 30.0               # ... or taken further than this from the station
_projects: Dict[str, Dict[str, Dict[str, Any]]] = {}


def project_rows(block: str) -> Dict[str, Dict[str, Any]]:
    """{frame name: its row of the block's project.json} (read once per block; {} when it is not there)."""
    if block not in _projects:
        rows: Dict[str, Dict[str, Any]] = {}
        for f in (Path(block) / "colmap" / "project.json", Path(block) / "project.json"):
            if f.is_file():
                rows = {r.get("name"): r for r in _read(f).get("images") or []}
                break
        _projects[block] = rows
    return _projects[block]


def _hours(lmst) -> Optional[float]:
    """An LMST as hours: a number, or 'hh:mm:ss' (with or without a sol in front)."""
    if isinstance(lmst, (int, float)):
        return float(lmst)
    m = re.search(r"(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?\s*$", str(lmst or ""))
    return (int(m.group(1)) + int(m.group(2)) / 60 + float(m.group(3) or 0) / 3600) if m else None


def _hm(h: Optional[float]) -> str:
    return "" if h is None else f"{int(h):02d}:{int(round((h - int(h)) * 60)) % 60:02d}"


def primary_set(names: List[str], rows: Dict[str, Dict[str, Any]], sol: Optional[int]) -> List[str]:
    """The primary frames (Christian, 29 Nov 2026: "the primary frames should be the EOD navcam images taken at one
    time of day"): the station's Navcam frames of its sol; of those, the largest run with no gap over 90 minutes."""
    own = [n for n in names if n[:1].upper() == "N" and _sol(n) == sol]
    t = {n: _hours((rows.get(n) or {}).get("lmst")) for n in own}
    if not own or any(v is None for v in t.values()):
        return own
    order = sorted(own, key=lambda n: t[n])
    runs, cur = [], [order[0]]
    for a, b in zip(order, order[1:]):
        if t[b] - t[a] > 1.5:
            runs.append(cur)
            cur = []
        cur.append(b)
    runs.append(cur)
    best = max(runs, key=len)
    return [n for n in own if n in set(best)]


def frame_rows(folder: PathLike) -> List[Dict[str, Any]]:
    """One row per frame of the station in ``folder``: its role (primary / same station, other time / context /
    fill only) and what the block's project knows of it."""
    import numpy as np
    d = Path(folder)
    st, od, step = _read(d / "station.json"), _read(d / "ods.json"), _read(d / "step_ods.json")
    argv = step.get("argv") or []
    rows = project_rows(str(argv[1])) if len(argv) > 1 else {}
    images = list(st.get("images") or [])
    m = re.match(r"Sol(\d+)", d.name)
    sol = int(m.group(1)) if m else (st.get("sols") or [None])[0]
    prim = primary_set(images, rows, sol)
    ctx = [n for n in (od.get("context_sources") or []) if isinstance(n, str)]
    fill = [n for n in (od.get("fill_only_sources") or []) if isinstance(n, str)]
    fit = _read(d / "with_rover" / "rover_fit.json").get("frame_residual_px") or {}

    def vec(names, key):
        v = [rows[n][key] for n in names if n in rows and rows[n].get(key) is not None]
        return np.mean(np.array(v, float), axis=0) if v else None
    sun0, c0 = vec(prim, "sun_enu"), vec(prim, "prior_C")
    out, seen = [], set()
    for role, names in (("primary", prim), ("same station, other time", [n for n in images if n not in set(prim)]),
                        ("context", ctx), ("fill only", [n for n in fill if n not in set(ctx)])):
        for n in names:
            if n in seen:
                continue
            seen.add(n)
            r = rows.get(n) or {}
            row = {c: "" for c in FRAME_COLUMNS}
            row.update(station=d.name, role=role, frame=n, sol=r.get("sol", _sol(n) or ""), lmst=_hm(_hours(r.get("lmst"))),
                       sequence=_seq(n), rover_residual_px=fit.get(n, ""))
            if r.get("solar_elevation_deg") is not None:
                row["sun_elevation_deg"] = round(float(r["solar_elevation_deg"]), 1)
            if r.get("downsample_scale") is not None:
                row["resolution"] = "full" if float(r["downsample_scale"]) >= 0.99 else f"1/{round(1 / float(r['downsample_scale']))}"
            if r.get("camera_temperature_degC") is not None:
                row["temperature_c"] = round(float(r["camera_temperature_degC"]), 1)
            if c0 is not None and r.get("prior_C") is not None:
                row["distance_m"] = round(float(np.linalg.norm(np.array(r["prior_C"], float) - c0)), 2)
            if sun0 is not None and r.get("sun_enu") is not None:
                a, b = np.array(r["sun_enu"], float), sun0
                row["sun_angle_from_primary_deg"] = round(float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))), 1)
            out.append(row)
    return out


def _health(fr: List[Dict[str, Any]], st: Dict[str, Any], fit: Dict[str, Any]) -> Dict[str, Any]:
    """The station row's columns on its primary and context frames, with what is wrong with them in words."""
    import numpy as np
    out: Dict[str, Any] = {}
    prim = [r for r in fr if r["role"] == "primary"]
    ctx = [r for r in fr if r["role"] == "context"]
    num = lambda rs, k: [float(r[k]) for r in rs if r[k] != ""]                # noqa: E731
    hrs = lambda rs: [int(r["lmst"][:2]) + int(r["lmst"][3:]) / 60 for r in rs if r["lmst"]]   # noqa: E731
    bad = []
    hp = hrs(prim)
    if hp:
        out["primary_lmst"] = f"{_hm(min(hp))}-{_hm(max(hp))}"
        out["primary_minutes"] = round(60 * (max(hp) - min(hp)))
        if out["primary_minutes"] > PRIMARY_MAX_MINUTES:
            bad.append(f"taken over {out['primary_minutes']} min")
    se = num(prim, "sun_elevation_deg")
    if se:
        out["primary_sun_elevation_deg"] = f"{min(se):.0f}-{max(se):.0f}"
    left = {r["frame"][4:] for r in prim if r["frame"][1:2] == "L"}
    right = {r["frame"][4:23] for r in prim if r["frame"][1:2] == "R"}
    pairs = len({x[:19] for x in left} & right)
    out["primary_pairs"] = pairs
    out["primary_full_res"] = sum(1 for r in prim if r["resolution"] == "full")
    pf = st.get("pivot_fit") or {}
    out["primary_azimuth_deg"] = pf.get("azimuth_spread_deg", "")
    out["pivot_rms_mm"] = round(1000 * float(pf["rms_m"]), 1) if pf.get("rms_m") is not None else ""
    out["pivot_rule"] = pf.get("rule", 1)
    out["mast_tilt_deg"] = round(float(pf["mast_tilt_deg"]), 1) if pf.get("mast_tilt_deg") is not None else ""
    if len(prim) < 10:
        bad.append(f"only {len(prim)} frames")
    if 2 * pairs < len(prim) - 1:
        bad.append(f"{len(prim) - 2 * pairs} frames without their other eye")
    if isinstance(out["primary_azimuth_deg"], (int, float)) and out["primary_azimuth_deg"] < 250:      # a five-pointing 360 turns 288 deg between its first and last view
        bad.append(f"the frames turn only {out['primary_azimuth_deg']:.0f} deg")
    if pf.get("fallback"):
        bad.append(f"pivot: {pf['fallback']}")
    if isinstance(out["pivot_rms_mm"], float) and out["pivot_rms_mm"] > 3:
        bad.append(f"camera centers {out['pivot_rms_mm']} mm off one mast point")
    res = num(prim, "rover_residual_px")
    if res and max(res) > 3:
        bad.append(f"{sum(1 for v in res if v > 3)} frames disagree on the rover (> 3 px)")
    out["primary_health"] = "ok" if not bad else "; ".join(bad)
    cbad = []
    if ctx:
        out["context_sols"] = " ".join(str(v) for v in sorted({r["sol"] for r in ctx if r["sol"] != ""}))
        hc = hrs(ctx)
        if hc:
            out["context_lmst"] = f"{_hm(min(hc))}-{_hm(max(hc))}"
        sa, dm = num(ctx, "sun_angle_from_primary_deg"), num(ctx, "distance_m")
        if sa:
            out["context_sun_angle_deg"] = f"{np.median(sa):.0f} (max {max(sa):.0f})"
            if max(sa) > CONTEXT_MAX_SUN_DEG:
                cbad.append(f"{sum(1 for v in sa if v > CONTEXT_MAX_SUN_DEG)} frames lit more than {CONTEXT_MAX_SUN_DEG:.0f} deg from the primary set's sun")
        if dm:
            out["context_distance_m"] = f"{np.median(dm):.1f} (max {max(dm):.1f})"
            if max(dm) > CONTEXT_MAX_M:
                cbad.append(f"{sum(1 for v in dm if v > CONTEXT_MAX_M)} frames more than {CONTEXT_MAX_M:.0f} m away")
        out["context_health"] = "ok" if not cbad else "; ".join(cbad)
    else:
        out["context_health"] = "no context frames"
    tg = fit.get("targets") or {}
    out["targets_seen"] = tg.get("observations", "")
    out["targets_rms_px"] = tg.get("rms_px", "")
    return out


def notes() -> Dict[str, str]:
    return {k: v for k, v in _read(NOTES_FILE).items() if not k.startswith("_")}


def station_row(folder: PathLike, checks: Optional[Dict[str, Any]] = None, known: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """The table's row for the station in ``folder``."""
    import numpy as np
    d = Path(folder)
    st, od = _read(d / "station.json"), _read(d / "ods.json")
    step = _read(d / "step_ods.json")
    argv = step.get("argv") or []
    name = d.name
    row: Dict[str, Any] = {c: "" for c in COLUMNS}
    row["station"] = name
    row["site_drive"] = st.get("key") or ""
    row["block"] = Path(str(argv[1]).replace("\\", "/")).name if len(argv) > 1 else ""
    images = list(st.get("images") or [])
    m = re.match(r"Sol(\d+)", name)
    sol = int(m.group(1)) if m else (st.get("sols") or [None])[0]
    own = [n for n in images if _sol(n) == sol]
    row["cameras"] = " ".join(sorted({n[:1] for n in images}))
    row["sols"] = " ".join(str(s) for s in st.get("sols") or [])
    row["primary_sol"] = sol if sol is not None else ""
    fr = frame_rows(d)
    prim = [r["frame"] for r in fr if r["role"] == "primary"] or own
    row["primary_frames"] = len(prim)
    row["primary_sequences"] = " ".join(sorted({_seq(n) for n in prim} - {""}))
    row["other_sol_frames"] = len(images) - len(prim)
    row.update({k: v for k, v in _health(fr, st, _read(d / "with_rover" / "rover_fit.json")).items() if k in row})
    ctx = od.get("context_sources")
    row["context_frames"] = len(ctx) if isinstance(ctx, list) else (ctx if isinstance(ctx, int) else "")
    fo = od.get("fill_only_sources")
    row["fill_only_frames"] = len(fo) if isinstance(fo, list) else (fo if isinstance(fo, int) else "")
    row["panorama_made"] = step.get("finished", "")
    row["panorama_rpp"] = step.get("rpp", "")
    o = od.get("station") or {}
    if st.get("pivot_block_m") and o.get("pivot_block_m"):
        row["frame_moved_mm"] = round(1000 * float(np.linalg.norm(np.subtract(st["pivot_block_m"], o["pivot_block_m"]))), 1)
        try:
            R1, R2 = np.asarray(st["R_block_from_enu"], float), np.asarray(o["R_block_from_enu"], float)
            row["frame_moved_deg"] = round(float(np.degrees(np.arccos(np.clip((np.trace(R1 @ R2.T) - 1) / 2, -1, 1)))), 3)
        except (KeyError, ValueError):
            pass
    ck = (checks or {}).get(name) or next((_read(f) for f in d.glob("*_model_check.json")), {})
    if ck:
        row["terrain_level"], row["shell_level"], row["sky_level"] = ck.get("terrain_mean", ""), ck.get("shell_mean", ""), ck.get("sky_mean", "")
        row["holes_pct"] = round(100 * ck["holes"], 3) if isinstance(ck.get("holes"), (int, float)) else ""
        row["curtains_pct"] = round(100 * ck["curtains"], 2) if isinstance(ck.get("curtains"), (int, float)) else ""
        row["check_flags"] = "; ".join(ck.get("flags") or [])
        row["model_checked"] = ck.get("checked", "")
    fit = _read(d / "with_rover" / "rover_fit.json")
    if fit:
        pl, vf = fit.get("placement") or {}, fit.get("vf_check") or {}
        row["rover_placement"] = fit.get("result", "")
        row["rover_shift_mm"] = pl.get("shift_mm", "")
        row["fiducials_label_mm"], row["fiducials_fit_mm"] = vf.get("median_mm_label", ""), vf.get("median_mm_fit", "")
        row["rover_frames_flagged"] = len(fit.get("frames_flagged") or [])
    issues = []
    mv = row["frame_moved_mm"]
    if isinstance(mv, float) and mv > 2:
        issues.append(f"made in an older block alignment ({mv:.0f} mm off): to be made again")
    known = notes() if known is None else known
    if known.get(name):
        issues.append(known[name])
    row["known_issues"] = " | ".join(issues)
    for k, what in (("primary_health", "primary frames"), ("context_health", "context frames")):
        if row.get(k) not in ("", "ok", "no context frames"):
            issues.append(f"{what}: {row[k]}")
    row["known_issues"] = " | ".join(issues)
    bad = bool(row["check_flags"]) or (isinstance(mv, float) and mv > 2) or len(issues) > 0
    row["quality"] = "" if not ck and not od else ("check" if bad or known.get(name) else "ok")
    return row


def write_table(root: PathLike, out: Optional[PathLike] = None) -> List[Dict[str, Any]]:
    """The table of the stations under ``root`` (folders with a ``station.json``), written as ``stations.csv`` (and
    ``stations.xlsx`` when openpyxl is installed) in ``out`` (default ``root``).  The rows."""
    root = Path(root)
    out = Path(out) if out else root
    checks = _read(root / "model_checks.json")
    known = notes()
    folders = [d for d in sorted(root.iterdir()) if d.is_dir() and (d / "station.json").is_file()]
    rows = [station_row(d, checks, known) for d in folders]
    frames = [r for d in folders for r in frame_rows(d)]
    with open(out / "station_frames.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FRAME_COLUMNS)
        w.writeheader()
        w.writerows(frames)
    with open(out / "stations.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    try:
        import openpyxl
        from openpyxl.utils import get_column_letter
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "stations"
        ws.append(COLUMNS)
        for r in rows:
            ws.append([r[c] for c in COLUMNS])
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        for i, c in enumerate(COLUMNS, 1):
            ws.column_dimensions[get_column_letter(i)].width = min(60, max(10, len(c) + 2, *(len(str(r[c])) + 1 for r in rows))) if rows else 12
        wf = wb.create_sheet("frames")
        wf.append(FRAME_COLUMNS)
        for r in frames:
            wf.append([r[c] for c in FRAME_COLUMNS])
        wf.freeze_panes = "D2"
        wf.auto_filter.ref = wf.dimensions
        for i, c in enumerate(FRAME_COLUMNS, 1):
            wf.column_dimensions[get_column_letter(i)].width = 60 if c == "frame" else max(10, len(c) + 2)
        info = wb.create_sheet("about")
        for line in (f"made {time.strftime('%Y-%m-%d %H:%M')} by rover_photogrammetry.ibr.station_table from {root}",
                     "levels: the model's mean brightness against the panorama's (1 = equal)",
                     "primary frames: the station's Navcam frames of its sol, taken in one run (no gap over 90 min); the sheet 'frames' names every frame and its role",
                     "context frames: frames of other stations that fill the ground the rover hides; their sun is compared with the primary set's",
                     "targets: the surveyed deck targets found in the primary frames, and their rms against the rover's placement (full-resolution px)",
                     "frame_moved: the block's alignment now against the one the panorama was made in",
                     "fiducials: the VFs and surveyed targets against the rover's placement (label fit, then the fit on the frames)",
                     "known_issues: rover_photogrammetry/data/station_notes.json, and what the records show"):
            info.append([line])
        wb.save(out / "stations.xlsx")
    except Exception as e:                                       # noqa: BLE001 - the csv stands
        print(f"station table: stations.xlsx not written ({type(e).__name__}: {e})", flush=True)
    return rows


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m rover_photogrammetry.ibr.station_table", description=__doc__.split("\n\n")[0])
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rows = write_table(a.root, a.out)
    print(f"{len(rows)} stations -> {Path(a.out or a.root) / 'stations.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
