"""
rpp.ibr.station_table - one table of every station: its frames, how it was made, its checks and its known issues.

Christian, 28 Nov 2026: "Make and maintain a spreadsheet of every station, its primary images, context images,
quality, known issues, etc."  The table is made from the stations' own records (``station.json``, ``ods.json``,
``step_ods.json``, the model check, ``with_rover/rover_fit.json``) and the notes kept in
``rpp/data/station_notes.json`` (known issues, by station; edited by hand).  The finishing pass writes it after every
station (``stations.csv`` and, with openpyxl, ``stations.xlsx`` in the stations' root), so it is as current as the
products.

    python -m rpp.ibr.station_table D:\\rover_blocks_f3\\single_sites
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
           "other_sol_frames", "context_frames", "fill_only_frames", "panorama_made", "panorama_rpp", "frame_moved_mm",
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
    row["primary_frames"] = len(own)
    row["primary_sequences"] = " ".join(sorted({_seq(n) for n in own} - {""}))
    row["other_sol_frames"] = len(images) - len(own)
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
    bad = bool(row["check_flags"]) or (isinstance(mv, float) and mv > 2)
    row["quality"] = "" if not ck and not od else ("check" if bad or known.get(name) else "ok")
    return row


def write_table(root: PathLike, out: Optional[PathLike] = None) -> List[Dict[str, Any]]:
    """The table of the stations under ``root`` (folders with a ``station.json``), written as ``stations.csv`` (and
    ``stations.xlsx`` when openpyxl is installed) in ``out`` (default ``root``).  The rows."""
    root = Path(root)
    out = Path(out) if out else root
    checks = _read(root / "model_checks.json")
    known = notes()
    rows = [station_row(d, checks, known) for d in sorted(root.iterdir()) if d.is_dir() and (d / "station.json").is_file()]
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
        info = wb.create_sheet("about")
        for line in (f"made {time.strftime('%Y-%m-%d %H:%M')} by rpp.ibr.station_table from {root}",
                     "levels: the model's mean brightness against the panorama's (1 = equal)",
                     "frame_moved: the block's alignment now against the one the panorama was made in",
                     "fiducials: the VFs and surveyed targets against the rover's placement (label fit, then the fit on the frames)",
                     "known_issues: rpp/data/station_notes.json, and what the records show"):
            info.append([line])
        wb.save(out / "stations.xlsx")
    except Exception:                                            # noqa: BLE001 - the csv stands
        pass
    return rows


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m rpp.ibr.station_table", description=__doc__.split("\n\n")[0])
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rows = write_table(a.root, a.out)
    print(f"{len(rows)} stations -> {Path(a.out or a.root) / 'stations.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
