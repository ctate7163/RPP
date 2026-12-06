"""z98: after a special remake, one table of what each intervention was meant to change, per station.

    python scripts/dev/remake_check/check_remakes.py D:\\rover_blocks_f3\\single_sites Sol0474 Sol1412_Z34 Sol1454 ...

Reads only the station folders' JSON (remade.json, ods.json, ground_plane.json, *_model_check.json,
*_station_mesh_terrain.json, with_rover/rover_fit.json) and writes remake_check.csv / .md beside the first station.
Each column has the value it must reach for the fix to count as working:

  tag                 z98_six (the special remake ran on this code)
  plane_share         0 (z98: no ground plane beyond the mesh; Bell Island was 0.015, Marble Mountain 0.0036)
  rim_ground_share    higher than before (z98: the far field now joins the mesh rim; Bell Island was 0.06)
  hazcam_points       > 0 where Hazcam frames were given (z97; was 0)
  walls_after         <= 150 (z84 wall guard, z95 opened walls)
  view_faces          > 0 near tall rocks (z93/z95 range-image faces)
  flags / warnings    none terribly wrong; warnings listed
"""
import csv
import json
import sys
from pathlib import Path


def _read(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def row(d: Path):
    lab = d.name
    rem, od, gp = _read(d / "remade.json"), _read(d / "ods.json"), _read(d / "ground_plane.json")
    mc, tr = _read(d / f"{lab}_model_check.json"), _read(d / f"{lab}_station_mesh_terrain.json")
    fit = _read(d / "with_rover" / "rover_fit.json")
    cov = ((od.get("eyes") or {}).get("left") or {}).get("coverage") or {}
    ts = tr.get("top_sheet") or {}
    hp = fit.get("hazcam_points") or {}
    vp = ts.get("view_patches") or {}
    sbf = (hp.get("lost_at") or {}).get("sees_by_frame") or {}
    return {"station": lab, "tag": rem.get("tag"), "finished": rem.get("finished"), "rpp": rem.get("rpp"),
            "plane_share": cov.get("plane"), "plane_tilt_deg": gp.get("tilt_deg"),
            "rim_ground_share": ((od.get("far_field") or {}).get("mesh_rim") or {}).get("rim_ground_share"),
            "hazcam_frames": len(hp.get("frames") or []), "hazcam_points": hp.get("points"),
            "hazcam_sees_by_frame": ";".join(f"{k[:12]}={v}" for k, v in sbf.items() if "HAZ" in k.upper() or k[:1] in "FR"),
            "walls_before": (ts.get("wall_guard") or {}).get("walls_before"), "walls_after": (ts.get("wall_guard") or {}).get("walls_after"),
            "view_faces": vp.get("faces") if isinstance(vp, dict) else None,
            "largest_wrong_deg2": (mc.get("pivot") or {}).get("largest_wrong_deg2"),
            "flags": " | ".join(mc.get("flags") or []), "warnings": " | ".join(mc.get("warnings") or [])}


def main(root, labels):
    rows = [row(Path(root) / l) for l in labels]
    out = Path(root) / labels[0] / "remake_check.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    md += ["| " + " | ".join("" if v is None else str(v) for v in r.values()) + " |" for r in rows]
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
