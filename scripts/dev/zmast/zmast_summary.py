"""One table from the tests that place the Mastcam-Z 34 mm cameras in the mast frame (10 Dec 2026; Christian: "add the
tests necessary to pin point the z34 frame in the mast frame relative to ncam and the fiducials").

    python zmast_summary.py OUT      -> OUT\\zmast_summary.md

Reads what is there: OUT\\fid_*\\zcam34_fiducial_anchor.json (rpp_studies.calibration.zcam_fiducials: the cameras
against the surveyed deck targets) and OUT\\head_*\\zcam_mast_head_*.json (rpp_studies.calibration.zcam_mast_head: the
cameras against the Navcam through the blocks).  Level mast frame: origin the elevation axis on the azimuth axis, x the
level NL boresight, y right, z down (mm)."""
import json
import sys
from pathlib import Path

import numpy as np


def f3(v):
    return "(" + ", ".join(f"{float(a):+.2f}" for a in v) + ")"


def main(out: Path) -> int:
    L = ["# Mastcam-Z 34 mm in the mast frame: the tests side by side", "",
         "Level mast frame, mm: x forward (the level NL boresight), y right, z down.", ""]
    rows, nav = [], None
    L += ["## Against the surveyed deck targets (zcam_fiducials)", "",
          "| test | focal | eye | center (mm) | sd (mm) | along the boresight (mm) | focal scale (ppm) | frames | rms (px) |", "|---|---|---|---|---|---|---|---:|---:|"]
    for d in sorted(out.glob("fid_*")):
        f = d / "zcam34_fiducial_anchor.json"
        if not f.is_file():
            L.append(f"| {d.name} | - | - | no result | | | | | |")
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        for how, ft in rec["fits"].items():
            for e, v in ft["eyes"].items():
                sc = "held" if v.get("s_sd_ppm") is None else f"{v['s_ppm']:+.0f} +- {v['s_sd_ppm']:.0f}"
                L.append(f"| {d.name} | {how} | {e} | {f3(v['c_mast_mm'])} | {f3(v['c_mast_sd_mm'])} | {v['c_along_boresight_mm']:.2f} +- "
                         f"{v['c_along_boresight_sd_mm']:.2f} | {sc} | {v['frames']} | {v['rms_px']:.2f} |")
                rows.append((f"{d.name} {how}", e[:2], np.asarray(v["c_mast_mm"], float)))
            pr = ft.get("pair")
            if pr:
                L.append(f"| {d.name} | {how} | pair | baseline {pr['baseline_mm']:.2f} +- {pr['baseline_sd_mm']:.2f} mm | | | | | |")
    L += ["", "## Against the Navcam through the blocks (zcam_mast_head)", "",
          "| test | eye | center (mm) | 34 mm stations | scatter of the stations across the boresight (mm) |", "|---|---|---|---:|---|"]
    for d in sorted(out.glob("head_*")):
        for f in sorted(d.glob("zcam_mast_head_*.json")):
            rec = json.loads(f.read_text(encoding="utf-8"))
            nav = nav or rec.get("navcam_mast_mm")
            for cam, m in (rec.get("mount") or {}).items():
                if "centre_mast_mm" not in m:
                    continue
                st = [np.asarray(s["perp"], float) for s in rec.get("stations", []) if s.get("zoom") == 34 and s.get("cam") == cam and s.get("perp") is not None]
                sc = f3(np.std(st, axis=0)) if len(st) > 2 else "-"
                L.append(f"| {d.name} | {cam} | {f3(m['centre_mast_mm'])} | {m.get('stations_34')} | {sc} |")
                rows.append((d.name, cam, np.asarray(m["centre_mast_mm"], float)))
    if nav:
        L += ["", "## Relative to the Navcam", "", f"Navcam centers in the same frame: NL {f3(nav['NL'])}, NR {f3(nav['NR'])} mm.", "",
              "| test | eye | Mastcam-Z center minus the NL center (mm) |", "|---|---|---|"]
        for name, cam, c in rows:
            L.append(f"| {name} | {cam} | {f3(c - np.asarray(nav['NL'], float))} |")
    for cam in ("ZL", "ZR"):
        cs = np.array([c for _, k, c in rows if k == cam])
        if len(cs) > 1:
            L += ["", f"{cam}: {len(cs)} estimates; mean {f3(cs.mean(0))} mm; spread (max - min) {f3(cs.max(0) - cs.min(0))} mm."]
    (out / "zmast_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
