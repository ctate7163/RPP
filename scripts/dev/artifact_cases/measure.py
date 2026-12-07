"""Frozen artifact cases (z110; Christian, 7 Dec 2026: "the frozen artifact cases with baseline numbers").

Each case names a station, the artifact seen in the viewer and a number that measures it from the station's own files
(the viewer's ``<label>_station_scape.glb`` and the shell's json), with the baseline measured on the published files
of 7 Dec 2026 (before z110).  A change passes a case when its number is at or below the case's ``target``; a case that
gets worse than its baseline fails.  Nothing here makes or remakes a station; it reads what a station run made.

    python scripts/dev/artifact_cases/measure.py --root D:\\rover_blocks_f3 [--case NAME ...] [--out cases_result.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "crop_loop"))
import crop_loop as cl  # noqa: E402


def _glb_model(root: Path, label: str) -> Dict[str, Any]:
    return cl.model_from_glb(root / "single_sites" / label / f"{label}_station_scape.glb")


def holes(root: Path, label: str, **kw) -> Dict[str, Any]:
    """The background seen through the near terrain from the pivot and three eyes beside it (deg^2, worst eye)."""
    m = _glb_model(root, label)
    r = cl.hole_pixels(m)
    loops = cl.boundary_loops(m["V"], m["F"])
    outer = float(np.hypot(m["V"][:, 0], m["V"][:, 2]).max())
    inner = [x for x in loops if x["rh_max_m"] < outer - 1.0]
    return {"value": r["deg2_max"], "eyes": r["eyes"], "inner_rims": len(inner),
            "inner_rims_within_10m": sum(1 for x in inner if x["rh_min_m"] < 10.0)}


def shell_land_in_sky(root: Path, label: str, margin_deg: float = 2.0, **kw) -> Dict[str, Any]:
    """Shell triangles above the circle whose texture, interpolated across them, falls on the land part of the disc
    (deg^2): the vertical wrinkles - land colors in narrow strips up the sky."""
    meshes, imgs, _ = cl.load_glb(root / "single_sites" / label / f"{label}_station_scape.glb")
    sj = json.loads((root / "single_sites" / label / f"{label}_station_scape_shell.json").read_text(encoding="utf-8"))
    kd = np.asarray(sj["texture"]["knee_table_deg"], float)
    h = meshes["horizon"]
    V, F, uv = h["V"], h["F"], h["uv"]
    S = imgs[0].shape[0]
    rk = (S / 2 - 6) * 0.97                                     # the circle's radius on the disc (shell.write_disc)
    cen = V[F].mean(1)
    az = np.degrees(np.arctan2(cen[:, 0], -cen[:, 2])) % 360
    el = np.degrees(np.arctan2(cen[:, 1], np.hypot(cen[:, 0], cen[:, 2])))
    k_at = np.interp(az, np.arange(len(kd)) * 360.0 / len(kd), kd, period=360)
    lin = uv[F].mean(1)
    r = np.hypot(lin[:, 0] - 0.5, lin[:, 1] - 0.5) * S
    hit = (el > k_at + margin_deg) & (r < rk - 1)
    a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / np.maximum((cen ** 2).sum(1), 1e-9)
    return {"value": round(float(np.degrees(np.degrees(a[hit].sum()))), 2), "triangles": int(hit.sum()),
            "knee_max_jump_deg_per_deg": round(float(np.abs(np.diff(np.r_[kd, kd[0]])).max() * len(kd) / 360.0), 2)}


METRICS = {"holes": holes, "shell_land_in_sky": shell_land_in_sky}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=r"D:\rover_blocks_f3")
    ap.add_argument("--case", nargs="*")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))["cases"]
    res, bad = [], 0
    for c in cases:
        if a.case and c["name"] not in a.case:
            continue
        if c.get("metric") not in METRICS:
            res.append({"name": c["name"], "status": "not measured yet", "note": c.get("note")})
            continue
        try:
            m = METRICS[c["metric"]](Path(a.root), c["label"], **c.get("args", {}))
        except FileNotFoundError as e:
            res.append({"name": c["name"], "status": "files missing", "error": str(e)})
            continue
        v, base, tgt = m["value"], c.get("baseline"), c.get("target")
        st = "pass" if tgt is not None and v <= tgt else ("worse" if base is not None and v > base * 1.05 + 1e-6 else "open")
        bad += st == "worse"
        res.append(dict(name=c["name"], label=c["label"], status=st, value=v, baseline=base, target=tgt, detail=m))
        print(f"{c['name']:<28} {st:<6} {v:>10} (baseline {base}, target {tgt})", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
