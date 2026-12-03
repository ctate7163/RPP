"""
The Seitah Overlook zoom ladder from the block's latest alignment (1.1.0; Christian, 1 Dec 2026: "zcam_zoom_ladder_seitah_
sol121_zcam_states should inlucde z100 pull the latest seitah overlook block alignment points. make note of those
backlash offsets and use them for the offsets of the next 48, 79, and 100 joint").

ZCAM08114 of sol 121 steps the zoom 26-34-48-63-79-100-110 up and down at five pointings: the frames stepped up sit
in the low backlash state, those stepped down in the high one.  Until 1.1.0 the ladder came from a states run (every
image its own camera, aligned again - ``zcam_states_*``; the last, 9 Nov, had no 100 mm frame).  Here it comes from the
block as it is: its 3-D points and camera centers held, each frame's rotation and a scale of its focal length are fitted
to its own tie points (:func:`fit_frame`), so every frame gets a free f - the block's own bin cameras are not free at
every zoom (a high-state bin is held at the model where the site has few frames of its zoom).

    python -m rpp_studies.calibration.zoom_ladder D:\\rover_blocks_f3\\mars2020_sol_0113_seitah_overlook_zcam
        -> <root>\\camera_analysis\\zoom_ladder_seitah_<yyyymmdd>\\ (rows.csv, ladder.json, the figure)

``ladder.json`` holds per eye and zoom the high and low levels, the gap and the high / low ratio; ``ratios`` is what
the next Mastcam-Z joints of 48, 79 and 100 mm hold their eyes' ratios at (:data:`LADDER_ZOOMS`,
:func:`ladder_ratios`; the joint reads the newest ladder under the root or ``RPP_ZCAM_LADDER``).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from rpp import env as rpp_env

PathLike = Union[str, os.PathLike]
SEQUENCE, SOL = "ZCAM08114", 121
LADDER_ZOOMS = (48, 79, 100)          # the zooms whose next joints hold the ladder's ratios (Christian, 1 Dec 2026)
MIN_POINTS = 12                       # a frame with fewer held tie points is not fitted
RATIO_WINDOW = (1.0005, 1.02)         # a ladder ratio outside this is not used (no physical gap that size)


def _rot(v) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(v, float)).as_matrix()


def fit_frame(X: np.ndarray, uv: np.ndarray, R0: np.ndarray, C0: np.ndarray,
              project: Callable[[np.ndarray, float], np.ndarray], loss_px: float = 1.0) -> Dict[str, Any]:
    """The frame's rotation change (rotation vector, rad) and focal scale s (f = f0 (1 + s)) that fit its tie points:
    ``X`` (n, 3) held world points, ``uv`` (n, 2) their measured pixels, the block's pose (``R0`` camera <- world,
    center ``C0``, held), ``project(Xc, s)`` the camera's pixels of camera-frame points with the focal scaled."""
    from scipy.optimize import least_squares
    Xw = np.asarray(X, float) - np.asarray(C0, float)

    def res(p):
        Xc = (Xw @ R0.T) @ _rot(p[:3]).T
        return (project(Xc, p[3]) - uv).ravel()

    r = least_squares(res, np.zeros(4), loss="soft_l1", f_scale=loss_px, x_scale=[1e-3, 1e-3, 1e-3, 1e-3])
    e = res(r.x).reshape(-1, 2)
    J = r.jac
    try:
        cov = np.linalg.inv(J.T @ J) * float(np.median(np.sum(e ** 2, axis=1)) / 2.0)
        sd_s = float(np.sqrt(cov[3, 3]))
    except np.linalg.LinAlgError:
        sd_s = float("nan")
    return {"s": float(r.x[3]), "sd_s": sd_s, "rot_mrad": (r.x[:3] * 1e3).tolist(), "n": int(len(uv)),
            "rms_px": float(np.sqrt(np.mean(np.sum(e ** 2, axis=1)))), "median_px": float(np.median(np.hypot(e[:, 0], e[:, 1])))}


def block_rows(work: PathLike, sequence: str = SEQUENCE, sol: int = SOL, model: str = "cahv_ba") -> List[Dict[str, Any]]:
    """One row per registered frame of ``sequence`` (sol ``sol``) of the block: eye, zoom, clock (SCLK s), state (the
    block's: "low" for its regular-state bins, "high" for the backlash state, "single" at 110 mm), the fitted f / label
    f (``ratio``), its sd, the tie points."""
    import pycolmap
    w = Path(work)
    root = w / "colmap" if (w / "colmap" / "project.json").is_file() else w
    proj = json.loads((root / "project.json").read_text(encoding="utf-8"))
    rec = pycolmap.Reconstruction(str(root / "sparse" / model))
    by_name = {im.name: im for im in rec.images.values()}
    rows = []
    for r in proj["images"]:
        if r.get("sequence") != sequence or int(r.get("sol") or -1) != int(sol) or r["name"] not in by_name:
            continue
        im = by_name[r["name"]]
        cam = rec.cameras[im.camera_id]
        pts = [(p.xy, rec.points3D[p.point3D_id].xyz) for p in im.points2D if p.has_point3D()]
        if len(pts) < MIN_POINTS:
            continue
        uv = np.array([p[0] for p in pts], float)
        X = np.array([p[1] for p in pts], float)
        cw = im.cam_from_world() if callable(getattr(im, "cam_from_world", None)) else im.cam_from_world
        R0 = np.asarray(cw.rotation.matrix(), float)
        C0 = np.asarray(im.projection_center(), float)
        base = np.asarray(cam.params, float)
        fi = [i for i, n in enumerate(cam.params_info.split(", ")) if n in ("fx", "fy", "f")] if hasattr(cam, "params_info") else [0, 1]

        def project(Xc, s, cam=cam, base=base, fi=fi):
            p = base.copy()
            p[fi] *= 1.0 + s
            c = pycolmap.Camera(model=cam.model, width=cam.width, height=cam.height, params=p)
            try:                                     # pycolmap >= 3.10: camera-frame points
                uv = np.asarray(c.img_from_cam(Xc), float)
                if uv.shape == (len(Xc), 2):
                    return uv
            except Exception:                        # noqa: BLE001 - older pycolmap: normalized coordinates
                pass
            return np.asarray(c.img_from_cam(Xc[:, :2] / Xc[:, 2:3]), float)

        f = fit_frame(X, uv, R0, C0, project)
        f0 = float(np.sqrt(np.prod(base[fi[:2]]))) if len(fi) >= 2 else float(base[fi[0]])
        st = r.get("focus_state") or ""
        g = str(r.get("instrument") or r.get("camera_group"))          # "ZL100_F03468_s0121_ZCAM08114_reg"
        try:
            clock = float(str(r.get("sclk_key", "0")).replace("_", "."))
        except ValueError:
            clock = float(r.get("image_id") or 0)
        rows.append({"name": r["name"], "eye": g[:2], "zoom": int(g[2:5]), "clock": clock,
                     "state": "low" if st == "regular" else ("single" if st == "single" else "high"),
                     "block_bin": r.get("instrument"), "f_px": f0 * (1.0 + f["s"]), "label_f_px": float(r.get("label_f_px") or f0),
                     "ratio": f0 * (1.0 + f["s"]) / float(r.get("label_f_px") or f0), "sd_ratio": f0 * f["sd_s"] / float(r.get("label_f_px") or f0),
                     "observations": f["n"], "rms_px": f["rms_px"], "focus": float(r.get("focus_count") or "nan")})
    return rows


def ladder_ratios(gaps: Dict[str, Dict[str, Any]], zooms: Sequence[int] = LADDER_ZOOMS) -> Dict[str, float]:
    """{"ZL048": high / low, ...} of the ladder's gaps for ``zooms``, each inside :data:`RATIO_WINDOW`."""
    out = {}
    for k, g in gaps.items():
        if int(k[2:5]) in zooms and g.get("high") and g.get("low"):
            r = float(g["high"]) / float(g["low"])
            if RATIO_WINDOW[0] <= r <= RATIO_WINDOW[1]:
                out[k] = r
    return out


def newest_ladder(root: Optional[PathLike] = None) -> Optional[Path]:
    """``RPP_ZCAM_LADDER`` (a ladder.json), else the newest ``camera_analysis/zoom_ladder_seitah_*/ladder.json`` under
    ``root`` (default RPP_FREEZE_ROOT, then D:\\rover_blocks_f3)."""
    e = rpp_env.get("RPP_ZCAM_LADDER")
    if e and e.strip().lower() in ("none", "off", "-"):         # the joints' own rules, no ladder (the tests)
        return None
    if e and Path(e).is_file():
        return Path(e)
    roots = [root] if root else [rpp_env.get("RPP_FREEZE_ROOT"), r"D:\rover_blocks_f3"]
    hits = []
    for r in roots:
        if r and Path(r).is_dir():
            hits += list(Path(r).glob("camera_analysis/zoom_ladder_seitah_*/ladder.json"))
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


# 3 (2 Dec 2026): no title, 110 mm as down triangles, x labels on the lower row only; 2 (1 Dec 15:10):
LADDER_FIGURE_VERSION = 3          # 79-110 mm right-aligned, the legend lower left; a ladder of another version is drawn again


def make(work: PathLike, out: Optional[PathLike] = None, dpi: int = 200) -> Dict[str, Any]:
    from .plots import plot_zoom_ladder, zoom_ladder_gaps
    w = Path(work)
    rows = block_rows(w)
    if not rows:
        raise ValueError(f"no {SEQUENCE} frame of sol {SOL} with {MIN_POINTS} tie points in {w}")
    root = w.parent
    out = Path(out) if out else root / "camera_analysis" / f"zoom_ladder_seitah_{datetime.date.today():%Y%m%d}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rows.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    lad = [dict(r, state="high" if r["state"] == "single" else r["state"]) for r in rows]
    png = out / f"zcam_zoom_ladder_seitah_sol121_block_{out.name.rsplit('_', 1)[-1]}.png"
    gaps = plot_zoom_ladder(lad, png, dpi=dpi, title=f"Seitah Overlook {SEQUENCE}, sol {SOL}: each frame's own focal length on "
                            f"the block's latest alignment ({w.name}); up triangles high state, down low; symbol size: tie points")
    rec = {"made": datetime.datetime.now().isoformat(timespec="seconds"), "block": str(w), "sequence": SEQUENCE, "sol": SOL,
           "method": "each frame's rotation and focal scale fitted to the block's held points and centers",
           "frames": len(rows), "gaps": gaps, "ratios": ladder_ratios(gaps),
           "ratios_note": "high / low focal ratio per eye; the next 48, 79 and 100 mm Mastcam-Z joints hold their eyes here",
           "figure": png.name, "figure_version": LADDER_FIGURE_VERSION}
    (out / "ladder.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rpp_studies.calibration.zoom_ladder", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", nargs="?", default=r"D:\rover_blocks_f3\mars2020_sol_0113_seitah_overlook_zcam")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args(argv)
    rec = make(a.work, a.out, a.dpi)
    for k, g in sorted(rec["gaps"].items()):
        if g.get("gap_pct") is not None:
            print(f"{k}: gap {g['gap_pct']:.3f} % (high {g['n_high']}, low {g['n_low']} frames)")
    print("ratios for the next joints: " + ", ".join(f"{k} {v:.4f}" for k, v in sorted(rec["ratios"].items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
