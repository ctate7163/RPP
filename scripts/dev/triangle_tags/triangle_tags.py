"""Triangle tags (z110; Christian, 7 Dec 2026: "triangle tags computed by a script"; the architecture note of 7 Dec:
"Tag every triangle as measured, interpolated or invented").

For a made station, each triangle of the Full 3D terrain (``<label>_station_scape_terrain.npz``) gets one tag from the
distance of its centroid to the nearest fused MVS point the station's mesh was made of (``mesh_report.json``
``points_file``, read with ``rpp.ibr.station_mesh.load_support``):

    measured      d <= max(MEASURED_M, MEASURED_FRAC * range)       a point lies on it
    interpolated  d <= max(INTERP_M, INTERP_FRAC * range)           points near it; the surface between them is guessed
    invented      beyond                                            no point near it: fill, apron, a closed hole

The output is a report (area in m^2 and the share of the terrain seen from the pivot, by range ring) and the tags
(uint8 per face: 0 measured, 1 interpolated, 2 invented) beside the terrain, ``<label>_triangle_tags.npz``.  It reads
only; nothing in a station run uses the tags yet (1.1.3: the viewer's "show invented" skin and the frozen cases).

    python scripts/dev/triangle_tags/triangle_tags.py D:\\rover_blocks_f3\\single_sites\\Sol0073 [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

MEASURED_M, MEASURED_FRAC = 0.03, 0.01
INTERP_M, INTERP_FRAC = 0.30, 0.05
RINGS_M = (0, 2, 5, 10, 20, 40, 75, 1e9)
TAG_NAMES = ("measured", "interpolated", "invented")


def scape_frame(points_block: np.ndarray, mesh_report: Dict[str, Any]) -> np.ndarray:
    """Block-frame points into the Full 3D frame: x east, y up, z south, about the pivot (m)."""
    st = mesh_report["station"]
    p0 = np.asarray(mesh_report.get("pivot_block_m") or st["pivot_block_m"], float)
    e, n, u = (np.asarray(st[k], float) for k in ("east_block", "north_block", "up_block"))
    d = np.asarray(points_block, float) - p0
    return np.c_[d @ e, d @ u, -(d @ n)]


def tags_for(V: np.ndarray, F: np.ndarray, support: np.ndarray) -> Dict[str, np.ndarray]:
    """Per face: its tag, the distance (m) from its centroid to the nearest support point, its range and area."""
    from scipy.spatial import cKDTree
    c = V[F].mean(1)
    rng = np.linalg.norm(c, axis=1)
    d, _ = cKDTree(support).query(c, k=1, workers=-1)
    a = np.maximum(MEASURED_M, MEASURED_FRAC * rng)
    b = np.maximum(INTERP_M, INTERP_FRAC * rng)
    tag = np.where(d <= a, 0, np.where(d <= b, 1, 2)).astype(np.uint8)
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    return {"tag": tag, "distance_m": d.astype(np.float32), "range_m": rng.astype(np.float32), "area_m2": area}


def seen_from_pivot(V: np.ndarray, F: np.ndarray, dpp: float = 0.1) -> np.ndarray:
    """Faces the pivot sees (an equirect raster of the terrain from the origin, ``dpp`` deg per pixel)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "crop_loop"))
    import crop_loop as cl
    view = cl.View("equirect", (0.0, 360.0), (-89.0, 30.0), dpp)
    r = cl.raster(view, V, F)
    face = r["face"]
    seen = np.zeros(len(F), bool)
    seen[np.unique(face[face >= 0])] = True
    return seen


def report(t: Dict[str, np.ndarray], seen: Optional[np.ndarray] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"thresholds": {"measured": [MEASURED_M, MEASURED_FRAC], "interpolated": [INTERP_M, INTERP_FRAC]},
                           "rings": []}
    for lo, hi in zip(RINGS_M[:-1], RINGS_M[1:]):
        m = (t["range_m"] >= lo) & (t["range_m"] < hi)
        row: Dict[str, Any] = {"ring_m": [lo, hi if hi < 1e8 else None], "faces": int(m.sum())}
        tot = float(t["area_m2"][m].sum()) or 1.0
        for k, nm in enumerate(TAG_NAMES):
            row[nm + "_share"] = round(float(t["area_m2"][m & (t["tag"] == k)].sum()) / tot, 4)
        if seen is not None:
            ms = m & seen
            tots = float(t["area_m2"][ms].sum()) or 1.0
            for k, nm in enumerate(TAG_NAMES):
                row[nm + "_share_seen"] = round(float(t["area_m2"][ms & (t["tag"] == k)].sum()) / tots, 4)
        out["rings"].append(row)
    tot = float(t["area_m2"].sum()) or 1.0
    out["all"] = {nm: round(float(t["area_m2"][t["tag"] == k].sum()) / tot, 4) for k, nm in enumerate(TAG_NAMES)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("station_dir")
    ap.add_argument("--label")
    ap.add_argument("--out")
    ap.add_argument("--no-seen", action="store_true", help="skip the pivot's view (no crop_loop raster)")
    a = ap.parse_args(argv)
    d = Path(a.station_dir)
    label = a.label or d.name
    z = np.load(d / f"{label}_station_scape_terrain.npz")
    V, F = z["V"].astype(np.float64), z["F"].astype(np.int64)
    mr = json.loads((d / "mesh_report.json").read_text(encoding="utf-8"))
    from rpp.ibr.station_mesh import load_support
    st = mr["station"]
    sup = load_support(d, np.asarray(mr["pivot_block_m"], float), np.asarray(st["up_block"], float))
    if sup is None:
        print("no support points (mesh_report.json points_file not found)")
        return 1
    t = tags_for(V, F, scape_frame(sup, mr))
    rep = report(t, None if a.no_seen else seen_from_pivot(V, F))
    rep.update(label=label, points=int(len(sup)), faces=int(len(F)))
    np.savez_compressed(d / f"{label}_triangle_tags.npz", tag=t["tag"], distance_m=t["distance_m"])
    txt = json.dumps(rep, indent=1)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
