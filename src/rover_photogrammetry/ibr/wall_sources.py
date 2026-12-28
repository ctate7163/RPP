"""1.0.7: which images made the mesh that stands in front of a station's terrain - a report, nothing changed.

Christian, 24 Nov 2026 (the wall at Wildcat Ridge): "It probably comes from just a few bad depth maps that we could
exclude" - "Yes, run the diagnostic first so that we know which images to exclude later."

A station's mesh is made from its block's fused cloud (``dense_workspace.json``: "points").  COLMAP keeps, beside the
cloud, the images that made each point (``fused.ply.vis``).  The station's center depth says where the wall is
(:func:`rover_photogrammetry.ibr.sky.off_terrain`: near surface in front of the terrain part, or where that has nothing); the cloud's
points in those directions at the wall's range are the wall's, and their images are counted.

    python -m rover_photogrammetry.ibr.wall_sources D:\\rover_blocks_f3\\single_sites\\Sol0502 --copy-to D:\\rover_blocks\\_transfer

writes ``wall_sources.json`` and ``.md`` in the station's folder (and copies them, named for the station): per image
the wall's points it helped make, the share of the wall's points that is, and the same image's share of the cloud's
other points near the station - an image far over its usual share is a bad depth map.  Reads only.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

PathLike = Union[str, Path]
NEAR_M = 25.0                    # the cloud's points looked at: within this of the pivot
WALL_BAND = (0.5, 1.25)          # a wall point: its range within these x the center depth's there ...
WALL_FRONT = 0.85                # ... and nearer than this x the cleaned depth (the terrain behind), where that has a surface


def _image_names(workspace: Path) -> Optional[List[str]]:
    """The dense workspace's images in COLMAP's fusion order (registered images by ascending id), read from its
    ``sparse/images.bin`` or ``images.txt`` here - no pycolmap in this process (25 Nov 2026: the first run on the PC
    did not come back within an hour; why is not known, and this keeps one more library out of the process)."""
    import struct
    sp = workspace / "sparse"
    got: List[tuple] = []
    try:
        if (sp / "images.bin").is_file():
            b = (sp / "images.bin").read_bytes()
            n, o = struct.unpack_from("<Q", b, 0)[0], 8
            for _ in range(n):
                image_id = struct.unpack_from("<I", b, o)[0]
                o += 4 + 7 * 8 + 4
                e = b.index(b"\x00", o)
                name = b[o:e].decode("utf-8", "replace")
                o = e + 1
                o += 8 + 24 * struct.unpack_from("<Q", b, o)[0]
                got.append((image_id, name))
        elif (sp / "images.txt").is_file():
            lines = [ln for ln in (sp / "images.txt").read_text(encoding="utf-8", errors="replace").splitlines() if not ln.startswith("#")]
            for ln in lines[0::2]:
                w = ln.split()
                if len(w) >= 10:
                    got.append((int(w[0]), w[9]))
    except Exception:                                            # noqa: BLE001 - the indices then
        return None
    return [nm for _, nm in sorted(got)] or None


def _vis_of(path: Path, wanted: np.ndarray, n_points: int) -> List[np.ndarray]:
    """The image lists of the points ``wanted`` (ascending indices) from a ``fused.ply.vis``."""
    raw = np.fromfile(path, dtype=np.uint32)
    n = int(raw[0]) | (int(raw[1]) << 32)
    if n != n_points:
        raise ValueError(f"{path.name}: {n} points, the cloud has {n_points}")
    out, i, w, nw = [], 2, 0, len(wanted)
    for p in range(n):
        if w >= nw:
            break
        k = int(raw[i])
        if p == wanted[w]:
            out.append(raw[i + 1:i + 1 + k].copy())
            w += 1
        i += 1 + k
    return out


def tally(P: np.ndarray, rng: np.ndarray, cleaned: np.ndarray, mask: np.ndarray, azimuth0_deg: float = 0.0) -> Dict[str, np.ndarray]:
    """Of points ``P`` (n, 3; m about the pivot, x east, y up, z south): which are the wall's (in a pixel of ``mask``, at
    the center depth ``rng``'s range, in front of the ``cleaned`` depth) and which are near the pivot at all."""
    r = np.linalg.norm(P, axis=1)
    near = (r > 0.3) & (r < NEAR_M)
    H, W = rng.shape
    el = np.degrees(np.arcsin(np.clip(P[:, 1] / np.maximum(r, 1e-9), -1.0, 1.0)))
    az = (np.degrees(np.arctan2(P[:, 0], -P[:, 2])) - azimuth0_deg) % 360.0
    yy = np.clip(((90.0 - el) / 180.0 * H).astype(int), 0, H - 1)
    xx = np.clip((az / 360.0 * W).astype(int), 0, W - 1)
    d, c = rng[yy, xx], cleaned[yy, xx]
    wall = near & mask[yy, xx] & np.isfinite(d) & (r > WALL_BAND[0] * d) & (r < WALL_BAND[1] * d) & (~np.isfinite(c) | (r < WALL_FRONT * c))
    return {"wall": wall, "near": near, "range": r}


def _note(d: Path, text: str) -> None:
    """A line in ``wall_sources_progress.txt`` of the station's folder, at once (25 Nov 2026: the first run on the PC
    stood for an hour without a word - its output goes to the launcher's log only when it ends)."""
    try:
        with open(d / "wall_sources_progress.txt", "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {text}\n")
    except OSError:
        pass


def find(folder: PathLike, copy_to: Optional[PathLike] = None, limit_min: float = 20.0) -> Dict[str, Any]:
    import os
    import threading
    d = Path(folder)
    t0 = time.time()
    _note(d, f"start (limit {limit_min} min)")

    def _give_up():                                              # never in the way of the stations' pass
        _note(d, f"gave up after {limit_min} min")
        os._exit(3)
    guard = threading.Timer(limit_min * 60.0, _give_up)
    guard.daemon = True
    guard.start()
    try:
        return _find(d, copy_to, t0)
    finally:
        guard.cancel()


def run_limited(folder: PathLike, copy_to: Optional[PathLike], limit_min: float) -> int:
    """The work in a child process that is ended after ``limit_min`` minutes whatever it is doing (a thread's timer
    cannot end a process that stands inside a library call)."""
    import subprocess
    import sys
    d = Path(folder)
    cmd = [sys.executable, "-m", "rover_photogrammetry.ibr.wall_sources", str(d), "--inner", "--limit-min", str(limit_min)]
    if copy_to:
        cmd += ["--copy-to", str(copy_to)]
    try:
        return subprocess.run(cmd, timeout=limit_min * 60.0 + 30.0).returncode
    except subprocess.TimeoutExpired:
        _note(d, f"ended from outside after {limit_min} min")
        return 3


def _find(d: Path, copy_to: Optional[PathLike], t0: float) -> Dict[str, Any]:
    from ..sfm.dense import read_ply_vertices
    from .sky import off_terrain, terrain_depth
    from .station_mesh import page_frame
    _note(d, "modules in")
    st = json.loads((d / "station.json").read_text(encoding="utf-8"))
    dw = json.loads((d / "dense_workspace.json").read_text(encoding="utf-8"))
    cloud = Path(dw["points"])
    dep = next(iter(sorted(d.glob("*ods_centre_depth.npz"))))
    prefix = dep.name[:-len("ods_centre_depth.npz")]
    with np.load(dep) as z:
        rng = z["range"].astype(np.float32)
    try:
        az0 = float(json.loads((d / "ods.json").read_text(encoding="utf-8")).get("azimuth_of_column_0_deg") or 0.0)
    except (OSError, ValueError):
        az0 = 0.0
    with np.load(d / f"{prefix}station_scape_terrain.npz") as z:
        td = terrain_depth(z["V"], z["F"], rng.shape, az0)
    if td is None:
        raise RuntimeError("open3d is needed for the terrain part's depth")
    _note(d, "the terrain part's depth made")
    cleaned, mask, off = off_terrain(rng, td)
    _note(d, f"off the terrain part: {off}")
    rec: Dict[str, Any] = {"station": st.get("station"), "folder": str(d), "cloud": str(cloud), "off_terrain": off,
                           "rule": f"the cloud's points within {NEAR_M} m of the pivot, in a pixel the center depth has off the terrain "
                                   f"part, at {WALL_BAND} x that depth and nearer than {WALL_FRONT} x the terrain behind"}
    if not mask.any():
        rec["note"] = "nothing stands in front of the terrain part"
    else:
        _, verts = read_ply_vertices(cloud)
        _note(d, f"the cloud read: {len(verts)} points")
        X = np.stack([np.asarray(verts[k], np.float64) for k in ("x", "y", "z")], axis=1)
        P = page_frame(X, np.asarray(st["pivot_block_m"], float), np.asarray(st["east_block"], float),
                       np.asarray(st["up_block"], float), np.asarray(st["north_block"], float))
        del X
        t = tally(np.asarray(P, np.float64), rng, cleaned, mask, az0)
        wall_i, near_i = np.flatnonzero(t["wall"]), np.flatnonzero(t["near"] & ~t["wall"])
        _note(d, f"{len(wall_i)} wall points, {len(near_i)} other near points")
        rec.update(points_in_cloud=int(len(P)), points_near=int(t["near"].sum()), wall_points=int(len(wall_i)),
                   wall_range_m=[round(float(v), 2) for v in np.percentile(t["range"][wall_i], [5, 50, 95])] if len(wall_i) else None)
        vis_f = Path(str(cloud) + ".vis")
        if len(wall_i) and vis_f.is_file():
            rest_i = near_i[::max(1, len(near_i) // 400000)]                 # a sample of the other near points
            both = np.unique(np.concatenate([wall_i, rest_i]))
            vis = dict(zip(both.tolist(), _vis_of(vis_f, both, len(P))))
            _note(d, "the points' images read")
            names = _image_names(cloud.parent)
            _note(d, f"image names: {len(names) if names else None}")
            n_img = 1 + max((int(v.max()) for v in vis.values() if len(v)), default=0)
            cw, cr = np.zeros(n_img, int), np.zeros(n_img, int)
            for i in wall_i.tolist():
                cw[vis[i]] += 1
            for i in rest_i.tolist():
                cr[vis[i]] += 1
            own = set(st.get("images") or []) if isinstance(st.get("images"), list) else set()
            rows = []
            for k in np.argsort(-cw):
                if cw[k] == 0:
                    break
                nm = names[k] if names and k < len(names) else f"image index {k}"
                rows.append({"image": nm, "wall_points": int(cw[k]), "share_of_wall": round(cw[k] / len(wall_i), 4),
                             "share_of_other_near_points": round(cr[k] / max(len(rest_i), 1), 4),
                             "this_station": (nm in own) if own else None})
            rec["images"] = rows
            rec["images_per_wall_point_median"] = float(np.median([len(vis[i]) for i in wall_i.tolist()]))
            rec["names_from"] = "the dense workspace's sparse/images.bin or .txt, registered images by ascending id" if names else "indices only (no sparse model read)"
        elif len(wall_i):
            rec["note"] = f"{vis_f.name} is not there: no images per point"
    rec["seconds"] = round(time.time() - t0, 1)
    (d / "wall_sources.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    lines = [f"# What made the mesh in front of the terrain at {rec['station']}", "",
             f"{rec.get('wall_points', 0)} of the cloud's {rec.get('points_near', 0)} points within {NEAR_M} m; off the terrain part: {off}", ""]
    if rec.get("images"):
        lines += ["| image | wall points | share of the wall | share of the other near points | this station's |", "|---|---:|---:|---:|---|"]
        lines += [f"| {r['image']} | {r['wall_points']} | {r['share_of_wall']:.3f} | {r['share_of_other_near_points']:.3f} | {r['this_station']} |"
                  for r in rec["images"][:60]]
    else:
        lines.append(rec.get("note", ""))
    (d / "wall_sources.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if copy_to:
        for ext in ("json", "md"):
            shutil.copyfile(d / f"wall_sources.{ext}", Path(copy_to) / f"wall_sources_{d.name}.{ext}")
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--copy-to", type=Path, default=None)
    ap.add_argument("--limit-min", type=float, default=20.0, help="give up (exit 3) after this many minutes")
    ap.add_argument("--inner", action="store_true", help="the work itself (the command without it starts this in a child)")
    a = ap.parse_args(argv)
    if not a.inner:
        return run_limited(a.folder, a.copy_to, a.limit_min)
    rec = find(a.folder, a.copy_to, a.limit_min)
    print(f"{rec['station']}: {rec.get('wall_points', 0)} wall points; " + (", ".join(f"{r['image'][:28]} {r['share_of_wall']:.2f}" for r in (rec.get('images') or [])[:6]) or rec.get("note", "")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
