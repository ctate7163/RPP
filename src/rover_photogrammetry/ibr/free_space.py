"""
rover_photogrammetry.ibr.free_space - the fused points that lie in space a camera saw through (Christian, 8 Dec 2026: "Add the free
space check", after Rockytop Sol0474 kept 321 steep walls no MVS point carries).

COLMAP's fusion keeps a point that two or more depth maps agree on.  Two maps can agree on a wrong surface (a slab
floating behind a crest, a wall hung from a few stray points): they were made from nearby views and share the same
mistake.  Every other camera of the block whose ray passes through that place saw something FARTHER along the same
ray - the ground behind - so the place is empty.  A wall that hangs from such points is then free to go: the sheet's
support tests (:func:`rover_photogrammetry.ibr.station_mesh.load_support`, :func:`rover_photogrammetry.ibr.mesh.gate_scene_walls`) no longer count them.

For each point X within ``radius_m`` of the mast axis and each image of the dense workspace with a geometric depth
map (cameras within ``camera_radius_m`` of the pivot):

* X projects to the map at (u, v) with depth z (the camera's z axis);
* **conflict**: every valid depth in the (2 ``WINDOW_PX`` + 1)^2 window around (u, v) is farther than
  z (1 + ``REL``) + ``ABS_M`` - the camera saw past X, and not just past its edge;
* **support**: the depth at (u, v) is within max(``ABS_M``, ``REL`` z) of z;
* nothing (occluded, no depth, outside the map) otherwise.

A point is dropped when it has at least ``MIN_CONFLICTS`` conflicts and more conflicts than supports (the images that
fused it support it, so a point needs more cameras seeing through it than seeing it).  Returns the drop mask and a
record.  Needs pycolmap (the workspace's ``sparse`` model) and the ``stereo/depth_maps/*.geometric.bin`` files; the
cloud is untouched when they are not there.

Standalone on purpose (numpy, scipy-free, pycolmap): the same file runs as the PC test
(``scripts/dev/free_space/free_space_test.py``) before it is part of a station run.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger("rover_photogrammetry.ibr")

FREE_SPACE = True               # 9 Dec 2026 (Christian: "If you need a spike test ... run it in the rpv update"): on in
                                # the station run; Sol0474 is made first and its model check is the test
DROPPED_POINTS_FILE = "fused_dropped.npy"   # beside mesh_report.json: every point the mesh step's filters dropped
REL = 0.03                      # depth tolerance, share of the point's depth ...
ABS_M = 0.05                    # ... and at least this (m)
WINDOW_PX = 2                   # a conflict needs the whole (2 w + 1)^2 window of the map farther than the point
MIN_CONFLICTS = 2               # a point is dropped with at least this many cameras seeing through it ...
RADIUS_M = 45.0                 # the points looked at: within this of the mast axis
CAMERA_RADIUS_M = 120.0         # the cameras used: within this of the pivot
MAX_DEPTH_M = 150.0             # a map's depth beyond this is no depth
CHUNK = 4_000_000               # points projected at a time (memory)


def read_colmap_array(path) -> np.ndarray:
    """A COLMAP dense map (``width&height&channels&`` then float32, column-major) as (height, width)."""
    raw = Path(path).read_bytes()
    k, n = 0, 0
    while n < 3:
        if k >= min(len(raw), 64):
            raise ValueError(f"not a COLMAP dense map: {path}")
        if raw[k:k + 1] == b"&":
            n += 1
        k += 1
    w, h, c = (int(x) for x in raw[:k].decode("ascii").strip("&").split("&"))
    a = np.frombuffer(raw[k:], dtype=np.float32, count=w * h * c).reshape((w, h, c), order="F")
    return np.transpose(a, (1, 0, 2))[:, :, 0]


def _pinhole(cam) -> Tuple[float, float, float, float, int, int]:
    """(fx, fy, cx, cy, width, height) of an undistorted workspace camera (PINHOLE or SIMPLE_PINHOLE)."""
    p = np.asarray(cam.params, float)
    name = str(getattr(cam, "model_name", None) or cam.model).upper()
    if "SIMPLE_PINHOLE" in name or len(p) == 3:
        return float(p[0]), float(p[0]), float(p[1]), float(p[2]), int(cam.width), int(cam.height)
    return float(p[0]), float(p[1]), float(p[2]), float(p[3]), int(cam.width), int(cam.height)


def _window_min(d: np.ndarray, w: int) -> np.ndarray:
    """The minimum valid (> 0) depth in the (2 w + 1)^2 window of every pixel; +inf where none."""
    big = np.where(d > 0, d, np.inf).astype(np.float32)
    out = big.copy()
    h, wd = big.shape
    pad = np.pad(big, w, constant_values=np.inf)
    for dy in range(2 * w + 1):
        for dx in range(2 * w + 1):
            np.minimum(out, pad[dy:dy + h, dx:dx + wd], out=out)
    return out


def classify(points: np.ndarray, R: np.ndarray, C: np.ndarray, K: Tuple[float, float, float, float, int, int],
             depth: np.ndarray, wmin: Optional[np.ndarray] = None, rel: float = REL, abs_m: float = ABS_M,
             window_px: int = WINDOW_PX) -> Tuple[np.ndarray, np.ndarray]:
    """(conflict (n,) bool, support (n,) bool) of ``points`` (world, (n, 3)) against one camera (``R`` world->camera,
    center ``C``) and its depth map (any resolution: the camera's pixels are scaled to it)."""
    fx, fy, cx, cy, W, H = K
    h, w = depth.shape
    sx, sy = w / float(W), h / float(H)
    Xc = (np.asarray(points, np.float32) - np.asarray(C, np.float32)) @ np.asarray(R, np.float32).T
    z = Xc[:, 2]
    n = len(points)
    conflict = np.zeros(n, bool)
    support = np.zeros(n, bool)
    front = z > 0.05
    if not front.any():
        return conflict, support
    i = np.flatnonzero(front)
    u = (fx * Xc[i, 0] / z[i] + cx) * sx
    v = (fy * Xc[i, 1] / z[i] + cy) * sy
    ui, vi = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    i, ui, vi = i[inside], ui[inside], vi[inside]
    if not len(i):
        return conflict, support
    if wmin is None:
        wmin = _window_min(depth, window_px)
    zi = z[i]
    dc = depth[vi, ui]
    dm = wmin[vi, ui]
    tol = np.maximum(abs_m, rel * zi)
    conflict[i] = np.isfinite(dm) & (dm > zi * (1.0 + rel) + abs_m)
    support[i] = (dc > 0) & (np.abs(dc - zi) <= tol)
    return conflict, support


def workspace_views(ws: Path, pivot: np.ndarray, camera_radius_m: float = CAMERA_RADIUS_M):
    """(R world->camera, C, (fx, fy, cx, cy, W, H), depth map) of each image of the dense workspace ``ws`` with a
    geometric depth map whose camera is within ``camera_radius_m`` of ``pivot``; None for an image left out."""
    import pycolmap
    model = pycolmap.Reconstruction(str(ws / "sparse"))
    dm_dir = ws / "stereo" / "depth_maps"
    for im in sorted(model.images.values(), key=lambda im: im.name):
        f = dm_dir / f"{im.name}.geometric.bin"
        Cw = np.asarray(im.projection_center(), float)
        if not f.is_file() or np.linalg.norm(Cw - pivot) > camera_radius_m:
            yield None
            continue
        try:
            d = read_colmap_array(f)
        except (OSError, ValueError):
            yield None
            continue
        d = np.where((d > 0) & (d < MAX_DEPTH_M), d, 0).astype(np.float32)
        if not (d > 0).any():
            yield None
            continue
        cw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        yield np.asarray(cw.rotation.matrix(), float), Cw, _pinhole(model.cameras[im.camera_id]), d


def add_view(Xs: np.ndarray, view, nconf: np.ndarray, nsup: np.ndarray) -> None:
    """Add one view's conflicts and supports (:func:`classify`) to the counts, in chunks."""
    R, C, K, d = view
    wmin = _window_min(d, WINDOW_PX)
    for a in range(0, len(Xs), CHUNK):
        c, s = classify(Xs[a:a + CHUNK], R, C, K, d, wmin)
        nconf[a:a + CHUNK] += c
        nsup[a:a + CHUNK] += s


def free_space_points(points: np.ndarray, workspace, pivot: Sequence[float], up: Sequence[float],
                      radius_m: float = RADIUS_M, camera_radius_m: float = CAMERA_RADIUS_M,
                      min_conflicts: int = MIN_CONFLICTS, progress: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
    """(drop mask (n,), record) - see the module.  ``workspace``: the dense workspace (``fused.ply``'s folder: its
    ``sparse`` model and ``stereo/depth_maps``)."""
    X = np.asarray(points)
    drop = np.zeros(len(X), bool)
    ws = Path(workspace)
    dm_dir, sp = ws / "stereo" / "depth_maps", ws / "sparse"
    rec: Dict[str, Any] = {"rule": "a point is dropped when cameras see through it: at least min_conflicts conflicts "
                                   "and more conflicts than supports", "rel": REL, "abs_m": ABS_M, "window_px": WINDOW_PX,
                           "min_conflicts": int(min_conflicts), "radius_m": radius_m, "camera_radius_m": camera_radius_m}
    if not (sp / "images.bin").is_file() or not dm_dir.is_dir():
        rec["skipped"] = f"no {sp}/images.bin or {dm_dir}"
        return drop, rec
    t0 = time.time()
    P = np.asarray(pivot, float)
    u_ = np.asarray(up, float) / np.linalg.norm(up)
    v = X - P
    hd = np.linalg.norm(v - (v @ u_)[:, None] * u_, axis=1)
    sel = np.flatnonzero(hd <= radius_m)
    Xs = X[sel].astype(np.float32)
    nconf = np.zeros(len(sel), np.int16)
    nsup = np.zeros(len(sel), np.int16)
    used, skipped = 0, 0
    for view in workspace_views(ws, P, camera_radius_m):
        if view is None:
            skipped += 1
            continue
        add_view(Xs, view, nconf, nsup)
        used += 1
        if progress and used % 25 == 0:
            log.info("free space: %d images, %.0f s", used, time.time() - t0)
    bad = (nconf >= int(min_conflicts)) & (nconf > nsup)
    drop[sel[bad]] = True
    rec.update(points_looked_at=int(len(sel)), images_used=used, images_skipped=skipped, dropped=int(bad.sum()),
               with_any_conflict=int((nconf > 0).sum()), seconds=round(time.time() - t0, 1))
    rec["_conflicts"], rec["_supports"], rec["_index"] = nconf, nsup, sel            # for the test's report (not JSON)
    return drop, rec
