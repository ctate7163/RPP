"""rover_photogrammetry.ibr.surface_checks (1.1.3) - the full-3D terrain against the block mesh it was made from, in numbers.

Christian, 10 Dec 2026: "the full-3d surface should be a simplified version of the block mesh.  This simplification
must not add problematic geometry like the spikes.  It should mainly fill holes smoothly and decrease triangle count far
from the viewer.  Besides that, it should look a lot like the block mesh."  The model check (rover_photogrammetry.ibr.model_check)
compares the model with the panorama from a few eyes and saw none of the needles, black patches and walls of the
bundle-i stations (flags [] on every one).  Here the surface itself is measured, with no rendering:

* invented    full-3D surface farther than the tolerance from every block-mesh surface (area, m2 and share):
              ``invented_steep`` (slope over STEEP_DEG: needles, curtains, walls - the bad kind) and ``invented_gentle``
              (hole fill, smooth - allowed);
* needles     thin steep triangles (height over NEEDLE_MIN_M, height / width over NEEDLE_RATIO), counted, and how many
              of them are invented;
* lost        block-mesh surface within NEAR_M of the pivot that the full-3D surface does not follow (rock tops shaved) -
              the other direction, asked of the block mesh's upper side alone;
* uncolored   the share of the terrain's area whose texture is black (no frame colored it and nothing filled it).

The tolerance grows with the distance from the pivot (the triangles do): max(TOL_M, TOL_FRAC x range).
``check_folder`` writes ``<prefix>_surface_check.json`` and returns the record with ``flags``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

TOL_M = 0.02
TOL_FRAC = 0.01
STEEP_DEG = 60.0
NEEDLE_MIN_M = 0.04
NEEDLE_RATIO = 4.0
NEAR_M = 10.0
SAMPLES_PER_TRIANGLE = 4            # the centroid and three points toward the corners
BLACK_LEVEL = 6                     # a texel with every channel under this is uncolored
LIMITS = {"invented_steep_m2_near": 0.05, "needles_invented_near": 20, "uncolored_share_near": 0.002,
          "lost_share_near": 0.003}         # about 1 m2 within 10 m; the first three stations measured since it counts the upper side: 0 to 0.0004
BLOCK_FINE_M2 = 0.003               # a block-mesh triangle larger than this (30 cm2) near the pivot is fill or the lower sheet
FILE = "surface_check.json"


def read_ply(path) -> Tuple[np.ndarray, np.ndarray]:
    """Vertices (n, 3) float64 and faces (m, 3) uint32 of a binary little-endian PLY of triangles (Open3D's)."""
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            head += f.readline()
        lines = head.decode("ascii", "replace").splitlines()
        if "format binary_little_endian" not in lines[1]:
            raise ValueError(f"{path}: not a binary little-endian PLY")
        nv = nf = 0
        props: list = []
        cur = None
        for ln in lines:
            t = ln.split()
            if t[:2] == ["element", "vertex"]:
                nv, cur = int(t[2]), "v"
            elif t[:2] == ["element", "face"]:
                nf, cur = int(t[2]), "f"
            elif t[:1] == ["property"] and cur == "v":
                props.append((t[2], {"double": "<f8", "float": "<f4", "uchar": "u1", "int": "<i4", "uint": "<u4"}[t[1]]))
        vt = np.dtype(props)
        v = np.frombuffer(f.read(nv * vt.itemsize), vt, nv)
        V = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
        ft = np.dtype([("n", "u1"), ("i", "<u4", (3,))])
        F = np.frombuffer(f.read(nf * ft.itemsize), ft, nf)["i"].astype(np.uint32)
    return V, F


def to_block(V_station: np.ndarray, station: Dict[str, Any]) -> np.ndarray:
    """Station frame (x east, y up, z south) -> the block frame: ENU = (x, -z, y); block = R_block_from_enu ENU + pivot."""
    V = np.asarray(V_station, np.float64)
    enu = np.stack([V[:, 0], -V[:, 2], V[:, 1]], axis=1)
    R = np.asarray(station.get("R_block_from_enu") if station.get("R_block_from_enu") is not None else np.eye(3), float)
    return enu @ R.T + np.asarray(station["pivot_block_m"], float)


def _tri_samples(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    T = V[F]
    c = T.mean(axis=1)
    return np.concatenate([c[:, None], 0.5 * (T + c[:, None])], axis=1)            # (m, 4, 3)


def _surface_points(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    T = V[F]
    return np.concatenate([V, T.mean(axis=1), 0.5 * (T[:, 0] + T[:, 1]), 0.5 * (T[:, 1] + T[:, 2]), 0.5 * (T[:, 2] + T[:, 0])])


def _distance(points: np.ndarray, V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Distance from each point to the mesh's surface (Open3D); without Open3D to its nearest surface sample."""
    try:
        import open3d as o3d
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
        out = np.empty(len(points), np.float32)
        for i in range(0, len(points), 2_000_000):
            out[i:i + 2_000_000] = sc.compute_distance(o3d.core.Tensor(np.ascontiguousarray(points[i:i + 2_000_000], np.float32))).numpy()
        return out.astype(np.float64)
    except ImportError:
        from scipy.spatial import cKDTree
        d = cKDTree(_surface_points(V, F)).query(points, distance_upper_bound=1.0)[0]
        return np.where(np.isfinite(d), d, 1.0)


def measure(V: np.ndarray, F: np.ndarray, Vb: np.ndarray, Fb: np.ndarray, pivot: np.ndarray, up: np.ndarray,
            colors: Optional[np.ndarray] = None, radius_m: Optional[float] = None) -> Dict[str, Any]:
    """The numbers of the module's head for the full-3D terrain (V, F) and the block mesh (Vb, Fb), all in one frame.
    ``colors`` (m, 3) uint8: the texture at the triangles' centroids."""
    V, Vb = np.asarray(V, np.float64), np.asarray(Vb, np.float64)
    up = np.asarray(up, float) / np.linalg.norm(up)
    T = V[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    nrm = n / np.maximum(2 * area, 1e-20)[:, None]
    slope = np.degrees(np.arccos(np.clip(np.abs(nrm @ up), 0, 1)))
    c = T.mean(axis=1)
    rel = c - pivot
    rng = np.linalg.norm(rel - np.outer(rel @ up, up), axis=1)                     # horizontal range from the mast axis
    rmax = float(radius_m or np.percentile(rng, 99.9))
    # the block mesh near the model only
    relb = Vb - pivot
    keepv = np.linalg.norm(relb - np.outer(relb @ up, up), axis=1) < rmax + 1.0
    fb = Fb[keepv[Fb].all(axis=1)]
    S = _tri_samples(V, F)
    d = _distance(S.reshape(-1, 3), Vb, fb).reshape(len(F), -1).mean(axis=1)
    tol = np.maximum(TOL_M, TOL_FRAC * rng)
    inv = d > tol
    steep = slope > STEEP_DEG
    near = rng < NEAR_M
    h = (T @ up).max(axis=1) - (T @ up).min(axis=1)                                # the triangle's height
    horiz = T - (T @ up)[..., None] * up
    e = np.linalg.norm(horiz - np.roll(horiz, 1, axis=1), axis=2).max(axis=1)      # its widest horizontal edge
    needle = steep & (h > NEEDLE_MIN_M) & (h > NEEDLE_RATIO * np.maximum(e, 1e-4) / 2.0) & (2 * area / np.maximum(h, 1e-6) < h / NEEDLE_RATIO)
    A = lambda m: round(float(area[m].sum()), 3)                                   # noqa: E731
    out: Dict[str, Any] = {
        "triangles": int(len(F)), "area_m2": A(slice(None)), "area_near_m2": A(near), "near_m": NEAR_M,
        "tolerance": f"max({TOL_M} m, {TOL_FRAC} x range)",
        "invented_m2": A(inv), "invented_share": round(float(area[inv].sum() / area.sum()), 4),
        "invented_steep_m2": A(inv & steep), "invented_gentle_m2": A(inv & ~steep),
        "invented_steep_m2_near": A(inv & steep & near), "invented_gentle_m2_near": A(inv & ~steep & near),
        "needles": int(needle.sum()), "needles_near": int((needle & near).sum()),
        "needles_invented": int((needle & inv).sum()), "needles_invented_near": int((needle & inv & near).sum()),
        "distance_to_block_mesh_mm": {"median": round(1e3 * float(np.median(d)), 1), "p95": round(1e3 * float(np.percentile(d, 95)), 1),
                                      "p99_near": round(1e3 * float(np.percentile(d[near], 99)), 1) if near.any() else None},
    }
    # the other direction, near the pivot: block-mesh surface the model does not follow
    cb = Vb[fb].mean(axis=1)
    relc = cb - pivot
    rb = np.linalg.norm(relc - np.outer(relc @ up, up), axis=1)
    nb = np.cross(Vb[fb[:, 1]] - Vb[fb[:, 0]], Vb[fb[:, 2]] - Vb[fb[:, 0]])
    ab = 0.5 * np.linalg.norm(nb, axis=1)
    # The measured surface: not the coarse sheet under it or the fill - and only what faces up.  Within 4 m of the pivot the block mesh has
    # a lower sheet as fine as the ground, which nobody sees, and until 1.2.1.dev20 all of it was "lost": 0.08 to 0.11 at every one of 63
    # stations, over the limit everywhere, so the check said nothing (the audit of 27 Dec 2026).  At Sol0474, 0116 and 0248 that sheet is
    # 99.6 to 99.8 % of what was lost, and of the upper side at most 0.04 % is
    mb = (rb < NEAR_M) & (ab < BLOCK_FINE_M2) & (nb @ up > 0)
    db = _distance(cb[mb], V, F[rng < NEAR_M + 1.0])
    lost = db > np.maximum(TOL_M, TOL_FRAC * rb[mb])
    out.update(block_area_near_m2=round(float(ab[mb].sum()), 3), lost_m2_near=round(float(ab[mb][lost].sum()), 3),
               lost_share_near=round(float(ab[mb][lost].sum() / max(ab[mb].sum(), 1e-9)), 4),
               block_to_model_mm_near={"median": round(1e3 * float(np.median(db)), 1), "p95": round(1e3 * float(np.percentile(db, 95)), 1)})
    if colors is not None:
        black = (np.asarray(colors) < BLACK_LEVEL).all(axis=1)
        out.update(uncolored_m2=A(black), uncolored_m2_near=A(black & near),
                   uncolored_share_near=round(float(area[black & near].sum() / max(area[near].sum(), 1e-9)), 5))
    flags = []
    for k, lim in LIMITS.items():
        if out.get(k) is not None and out[k] > lim:
            flags.append(f"{k} {out[k]} (limit {lim})")
    out["flags"] = flags
    out["_masks"] = {"invented": inv, "steep": steep, "needle": needle, "near": near, "d": d}
    return out


def check_folder(folder, prefix: str, block_mesh=None, write: bool = True) -> Dict[str, Any]:
    """The station folder's full-3D terrain (``<prefix>_station_scape_terrain.npz``, the faces the model shows) against
    its block mesh (``mesh.ply`` of the folder unless given)."""
    import cv2
    d = Path(folder)
    p = f"{prefix + '_' if prefix else ''}"
    z = np.load(d / f"{p}station_scape_terrain.npz")
    V, F = z["V"].astype(np.float64), z["F"].astype(np.int64)
    try:
        from .station_mesh import terrain_faces          # 1.1.4: its home (shell.py only re-exports it)
        F = np.asarray(terrain_faces(d, p, z["V"], z["F"])[0]).astype(np.int64)
    except Exception:                                            # noqa: BLE001 - every face then
        pass
    st = json.loads((d / "station.json").read_text(encoding="utf-8"))
    Vb, Fb = read_ply(block_mesh or d / "mesh.ply")
    colors = None
    sf, disc = d / f"{p}station_scape_shell.npz", d / f"{p}station_scape_disc.jpg"
    uv, tex = z["uv"], d / f"{p}station_scape_terrain.jpg"
    if sf.is_file() and disc.is_file():
        s = np.load(sf)
        if "terrain_uv" in s.files and len(s["terrain_uv"]) == len(V):
            uv, tex = s["terrain_uv"], disc
    if Path(tex).is_file():
        img = cv2.imread(str(tex), cv2.IMREAD_COLOR)
        cuv = uv[F].mean(axis=1)
        x = np.clip((cuv[:, 0] % 1.0) * img.shape[1], 0, img.shape[1] - 1).astype(int)
        y = np.clip((1.0 - cuv[:, 1]) * img.shape[0], 0, img.shape[0] - 1).astype(int)
        colors = img[y, x]
    rec = measure(to_block(V, st), F, Vb, Fb, np.asarray(st["pivot_block_m"], float), np.asarray(st["up_block"], float), colors)
    rec.pop("_masks", None)
    rec["station"] = d.name
    if write:
        (d / f"{p}{FILE}").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec
