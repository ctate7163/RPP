"""
rpp.ibr.mesh - one clean surface for a station: the fused points meshed, the mesh cleaned, a far-field sphere.

Plan of 31 Oct 2026 (step 2).  The dense fusion (``rpp dense``, ``<project>/dense/fused.ply``) gives points; a
mesh from them is one surface every image's depth map is then cast from (:mod:`.raycast`), so the depth maps agree
with each other by construction.  The surface comes from COLMAP's Delaunay mesher when the COLMAP executable is at
hand (it carves free space with the visibility rays and is honest about holes), else from Open3D's Poisson
reconstruction with its low-density skin trimmed (the fallback is named in the report).

Cleanup, in order, each step counted in ``mesh_report.json``:

1. connected components holding less than ``component_fraction`` of the triangles are dropped (floaters);
2. rubber sheets: triangles both long-edged (longest edge > max(0.10 m, 4 x 3 x range x 0.68 mrad)) and grazing
   as seen from the pivot (|n . v| < ``grazing``) are dropped - the skins stretched across occlusion edges;
3. support: triangles whose centroid is farther than tau(range) + half their longest edge from the nearest fused
   point are dropped (surface hallucinated over gaps);
4. radius: terrain farther than ``radius_m`` (30 m; 20 m on 10 Nov morning) from the mast's axis - the vertical through the pivot,
   horizontal distance - is dropped (Christian, 10 Nov 2026: "cut off at 20 m from the axis of the mast rotation", then 30 m);
   the ground plane takes over beyond it;
5. quadric decimation to ``target_triangles`` and five Taubin smoothing iterations (no shrinkage).

Beyond the mesh (10 Nov 2026): **the ground plane** out to ``plane_radius_m`` (100 m) from the axis, then **the sky
at infinity** (:mod:`.raycast`).  The plane (:func:`fit_ground_plane`) is fitted to the terrain the station sees,
the fused points and the block's tie points 3-100 m from the axis: the median point of every 10 deg x range-ring
bin, then a Huber line fit z = a x + b y + c over the bins, so the near field's density does not outvote the far
rings and an outlier bin does not tilt it.  It follows the regional slope (a horizontal plane on a 10 deg slope is
17 m off at 100 m); ``horizontal=True``, or a tilt over 20 deg, or fewer than 8 bins, gives the horizontal plane at
the median height instead.  Its misfit per ring is in ``ground_plane.json``; the tie points on it are checked again
in the depth maps' report.  The mesh's holes within 30 m show the plane too.  Beyond 100 m the 64 mm disparity of an
8K equirect is under a pixel (about 0.7 px at 100 m), so the sky at infinity shows no stereo error to speak of.
Only the fused points within ``radius_m`` + 5 m are meshed; the farther ones feed the plane fit.

tau(z) = max(0.05 m, 0.02 z, 3 sigma_z) with sigma_z the single-pair Navcam estimate at half resolution
(0.5 px x 0.68 mrad x z^2 / 0.424 m) - the depth tolerance of the support check, the coherence check and the
visibility test of the ODS render.
"""
from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

log = logging.getLogger("rpp.ibr.mesh")
PathLike = Union[str, Path]

NAVCAM_HALF_IFOV_RAD = 0.68e-3       # Navcam at half resolution (8K ODS sampling)
NAVCAM_BASELINE_M = 0.424
DEFAULT_RADIUS_M = 75.0             # the mesh: horizontal distance from the mast axis (10 Nov: 20 m, then 30; 12 Nov, 0.97.0: 50 m - Christian: "make sure it extends all the way to 50. The mesh can be extra simplified at that distances")
#                                     12 Nov, later: 75 m - "the terrain should go out further to maybe 75 m. the sky sphere can be at
#                                     infinity, and a plane extending out to 200 m should blend between the terrain and sky")
DEFAULT_PLANE_RADIUS_M = 200.0      # the ground plane out to here (horizontal); then the sky at infinity
DEFAULT_FAR_RADIUS_M = 100.0        # the 0.96.0 prototype's finite far sphere (rpp mesh --far-radius)
PLANE_RINGS_M = (3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 45.0, 65.0, 100.0, 140.0, 200.0)
PLANE_SECTOR_DEG = 10.0
PLANE_MAX_TILT_DEG = 20.0
PLANE_MIN_BINS = 8
PLANE_MIN_POINTS_PER_BIN = 5
DEFAULT_TARGET_TRIANGLES = 6_000_000
# 10 Nov (Christian: "The near and mid terrain needs a little more detail and higher polygon count"): Poisson per zone of
# horizontal distance from the mast axis - each zone meshed from the points within its outer edge + 1 m, so its octree
# box is small and depth 10 is ~1 cm at 0-4 m, ~2.5 cm at 4-12 m, ~4 cm at 12-20 m, ~6 cm at 20-30 m; the zones overlap by ZONE_OVERLAP_M
# (no gap for a ray to fall through)
MESH_ZONES = ((0.0, 4.0, 10), (4.0, 12.0, 10), (12.0, 20.0, 10), (20.0, 30.0, 10), (30.0, None, 9))   # (inner m, outer m or None = the mesh radius, depth); 0.97.0: 30-50 m at depth 9 (~20 cm), "extra simplified"
ZONE_OVERLAP_M = 0.3
GRAZING = 0.10
COMPONENT_FRACTION = 0.01


def sigma_z(z) -> np.ndarray:
    """The single-pair Navcam depth error at half resolution (meters) at range ``z``."""
    z = np.asarray(z, float)
    return 0.5 * NAVCAM_HALF_IFOV_RAD * z ** 2 / NAVCAM_BASELINE_M


def tau_m(z) -> np.ndarray:
    """tau(z) = max(0.05 m, 0.02 z, 3 sigma_z): the depth tolerance at range ``z``."""
    z = np.asarray(z, float)
    return np.maximum(0.05, np.maximum(0.02 * z, 3.0 * sigma_z(z)))


# ----------------------------------------------------------------------------- geometry as arrays
def triangle_geometry(V: np.ndarray, F: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(centroids (m, 3), unit normals (m, 3), longest edge (m,)) of the triangles ``F`` over the vertices ``V``."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cen = (a + b + c) / 3.0
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    n = n / np.where(ln > 0, ln, 1.0)[:, None]
    e = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], axis=1)
    return cen, n, e.max(axis=1)


def connected_components(F: np.ndarray, n_vertices: int) -> np.ndarray:
    """A component label per triangle (triangles sharing a vertex are connected): union-find over the vertices."""
    parent = np.arange(n_vertices)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for tri in F:
        r0 = find(tri[0])
        for v in tri[1:]:
            r = find(v)
            if r != r0:
                parent[r] = r0
    roots = np.array([find(v) for v in F[:, 0]])
    _, labels = np.unique(roots, return_inverse=True)
    return labels


def keep_triangles(V: np.ndarray, F: np.ndarray, keep: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``F[keep]`` with the unused vertices dropped and the indices renumbered."""
    F2 = F[keep]
    used = np.unique(F2)
    remap = -np.ones(len(V), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F2]


def horizontal_distance(X: np.ndarray, pivot: Sequence[float], up: Sequence[float] = (0, 0, 1)) -> np.ndarray:
    """Distance of the points from the vertical axis (``up``) through ``pivot``: the mast's azimuth axis to within
    the rover's tilt (a 5 deg tilt moves the 20 m boundary by 0.2 m for ground 2 m below the head)."""
    u = np.asarray(up, float) / np.linalg.norm(up)
    d = np.asarray(X, float).reshape(-1, 3) - np.asarray(pivot, float)
    return np.linalg.norm(d - (d @ u)[:, None] * u, axis=1)


def _horizontal_axes(up: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.asarray(up, float) / np.linalg.norm(up)
    a = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = a - (a @ u) * u
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1), u


def fit_ground_plane(points: np.ndarray, pivot: Sequence[float], up: Sequence[float] = (0, 0, 1),
                     radius_m: float = DEFAULT_PLANE_RADIUS_M, rings: Sequence[float] = PLANE_RINGS_M,
                     sector_deg: float = PLANE_SECTOR_DEG, horizontal: bool = False,
                     max_tilt_deg: float = PLANE_MAX_TILT_DEG) -> Dict[str, Any]:
    """The ground plane of a station (see the module doc): ``normal`` (unit, upward), ``offset`` (n . X = offset),
    ``centre`` (the pivot), ``up``, ``radius_m`` (its horizontal reach), the tilt and its downhill azimuth, the
    misfit per ring, and how it was made."""
    P = np.asarray(pivot, float)
    e1, e2, u = _horizontal_axes(up)
    X = np.asarray(points, float).reshape(-1, 3)
    X = X[np.all(np.isfinite(X), axis=1)]
    d = X - P
    x, y, z = d @ e1, d @ e2, d @ u
    r = np.hypot(x, y)
    rings = np.asarray([v for v in rings if v <= radius_m] + ([radius_m] if rings[-1] < radius_m else []), float)
    sel = (r >= rings[0]) & (r <= rings[-1])
    rep: Dict[str, Any] = {"centre": P.tolist(), "up": u.tolist(), "radius_m": float(radius_m), "points": int(sel.sum())}
    bins = []
    if sel.any():
        ring = np.clip(np.searchsorted(rings, r[sel], side="right") - 1, 0, len(rings) - 2)
        sec = np.floor((np.degrees(np.arctan2(y[sel], x[sel])) % 360.0) / sector_deg).astype(int)
        key = ring * 1000 + sec
        order = np.argsort(key, kind="stable")
        ks, starts = np.unique(key[order], return_index=True)
        ends = np.r_[starts[1:], len(order)]
        xs, ys, zs = x[sel][order], y[sel][order], z[sel][order]
        for k, a, b in zip(ks, starts, ends):
            if b - a < PLANE_MIN_POINTS_PER_BIN:
                continue
            bins.append((int(k // 1000), float(np.median(xs[a:b])), float(np.median(ys[a:b])), float(np.median(zs[a:b])), int(b - a)))
    rep["bins"] = len(bins)
    B = np.array([b[1:4] for b in bins]) if bins else np.zeros((0, 3))
    az_cov = len({int((np.degrees(np.arctan2(b[2], b[1])) % 360) // 30) for b in bins}) * 30
    rep["azimuth_coverage_deg"] = int(az_cov)
    a_, b_, c_ = 0.0, 0.0, float(np.median(B[:, 2])) if len(B) else (float(np.median(z[sel])) if sel.any() else -2.0)
    method = "fit"
    if horizontal:
        method = "horizontal (asked)"
    elif len(B) < PLANE_MIN_BINS or az_cov < 90:
        method = f"horizontal ({len(B)} bins over {az_cov} deg of azimuth: too few to fit a tilt)"
    else:
        A = np.c_[B[:, 0], B[:, 1], np.ones(len(B))]
        w = np.ones(len(B))
        coef = np.array([0.0, 0.0, c_])
        for _ in range(20):                                    # Huber IRLS, scale 0.3 m
            sw = np.sqrt(w)
            coef = np.linalg.lstsq(A * sw[:, None], B[:, 2] * sw, rcond=None)[0]
            res = B[:, 2] - A @ coef
            k = 1.345 * max(0.3, 1.4826 * float(np.median(np.abs(res - np.median(res)))))
            w = np.where(np.abs(res) <= k, 1.0, k / np.maximum(np.abs(res), 1e-12))
        tilt = float(np.degrees(np.arctan(np.hypot(coef[0], coef[1]))))
        if tilt > max_tilt_deg:
            method = f"horizontal (the fit tilted {tilt:.1f} deg > {max_tilt_deg:g})"
        else:
            a_, b_, c_ = (float(v) for v in coef)
    n = u - a_ * e1 - b_ * e2
    n /= np.linalg.norm(n)
    point = P + c_ * u
    grad = a_ * e1 + b_ * e2                                  # uphill, horizontal
    rep.update({"method": method, "normal": n.tolist(), "offset": float(n @ point), "point": point.tolist(),
                "height_below_pivot_m": float(-c_), "tilt_deg": float(np.degrees(np.arctan(np.hypot(a_, b_)))),
                "downhill_direction": (-grad / np.linalg.norm(grad)).tolist() if np.hypot(a_, b_) > 0 else None})
    if len(B):
        res = B[:, 2] - (a_ * B[:, 0] + b_ * B[:, 1] + c_)
        rr = np.array([b[0] for b in bins])
        rep["rms_m"] = float(np.sqrt(np.mean(res ** 2)))
        rep["by_ring"] = [{"ring_m": [float(rings[i]), float(rings[i + 1])], "bins": int((rr == i).sum()),
                           "median_dz_m": float(np.median(res[rr == i])), "p90_abs_dz_m": float(np.quantile(np.abs(res[rr == i]), 0.9))}
                          for i in range(len(rings) - 1) if (rr == i).any()]
    return rep


SUPPORT_SLIVERS = True     # 1.1.2 z84 (Christian, 5 Dec 2026, 17:42: "nip those in the bud wherever in the processing
#                            chain those are added"; 3 Dec: not in the MVS -> not real): the support step judged a triangle
#                            by its centroid less half its longest edge, so a 0.6 m sliver standing on one point passed
#                            (Rockytop Sol0474: 147 tall slivers behind the rock in mesh.ply, none carried by the MVS).  A
#                            steep triangle longer than twice the tolerance must have SLIVER_SUPPORT_SHARE of
#                            SLIVER_SAMPLES points on it within the tolerance of a point.
SLIVER_STEEP_COS = 0.3
SLIVER_SAMPLES = 10
SLIVER_SUPPORT_SHARE = 0.5


def support_share(V: np.ndarray, F: np.ndarray, tree, pivot) -> np.ndarray:
    """(m,) the share of SLIVER_SAMPLES fixed points on each triangle (barycentric, the same for every triangle) that
    lie within tau(range) of a point of ``tree`` (a cKDTree of the MVS points)."""
    w = np.random.default_rng(0).dirichlet([1.0, 1.0, 1.0], SLIVER_SAMPLES)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    S = (w[None, :, 0:1] * a[:, None] + w[None, :, 1:2] * b[:, None] + w[None, :, 2:3] * c[:, None]).reshape(-1, 3)
    d, _ = tree.query(S, k=1)
    r = np.linalg.norm(S - np.asarray(pivot, float), axis=1)
    return (d <= tau_m(r)).reshape(len(F), SLIVER_SAMPLES).mean(1)


def clean_arrays(V: np.ndarray, F: np.ndarray, pivot: Sequence[float], points: Optional[np.ndarray] = None,
                 radius_m: float = DEFAULT_RADIUS_M, component_fraction: float = COMPONENT_FRACTION,
                 grazing: float = GRAZING, up: Optional[Sequence[float]] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Cleanup steps 1-4 on arrays: components, rubber sheets, support (when ``points`` are given), radius (the
    horizontal distance from the axis along ``up`` through the pivot; the 3-D range when ``up`` is None).
    Returns (V, F, report) with the triangles in and out per step."""
    P = np.asarray(pivot, float)
    rep: Dict[str, Any] = {"triangles_in": int(len(F)), "steps": []}
    # 1 components
    if len(F) and component_fraction > 0:
        lab = connected_components(F, len(V))
        counts = np.bincount(lab)
        keep = counts[lab] >= component_fraction * len(F)
        rep["steps"].append({"step": "components", "removed": int((~keep).sum()), "components": int(len(counts)),
                             "kept_components": int((counts >= component_fraction * len(F)).sum())})
        V, F = keep_triangles(V, F, keep)
    # 2 rubber sheets
    if len(F):
        cen, n, longest = triangle_geometry(V, F)
        v = cen - P
        r = np.linalg.norm(v, axis=1)
        v = v / np.where(r > 0, r, 1.0)[:, None]
        long_edge = longest > np.maximum(0.10, 4.0 * 3.0 * r * NAVCAM_HALF_IFOV_RAD)
        graze = np.abs(np.sum(n * v, axis=1)) < grazing
        keep = ~(long_edge & graze)
        rep["steps"].append({"step": "rubber_sheets", "removed": int((~keep).sum()), "long_edged": int(long_edge.sum()),
                             "grazing": int(graze.sum())})
        V, F = keep_triangles(V, F, keep)
    # 3 support
    if len(F) and points is not None and len(points):
        from scipy.spatial import cKDTree
        cen, nrm_, longest = triangle_geometry(V, F)
        tree = cKDTree(np.asarray(points, float))
        d, _ = tree.query(cen, k=1)
        r = np.linalg.norm(cen - P, axis=1)
        d_eff = np.maximum(0.0, d - 0.5 * longest)          # a triangle's own size: its centroid is never on a point
        keep = d_eff <= tau_m(r)
        slivers = 0
        if SUPPORT_SLIVERS and up is not None:          # 1.1.2 z84: the half-edge allowance let tall slivers through
            u_ = np.asarray(up, float) / np.linalg.norm(up)
            steep = (np.abs(nrm_ @ u_) < SLIVER_STEEP_COS) & keep
            cand = np.nonzero(steep & (longest > 2.0 * tau_m(r)))[0]
            if len(cand):
                ok = support_share(V, F[cand], tree, P) >= SLIVER_SUPPORT_SHARE
                keep[cand[~ok]] = False
                slivers = int((~ok).sum())
        rep["steps"].append({"step": "support", "removed": int((~keep).sum()), "median_distance_m": float(np.median(d)),
                             "steep_long_unsupported": slivers})
        V, F = keep_triangles(V, F, keep)
    # 4 radius
    if len(F) and radius_m:
        cen, _, _ = triangle_geometry(V, F)
        dist = horizontal_distance(cen, P, up) if up is not None else np.linalg.norm(cen - P, axis=1)
        keep = dist <= radius_m
        rep["steps"].append({"step": "radius", "removed": int((~keep).sum()), "radius_m": float(radius_m),
                             "measured": "from the mast axis (horizontal)" if up is not None else "from the pivot (3-D)"})
        V, F = keep_triangles(V, F, keep)
    rep["triangles_out"] = int(len(F))
    rep["vertices_out"] = int(len(V))
    return V, F, rep


def coverage_by_range(V: np.ndarray, F: np.ndarray, pivot: Sequence[float], rings=(0, 2, 5, 10, 20, 40, 60, 100)) -> list:
    """Triangles and area per range ring from the pivot (the report's coverage table)."""
    if not len(F):
        return []
    cen, _, _ = triangle_geometry(V, F)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    r = np.linalg.norm(cen - np.asarray(pivot, float), axis=1)
    out = []
    for lo, hi in zip(rings[:-1], rings[1:]):
        m = (r >= lo) & (r < hi)
        out.append({"range_m": [lo, hi], "triangles": int(m.sum()), "area_m2": float(area[m].sum())})
    return out


def sphere_arrays(pivot: Sequence[float], radius: float = DEFAULT_FAR_RADIUS_M, step_deg: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """A UV sphere about ``pivot`` with ~``step_deg`` facets, triangles facing inwards (seen from the pivot)."""
    P = np.asarray(pivot, float)
    n_az = max(8, int(round(360.0 / step_deg)))
    n_el = max(4, int(round(180.0 / step_deg)))
    az = np.linspace(0, 2 * np.pi, n_az, endpoint=False)
    el = np.linspace(-np.pi / 2, np.pi / 2, n_el + 1)
    V = [P + np.array([0.0, 0.0, -radius])]
    for e in el[1:-1]:
        ce, se = np.cos(e), np.sin(e)
        V.extend(P + radius * np.stack([ce * np.cos(az), ce * np.sin(az), np.full_like(az, se)], axis=1))
    V.append(P + np.array([0.0, 0.0, radius]))
    V = np.asarray(V)
    F = []
    rows = n_el - 1
    base = lambda k: 1 + k * n_az            # noqa: E731
    for j in range(n_az):
        F.append([0, base(0) + (j + 1) % n_az, base(0) + j])
    for k in range(rows - 1):
        for j in range(n_az):
            a, b = base(k) + j, base(k) + (j + 1) % n_az
            c, d = base(k + 1) + j, base(k + 1) + (j + 1) % n_az
            F.append([a, b, d])
            F.append([a, d, c])
    top = len(V) - 1
    for j in range(n_az):
        F.append([top, base(rows - 1) + j, base(rows - 1) + (j + 1) % n_az])
    return V, np.asarray(F, dtype=np.int64)


# ----------------------------------------------------------------------------- Open3D in and out
def _o3d():
    try:
        import open3d as o3d
    except ImportError as e:                                                        # pragma: no cover
        raise ImportError('rpp.ibr needs open3d (0.20 or later for Python 3.13): python -m pip install "open3d>=0.20"') from e
    return o3d


def to_o3d(V: np.ndarray, F: np.ndarray):
    o3d = _o3d()
    m = o3d.geometry.TriangleMesh()
    m.vertices = o3d.utility.Vector3dVector(np.asarray(V, float))
    m.triangles = o3d.utility.Vector3iVector(np.asarray(F, np.int32))
    return m


def from_o3d(m) -> Tuple[np.ndarray, np.ndarray]:
    return np.asarray(m.vertices, float), np.asarray(m.triangles, np.int64)


def read_points(ply: PathLike) -> np.ndarray:
    """The points of a PLY (``fused.ply``) as (n, 3)."""
    return np.asarray(_o3d().io.read_point_cloud(str(ply)).points, float)


ONE_PLACE = True                # 1.0.9: fused points seen from one place only are kept only among triangulated ones
ONE_PLACE_M = 0.02              # ... the frames that fused a point all stood within this of each other: one place
ONE_PLACE_NEAR = (0.05, 0.005)  # ... it stays when the triangulated points within this (m, + x its range) ...
ONE_PLACE_SUPPORT = 3           # ... are this many or more
ONE_PLACE_RADIUS_M = 25.0       # ... looked at within this of the mast axis (beyond, the cloud as it is)


def read_vis(vis: PathLike) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """COLMAP's ``fused.ply.vis``: (counts (n,), starts (n,) into ``ids``, ids) - the images (their index in the
    dense workspace's model, by image id) each fused point was made from."""
    raw = np.fromfile(str(vis), np.uint32)
    n = int(raw[0]) | (int(raw[1]) << 32)
    a = raw[2:]
    cnt = np.empty(n, np.int64)
    start = np.empty(n, np.int64)
    p = 0
    for i in range(n):                                          # (each record is its count, then that many ids)
        c = int(a[p])
        cnt[i] = c
        start[i] = p + 1
        p += 1 + c
    return cnt, start, a


def one_place_points(points: np.ndarray, ply: PathLike, pivot: Sequence[float], up: Sequence[float],
                     radius_m: float = ONE_PLACE_RADIUS_M) -> Tuple[np.ndarray, Dict[str, Any]]:
    """1.0.9 (Christian, 29 Nov 2026: "The spikes coming from the 'repared' mesh look like a huge problem.  Go back in
    the processing chain until you find the root cause and fix it there"): the fused points that no two PLACES saw.

    COLMAP's fusion keeps a point that two depth maps agree on (``min_num_pixels`` 2).  A station's Hazcams take the
    same view again on later sols with the rover standing still: two such frames agree on anything, sky included,
    because their depth maps were made from the same view - nothing was triangulated between them.  Bell Island
    (Sol1454): 15 % of the points within 20 m were fused from frames that stood within 1 cm of each other; the post
    2.9 m tall 4 m from the mast was 27 such points, fused from front-Hazcam frames of sols 1456 and 1458 where the
    sky beside the deployed arm had escaped the sky mask.  Points 0.5 - 1 m over the local ground: 87 % of them of
    one place; points on the ground: 14 %.

    A point whose frames (``ply`` + ``.vis``; the dense workspace's ``sparse`` model for their centers) all stood
    within ``ONE_PLACE_M`` of each other is kept only where ``ONE_PLACE_SUPPORT`` triangulated points lie within
    ``ONE_PLACE_NEAR`` of it: on the ground among others it stays, alone in the air it goes (Bell Island: 0.2 % of
    the points, 0.2 % of those on the ground, 76 % of those 0.5 - 1 m up, the post whole).  Returns (drop mask,
    record); nothing dropped when the files are not there."""
    from scipy.spatial import cKDTree
    X = np.asarray(points, float)
    drop = np.zeros(len(X), bool)
    ply = Path(ply)
    vis, sp = Path(str(ply) + ".vis"), ply.parent / "sparse"
    rec: Dict[str, Any] = {"rule": "points fused from one place only kept among triangulated ones", "place_m": ONE_PLACE_M,
                           "near": list(ONE_PLACE_NEAR), "support": ONE_PLACE_SUPPORT, "radius_m": radius_m}
    if not vis.is_file() or not (sp / "images.bin").is_file():
        rec["skipped"] = f"no {vis.name} or {sp}/images.bin"
        return drop, rec
    import pycolmap
    t0 = time.time()
    model = pycolmap.Reconstruction(str(sp))
    ids = sorted(model.images)
    C = np.array([np.asarray(model.images[i].projection_center(), float) for i in ids])
    cnt, start, a = read_vis(vis)
    if len(cnt) != len(X):
        rec["skipped"] = f"{vis.name} has {len(cnt)} points, the cloud {len(X)}"
        return drop, rec
    sel = np.flatnonzero(horizontal_distance(X, pivot, up) <= float(radius_m))
    c = cnt[sel]
    ok = c > 0
    sel, c = sel[ok], c[ok]
    flat = np.repeat(start[sel], c) + (np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c))
    img = np.minimum(a[flat].astype(np.int64), len(ids) - 1)
    off = np.r_[0, np.cumsum(c)[:-1]]
    lo = np.stack([np.minimum.reduceat(C[img, k], off) for k in range(3)], 1)
    hi = np.stack([np.maximum.reduceat(C[img, k], off) for k in range(3)], 1)
    one = np.linalg.norm(hi - lo, axis=1) < ONE_PLACE_M
    rec.update(points_looked_at=int(len(sel)), one_place=int(one.sum()))
    if one.any() and (~one).any():
        tri = cKDTree(X[sel[~one]])
        q = sel[one]
        r = np.linalg.norm(X[q] - np.asarray(pivot, float), axis=1)
        n_near = tri.query_ball_point(X[q], ONE_PLACE_NEAR[0] + ONE_PLACE_NEAR[1] * r, return_length=True)
        drop[q[np.asarray(n_near) < ONE_PLACE_SUPPORT]] = True
    rec.update(dropped=int(drop.sum()), seconds=round(time.time() - t0, 1))
    return drop, rec


def read_points_normals(ply: PathLike) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """(points (n, 3), normals (n, 3) or None) of a PLY: COLMAP's fused cloud carries normals oriented to its cameras."""
    pc = _o3d().io.read_point_cloud(str(ply))
    P = np.asarray(pc.points, float)
    return P, (np.asarray(pc.normals, float) if pc.has_normals() else None)


def read_mesh(ply: PathLike) -> Tuple[np.ndarray, np.ndarray]:
    return from_o3d(_o3d().io.read_triangle_mesh(str(ply)))


def write_mesh(ply: PathLike, V: np.ndarray, F: np.ndarray) -> Path:
    o3d = _o3d()
    Path(ply).parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(ply), to_o3d(V, F), write_ascii=False, compressed=False, print_progress=False)
    return Path(ply)


def poisson_arrays(points: np.ndarray, normals: Optional[np.ndarray] = None, depth: int = 10,
                   density_quantile: float = 0.02, viewpoint: Optional[Sequence[float]] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Open3D Poisson over the points, the lowest ``density_quantile`` of the vertices (the skin Poisson stretches
    over gaps) trimmed.  Normals: the given ones (the fused cloud's, oriented to the cameras by COLMAP); else
    estimated and turned toward ``viewpoint`` (the mast head) - 10 Nov: before, a cloud of more than 200,000
    points got unoriented normals, which Poisson turns into lumps and holes."""
    o3d = _o3d()
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, float))
    nsrc = "given"
    if normals is not None and len(normals) == len(points) and np.isfinite(normals).all() and np.abs(normals).sum() > 0:
        pcd.normals = o3d.utility.Vector3dVector(np.asarray(normals, float))
    else:
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.5, max_nn=30))
        if viewpoint is not None:
            pcd.orient_normals_towards_camera_location(np.asarray(viewpoint, float))
            nsrc = "estimated, toward the mast head"
        elif len(points) < 200_000:
            pcd.orient_normals_consistent_tangent_plane(10)
            nsrc = "estimated, tangent-plane orientation"
        else:
            nsrc = "estimated, unoriented"
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=int(depth))
    dens = np.asarray(dens)
    if len(dens) and density_quantile > 0:
        thr = np.quantile(dens, density_quantile)
        mesh.remove_vertices_by_mask(dens < thr)
    V, F = from_o3d(mesh)
    return V, F, {"method": "poisson (open3d, fallback)", "depth": int(depth), "density_quantile": density_quantile,
                  "normals": nsrc}


# 0.99.32 (Christian, 18 Nov 2026: "Mesh the 0-4 m zone as a height field seen from the mast, which cannot curl or leave
# patches"): the innermost zone is one height per cell of a horizontal grid - no surface can fold over a hole's rim
HEIGHT_FIELD_TO_M = 4.0           # the zones that end within this of the mast axis are height fields (0: Poisson)
HEIGHT_FIELD_CELL_M = 0.015       # the grid's cell (the cloud has a point every 6 mm or so there)
HEIGHT_FIELD_MIN_POINTS = 3       # a cell with fewer points has no height of its own (0.99.38: 2 until 0.99.37)
HEIGHT_FIELD_CLOSE = 2            # passes that give an empty cell with >= 5 of 8 neighbors their mean
# 0.99.38 (Christian, 19 Nov 2026: "the rockytop mesh has some spiky artifacts. remove the spikes. the dark normal
# patches ..."): the spikes (up to 4 m tall at 2-4 m from the mast, Sol 461) were cells of two points, whose "median"
# was the higher one; the dark patches (fill, no measured surface) were cells the cloud thins out in beyond 2-3 m; the
# walls round the boulder at Sol 474 and 477 are what a height field makes of a rock face (one height per column).
HEIGHT_FIELD_LEVELS = (2, 4, 8)   # coarser grids (x the cell) whose medians fill the empty cells and judge the sparse ones
HEIGHT_FIELD_SPIKE_M = 0.10       # a cell of few points this far above or below the 4x grid's median there is dropped
HEIGHT_FIELD_SPIKE_POINTS = 8     # ... "few"
HEIGHT_FIELD_STEEP_M = 0.06       # a step between neighboring cells larger than this (about 76 deg at 1.5 cm) is a face:
HEIGHT_FIELD_STEEP_GROW = 4       # the cells about it (grown this many cells, the enclosed ones too) are meshed by Poisson
# 0.99.51 (Christian, 20 Nov 2026: "why does the mesh have these squares of low res triangles?"; "the normal map also has
# these strange square artifacts"): one stray cell 6 cm off its neighbors on flat ground made a Poisson square (about 15
# cm) with a crack round it - 12-14 % of the 0-4 m disc on the block clouds (sparser than a station's own, so many
# cells take a coarser grid's height and a lone measured one stands out)
HEIGHT_FIELD_OUTLIER_M = HEIGHT_FIELD_STEEP_M   # a cell this far from the median of its 3 x 3 neighbors takes that median
HEIGHT_FIELD_FACE_MIN_CELLS = 6   # a face: a connected run of at least this many step cells (fewer: the height field's)


def _grid_medians(x: np.ndarray, y: np.ndarray, z: np.ndarray, cell: float, N: int, min_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """(H, count) on a 2N x 2N grid of ``cell``: the median height of each cell's points (the mean of the two middle
    ones for an even count), NaN where fewer than ``min_points``."""
    ix, iy = np.floor(x / cell).astype(np.int64) + N, np.floor(y / cell).astype(np.int64) + N
    ok = (ix >= 0) & (ix < 2 * N) & (iy >= 0) & (iy < 2 * N)
    H = np.full((2 * N, 2 * N), np.nan)
    C = np.zeros((2 * N, 2 * N), np.int64)
    if ok.any():
        key = iy[ok] * (2 * N) + ix[ok]
        order = np.lexsort((z[ok], key))
        ks, zs = key[order], z[ok][order]
        st = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        cnt = np.diff(np.r_[st, len(ks)])
        C.ravel()[ks[st]] = cnt
        good = cnt >= int(min_points)
        lo_i, hi_i = st + (cnt - 1) // 2, st + cnt // 2
        H.ravel()[ks[st[good]]] = 0.5 * (zs[lo_i[good]] + zs[hi_i[good]])
    return H, C


def _upsample(Hc: np.ndarray, f: int, shape: Tuple[int, int]) -> np.ndarray:
    """A coarse grid's heights (NaN where none) at the fine grid's cells: normalized bilinear, NaN where no coarse cell
    near has a height."""
    import cv2
    have = np.isfinite(Hc).astype(np.float32)
    num = cv2.resize(np.where(have > 0, Hc, 0.0).astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    den = cv2.resize(have, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    out = np.where(den > 0.25, num / np.maximum(den, 1e-6), np.nan)
    own = np.repeat(np.repeat(np.isfinite(Hc), f, axis=0), f, axis=1)[:shape[0], :shape[1]]
    return np.where(own, out, np.nan)                            # only inside a coarse cell that has points itself


def height_field_arrays(points: np.ndarray, pivot: Sequence[float], up: Sequence[float], radius_m: float,
                        cell_m: Optional[float] = None, min_points: int = HEIGHT_FIELD_MIN_POINTS,
                        close: int = HEIGHT_FIELD_CLOSE, steep: Optional[Dict[str, Any]] = None
                        ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """(V, F, record): the points within ``radius_m`` of the mast axis as a height field - a square grid across the
    vertical (``up``), a vertex at each cell with points (its center, at the points' median height), two triangles
    where four neighboring cells have one, one where three do.  0.99.38: a cell of few points far from the median of
    the 4x coarser grid there is dropped (a spike); the empty cells take the coarser grids' heights (2x, 4x, 8x, the
    finest that has one); small gaps are closed (``close``); a larger one stays open for :func:`fill_terrain`.  Where
    neighboring cells differ by more than HEIGHT_FIELD_STEEP_M (a rock's face) no triangle is made: ``steep`` (a dict)
    receives ``inside(points) -> bool``, the cells to mesh by Poisson instead.  The triangles' normals point up."""
    from scipy import ndimage
    P = np.asarray(pivot, float)
    e, n, u = _horizontal_axes(up)
    d = np.asarray(points, float) - P
    x, y, z = d @ e, d @ n, d @ u
    inr = np.hypot(x, y) <= radius_m
    x, y, z = x[inr], y[inr], z[inr]
    if cell_m is None:                                          # about four points to a cell, HEIGHT_FIELD_CELL_M at least
        cell_m = max(HEIGHT_FIELD_CELL_M, float(np.sqrt(4.0 * np.pi * float(radius_m) ** 2 / max(len(x), 1))))
    N = int(np.ceil(float(radius_m) / cell_m))
    H, C = _grid_medians(x, y, z, cell_m, N, min_points)
    measured0 = int(np.isfinite(H).sum())
    coarse = {}
    for f in HEIGHT_FIELD_LEVELS:
        Nc = int(np.ceil(N / f))
        Hc, _ = _grid_medians(x, y, z, cell_m * f, Nc, min_points)
        up_ = _upsample(Hc, f, (2 * Nc * f, 2 * Nc * f))
        off = Nc * f - N                                        # the coarse grid is centered the same way
        coarse[f] = up_[off:off + 2 * N, off:off + 2 * N]
    ref = coarse[4] if 4 in coarse else coarse[max(coarse)]
    spike = np.isfinite(H) & np.isfinite(ref) & (C < HEIGHT_FIELD_SPIKE_POINTS) & (np.abs(H - ref) > HEIGHT_FIELD_SPIKE_M)
    H[spike] = np.nan
    from_coarse = 0
    jj0, ii0 = np.mgrid[0:2 * N, 0:2 * N]
    inside_disc = np.hypot((ii0 - N + 0.5) * cell_m, (jj0 - N + 0.5) * cell_m) <= radius_m
    for f in HEIGHT_FIELD_LEVELS:                               # the empty cells from the finest coarser grid with a height
        add = ~np.isfinite(H) & np.isfinite(coarse[f]) & inside_disc
        H[add] = coarse[f][add]
        from_coarse += int(add.sum())
    for _ in range(int(close)):
        have = np.isfinite(H)
        Hp = np.pad(np.where(have, H, 0.0), 1)
        Wp = np.pad(have.astype(float), 1)
        s_ = sum(Hp[1 + a:1 + a + 2 * N, 1 + b:1 + b + 2 * N] for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0))
        w = sum(Wp[1 + a:1 + a + 2 * N, 1 + b:1 + b + 2 * N] for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0))
        add = ~have & (w >= 5)
        H[add] = s_[add] / w[add]
    have = np.isfinite(H)
    outliers = 0
    if HEIGHT_FIELD_OUTLIER_M and have.any():                 # 0.99.51: a lone cell off its neighbors is smoothed
        Hp = np.pad(np.where(have, H, np.nan), 1, constant_values=np.nan)
        nb = np.stack([Hp[1 + a:1 + a + 2 * N, 1 + b:1 + b + 2 * N] for a in (-1, 0, 1) for b in (-1, 0, 1)])
        with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(nb, axis=0)
            cnt = np.isfinite(nb).sum(axis=0)
        odd = have & (cnt >= 5) & np.isfinite(med) & (np.abs(H - med) > HEIGHT_FIELD_OUTLIER_M)
        H[odd] = med[odd]
        outliers = int(odd.sum())
        del Hp, nb
    # a rock's face: a step between neighbors; the cells about it (and those it encloses) are left to Poisson
    Hz = np.where(have, H, np.nan)
    jump = np.zeros_like(have)
    with np.errstate(invalid="ignore"):
        dx = np.abs(Hz[:, 1:] - Hz[:, :-1]) > HEIGHT_FIELD_STEEP_M
        dy = np.abs(Hz[1:, :] - Hz[:-1, :]) > HEIGHT_FIELD_STEEP_M
    jump[:, 1:] |= dx
    jump[:, :-1] |= dx
    jump[1:, :] |= dy
    jump[:-1, :] |= dy
    steep_m = np.zeros_like(have)
    small_faces = 0
    if jump.any() and HEIGHT_FIELD_FACE_MIN_CELLS > 1:          # 0.99.51: only a connected step is a face
        lab, nl = ndimage.label(jump, structure=np.ones((3, 3), bool))
        sizes = np.bincount(lab.ravel(), minlength=nl + 1)
        keep_l = sizes >= int(HEIGHT_FIELD_FACE_MIN_CELLS)
        keep_l[0] = False
        small_faces = int((~keep_l[1:]).sum())
        jump = keep_l[lab]
    if jump.any():
        steep_m = ndimage.binary_dilation(jump, iterations=int(HEIGHT_FIELD_STEEP_GROW))
        steep_m = ndimage.binary_fill_holes(steep_m)
    vid = np.full(H.shape, -1, np.int64)
    vid[have] = np.arange(int(have.sum()))
    jj, ii = np.nonzero(have)                                   # rows are y, columns x
    V = P + ((ii - N + 0.5) * cell_m)[:, None] * e + ((jj - N + 0.5) * cell_m)[:, None] * n + H[have][:, None] * u
    a_, b_, c_, d_ = vid[:-1, :-1], vid[:-1, 1:], vid[1:, 1:], vid[1:, :-1]     # (x, y), (x+1, y), (x+1, y+1), (x, y+1)
    st4 = steep_m[:-1, :-1] | steep_m[:-1, 1:] | steep_m[1:, 1:] | steep_m[1:, :-1]
    m4 = (a_ >= 0) & (b_ >= 0) & (c_ >= 0) & (d_ >= 0) & ~st4
    tris = [np.stack([a_[m4], b_[m4], c_[m4]], 1), np.stack([a_[m4], c_[m4], d_[m4]], 1)]
    for miss, tri in (((a_ < 0), (b_, c_, d_)), ((b_ < 0), (a_, c_, d_)), ((c_ < 0), (a_, b_, d_)), ((d_ < 0), (a_, b_, c_))):
        m3 = miss & (tri[0] >= 0) & (tri[1] >= 0) & (tri[2] >= 0) & ~st4
        tris.append(np.stack([tri[0][m3], tri[1][m3], tri[2][m3]], 1))
    F = np.vstack(tris).astype(np.int64) if len(V) else np.zeros((0, 3), np.int64)
    if steep is not None:
        grown = ndimage.binary_dilation(steep_m, iterations=1) if steep_m.any() else steep_m

        def inside(Q: np.ndarray, _g=grown) -> np.ndarray:
            dq = np.asarray(Q, float) - P
            qi = np.floor((dq @ e) / cell_m).astype(np.int64) + N
            qj = np.floor((dq @ n) / cell_m).astype(np.int64) + N
            okq = (qi >= 0) & (qi < 2 * N) & (qj >= 0) & (qj < 2 * N)
            out = np.zeros(len(dq), bool)
            out[okq] = _g[qj[okq], qi[okq]]
            return out
        def snap(Q: np.ndarray, _s=steep_m, _H=np.where(have, H, np.nan)) -> np.ndarray:
            """0.99.51: the Poisson patch's vertices outside the face cells (its ring over the height field) put on the
            height field - the patch meets the grid without a crack."""
            Q = np.array(Q, float, copy=True)
            dq = Q - P
            qi = np.floor((dq @ e) / cell_m).astype(np.int64) + N
            qj = np.floor((dq @ n) / cell_m).astype(np.int64) + N
            okq = (qi >= 0) & (qi < 2 * N) & (qj >= 0) & (qj < 2 * N)
            ring = np.zeros(len(Q), bool)
            ring[okq] = ~_s[qj[okq], qi[okq]] & np.isfinite(_H[qj[okq], qi[okq]])
            if ring.any():
                z_now = dq[ring] @ u
                Q[ring] += (_H[qj[ring], qi[ring]] - z_now)[:, None] * u
            return Q
        steep.update(inside=inside, snap=snap, cells=int(steep_m.sum()))
    return V, F, {"method": "height field", "cell_m": float(cell_m), "cells_measured": measured0,
                  "spikes_dropped": int(spike.sum()), "cells_from_coarser_grids": from_coarse,
                  "cells_closed": int(have.sum()) - measured0 + int(spike.sum()) - from_coarse,
                  "faces_to_poisson_cells": int(steep_m.sum()), "outliers_smoothed": outliers,
                  "step_blobs_too_small_for_a_face": small_faces, "triangles": int(len(F))}


# 1.1.4 (Christian, 12 Dec 2026, 13:18: "The full-3d terrain should be one surface made from the poisson mesh ... Mesh
# once, not per zone.  Do a single Poisson pass in range-warped space ... Trim the Poisson underside in the same step, so
# each vertical line through the ground crosses the surface once"): the zones of MESH_ZONES were meshed apart and kept
# 0.3 m past their edges, so every zone circle held two to four overlapping sheets (the black rings, and the stitch of
# 1.1.4.dev3 that cut them open).  Now the cloud is meshed once, in a space where the range from the pivot is
# compressed (:func:`range_warp`, the warp the direct surface simplifies in): one octree whose cells are ONE_CELL_M
# near the rover and grow with the range (about 5 cm across at 30 m, 10 cm at 100 m), then the vertices are mapped back.
ONE_SURFACE = True                # False: the zones of MESH_ZONES as until 1.1.4.dev4
ONE_NEAR_M = 2.0                  # the warp: the space is unscaled within this range of the pivot (3-D) ...
ONE_RANGE_POWER = 0.6             # ... and scaled by (range / ONE_NEAR_M) ** -power beyond it (station_mesh.TOP_*)
ONE_CELL_M = 0.01                 # the octree's cell in the warped space (= its size near the rover)
ONE_MAX_DEPTH = 12                # the octree is never deeper than this
UNDERSIDE_COS = -0.2              # a triangle facing down more than this (its normal on the up axis) ...
UNDERSIDE_ABOVE_M = 1.0           # ... with the surface above it within this is Poisson's underside: dropped
UNDERSIDE_PASSES = 3
# 1.1.4.dev6 (12 Dec 2026, Sol0477's cloud): the rule above also took measured overhang faces - a real overhang always
# has its rock above it (measured down-tilted points left without surface: 10-20 %, the zones 5-13 %).  A down-facing
# triangle stays when measured points that themselves face down lie on it.
OVERHANG_POINT_COS = -0.1         # a measured point "faces down": its normal on the up axis under this
OVERHANG_CELLS = 2.0              # ... and lies within this many cells (at the triangle's range) of the triangle's center
OVERHANG_MIN_M = 0.03
OVERHANG_POINTS = 4               # ... at least this many of them
ONE_RUBBER_CELLS = 6.0            # a triangle this many cells long at its range, seen at a grazing angle, is a rubber sheet


def range_warp(X: np.ndarray, P: Sequence[float], back: bool = False, near_m: float = ONE_NEAR_M,
               power: float = ONE_RANGE_POWER) -> np.ndarray:
    """The points about ``P`` scaled by (range / near_m) ** -power beyond ``near_m`` (3-D range), or back."""
    P = np.asarray(P, float)
    v = np.asarray(X, float) - P
    r = np.linalg.norm(v, axis=1)
    if back:
        r0 = np.where(r > near_m, near_m * (np.maximum(r, 1e-12) / near_m) ** (1.0 / (1.0 - power)), r)
        return P + v * (r0 / np.maximum(r, 1e-12))[:, None]
    return P + v * np.where(r > near_m, (np.maximum(r, 1e-12) / near_m) ** -power, 1.0)[:, None]


def range_warp_normals(N: np.ndarray, X: np.ndarray, P: Sequence[float], near_m: float = ONE_NEAR_M,
                       power: float = ONE_RANGE_POWER) -> np.ndarray:
    """The normals ``N`` at the points ``X`` carried into the warped space: by the inverse transpose of the warp's
    Jacobian, s (I - power r r^T) beyond ``near_m``, i.e. n + power / (1 - power) (r . n) r, normalized."""
    N = np.asarray(N, float)
    v = np.asarray(X, float) - np.asarray(P, float)
    r = np.linalg.norm(v, axis=1)
    rh = v / np.maximum(r, 1e-12)[:, None]
    k = np.where(r > near_m, power / (1.0 - power), 0.0)
    out = N + (k * (rh * N).sum(axis=1))[:, None] * rh
    return out / np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]


def trim_underside(V: np.ndarray, F: np.ndarray, up: Sequence[float], cos_down: float = UNDERSIDE_COS,
                   above_m: float = UNDERSIDE_ABOVE_M, passes: int = UNDERSIDE_PASSES,
                   down_points: Optional[np.ndarray] = None, reach_m=None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Poisson's underside left out: the triangles that face down (normal . up < ``cos_down``) with the surface
    above them within ``above_m`` (a ray up from the triangle's center).  An overhang facing down with nothing over
    it stays, and so does a measured one: a triangle with one of ``down_points`` (the cloud's points whose own
    normals face down) within ``reach_m(centers)`` of its center.  Then the small pieces left hanging are dropped
    (see :func:`clean_arrays`' components)."""
    o3d = _o3d()
    u = np.asarray(up, float) / np.linalg.norm(up)
    rep: Dict[str, Any] = {"passes": [], "measured_overhang_kept": 0}
    tree = None
    if down_points is not None and len(down_points) and reach_m is not None:
        from scipy.spatial import cKDTree
        tree = cKDTree(np.asarray(down_points, float))
    for _ in range(int(passes)):
        if not len(F):
            break
        cen, n, _ = triangle_geometry(V, F)
        cand = np.flatnonzero((n @ u) < cos_down)
        if tree is not None and len(cand):                       # measured overhangs stay
            kk = min(OVERHANG_POINTS, tree.n)                    # not one stray point: the k-th nearest
            dd, _ = tree.query(cen[cand], k=kk)
            dd = dd if dd.ndim == 1 else dd[:, -1]
            held = dd <= np.asarray(reach_m(cen[cand]), float)
            rep["measured_overhang_kept"] = max(rep["measured_overhang_kept"], int(held.sum()))
            cand = cand[~held]
        if not len(cand):
            rep["passes"].append(0)
            break
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.core.Tensor(np.asarray(V, np.float32)), o3d.core.Tensor(np.asarray(F, np.uint32)))
        o = cen[cand] + u * 1e-3
        rays = np.concatenate([o, np.broadcast_to(u, o.shape)], axis=1).astype(np.float32)
        t = sc.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        drop = np.zeros(len(F), bool)
        drop[cand[np.isfinite(t) & (t <= above_m)]] = True
        rep["passes"].append(int(drop.sum()))
        if not drop.any():
            break
        V, F = keep_triangles(V, F, ~drop)
    rep["dropped"] = int(sum(rep["passes"]))
    if len(F):                                                   # what the underside held up alone
        lab = connected_components(F, len(V))
        cnt = np.bincount(lab)
        keep = cnt[lab] >= COMPONENT_FRACTION * len(F)
        rep["pieces_dropped"] = int((~keep).sum())
        V, F = keep_triangles(V, F, keep)
    return V, F, rep


def one_surface_poisson(points: np.ndarray, normals: Optional[np.ndarray], pivot: Sequence[float], up: Sequence[float],
                        radius_m: float, clean: Optional[Dict[str, Any]] = None, cell_m: float = ONE_CELL_M,
                        max_depth: int = ONE_MAX_DEPTH) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """One Poisson over the whole cloud in the range-warped space (:func:`range_warp`), mapped back, cleaned like a
    zone (``clean`` = clean_arrays' keywords) and without its underside (:func:`trim_underside`): one connected sheet,
    nothing to cut or stitch.  Returns (V, F, surface report, cleanup report) like :func:`zoned_poisson`."""
    P = np.asarray(pivot, float)
    X = np.asarray(points, float)
    Xw = range_warp(X, P)
    Nw = None
    if normals is not None and len(normals) == len(X):
        Nw = range_warp_normals(normals, X, P)
    ext = float((Xw.max(axis=0) - Xw.min(axis=0)).max()) if len(Xw) else 1.0
    depth = int(np.clip(np.ceil(np.log2(max(ext * 1.1, 1e-3) / float(cell_m))), 6, int(max_depth)))
    # no density trim: in the warped space the far ground is the densest and the ground by the rover the thinnest, so
    # a quantile of the density opened holes at 0-2 m (22 % on the test terrain); the support step bounds the sheet
    Vw, F, how = poisson_arrays(Xw, Nw, depth=depth, viewpoint=P, density_quantile=0.0)
    V = range_warp(Vw, P, back=True)
    # the rubber-sheet rule by the cell's own size at its range (the zones' rule - a long edge seen at a grazing angle
    # - took the far flat ground, whose cells are long along the line of sight by construction: 7-50 % holes at 10-29 m)
    kw = dict(clean or {})
    graze = float(kw.pop("grazing", GRAZING))
    V, F, crep = clean_arrays(V, F, P, points=X, up=up, radius_m=radius_m, grazing=0.0, **kw)
    if len(F):
        cen, n, longest = triangle_geometry(V, F)
        v = cen - P
        r = np.linalg.norm(v, axis=1)
        cell = (ext * 1.1 / 2 ** depth) * np.maximum(r / ONE_NEAR_M, 1.0) ** ONE_RANGE_POWER / (1.0 - ONE_RANGE_POWER)
        bad = (longest > ONE_RUBBER_CELLS * cell) & (np.abs((n * v).sum(axis=1)) < graze * np.maximum(r, 1e-9))
        crep["steps"].append({"step": "rubber_sheets (by cell size, 1.1.4)", "removed": int(bad.sum())})
        V, F = keep_triangles(V, F, ~bad)
    u_ = np.asarray(up, float) / np.linalg.norm(up)
    cell0 = ext * 1.1 / 2 ** depth

    def reach(c):                                                # OVERHANG_CELLS cells at the triangle's range
        rr = np.linalg.norm(np.asarray(c, float) - P, axis=1)
        return np.maximum(OVERHANG_MIN_M, OVERHANG_CELLS * cell0 * np.maximum(rr / ONE_NEAR_M, 1.0) ** ONE_RANGE_POWER)
    down = None
    if normals is not None and len(normals) == len(X):
        down = X[(np.asarray(normals, float) @ u_) < OVERHANG_POINT_COS]
    V, F, under = trim_underside(V, F, up, down_points=down, reach_m=reach)
    crep["steps"].append({"step": "underside (1.1.4)", "removed": under["dropped"] + under.get("pieces_dropped", 0), **under})
    crep["triangles_out"], crep["vertices_out"] = int(len(F)), int(len(V))
    how = dict(how, method="one poisson in range-warped space (1.1.4)", warped_extent_m=round(ext, 2), depth=depth,
               cell_near_m=round(ext * 1.1 / 2 ** depth, 4), near_m=ONE_NEAR_M, range_power=ONE_RANGE_POWER)
    return V, F, how, crep


def zoned_poisson(points: np.ndarray, normals: Optional[np.ndarray], pivot: Sequence[float], up: Sequence[float],
                  radius_m: float, zones=MESH_ZONES, overlap_m: float = ZONE_OVERLAP_M,
                  clean: Optional[Dict[str, Any]] = None, height_field: bool = True) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Poisson per zone of horizontal distance from the axis (see MESH_ZONES), each part cleaned (``clean`` =
    clean_arrays' keywords) and clipped to its zone +- ``overlap_m``, the parts joined.  Returns (V, F, surface
    report, cleanup report)."""
    P = np.asarray(pivot, float)
    h = horizontal_distance(points, P, up)
    Vs, Fs, parts, cleans = [], [], [], []
    base = 0
    for lo, hi, depth in zones:
        outer = float(radius_m) if hi is None else min(float(hi), float(radius_m))
        if lo >= outer:
            continue
        sel = h <= outer + 1.0
        if lo > 0:
            sel &= h >= max(0.0, lo - 1.0)
        if sel.sum() < 500:
            parts.append({"zone_m": [lo, outer], "points": int(sel.sum()), "triangles": 0})
            continue
        last = hi is None or float(hi) >= float(radius_m)          # the outermost zone ends at the mesh radius itself
        if height_field and lo == 0 and HEIGHT_FIELD_TO_M and outer <= HEIGHT_FIELD_TO_M and not last:      # 0.99.32
            st_: Dict[str, Any] = {}
            V, F, how = height_field_arrays(points[sel], P, up, outer + overlap_m, steep=st_)
            crep = {"triangles_in": int(len(F)), "steps": [{"step": "height field", "removed": 0, **how}], "triangles_out": int(len(F))}
            if st_.get("cells"):                                 # 0.99.38: the rocks' faces by Poisson
                V2, F2, how2 = poisson_arrays(points[sel], None if normals is None else normals[sel], depth=depth, viewpoint=P)
                V2, F2, crep2 = clean_arrays(V2, F2, P, points=points[sel], up=up, radius_m=outer + overlap_m, **(clean or {}))
                if len(F2):
                    cen2, _, _ = triangle_geometry(V2, F2)
                    V2, F2 = keep_triangles(V2, F2, st_["inside"](cen2))
                    if "snap" in st_ and len(V2):                # 0.99.51: no crack round the patch
                        V2 = st_["snap"](V2)
                    if SUPPORT_SLIVERS and len(F2):              # 1.1.2 z84: the snap moves vertices after the support
                        from scipy.spatial import cKDTree        # step - its steep, long triangles checked again
                        c2, n2, l2 = triangle_geometry(V2, F2)
                        u_ = np.asarray(up, float) / np.linalg.norm(up)
                        cand = np.nonzero((np.abs(n2 @ u_) < SLIVER_STEEP_COS) & (l2 > 2.0 * tau_m(np.linalg.norm(c2 - P, axis=1))))[0]
                        if len(cand):
                            okc = support_share(V2, F2[cand], cKDTree(np.asarray(points[sel], float)), P) >= SLIVER_SUPPORT_SHARE
                            drop = np.zeros(len(F2), bool)
                            drop[cand[~okc]] = True
                            V2, F2 = keep_triangles(V2, F2, ~drop)
                            how["face_slivers_dropped_after_snap"] = int(drop.sum())
                    F = np.vstack([np.asarray(F, np.int64), np.asarray(F2, np.int64) + len(V)]) if len(F2) else F
                    V = np.vstack([V, V2]) if len(F2) else V
                how = dict(how, method="height field + poisson on the faces", poisson_face_triangles=int(len(F2)))
                crep["steps"].append({"step": "poisson on the faces (0.99.38)", "triangles": int(len(F2))})
                crep["triangles_out"] = int(len(F))
        else:
            V, F, how = poisson_arrays(points[sel], None if normals is None else normals[sel], depth=depth, viewpoint=P)
            V, F, crep = clean_arrays(V, F, P, points=points[sel], up=up, radius_m=outer if last else outer + overlap_m,
                                      **(clean or {}))
        if len(F):
            cen, _, _ = triangle_geometry(V, F)
            keep = horizontal_distance(cen, P, up) >= lo - (overlap_m if lo > 0 else 0.0)
            V, F = keep_triangles(V, F, keep)
        parts.append({"zone_m": [lo, outer], "points": int(sel.sum()), "depth": int(depth), "triangles": int(len(F)),
                      "normals": how.get("normals"), "method": how.get("method", "poisson")})
        cleans.append({"zone_m": [lo, outer], **crep})
        Vs.append(V)
        Fs.append(F + base)
        base += len(V)
    V = np.vstack(Vs) if Vs else np.zeros((0, 3))
    F = np.vstack(Fs) if Fs else np.zeros((0, 3), np.int64)
    how = {"method": "poisson per zone (open3d)", "zones": parts, "overlap_m": overlap_m}
    crep = {"triangles_in": int(sum(c["triangles_in"] for c in cleans)), "steps": [s_ for c in cleans for s_ in
            [{**st, "zone_m": c["zone_m"]} for st in c["steps"]]], "triangles_out": int(len(F)), "vertices_out": int(len(V))}
    return V, F, how, crep


def delaunay_mesh(dense_dir: PathLike, out_ply: PathLike, colmap_exe: str = "colmap") -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """COLMAP's Delaunay mesher over a dense workspace (``fused.ply`` + ``.vis``) through the executable."""
    cmd = [colmap_exe, "delaunay_mesher", "--input_type", "dense", "--input_path", str(dense_dir), "--output_path", str(out_ply)]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not Path(out_ply).is_file():
        raise RuntimeError(f"colmap delaunay_mesher failed (exit {r.returncode}): {(r.stderr or r.stdout)[-400:]}")
    V, F = read_mesh(out_ply)
    return V, F, {"method": "delaunay (colmap)", "seconds": round(time.time() - t0, 1)}


def decimate_and_smooth(V: np.ndarray, F: np.ndarray, target_triangles: int = DEFAULT_TARGET_TRIANGLES,
                        taubin_iterations: int = 5) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Quadric decimation to ``target_triangles`` (when the mesh is larger) and Taubin smoothing."""
    rep = {"triangles_before": int(len(F))}
    if not len(F):
        return V, F, rep
    m = to_o3d(V, F)
    if target_triangles and len(F) > target_triangles:
        m = m.simplify_quadric_decimation(target_number_of_triangles=int(target_triangles))
    if taubin_iterations:
        m = m.filter_smooth_taubin(number_of_iterations=int(taubin_iterations))
    m.remove_degenerate_triangles()
    m.remove_unreferenced_vertices()
    V, F = from_o3d(m)
    rep.update(triangles_after=int(len(F)), taubin_iterations=int(taubin_iterations))
    return V, F, rep


# ----------------------------------------------------------------------------- the station's surface
def points_by_ring(points: np.ndarray, pivot: Sequence[float], up: Sequence[float] = (0, 0, 1),
                   rings=(0, 2, 5, 10, 15, 20, 30, 45, 65, 100)) -> list:
    """Fused points per ring of horizontal distance from the axis: how far the dense cloud reaches."""
    h = horizontal_distance(points, pivot, up) if len(points) else np.zeros(0)
    return [{"ring_m": [lo, hi], "points": int(((h >= lo) & (h < hi)).sum())} for lo, hi in zip(rings[:-1], rings[1:])]


ROVER_MODEL_PARTS = ("body", "arm", "arm_base", "suspension", "wheels", "antenna")     # of rpp.ibr.rover_model, with ``deck``
FLOAT_CLEARANCE_M = 1.0      # beyond FLOAT_BEYOND_M the surface is at least this far below the cameras
FLOAT_BEYOND_M = 3.0         # (horizontal distance from the mast axis; inside it the rover reaches up to the head)


def height_above_plane(X: np.ndarray, plane: Dict[str, Any], up: Sequence[float] = (0, 0, 1)) -> np.ndarray:
    """The vertical height of points above the ground plane (m)."""
    n = np.asarray(plane["normal"], float)
    u = np.asarray(up, float) / np.linalg.norm(up)
    return (np.asarray(X, float) @ n - float(plane["offset"])) / float(n @ u)


FLOAT_GROUND_CELL_M = 2.0     # 0.97.0: the local ground under a point - a grid of this cell size ...
FLOAT_GROUND_PERCENTILE = 20.0   # ... holding this percentile of its points' heights above the plane, median-smoothed
FLOAT_GROUND_MIN_POINTS = 5
FLOAT_GROUND_MAX_RISE = 0.30  # the local ground is taken no higher than this x the distance above the plane (17 deg)
FLOAT_SUPPORT_CELL_M = 0.5    # 0.97.0: a column of this size whose points climb from the ground ...
FLOAT_SUPPORT_GAP_M = 0.3     # ... in steps no larger than this is a boulder, not a floater
FLOAT_RANGE_FRACTION = 0.05   # far terrain: the allowed height above the local ground grows to this x the distance


def local_ground(points: np.ndarray, pivot: Sequence[float], up: Sequence[float], plane: Dict[str, Any],
                 cell_m: float = FLOAT_GROUND_CELL_M) -> Dict[str, Any]:
    """The ground under the terrain cloud as heights above the plane on a horizontal grid about the pivot: per cell
    the ``FLOAT_GROUND_PERCENTILE`` of its points (>= ``FLOAT_GROUND_MIN_POINTS``), then a 3 x 3 median over the
    filled cells, capped at ``FLOAT_GROUND_MAX_RISE`` x the distance.  {"cell_m", "origin", "e", "n", "grid"
    (NaN: no ground known there)} for :func:`ground_height`."""
    P = np.asarray(pivot, float)
    u = np.asarray(up, float) / np.linalg.norm(up)
    e = np.cross([0.0, 1.0, 0.0], u); e = e / np.linalg.norm(e)
    n = np.cross(u, e)
    X = np.asarray(points, float)
    d = X - P
    x, y = d @ e, d @ n
    h = height_above_plane(X, plane, up)
    R = max(float(np.hypot(x, y).max()) if len(X) else 1.0, cell_m) + cell_m
    m = int(np.ceil(2 * R / cell_m))
    i = np.clip(((x + R) / cell_m).astype(int), 0, m - 1); j = np.clip(((y + R) / cell_m).astype(int), 0, m - 1)
    grid = np.full((m, m), np.nan)
    if len(X):
        key = i * m + j
        order = np.argsort(key, kind="stable")
        ks, hs = key[order], h[order]
        starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        ends = np.r_[starts[1:], len(ks)]
        for a, b in zip(starts, ends):
            if b - a >= FLOAT_GROUND_MIN_POINTS:
                grid[ks[a] // m, ks[a] % m] = np.percentile(hs[a:b], FLOAT_GROUND_PERCENTILE)
        pad = np.pad(grid, 1, constant_values=np.nan)
        st = np.stack([pad[1 + di:1 + di + m, 1 + dj:1 + dj + m] for di in (-1, 0, 1) for dj in (-1, 0, 1)])
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sm = np.nanmedian(st, axis=0)
        grid = np.where(np.isfinite(grid), sm, np.nan)
        cx = (np.arange(m) + 0.5) * cell_m - R
        rr = np.hypot(cx[:, None], cx[None, :])
        grid = np.minimum(grid, FLOAT_GROUND_MAX_RISE * rr)
    return {"cell_m": float(cell_m), "half_m": float(R), "e": e, "n": n, "grid": grid}


def ground_height(X: np.ndarray, pivot: Sequence[float], ground: Dict[str, Any]) -> np.ndarray:
    """The local ground (height above the plane, m) under points ``X``; 0 (the plane) where the grid has none in
    the point's cell or its eight neighbors."""
    d = np.asarray(X, float) - np.asarray(pivot, float)
    c, R, g = ground["cell_m"], ground["half_m"], ground["grid"]
    m = g.shape[0]
    i = np.clip(((d @ ground["e"] + R) / c).astype(int), 0, m - 1); j = np.clip(((d @ ground["n"] + R) / c).astype(int), 0, m - 1)
    out = g[i, j]
    miss = ~np.isfinite(out)
    if miss.any():
        pad = np.pad(g, 1, constant_values=np.nan)
        st = np.stack([pad[1 + di + i[miss], 1 + dj + j[miss]] for di in (-1, 0, 1) for dj in (-1, 0, 1)])
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            nb = np.nanmedian(st, axis=0)
        out = out.copy(); out[miss] = np.where(np.isfinite(nb), nb, 0.0)
    return out


def floating(X: np.ndarray, pivot: Sequence[float], up: Sequence[float], plane: Dict[str, Any],
             clearance_m: float = FLOAT_CLEARANCE_M, beyond_m: float = FLOAT_BEYOND_M,
             ground: Optional[Dict[str, Any]] = None, supported: bool = True) -> np.ndarray:
    """Points that cannot be surface seen from the mast (Christian, 10 Nov: "floating polygons should be removed ...
    everything above the cameras and every thing 1 meter below the camera beyond 3 meters"): above the cameras
    anywhere, or beyond ``beyond_m`` of the mast axis and higher than ``clearance_m`` below the cameras.

    Heights are above the ground.  Without ``ground`` that is the fitted plane (0.96).  On terrain that is not a
    plane the rule then removes the terrain itself: at Rockytop (plane rms 1.1 m, the camera 1.5 m above it) it took
    42 % of the fused points at 15-20 m and 71 % at 20-30 m, whole sectors of them, so the mesh ended at about 15 m
    there.  0.97.0: with ``ground`` (:func:`local_ground` of the terrain cloud) the height is above the local
    ground, and beyond ``beyond_m`` the allowed height is max(camera height - ``clearance_m``,
    ``FLOAT_RANGE_FRACTION`` x distance) - a 2 m rise in the ground 40 m away is terrain, 2 m above the ground at
    5 m is not."""
    X = np.asarray(X, float)
    hc = float(height_above_plane(np.asarray(pivot, float)[None], plane, up)[0])
    h = height_above_plane(X, plane, up)
    r = horizontal_distance(X, pivot, up)
    if ground is None:
        return (h > hc) | ((r > beyond_m) & (h > hc - clearance_m))
    hl = h - ground_height(X, pivot, ground)
    allow = np.maximum(hc - clearance_m, FLOAT_RANGE_FRACTION * r)
    fl = ((r <= beyond_m) & (h > hc)) | ((r > beyond_m) & (hl > allow))
    far = r > beyond_m
    if supported and (fl & far).any():
        # 0.97.0 (Christian, 12 Nov 2026, Rockytop: a 1.5 m boulder 8 m away, whole in the stereo depth map, had "a gap in
        # its center"): a boulder is not floating - its surface goes down to the ground.  In columns of
        # FLOAT_SUPPORT_CELL_M the points are followed upwards from the lowest one; while that one is within the allowed
        # height and no step is larger than FLOAT_SUPPORT_GAP_M the points are supported and stay.
        P0 = np.asarray(pivot, float)
        u = np.asarray(up, float) / np.linalg.norm(up)
        e_ = np.cross([0.0, 1.0, 0.0], u); e_ = e_ / np.linalg.norm(e_)
        n_ = np.cross(u, e_)
        idx = np.flatnonzero(far)
        d = X[idx] - P0
        ci = np.floor((d @ e_) / FLOAT_SUPPORT_CELL_M).astype(np.int64)
        cj = np.floor((d @ n_) / FLOAT_SUPPORT_CELL_M).astype(np.int64)
        key = (ci - ci.min()) * (int(cj.max() - cj.min()) + 1) + (cj - cj.min())
        order = np.lexsort((hl[idx], key))
        ks, hs, al = key[order], hl[idx][order], allow[idx][order]
        start = np.r_[True, ks[1:] != ks[:-1]]
        brk = np.r_[False, (hs[1:] - hs[:-1]) > FLOAT_SUPPORT_GAP_M] & ~start
        first = np.flatnonzero(start)
        seg = np.cumsum(start) - 1
        cs = np.cumsum(brk)
        ok = ((cs - cs[first][seg]) == 0) & (hs[first][seg] <= al[first][seg])
        keep = np.zeros(len(X), bool)
        keep[idx[order[ok]]] = True
        fl &= ~keep
    return fl


# 0.99.19 (Christian, 17 Nov 2026: "the rockytop 3d model did not capture the tall rocks to the north very well and the
# sky had many floating artifacts behind it" - "Replace the height rule with a connectivity rule"): THE SUPPORT RULE.
# The height rule above keeps what is low and drops what is high: on the whole-block Rockytop cloud it kept nothing more
# than about 2 m above the local ground within 30 m (70 % of what it dropped within 20 m lay to the north, the tall
# rocks) while a floater low over a far horizon passed.  What tells a rock from a floater is not its height but
# whether it stands on the ground: the cloud goes into voxels of SUPPORT_VOXEL_M, occupied voxels grow by
# SUPPORT_BRIDGE voxels (stereo leaves gaps on a rock's face), and the connected sets of voxels are found.  A set
# that holds SUPPORT_MIN_GROUND voxels of ground (points within SUPPORT_GROUND_BAND_M of the local ground) is terrain,
# whatever its height; the rest floats and goes.  Above the cameras within FLOAT_BEYOND_M of the mast nothing stays
# (the rover's own parts), as before.
SUPPORT_VOXEL_M = 0.4
SUPPORT_BRIDGE = 1
SUPPORT_GROUND_BAND_M = 0.5
SUPPORT_MIN_GROUND = 40
SUPPORT_HEIGHT_M = (-30.0, 60.0)      # the voxel grid's reach above the plane; outside it nothing is terrain


def support_grid(points: np.ndarray, pivot: Sequence[float], up: Sequence[float], plane: Dict[str, Any],
                 ground: Dict[str, Any], radius_m: float) -> Dict[str, Any]:
    """The voxels of ``points`` that stand on the ground (see THE SUPPORT RULE): {"keep" (nx, ny, nz) bool - grown
    by the bridge, so that a surface between kept points is inside -, "origin", "voxel_m", "axes", "components",
    "ground_components", "voxels", "voxels_kept"}.  :func:`supported` asks it about points."""
    from scipy import ndimage
    P = np.asarray(pivot, float)
    e, n, u = _horizontal_axes(up)
    X = np.asarray(points, float)
    d = X - P
    x, y = d @ e, d @ n
    h = height_above_plane(X, plane, up)
    R = float(radius_m) + 2.0
    v = SUPPORT_VOXEL_M
    lo = np.array([-R, -R, SUPPORT_HEIGHT_M[0]])
    shape = (int(np.ceil(2 * R / v)), int(np.ceil(2 * R / v)), int(np.ceil((SUPPORT_HEIGHT_M[1] - SUPPORT_HEIGHT_M[0]) / v)))
    ijk = np.floor((np.c_[x, y, h] - lo) / v).astype(np.int64)
    ok = np.all((ijk >= 0) & (ijk < np.array(shape)), axis=1)
    occ = np.zeros(shape, bool)
    occ[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]] = True
    hl = h - ground_height(X, pivot, ground)
    g = ok & (np.abs(hl) <= SUPPORT_GROUND_BAND_M)
    seed = np.zeros(shape, bool)
    seed[ijk[g, 0], ijk[g, 1], ijk[g, 2]] = True
    grown = ndimage.binary_dilation(occ, structure=np.ones((3, 3, 3), bool), iterations=SUPPORT_BRIDGE) if SUPPORT_BRIDGE else occ
    lab, ncomp = ndimage.label(grown, structure=np.ones((3, 3, 3), bool))
    counts = np.bincount(lab[seed], minlength=ncomp + 1)
    counts[0] = 0
    good = counts >= SUPPORT_MIN_GROUND
    if not good.any() and ncomp:                                 # a tiny cloud: its largest set
        good[int(np.argmax(np.bincount(lab[occ], minlength=ncomp + 1)[1:])) + 1] = True
    keep = good[lab]
    return {"keep": keep, "origin": lo, "voxel_m": v, "axes": (u, e, n), "pivot": P, "plane": plane, "up": up,
            "components": int(ncomp), "ground_components": int(good.sum()), "voxels": int(occ.sum()),
            "voxels_kept": int((keep & occ).sum())}


def supported(X: np.ndarray, grid: Dict[str, Any]) -> np.ndarray:
    """True for the points of ``X`` inside the kept voxels of a :func:`support_grid`."""
    X = np.asarray(X, float)
    u, e, n = grid["axes"]
    d = X - grid["pivot"]
    c = np.c_[d @ e, d @ n, height_above_plane(X, grid["plane"], grid["up"])]
    ijk = np.floor((c - grid["origin"]) / grid["voxel_m"]).astype(np.int64)
    shape = np.array(grid["keep"].shape)
    ok = np.all((ijk >= 0) & (ijk < shape), axis=1)
    out = np.zeros(len(X), bool)
    out[ok] = grid["keep"][ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
    return out


def unsupported(X: np.ndarray, pivot: Sequence[float], up: Sequence[float], plane: Dict[str, Any], grid: Dict[str, Any],
                beyond_m: float = FLOAT_BEYOND_M) -> np.ndarray:
    """What the support rule removes from ``X``: points outside the terrain's voxels, and - within ``beyond_m`` of the
    mast axis - anything above the cameras."""
    X = np.asarray(X, float)
    hc = float(height_above_plane(np.asarray(pivot, float)[None], plane, up)[0])
    near_high = (horizontal_distance(X, pivot, up) <= beyond_m) & (height_above_plane(X, plane, up) > hc)
    return near_high | ~supported(X, grid)


ROVER_FOOTPRINT_X_M = (-1.75, 1.60)   # RMECH x of the ground the rover stands over (rear of the RTG to the stowed turret)
ROVER_FOOTPRINT_Y_M = (-1.50, 1.50)   # RMECH y: outside the wheels (track about 2.7 m)
FILL_AZ_STEP_DEG = 1.0                # the fill's polar grid about the mast axis: azimuth step (0.99.20: 1 deg, was 2) ...
FILL_RING0_M = 0.4                    # ... and rings from here, each FILL_RING_RATIO x the last, to the mesh radius
FILL_RING_RATIO = 1.03                # 0.99.20 (Christian, 17 Nov 2026: "smoother hole filling on a finer grid"): was 1.06
FILL_EXTRAPOLATE_NEIGHBORS = 24       # beyond the covered cells' hull: the plane through this many nearest covered cells
# 0.99.20 ("remove the flat extension ... render the multi station full block mesh out to 75 instead"): the mesh ends
# at its radius - no apron falling to the regional ground plane, and the plane's reach for the rays is the mesh radius
# too (it only catches a ray that slips through the mesh).  Beyond the mesh the far field takes over (rpp.ibr.ods).
# (z110 prune: the switch FLAT_EXTENSION, off since 0.99.20, and its FILL_APRON_TO_M are gone; an apron is made only
# when a caller passes apron_to_m.)
# 0.97.0 (Christian, 12 Nov 2026, Van Zyl: "the mesh preview still has some holes near the horizon ... so that they
# don't appear as holes in the stereo view"): far from the mast the Poisson mesh is ragged - gaps smaller than a grid
# cell, which the hole rule below does not see.  From FILL_UNDERLAY_FROM_M on every cell of the grid gets its two
# triangles, FILL_UNDERLAY_DROP_M below the cell heights: a ray through a gap ends on it, at the terrain's range.
# Past the mesh radius the grid goes on to the caller's apron_to_m when one is given, its height falling to the plane's.
FILL_UNDERLAY_FROM_M = 20.0
FILL_UNDERLAY_DROP_M = 0.05
# 0.97.13: nearer than FILL_UNDERLAY_FROM_M every cell gets a second sheet of the interpolated surface,
# FILL_NEAR_DROP_M below the cell heights (deep enough not to cover a hollow beside a rock; a ray through a gap of the
# mesh ends on it, not on the regional ground plane, which no longer reaches within raycast.PLANE_FROM_M of the axis).
FILL_NEAR_DROP_M = 0.20
# 0.99.32 (Christian, 18 Nov 2026: "Stitch the fill to the hole edges instead of overlapping its neighbors"): the fill's
# sheet is hung from the LOW side of the measured surface around a hole (a covered cell's lowest triangles, not its
# median) and a little under it, so it meets the hole's rim from below and never lies on top of the cells beside it
FILL_RIM_PERCENTILE = 5.0         # a covered cell's height for the fill: this percentile of its triangles' heights
FILL_TUCK_M = 0.005               # ... less this
FILL_MIN_COVER = 0.6              # a cell counts as covered when its triangles' area is this share of the cell's
FILL_ROVER_REF_RADIUS_M = 5.0    # rover_keep_m: the ground's height from the triangles within this of the axis, off the footprint


# 1.0.1 (Christian, 21 Nov 2026, on Van Zyl, Rockytop, Skinner Ridge, Wildcat Ridge and Chal Rocks: "a wrong large rounded
# hill behind the rover", "mesh floaters and spikes" - "How can we prevent these sorts of misshapen mesh artifacts?"):
# THE FILL MUST NOT CONTRADICT WHAT WAS SEEN.  The dark shapes in the normal maps were the hole fill: a smooth surface
# over every cell without measured surface, interpolated from the cells around it.  Over a wide hole the cubic rose
# well above its rim (Van Zyl: 2 m over a 40 deg sector nobody measured); behind an outcrop it climbed the occlusion
# shadow to the ridge and stood in front of measured terrain (Skinner Ridge: a 20 m "cone"); at the mesh's edge it
# rose above the skyline the cameras saw (Rockytop, Wildcat Ridge, Chal Rocks: dark "teeth" up to 30 m).  Three upper
# rules on the fill's node heights, each one that real terrain meets by definition:
# - THE RIM: the nodes away from measured surface are a harmonic surface over the hole (harmonic_hole_fill), which
#   cannot rise above its rim (the cubic overshot it; it was clipped only to the whole mesh's highest cell + 0.5 m);
#   a first try, a cap at the highest covered cell within FILL_RIM_WINDOW_DEG x FILL_RIM_WINDOW_RINGS, made plateaus
#   (FILL_RIM_BOUND, off);
# - THE LINE OF SIGHT: seen from the pivot, no higher than the ray to any measured surface farther out on the same
#   azimuth that the pivot sees (in its 1 deg column, at an elevation no lower than everything nearer) - a surface
#   there would have hidden it;
# - THE SKYLINE: no higher than the measured surface's highest elevation on that azimuth (+- FILL_SKY_SMOOTH_BINS;
#   azimuths whose measured surface stops short of FILL_SKY_REACH of the radius take their neighbors') - above it
#   the cameras saw sky or the far field.
FILL_SEEN_RULES = True
FILL_RIM_BOUND = False           # the rim bound (a plateau per window) - the harmonic fill replaced it
FILL_RIM_WINDOW_DEG = 25.0
FILL_RIM_WINDOW_RINGS = 3
FILL_SIGHT_MARGIN_DEG = 0.2       # the bounds sit this far under the rays ...
FILL_SIGHT_SLACK_M = 0.05         # ... plus this, so the fill meets measured ground without a step
FILL_SKY_SMOOTH_BINS = 2
FILL_SKY_REACH = 0.5             # ... an azimuth's skyline counts when its measured surface reaches this share of the radius
FILL_VISIBLE_TOL_DEG = 0.05       # a point counts as seen from the pivot when its elevation is within this of the nearer maximum


def harmonic_hole_fill(hn: np.ndarray, covered: np.ndarray, edges: np.ndarray, na: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    """1.0.1: the fill's nodes away from measured surface by harmonic (membrane) interpolation on the polar grid: each
    such node the weighted mean of its four neighbors (weights 1/dr^2 across rings, 1/(r dtheta)^2 along them), the
    nodes that touch a covered cell held at their interpolated height.  A harmonic surface lies between the highest
    and lowest of its boundary (the maximum principle): no dome over a wide hole (Van Zyl), no climb past its rim.
    The outer ring is free (no condition); a hole touching no covered cell keeps a faint pull to its old height."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    nr1 = len(edges)
    pad = np.vstack([covered[:1], covered, covered[-1:]])
    touch = pad[:-1] | pad[1:]
    touch = touch | np.roll(touch, 1, axis=1)                   # node (i, j) touches cells (i-1, i) x (j-1, j)
    touch[0, :] = touch[0, :].any()
    unknown = ~touch
    unknown[0, :] = False                                        # the axis keeps its one height
    n_u = int(unknown.sum())
    if n_u == 0:
        return hn, {"nodes": 0}
    idx = -np.ones(hn.shape, np.int64)
    idx[unknown] = np.arange(n_u)
    r = np.asarray(edges, float)
    dth = np.radians(FILL_AZ_STEP_DEG)
    rows, cols, vals = [], [], []
    rhs = np.zeros(n_u)
    diag = np.zeros(n_u)
    ii, jj = np.nonzero(unknown)
    k = idx[ii, jj]
    def link(i2, j2, w):
        j2 = j2 % na
        q = idx[i2, j2]
        diag[k] += w
        known = q < 0
        np.add.at(rhs, k[known], w[known] * hn[i2[known], j2[known]])
        rows.append(k[~known]); cols.append(q[~known]); vals.append(-w[~known])
    for di in (-1, 1):
        i2 = ii + di
        okk = (i2 >= 0) & (i2 < nr1)
        w = np.where(okk, 1.0 / np.maximum(np.abs(r[np.clip(i2, 0, nr1 - 1)] - r[ii]), 1e-3) ** 2, 0.0)
        i2c = np.clip(i2, 0, nr1 - 1)
        w = np.where(i2c == ii, 0.0, w)
        link(i2c, jj, w)
    wt = 1.0 / np.maximum(r[ii] * dth, 1e-3) ** 2
    for dj in (-1, 1):
        link(ii, jj + dj, wt)
    eps = 1e-6 * np.maximum(diag, 1e-12)                         # the faint pull (a hole with no rim stays solvable)
    diag += eps
    rhs += eps * hn[ii, jj]
    A = sp.csr_matrix((np.r_[np.concatenate(vals) if vals else [], diag],
                       (np.r_[np.concatenate(rows) if rows else [], np.arange(n_u)],
                        np.r_[np.concatenate(cols) if cols else [], np.arange(n_u)])), shape=(n_u, n_u))
    sol = spsolve(A.tocsc(), rhs)
    out = hn.copy()
    out[ii, jj] = sol
    return out, {"nodes": n_u, "max_change_m": round(float(np.max(np.abs(sol - hn[ii, jj]))), 2)}


# 1.0.1: THE MESH CHECKS (mesh_report.json "checks", and a warning in the log for each): the share of the terrain's area
# ground that the measured surface leaves to fill in each CHECK_SECTOR_DEG sector from CHECK_FROM_M to CHECK_TO_M
# (over CHECK_FILL_SHARE: no usable depth there - Van Zyl behind the rover; or a ridge hides it); fill above the measured skyline; steep long measured triangles (spikes: steeper than
# CHECK_SPIKE_STEEP from vertical... |normal . up| < CHECK_SPIKE_COS, CHECK_SPIKE_TALL_M tall, an edge over
# CHECK_SPIKE_EDGE x the median of the measured triangles at that range).
CHECK_SECTOR_DEG = 10.0
CHECK_FROM_M = 8.0
CHECK_TO_M = 30.0
CHECK_FILL_SHARE = 0.8
CHECK_SPIKE_COS = 0.2
CHECK_SPIKE_TALL_M = 0.5
CHECK_SPIKE_EDGE = 4.0


def mesh_checks(V: np.ndarray, F: np.ndarray, n_measured: int, n_terrain: int, pivot: Sequence[float],
                up: Sequence[float], north: Optional[Sequence[float]] = None, radius_m: float = DEFAULT_RADIUS_M) -> Dict[str, Any]:
    """1.0.1: the checks of a station mesh (see CHECK_SECTOR_DEG): ``F[:n_measured]`` the measured terrain,
    ``F[n_measured:n_terrain]`` its fill.  Azimuths from ``north`` (else from the block's +y)."""
    P = np.asarray(pivot, float)
    u = np.asarray(up, float) / np.linalg.norm(up)
    nn = np.asarray(north if north is not None else (0.0, 1.0, 0.0), float)
    nn = nn - (nn @ u) * u
    nn /= np.linalg.norm(nn)
    ee = np.cross(nn, u)
    T = np.asarray(V, float)[np.asarray(F[:n_terrain], np.int64)]
    if not len(T):
        return {"warnings": []}
    C = T.mean(1) - P
    x, y, z = C @ ee, C @ nn, C @ u
    az = np.degrees(np.arctan2(x, y)) % 360.0
    rr = np.hypot(x, y)
    el = np.degrees(np.arctan2(z, rr))
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    isf = np.arange(len(T)) >= n_measured
    out: Dict[str, Any] = {"warnings": []}
    ns = int(round(360.0 / CHECK_SECTOR_DEG))
    sec = (az // CHECK_SECTOR_DEG).astype(int) % ns
    far = (rr >= CHECK_FROM_M) & (rr <= min(CHECK_TO_M, radius_m))
    nz = np.abs(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]) @ u) * 0.5      # the triangles' area seen from above
    meas = np.bincount(sec[far & ~isf], weights=nz[far & ~isf], minlength=ns)
    ground = 0.5 * (min(CHECK_TO_M, float(radius_m)) ** 2 - CHECK_FROM_M ** 2) * np.radians(CHECK_SECTOR_DEG)
    share = np.clip(1.0 - meas / ground, 0.0, 1.0)              # the sector's ground the measured surface leaves to fill
    out["fill_share_by_sector"] = {f"{int(i * CHECK_SECTOR_DEG)}": round(float(s), 3) for i, s in enumerate(share)}
    bad = [int(i * CHECK_SECTOR_DEG) for i in np.flatnonzero(share > CHECK_FILL_SHARE)]
    out["mostly_fill_sectors_deg"] = bad
    if bad:
        out["warnings"].append(f"{len(bad)} sector(s) of {CHECK_SECTOR_DEG:g} deg at {CHECK_FROM_M:g}-{CHECK_TO_M:g} m are mostly "
                               f"fill (no measured surface): azimuth {', '.join(str(b) for b in bad)} deg")
    b2 = (az // 2).astype(int) % 180
    mxm = np.full(180, -90.0)
    np.maximum.at(mxm, b2[~isf], el[~isf])
    mxf = np.full(180, -90.0)
    if isf.any():
        np.maximum.at(mxf, b2[isf], el[isf])
    reach = np.zeros(180)                                       # only where the measured surface reaches out (a
    np.maximum.at(reach, b2[~isf], rr[~isf])                     # column it stops short in has no skyline to rise over)
    above = int(((mxf > mxm + 0.5) & (mxm > -90.0) & (reach >= FILL_SKY_REACH * radius_m)).sum())
    out["fill_above_skyline_sectors"] = above
    if above:
        out["warnings"].append(f"fill rises above the measured skyline in {above} two-degree sector(s)")
    Tm = T[~isf]
    if len(Tm):
        nrm = np.cross(Tm[:, 1] - Tm[:, 0], Tm[:, 2] - Tm[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        h = Tm @ u
        tall = h.max(1) - h.min(1)
        edge = np.linalg.norm(Tm[:, [1, 2, 0]] - Tm, axis=2).max(1)
        ring = np.minimum((rr[~isf] // 10).astype(int), 20)
        med = np.zeros(21)
        for k in np.unique(ring):
            med[k] = np.median(edge[ring == k])
        spike = (np.abs(nrm @ u) < CHECK_SPIKE_COS) & (tall > CHECK_SPIKE_TALL_M) & (edge > CHECK_SPIKE_EDGE * med[ring])
        out["spike_triangles"] = int(spike.sum())
        if spike.sum():
            hist = np.bincount(sec[~isf][spike], minlength=ns)
            out["spike_sectors_deg"] = {f"{int(i * CHECK_SECTOR_DEG)}": int(hist[i]) for i in np.argsort(hist)[::-1][:5] if hist[i]}
        if spike.sum() >= 100:
            out["warnings"].append(f"{int(spike.sum())} spike-like triangles (steep, tall, long-edged)")
    return out


def fill_height_bounds(r_m: np.ndarray, az_cell: np.ndarray, h_m: np.ndarray, hp: float, edges: np.ndarray, na: int,
                       med: np.ndarray, covered: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """1.0.1: the upper bounds of the fill's node heights above the plane (``(len(edges), na)``; see FILL_SEEN_RULES).
    ``r_m``, ``az_cell``, ``h_m``: the measured triangles' horizontal range, azimuth cell and height above the plane;
    ``hp``: the pivot's height above the plane; ``med`` / ``covered``: the covered cells' fill heights (rings x na).
    Returns (bounds, {"rim", "sight", "sky"}: each rule's bound alone, for the report)."""
    from scipy.ndimage import maximum_filter
    nr = len(edges) - 1
    rn = np.asarray(edges, float)[:, None]
    big = np.full((nr + 1, na), np.inf)
    # the rim
    M = np.where(covered, med, -np.inf)
    wa = max(1, int(round(FILL_RIM_WINDOW_DEG / FILL_AZ_STEP_DEG)))
    Mx = maximum_filter(M, size=(2 * FILL_RIM_WINDOW_RINGS + 1, 2 * wa + 1), mode=("nearest", "wrap"))
    pad = np.vstack([Mx[:1], Mx, Mx[-1:]])                      # node (i, j) touches cells (i-1, i) x (j-1, j)
    node = np.maximum(np.maximum(pad[:-1], pad[1:]), np.roll(np.maximum(pad[:-1], pad[1:]), 1, axis=1))
    rim = np.where(np.isfinite(node), node, np.inf)
    if len(r_m) == 0:
        return rim, {"rim": rim, "sight": big, "sky": big}
    el = np.arctan2(np.asarray(h_m, float) - hp, np.maximum(np.asarray(r_m, float), 1e-3))
    mg = np.radians(FILL_SIGHT_MARGIN_DEG)
    # the skyline
    sky = np.full(na, -np.inf)
    np.maximum.at(sky, az_cell, el)
    reach = np.zeros(na)                                         # an azimuth whose measured surface stops near the
    np.maximum.at(reach, az_cell, np.asarray(r_m, float))        # rover (Van Zyl's failed frame) says nothing of its
    have = np.isfinite(sky) & (reach >= FILL_SKY_REACH * float(edges[-1]))   # skyline: its neighbors' is taken
    if not have.any():
        have = np.isfinite(sky)
    jj = np.arange(na)
    g = jj[have]
    sky_f = np.interp(jj, np.r_[g - na, g, g + na], np.tile(sky[have], 3))
    sky_s = np.max(np.stack([np.roll(sky_f, k) for k in range(-FILL_SKY_SMOOTH_BINS, FILL_SKY_SMOOTH_BINS + 1)]), axis=0)
    node_sky = np.maximum(sky_s, np.roll(sky_s, 1))
    sky_b = hp + rn * np.tan(np.clip(node_sky - mg, -1.5, 1.5))[None, :] + FILL_SIGHT_SLACK_M
    # the line of sight
    order = np.lexsort((r_m, az_cell))
    a_s, r_s, e_s = np.asarray(az_cell)[order], np.asarray(r_m, float)[order], el[order]
    st = np.searchsorted(a_s, jj, side="left")
    en = np.searchsorted(a_s, jj, side="right")
    cell_b = np.full((nr + 1, na), np.inf)
    tol = np.radians(FILL_VISIBLE_TOL_DEG)
    for j in jj[en > st]:
        rr, ee = r_s[st[j]:en[j]], e_s[st[j]:en[j]]
        vis = ee >= np.maximum.accumulate(ee) - tol
        rv, ev = rr[vis], ee[vis]
        sm = np.minimum.accumulate(ev[::-1])[::-1]              # the lowest seen elevation from here outward
        k = np.searchsorted(rv, edges, side="right")
        m = k < len(rv)
        cell_b[m, j] = sm[k[m]]
    node_el = np.minimum(cell_b, np.roll(cell_b, 1, axis=1))
    sight = np.where(np.isfinite(node_el), hp + rn * np.tan(np.clip(node_el - mg, -1.5, 1.5)) + FILL_SIGHT_SLACK_M, np.inf)
    if not FILL_RIM_BOUND:
        rim = big
    return np.minimum(np.minimum(rim, sight), sky_b), {"rim": rim, "sight": sight, "sky": sky_b}


def under_rover(X: np.ndarray, pose: Dict[str, Any]) -> np.ndarray:
    """Points over the rover's footprint on the ground (``pose``: :func:`rpp.ibr.rover_deck.rover_pose`)."""
    from .rover_deck import block_to_mech
    M = block_to_mech(np.asarray(X, float), pose)
    return ((M[:, 0] >= ROVER_FOOTPRINT_X_M[0]) & (M[:, 0] <= ROVER_FOOTPRINT_X_M[1])
            & (M[:, 1] >= ROVER_FOOTPRINT_Y_M[0]) & (M[:, 1] <= ROVER_FOOTPRINT_Y_M[1]))


def fill_terrain(V: np.ndarray, F: np.ndarray, pivot: Sequence[float], up: Sequence[float], plane: Dict[str, Any],
                 radius_m: float, rover: Optional[Dict[str, Any]] = None,
                 underlay: bool = True, rover_keep_m: Optional[float] = None,
                 apron_to_m: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    0.97.0 (Christian, 12 Nov 2026: "interpolate terrain under the rover so that it is flattish terrain without
    holes. The far field should interpolate over hole in the terrain. This is especially important behind the
    rover"): the terrain mesh made whole out to ``radius_m``.

    A polar grid about the mast axis (``FILL_AZ_STEP_DEG`` x rings growing by ``FILL_RING_RATIO``).  A cell is
    *covered* when a triangle's centroid lies in it; its height is the median of those centroids above the plane.
    With ``rover`` (the rover pose) the triangles over the rover's footprint are removed first, so that ground is
    interpolated, not meshed from what the masks left.  The heights of the grid's nodes are interpolated linearly
    over the covered cells (nearest beyond their hull) - flat between the edges of a hole - and every cell that is
    not covered, and its neighbors, get two triangles.  Returns (V, F, {"cells", "covered", "filled", "triangles",
    "under_rover_triangles_removed", "filled_by_ring"}).
    """
    from scipy.interpolate import CloughTocher2DInterpolator
    from scipy.spatial import cKDTree
    P = np.asarray(pivot, float)
    u = np.asarray(up, float) / np.linalg.norm(up)
    e = np.cross([0.0, 1.0, 0.0], u); e = e / np.linalg.norm(e)
    n = np.cross(u, e)
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    rep: Dict[str, Any] = {"under_rover_triangles_removed": 0}
    if rover is not None and len(F):
        cen, _, _ = triangle_geometry(V, F)
        drop = under_rover(cen, rover)
        if rover_keep_m and drop.any():
            # 0.97.0: with the neighbors' frames in the cloud the ground under the rover is measured - what lies
            # within rover_keep_m of the ground's height around the footprint stays; what is higher (deck, belly,
            # mask leaks) or lower goes
            h = height_above_plane(cen, plane, up)
            dP = cen - P
            near = (~drop) & (np.hypot(dP @ e, dP @ n) < FILL_ROVER_REF_RADIUS_M)
            if near.sum() >= 50:
                ref = float(np.median(h[near]))
                keep_under = drop & (np.abs(h - ref) <= float(rover_keep_m))
                rep["under_rover_triangles_kept"] = int(keep_under.sum())
                rep["under_rover_ground_ref_m"] = ref
                drop &= ~keep_under
        rep["under_rover_triangles_removed"] = int(drop.sum())
        V, F = keep_triangles(V, F, ~drop)
    rep["measured_triangles"] = int(len(F))                     # 0.98.30: the fill's triangles come after these
    edges = [0.0, FILL_RING0_M]
    while edges[-1] < radius_m:
        edges.append(min(edges[-1] * FILL_RING_RATIO, float(radius_m)))
    apron_m = max(float(radius_m), float(apron_to_m)) if underlay and apron_to_m is not None else float(radius_m)
    while edges[-1] < apron_m:                                  # the apron: past the mesh, down to the plane
        edges.append(min(edges[-1] * FILL_RING_RATIO, apron_m))
    edges = np.array(edges)
    na, nr = int(round(360.0 / FILL_AZ_STEP_DEG)), len(edges) - 1
    hits = np.zeros((nr, na), int)
    hsum: Dict[Tuple[int, int], list] = {}
    if len(F):
        cen, _, _ = triangle_geometry(V, F)
        d = cen - P
        x, y = d @ e, d @ n
        r = np.hypot(x, y)
        ok = r < radius_m
        ir = np.clip(np.searchsorted(edges, r[ok], side="right") - 1, 0, nr - 1)
        ia = (np.floor(np.degrees(np.arctan2(y[ok], x[ok])) % 360.0 / FILL_AZ_STEP_DEG).astype(int)) % na
        h = height_above_plane(cen[ok], plane, up)
        key = ir * na + ia
        order = np.argsort(key, kind="stable")
        ks, hs = key[order], h[order]
        st = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        en = np.r_[st[1:], len(ks)]
        med = np.full((nr, na), np.nan)
        for a_, b_ in zip(st, en):
            med[ks[a_] // na, ks[a_] % na] = np.percentile(hs[a_:b_], FILL_RIM_PERCENTILE) - FILL_TUCK_M
            hits[ks[a_] // na, ks[a_] % na] = b_ - a_
    else:
        med = np.full((nr, na), np.nan)
    covered = hits > 0
    if len(F):                                                   # 0.97.0: a cell is covered by area, not by one triangle -
        a3, b3, c3 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]          # at a hole's rim (the rover's footprint) a few triangles
        ar = 0.5 * np.linalg.norm(np.cross(b3 - a3, c3 - a3), axis=1)[ok]      # in a cell left gaps to the plane
        asum = np.bincount(key, weights=ar, minlength=nr * na).reshape(nr, na)
        cell_area = (0.5 * (edges[1:] ** 2 - edges[:-1] ** 2) * np.radians(FILL_AZ_STEP_DEG))[:, None]
        covered &= asum >= FILL_MIN_COVER * cell_area
    rc = 0.5 * (edges[:-1] + edges[1:])
    ac = np.radians((np.arange(na) + 0.5) * FILL_AZ_STEP_DEG)
    cx, cy = rc[:, None] * np.cos(ac)[None, :], rc[:, None] * np.sin(ac)[None, :]
    an = np.radians(np.arange(na) * FILL_AZ_STEP_DEG)
    nx, ny = edges[:, None] * np.cos(an)[None, :], edges[:, None] * np.sin(an)[None, :]      # nodes (nr + 1, na)
    if covered.sum() >= 3:
        # 0.99.20: a smooth surface over the holes - a piecewise cubic with continuous slopes through the covered cells
        # (it was piecewise linear: flat facets between a hole's edges); beyond their hull (a station at the block's
        # edge) the plane through the nearest covered cells carries the ground's local slope on, where the nearest
        # cell's height alone made a step
        pts = np.c_[cx[covered], cy[covered]]
        vals = med[covered]
        try:
            hn = CloughTocher2DInterpolator(pts, vals)(nx, ny)
        except Exception:                                        # noqa: BLE001 - degenerate cells (all on a line)
            hn = np.full(nx.shape, np.nan)
        lo_, hi_ = float(vals.min()), float(vals.max())
        hn = np.clip(hn, lo_ - 0.5, hi_ + 0.5)                   # a cubic may overshoot beside a cliff
        miss = ~np.isfinite(hn)
        if miss.any():
            k = int(min(FILL_EXTRAPOLATE_NEIGHBORS, len(pts)))
            q = np.c_[nx[miss], ny[miss]]
            dist, idx = cKDTree(pts).query(q, k=k)
            dist, idx = dist.reshape(len(q), k), idx.reshape(len(q), k)
            w = 1.0 / np.maximum(dist, 1e-3) ** 2
            A = np.stack([np.ones_like(dist), pts[idx, 0] - q[:, None, 0], pts[idx, 1] - q[:, None, 1]], -1)   # plane about q
            AtA = np.einsum("nki,nk,nkj->nij", A, w, A) + 1e-6 * np.eye(3)[None]
            Atb = np.einsum("nki,nk,nk->ni", A, w, vals[idx])
            est = np.linalg.solve(AtA, Atb[..., None])[:, 0, 0]
            near_h = vals[idx[:, 0]]
            est = np.clip(est, near_h - 0.35 * dist[:, 0], near_h + 0.35 * dist[:, 0])   # at most a 19 degree slope on
            hn[miss] = est
    else:
        hn = np.zeros_like(nx)                                   # no terrain at all: the plane
    hn[0, :] = np.mean(hn[0, :])                                 # the axis is one point
    if FILL_SEEN_RULES and len(F) and ok.any() and covered.sum() >= 3:      # 1.0.1: what was seen bounds the fill
        hn, hrep = harmonic_hole_fill(hn, covered, edges, na)
        rep["fill_harmonic"] = hrep
        hp = float(height_above_plane(P[None, :], plane, up)[0])
        hi, parts = fill_height_bounds(r[ok], ia, h, hp, edges, na, med, covered)
        cut = (hn > hi) & (edges[:, None] <= float(radius_m) + 1e-6)     # the apron past the mesh is left as it was
        drop = np.where(cut, hn - hi, 0.0)
        rep["fill_bounds"] = {"nodes_lowered": int(cut.sum()), "max_lowered_m": round(float(drop.max()), 2),
                              "by_rule": {k: int((hn > v + 1e-9).sum()) for k, v in parts.items()}}
        hn = np.where(cut, hi, hn)
        hn[0, :] = np.min(hn[0, :])
    if underlay:
        rn = np.broadcast_to(edges[:, None], hn.shape)
        far = np.clip((rn - FILL_UNDERLAY_FROM_M) / max(0.1 * FILL_UNDERLAY_FROM_M, 1e-6), 0.0, 1.0)
        hn = hn - FILL_UNDERLAY_DROP_M * far                     # just under the terrain, from the underlay's start
        if apron_m > radius_m:                                   # the apron's height: the rim's, falling to the plane
            t = np.clip((rn - radius_m) / (apron_m - radius_m), 0.0, 1.0)
            hn = hn * (0.5 + 0.5 * np.cos(np.pi * t))
    nu = np.asarray(plane["normal"], float)
    Xn = P[None, None, :] + nx[..., None] * e + ny[..., None] * n
    # the node on the vertical through (x, y) at height hn above the plane
    h0 = height_above_plane(Xn.reshape(-1, 3), plane, up).reshape(nx.shape)
    Xn = Xn + (hn - h0)[..., None] * u
    Vf = Xn.reshape(-1, 3)
    idx = lambda i, j: i * na + (j % na)                         # noqa: E731
    Ff = []
    hole = ~covered
    need = hole.copy()                                           # and the covered cells around a hole: a mesh ends
    need |= np.roll(hole, 1, axis=1) | np.roll(hole, -1, axis=1)  # inside its cell, and a ray must not pass between
    need[1:] |= hole[:-1]
    need[:-1] |= hole[1:]
    if underlay:
        need |= (edges[:-1] >= FILL_UNDERLAY_FROM_M)[:, None]
    ii, jj = np.nonzero(need)
    for i, j in zip(ii, jj):
        a_, b_, c_, d_ = idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)
        if i == 0:
            Ff.append((a_, c_, d_))                              # the innermost ring: triangles from the axis
        else:
            Ff.append((a_, b_, c_)); Ff.append((a_, c_, d_))
    Ff = np.asarray(Ff, np.int64).reshape(-1, 3)
    near_tris = 0
    if underlay:                                                 # 0.97.13: a second sheet under every near cell - see
        inner = edges[:-1] < FILL_UNDERLAY_FROM_M                # FILL_NEAR_DROP_M; it rises to the first sheet at the
        ii, jj = np.nonzero(np.broadcast_to(inner[:, None], need.shape))    # ring where the far underlay starts: no slit
        Fn = []
        off = len(Vf)
        for i, j in zip(ii, jj):
            a_, b_, c_, d_ = (off + q for q in (idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)))
            if i == 0:
                Fn.append((a_, c_, d_))
            else:
                Fn.append((a_, b_, c_)); Fn.append((a_, c_, d_))
        if Fn:
            r_end = float(edges[int(inner.sum())])
            rn_ = np.broadcast_to(edges[:, None], nx.shape)
            taper = np.clip((r_end - rn_) / max(0.25 * r_end, 1e-6), 0.0, 1.0)
            Vf = np.vstack([Vf, (Xn - (FILL_NEAR_DROP_M * taper)[..., None] * u).reshape(-1, 3)])
            Ff = np.vstack([Ff, np.asarray(Fn, np.int64)])
            near_tris = len(Fn)
    rings = (0, 3, 10, 20, 30, 50, 1e9)
    inside = rc < radius_m                                       # the report: the mesh's own reach, not the apron
    by_ring = [{"ring_m": [lo, min(hi, float(radius_m))], "cells": int((inside & (rc >= lo) & (rc < hi)).sum() * na),
                "filled": int(hole[inside & (rc >= lo) & (rc < hi)].sum())} for lo, hi in zip(rings[:-1], rings[1:])
               if lo < radius_m]
    rep.update(cells=int(inside.sum() * na), covered=int(covered.sum()), filled=int(hole[inside].sum()), triangles=int(len(Ff)),
               underlay=({"from_m": FILL_UNDERLAY_FROM_M, "drop_m": FILL_UNDERLAY_DROP_M, "apron_to_m": apron_m,
                          "near_drop_m": FILL_NEAR_DROP_M, "near_triangles": int(near_tris)}
                         if underlay else None),
               filled_by_ring=by_ring, grid={"az_step_deg": FILL_AZ_STEP_DEG, "rings": int(nr)})
    if len(Ff):
        F = np.vstack([F, Ff + len(V)])
        V = np.vstack([V, Vf])
    return V, F, rep


# ------------------------------------------------------------------------------------------- 1.0.4: one sheet
TIDY = True
TIDY_UNDER_M = 0.35              # a triangle with another part of the mesh this near straight above it is the lower sheet
TIDY_UNDER_MIN_M = 0.001         # ... the ray starts this far above the triangle
# (z110 prune: TIDY_SAME_PIECE, off since 1.0.4 - dropping the lower sheet within one piece took the ground under a
# rock's overhang on Van Zyl - is gone with its TIDY_SAME_PIECE_MIN_M: only a sheet of another piece is a lower sheet.)
TIDY_WHOLLY = True               # a lower triangle goes only when its three corners are covered too
TIDY_LEVEL = 0.3                 # only triangles this level (|normal . up|) are a lower sheet: a steep face, whose own
#                                  bumps stand over it, stays
TIDY_SLIVER_TO_M = 10.0          # slivers are looked for within this of the mast axis
TIDY_SLIVER_GRAZE = 0.15         # a sliver: seen this edge-on from the pivot (|normal . view ray|) ...
TIDY_SLIVER_EDGE = 3.0           # ... with an edge this many times the median edge at its range
TIDY_SLIVER_ASPECT = 12.0        # or this long for its height, at twice the grazing limit
# (z110 prune: TIDY_DROP_FILL, off - the fill's underlay stays - is gone.)
TIDY_FRAGMENT_TRIANGLES = 60     # a piece of fewer triangles (after the steps above) is a flap: dropped
TIDY_LOOP_EDGES = 80             # a hole with at most this many edges ...
TIDY_LOOP_DIAMETER_M = 0.30      # ... and this wide (x (1 + range / 10 m)) is closed with a flat fan


def _pieces(F: np.ndarray, n_vertices: int) -> np.ndarray:
    """A label per triangle of the piece it belongs to (triangles sharing a vertex), by scipy - fast on millions."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as cc
    F = np.asarray(F, np.int64)
    i = np.concatenate([F[:, 0], F[:, 1]])
    j = np.concatenate([F[:, 1], F[:, 2]])
    _, lab = cc(coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(n_vertices, n_vertices)), directed=False)
    _, out = np.unique(lab[F[:, 0]], return_inverse=True)
    return out.ravel()


def _boundary_edges(F: np.ndarray) -> np.ndarray:
    """The directed edges (k, 2) that belong to one triangle only."""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    Es = np.sort(E, axis=1)
    key = Es[:, 0].astype(np.int64) * (1 << 32) + Es[:, 1]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    return E[cnt[inv.ravel()] == 1]


TIDY_ZIP_M = 0.12                # 1.0.4: a crack between two edges of the measured surface this wide (x range / 4 m beyond
TIDY_ZIP_TO_M = 20.0             # 4 m) is bridged, within this of the mast axis


def zip_cracks(V: np.ndarray, F: np.ndarray, pivot: Sequence[float], up: Sequence[float], width_m: float = TIDY_ZIP_M,
               to_m: float = TIDY_ZIP_TO_M) -> np.ndarray:
    """Triangles (k, 3) that bridge the cracks of the surface ``F``: every boundary edge gets a triangle to the
    nearest boundary vertex of another boundary loop within ``width_m`` (x range / 4 m beyond 4 m).  Van Zyl, the
    rock at 3.9 m: where the height field hands a steep face to the Poisson patch the two meet edge to edge without
    shared vertices - a ring of cracks around the face, the fill showing through.  Both rims get their triangles, so
    the strip is covered twice; they lie in the surface."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as cc
    from scipy.spatial import cKDTree
    B = _boundary_edges(np.asarray(F, np.int64))
    if not len(B):
        return np.zeros((0, 3), np.int64)
    _, loop = cc(coo_matrix((np.ones(len(B), np.int8), (B[:, 0], B[:, 1])), shape=(len(V), len(V))), directed=False)
    bv = np.unique(B)
    tree = cKDTree(V[bv])
    mid = 0.5 * (V[B[:, 0]] + V[B[:, 1]])
    r = horizontal_distance(mid, np.asarray(pivot, float), up)
    lim = width_m * np.maximum(1.0, r / 4.0)
    q = r < to_m
    d, j = tree.query(mid[q], k=64, distance_upper_bound=float(lim[q].max()) if q.any() else width_m)
    eb = B[q]
    out = []
    ok_any = np.zeros(len(eb), bool)
    pick = np.zeros(len(eb), np.int64)
    for k in range(d.shape[1]):
        good = np.isfinite(d[:, k]) & (d[:, k] < lim[q]) & ~ok_any
        c = bv[np.where(good, j[:, k], 0)]
        good &= loop[c] != loop[eb[:, 0]]
        pick[good] = c[good]
        ok_any |= good
    if ok_any.any():
        out.append(np.stack([eb[ok_any, 1], eb[ok_any, 0], pick[ok_any]], 1))
    return np.concatenate(out) if out else np.zeros((0, 3), np.int64)


def close_small_loops(V: np.ndarray, F: np.ndarray, pivot: Sequence[float], max_edges: int = TIDY_LOOP_EDGES,
                      max_diameter_m: float = TIDY_LOOP_DIAMETER_M) -> Tuple[np.ndarray, np.ndarray, int]:
    """Holes of the surface ``F`` that are simple loops of at most ``max_edges`` edges and ``max_diameter_m`` across
    (x (1 + range / 10 m)) get a fan about their centroid: (V with the centroids added, the new triangles, loops)."""
    B = _boundary_edges(np.asarray(F, np.int64))
    if not len(B):
        return V, np.zeros((0, 3), np.int64), 0
    out_deg = np.bincount(B[:, 0], minlength=len(V))
    in_deg = np.bincount(B[:, 1], minlength=len(V))
    nxt = np.full(len(V), -1, np.int64)
    nxt[B[:, 0]] = B[:, 1]
    simple = (out_deg <= 1) & (in_deg <= 1)
    seen = np.zeros(len(V), bool)
    P = np.asarray(pivot, float)
    newV, newF, n = [], [], 0
    for s in B[:, 0]:
        if seen[s]:
            continue
        loop, v, ok = [], int(s), True
        while not seen[v]:
            seen[v] = True
            loop.append(v)
            if not simple[v] or nxt[v] < 0:
                ok = False
            v = int(nxt[v]) if nxt[v] >= 0 else int(s)
            if len(loop) > 100000:
                ok = False
                break
        if not ok or v != s or not (3 <= len(loop) <= max_edges):
            continue
        X = V[loop]
        c = X.mean(0)
        if np.ptp(X, axis=0).max() > max_diameter_m * (1.0 + np.hypot(c[0] - P[0], c[1] - P[1]) / 10.0):
            continue
        ci = len(V) + len(newV)
        newV.append(c)
        a = np.asarray(loop, np.int64)
        b = np.roll(a, -1)
        newF.append(np.stack([b, a, np.full(len(a), ci)], 1))        # the boundary edge a -> b turned: the hole's side
        n += 1
    if not n:
        return V, np.zeros((0, 3), np.int64), 0
    return np.vstack([V, np.asarray(newV)]), np.concatenate(newF), n


def tidy_sheets(V: np.ndarray, F: np.ndarray, n_measured: int, pivot: Sequence[float], up: Sequence[float]
                ) -> Tuple[np.ndarray, np.ndarray, int, Dict[str, Any]]:
    """1.0.4 (Christian, 21 Nov 2026, Van Zyl: "the same rocks in van zyl have holes"; flaps and slits at rock edges):
    the terrain as one sheet.  Of ``F`` = the measured triangles [0, ``n_measured``) then the fill:

    1. slivers within ``TIDY_SLIVER_TO_M``: long triangles seen edge-on from the pivot (the surface drawn across a
       depth edge) are dropped;
    2. the lower sheet: a measured triangle with another part of the mesh within ``TIDY_UNDER_M`` straight above its
       centroid is dropped (the zones' overlap, a pocket behind a rock), and a fill triangle wholly under the measured
       surface (its corners and centroid) too - the fill's rim under the measured edge stays;
    3. pieces of fewer than ``TIDY_FRAGMENT_TRIANGLES`` triangles are dropped;
    4. small holes of the measured surface are closed with a flat fan.

    Returns (V, F, the new number of measured triangles, report).  A real overhang's underside goes with 2."""
    o3d = _o3d()
    F = np.asarray(F, np.int64)
    P = np.asarray(pivot, float)
    u = np.asarray(up, float) / np.linalg.norm(up)
    nm = int(n_measured)
    rep: Dict[str, Any] = {"triangles_in": int(len(F)), "measured_in": nm}
    is_fill = np.arange(len(F)) >= nm
    keep = np.ones(len(F), bool)
    cen, nrm, longest = triangle_geometry(V, F)
    rh = horizontal_distance(cen, P, u)
    # 1 slivers
    v = cen - P
    v /= np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None]
    graze = np.abs((nrm * v).sum(1))
    T = V[F]
    e = np.stack([np.linalg.norm(T[:, 1] - T[:, 0], axis=1), np.linalg.norm(T[:, 2] - T[:, 1], axis=1),
                  np.linalg.norm(T[:, 0] - T[:, 2], axis=1)], 1)
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    aspect = longest ** 2 / np.maximum(2.0 * area, 1e-12)
    near = (rh < TIDY_SLIVER_TO_M) & ~is_fill
    med = np.ones(len(F))
    if near.any():
        bins = np.minimum((rh[near] / 0.5).astype(int), int(TIDY_SLIVER_TO_M / 0.5))
        mb = np.array([np.median(longest[near][bins == b]) if (bins == b).any() else np.inf for b in range(bins.max() + 1)])
        med[near] = mb[bins]
    sliver = near & (((graze < TIDY_SLIVER_GRAZE) & (longest > TIDY_SLIVER_EDGE * med))
                     | ((graze < 2 * TIDY_SLIVER_GRAZE) & (aspect > TIDY_SLIVER_ASPECT) & (longest > 1.5 * med)))
    keep &= ~sliver
    rep["slivers"] = int(sliver.sum())
    # 2 the lower sheet (cast on the mesh without the slivers)
    def above(Fk, pts):
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.core.Tensor(np.asarray(V, np.float32)), o3d.core.Tensor(np.asarray(Fk, np.uint32)))
        rays = np.concatenate([pts + TIDY_UNDER_MIN_M * u, np.broadcast_to(u, pts.shape)], 1).astype(np.float32)
        ans = sc.cast_rays(o3d.core.Tensor(rays))
        return ans["t_hit"].numpy() + TIDY_UNDER_MIN_M, ans["primitive_ids"].numpy().astype(np.int64)
    idx = np.flatnonzero(keep)
    t, hit = above(F[idx], cen[idx])
    under = t < TIDY_UNDER_M
    hit_fill = np.zeros(len(idx), bool)
    hit_fill[under] = is_fill[idx[hit[under]]]
    level = np.abs(nrm @ u) > TIDY_LEVEL
    piece = np.full(len(F), -1, np.int64)
    piece[idx] = _pieces(F[idx], len(V))
    other = np.zeros(len(idx), bool)
    other[under] = piece[idx[hit[under]]] != piece[idx[under]]
    hit_level = np.zeros(len(idx), bool)
    hit_level[under] = level[idx[hit[under]]]
    low_meas = (under & ~is_fill[idx] & ~hit_fill & level[idx] & hit_level     # measured under measured: the lower goes
                & other)
    if TIDY_WHOLLY and low_meas.any():                         # ... when all of it is covered: no crack opens at the
        li = idx[low_meas]                                     # line where two sheets cross
        mall = idx[~is_fill[idx]]
        ok = np.ones(len(li), bool)
        for k in range(3):
            tt, hh = above(F[mall], T[li, k])
            ok &= (tt < TIDY_UNDER_M) & (piece[mall[np.where(tt < TIDY_UNDER_M, hh, 0)]] != piece[li])
        low_meas[np.flatnonzero(low_meas)[~ok]] = False
    fi = np.flatnonzero(keep & is_fill)
    low_fill = np.zeros(len(fi), bool)
    keep[idx[low_meas]] = False
    keep[fi[low_fill]] = False
    rep["lower_sheet"] = {"measured": int(low_meas.sum()), "fill": int(low_fill.sum()), "within_m": TIDY_UNDER_M}
    # 3 fragments of the measured surface
    mk = np.flatnonzero(keep & ~is_fill)
    if len(mk):
        lab = _pieces(F[mk], len(V))
        cnt = np.bincount(lab)
        frag = cnt[lab] < TIDY_FRAGMENT_TRIANGLES
        keep[mk[frag]] = False
        rep["fragments"] = {"triangles": int(frag.sum()), "pieces": int((cnt < TIDY_FRAGMENT_TRIANGLES).sum())}
    Fm, Ff = F[keep & ~is_fill], F[keep & is_fill]
    # 4 small holes closed
    Fz = zip_cracks(V, Fm, P, u) if TIDY_ZIP_M > 0 else np.zeros((0, 3), np.int64)   # the cracks between two rims
    rep["cracks_bridged"] = {"triangles": int(len(Fz)), "width_m": TIDY_ZIP_M}
    V2, Fc, loops = close_small_loops(V, Fm, P)              # (the small holes: of the surface before the bridges)
    Fm = np.vstack([Fm, Fz]) if len(Fz) else Fm
    rep["holes_closed"] = {"loops": int(loops), "triangles": int(len(Fc))}
    Fm = np.vstack([Fm, Fc]) if len(Fc) else Fm
    rep.update(measured_out=int(len(Fm)), triangles_out=int(len(Fm) + len(Ff)))
    return V2, np.vstack([Fm, Ff]) if len(Ff) else Fm, int(len(Fm)), rep


def build_station_mesh(points: np.ndarray, pivot: Sequence[float], out_dir: PathLike, normals: Optional[np.ndarray] = None,
                       dense_dir: Optional[PathLike] = None, colmap_exe: Optional[str] = None,
                       radius_m: float = DEFAULT_RADIUS_M, far_radius_m: Optional[float] = None,
                       target_triangles: int = DEFAULT_TARGET_TRIANGLES, poisson_depth: int = 10,
                       station: Optional[Dict[str, Any]] = None, up: Sequence[float] = (0, 0, 1),
                       plane_radius_m: float = DEFAULT_PLANE_RADIUS_M, ground_points: Optional[np.ndarray] = None,
                       horizontal_plane: bool = False, plane_points: Optional[np.ndarray] = None,
                       deck: Optional[Dict[str, Any]] = None, remove_floating: bool = True,
                       rover_model_parts: Optional[Sequence[str]] = ROVER_MODEL_PARTS, terrain_only: bool = False,
                       fill: bool = True, rover_pose: Optional[Dict[str, Any]] = None,
                       rover_keep_m: Optional[float] = None) -> Dict[str, Any]:
    """The whole of step 2 for one station: the surface (Delaunay through ``colmap_exe`` over ``dense_dir`` when
    given, else Poisson over the ``points`` within ``radius_m`` + 5 m of the axis), the cleanup (the mesh to
    ``radius_m`` from the axis), the decimation, the ground plane (:func:`fit_ground_plane` over ``points`` and
    ``ground_points``, the block's tie points) out to ``plane_radius_m``, then the sky at infinity - or a finite far
    sphere when ``far_radius_m`` is given (the 0.96.0 prototype).  ``mesh.ply``, ``ground_plane.json`` (and
    ``far_sphere.ply``) and ``mesh_report.json`` in ``out_dir``.  ``plane_points``: the terrain cloud for the plane
    when ``points`` hold more than terrain (``rpp mesh --rover``: the rover-masked cloud, not the rover's deck).
    ``deck``: the rover pose of :func:`rpp.ibr.rover_deck.rover_pose` (``--rover``): nothing below the deck top
    inside its footprint - the points there dropped, the vertices lifted onto it, and the deck floor added.
    ``remove_floating``: :func:`floating` points and triangles removed.  ``rover_model_parts`` (with ``deck``): the
    parts of the Perseverance model (:mod:`rpp.ibr.rover_model`) added to the mesh, the fused points on them
    dropped; None or empty: no model (the deck floors alone).  0.97.0: ``terrain_only`` - ``points`` are the
    rover-masked cloud (terrain alone): nothing of the rover is meshed from points, the deck floor is not needed, and
    with ``deck`` the Perseverance model is added to the finished terrain (the unmasked images then project onto
    it).  ``fill`` (:func:`fill_terrain`): the terrain interpolated under the rover (``rover_pose``, default
    ``deck``) and over every hole out to ``radius_m``.  Returns the report."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    points = np.asarray(points, float)
    deck_rep = None
    use_model = False
    if deck is not None and terrain_only:                       # 0.97.0: the terrain alone; the model comes after
        from . import rover_model
        use_model = bool(rover_model_parts) and rover_model.available()
        deck_rep = {"terrain_only": True}
    elif deck is not None:                                      # 10 Nov: a floor at the rover deck
        from .rover_deck import below_deck
        from . import rover_model
        use_model = bool(rover_model_parts) and rover_model.available()
        drop = below_deck(points, deck)
        deck_rep = {"points_below_dropped": int(drop.sum())}
        if use_model:                                           # the rover model stands for the points on it
            near = rover_model.near_model(points, deck, parts=rover_model_parts)
            deck_rep["points_on_model_dropped"] = int((near & ~drop).sum())
            drop |= near
            mast = rover_model.near_model(points, deck, near_m=rover_model.MAST_NEAR_M, parts=("mast",))
            deck_rep["points_on_mast_dropped"] = int((mast & ~drop).sum())     # the mast and its booms: not in the mesh
            drop |= mast
        if drop.any():
            points = points[~drop]
            if normals is not None:
                normals = np.asarray(normals)[~drop]
    all_points = points
    base = all_points if plane_points is None else np.asarray(plane_points, float)
    gp_in = base if ground_points is None or not len(ground_points) else np.vstack([base, np.asarray(ground_points, float)])
    plane = fit_ground_plane(gp_in, pivot, up, radius_m=plane_radius_m, horizontal=horizontal_plane)
    plane["sources"] = {"fused_points": int(len(base)), "tie_points": int(0 if ground_points is None else len(ground_points))}
    h = horizontal_distance(points, pivot, up)
    near = h <= radius_m + 5.0
    float_rep = None
    ground = None
    grid = None
    if remove_floating:                                         # 10 Nov: nothing floating above the terrain
        ground = local_ground(base[horizontal_distance(base, pivot, up) <= radius_m + 5.0], pivot, up, plane)   # 0.97.0
        # 0.99.20: the support rule (what stands on the ground stays, whatever its height) in place of the height rule
        grid = support_grid(points[near], pivot, up, plane, ground, radius_m + 5.0)
        fl = unsupported(points, pivot, up, plane, grid)
        float_rep = {"rule": "support (0.99.20): voxels connected to the ground stay", "voxel_m": SUPPORT_VOXEL_M,
                     "bridge_voxels": SUPPORT_BRIDGE, "ground_band_m": SUPPORT_GROUND_BAND_M, "beyond_m": FLOAT_BEYOND_M,
                     "components": grid["components"], "ground_components": grid["ground_components"],
                     "voxels": grid["voxels"], "voxels_kept": grid["voxels_kept"],
                     "heights_from": f"the local ground ({FLOAT_GROUND_CELL_M:g} m grid)",
                     "camera_height_above_plane_m": float(height_above_plane(np.asarray(pivot, float)[None], plane, up)[0]),
                     "points_dropped": int((fl & near).sum())}
        near &= ~fl
    points = points[near]
    if normals is not None:
        normals = np.asarray(normals)[near]
    if dense_dir is not None and colmap_exe:
        try:
            V, F, how = delaunay_mesh(dense_dir, out / "mesh_raw.ply", colmap_exe)
        except Exception as e:                                                      # noqa: BLE001
            log.warning("mesh: Delaunay failed (%s) - Poisson instead", e)
            V, F, how = poisson_arrays(points, normals, depth=poisson_depth, viewpoint=pivot)
            how["delaunay_error"] = str(e)[:300]
        V, F, clean = clean_arrays(V, F, pivot, points=points, radius_m=radius_m, up=up)
    else:
        zones = tuple((lo, hi, int(poisson_depth)) for lo, hi, _ in MESH_ZONES)
        # 0.99.32: the height field near the mast when the cloud is the terrain alone (a rover in the cloud - the deck
        # over the ground - is no height field)
        if ONE_SURFACE:                                         # 1.1.4: one sheet, not zones (see ONE_SURFACE)
            V, F, how, clean = one_surface_poisson(points, normals, pivot, up, radius_m)
        else:
            V, F, how, clean = zoned_poisson(points, normals, pivot, up, radius_m, zones=zones,
                                             height_field=bool(terrain_only))
    V, F, dec = decimate_and_smooth(V, F, target_triangles=target_triangles)
    if remove_floating and len(F):
        bad = unsupported(V, pivot, up, plane, grid)            # a surface the mesher drew away from the kept points
        dropf = bad[np.asarray(F)].all(axis=1)                   # (a triangle with a vertex in the terrain's voxels stays)
        F = np.asarray(F)[~dropf]
        float_rep["triangles_dropped"] = int(dropf.sum())
        log.info("mesh: floating surface - %d points and %d triangles removed (not connected to the ground: %d of %d sets "
                 "of voxels are terrain)", float_rep["points_dropped"], int(dropf.sum()), grid["ground_components"],
                 grid["components"])
    rover_tris = None
    fill_rep = None
    terrain_tris = [0, int(len(F))]                             # 0.98.30: the surface from the cloud (not fill, floor, model)
    if fill:                                                    # 0.97.0: no holes, flattish ground under the rover
        V, F, fill_rep = fill_terrain(V, F, pivot, up, plane, radius_m, rover=rover_pose if rover_pose is not None else deck,
                                      rover_keep_m=rover_keep_m, apron_to_m=None)
        log.info("mesh: terrain fill - %d of %d cells had no surface (%d triangles); %d triangles under the rover replaced",
                 fill_rep["filled"], fill_rep["cells"], fill_rep["triangles"], fill_rep["under_rover_triangles_removed"])
        if TIDY and len(F):                                     # 1.0.4: the terrain as one sheet
            try:
                V, F, nm_, tidy = tidy_sheets(V, F, int(fill_rep.get("measured_triangles", len(F))), pivot, up)
                fill_rep["measured_triangles"] = nm_
                fill_rep["tidy"] = tidy
                log.info("mesh: one sheet - %d slivers, %d + %d triangles of a lower sheet (measured, fill), %d of "
                         "small pieces dropped; %d small holes closed", tidy["slivers"], tidy["lower_sheet"]["measured"],
                         tidy["lower_sheet"]["fill"], (tidy.get("fragments") or {}).get("triangles", 0),
                         tidy["holes_closed"]["loops"])
            except Exception as e:                              # noqa: BLE001 - the mesh as it was
                log.warning("mesh: the one-sheet step failed (%s) - the mesh is left as it was", e)
        terrain_tris = [0, int(fill_rep.get("measured_triangles", len(F)))]
        try:                                                    # 1.0.1: the mesh checks
            chk = mesh_checks(V, F, int(fill_rep.get("measured_triangles", len(F))), int(len(F)), pivot, up,
                              north=(station or {}).get("north_block"), radius_m=radius_m)
            fill_rep["checks"] = chk
            for w_ in chk["warnings"]:
                log.warning("mesh check: %s", w_)
        except Exception as e:                                  # noqa: BLE001 - a check never stops the mesh
            log.warning("mesh check failed: %s", e)
    if deck is not None and terrain_only:
        if use_model:
            Vm, Fm = rover_model.model_in_block(deck, parts=rover_model_parts)
            rover_tris = [int(len(F)), int(len(F) + len(Fm))]       # the model's triangles: last in mesh.ply
            F = np.vstack([np.asarray(F, np.int64), np.asarray(Fm, np.int64) + len(V)])
            V = np.vstack([V, Vm])
            deck_rep.update(model_triangles=int(len(Fm)), model_parts=list(rover_model_parts))
            log.info("mesh: the rover model on the terrain - %d triangles (%s)", len(Fm), ", ".join(rover_model_parts))
        else:
            from .rover_deck import REAR_X_M, REAR_Y_M, deck_floor_arrays
            for kw in ({}, {"x_m": REAR_X_M, "y_m": REAR_Y_M}):
                Vd, Fd = deck_floor_arrays(deck, **kw)
                F = np.vstack([np.asarray(F, np.int64), np.asarray(Fd, np.int64) + len(V)])
                V = np.vstack([V, Vd])
            deck_rep["model"] = "not available: the deck floors alone"
    elif deck is not None:
        from .rover_deck import clamp_to_deck, deck_floor_arrays
        V, F, moved, cut = clamp_to_deck(V, deck, F)
        deck_rep["triangles_below_dropped"] = cut
        Vd, Fd = deck_floor_arrays(deck)
        F = np.vstack([np.asarray(F, np.int64), np.asarray(Fd, np.int64) + len(V)])
        V = np.vstack([V, Vd])
        if use_model:                                           # the Perseverance model, placed by the rover pose
            Vm, Fm = rover_model.model_in_block(deck, parts=rover_model_parts)
            F = np.vstack([F, np.asarray(Fm, np.int64) + len(V)])
            V = np.vstack([V, Vm])
            deck_rep.update(model_triangles=int(len(Fm)), model_parts=list(rover_model_parts))
            log.info("mesh: the rover model - %d points on it dropped, %d triangles added (%s)",
                     deck_rep["points_on_model_dropped"], len(Fm), ", ".join(rover_model_parts))
        else:
            from .rover_deck import REAR_X_M, REAR_Y_M          # the second floor behind the deck (holes in the back)
            Vr, Fr = deck_floor_arrays(deck, x_m=REAR_X_M, y_m=REAR_Y_M)
            F = np.vstack([F, np.asarray(Fr, np.int64) + len(V)])
            V = np.vstack([V, Vr])
            deck_rep["rear_floor_triangles"] = int(len(Fr))
        deck_rep.update(vertices_lifted=moved, floor_triangles=int(len(Fd)))
        log.info("mesh: the rover deck floor - %d points below it dropped, %d vertices lifted onto it, %d floor triangles",
                 deck_rep["points_below_dropped"], moved, len(Fd))
    write_mesh(out / "mesh.ply", V, F)
    # 0.99.20: the plane reaches no farther than the mesh ... and catches no ray: the fill leaves no cell open, and a
    # whole-block cloud's plane can be steep (Rockytop: 14 degrees, 11 m rms) - a wall in front of the sky
    plane["fit_radius_m"] = plane.get("radius_m")
    plane["radius_m"] = float(radius_m)
    plane["inner_m"] = float(radius_m)
    (out / "ground_plane.json").write_text(json.dumps(plane, indent=1, default=float), encoding="utf-8")
    files = {"mesh": str(out / "mesh.ply"), "ground_plane": str(out / "ground_plane.json")}
    sphere = None
    if far_radius_m:
        Vs, Fs = sphere_arrays(pivot, far_radius_m)
        write_mesh(out / "far_sphere.ply", Vs, Fs)
        files["far_sphere"] = str(out / "far_sphere.ply")
        sphere = {"radius_m": far_radius_m, "triangles": int(len(Fs))}
    elif (out / "far_sphere.ply").is_file():
        (out / "far_sphere.ply").unlink()                       # a stale prototype sphere would hide the sky
    rep = {"station": station, "pivot_block_m": [float(v) for v in np.asarray(pivot, float)], "surface": how,
           "points": int(len(all_points)), "points_meshed": int(len(points)), "points_by_ring": points_by_ring(all_points, pivot, up),
           "cleanup": clean, "decimation": dec,
           "scene": {"mesh_radius_m": float(radius_m), "mesh_radius_from": "the mast axis (horizontal)",
                     "plane": {k: plane[k] for k in ("method", "radius_m", "tilt_deg", "height_below_pivot_m", "rms_m", "bins")
                               if k in plane},
                     "beyond": "a far sphere" if sphere else "the sky at infinity"},
           "far_sphere": sphere, "rover_deck": deck_rep, "rover_triangles": rover_tris, "terrain_triangles": terrain_tris, "fill": fill_rep, "floating": float_rep, "coverage_by_range": coverage_by_range(V, F, pivot), "tau_m": {str(z): float(tau_m(z))
           for z in (2, 5, 10, 15, 20, 30, 50, 85)}, "files": files, "seconds": round(time.time() - t0, 1)}
    (out / "mesh_report.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    log.info("mesh: %d -> %d triangles (%s) within %g m of the axis; ground plane %s (tilt %.1f deg, %.2f m rms over %d "
             "bins) to %g m; then %s -> %s", clean["triangles_in"], len(F), how["method"], radius_m, plane["method"],
             plane["tilt_deg"], plane.get("rms_m", float("nan")), plane["bins"], plane["radius_m"],
             rep["scene"]["beyond"], out)
    return rep


def fresh_rover(out_dir: PathLike, mesh, mrep: Dict[str, Any]):
    """1.0.8 (Christian, 26 Nov 2026: "retexture the new rover 3d model that has been cleaned of two cylinders"): the
    station's mesh with its rover-model triangles (the last ones of ``mesh.ply``, as the mesh step of an earlier version
    left them) replaced by the model as this code has it, at the same rover pose (``rover_deck.json``).  (mesh,
    rover_triangles), or None when the folder has no rover model at the end of its mesh, no pose, or no model file."""
    from . import rover_model
    from .rover_deck import DECK_JSON
    V, F = mesh
    rt = mrep.get("rover_triangles")
    parts = (mrep.get("rover_deck") or {}).get("model_parts")
    f = Path(out_dir) / DECK_JSON
    if not rt or int(rt[1]) != len(F) or not parts or not f.is_file() or not rover_model.available():
        return None
    Vm, Fm = rover_model.model_in_block(json.loads(f.read_text(encoding="utf-8")), parts=parts)
    Fk = np.asarray(F, np.int64)[:int(rt[0])]
    return (np.vstack([np.asarray(V, float), Vm]), np.vstack([Fk, np.asarray(Fm, np.int64) + len(V)])), (len(Fk), len(Fk) + len(Fm))


def load_scene(out_dir: PathLike, rover_again: bool = False):
    """The :class:`rpp.ibr.raycast.Scene` of a station folder: the mesh, the ground plane and the sky (or the far
    sphere of a 0.96.0 prototype folder without ``ground_plane.json``)."""
    from .raycast import Scene
    out = Path(out_dir)
    if not (out / "mesh.ply").is_file():
        raise FileNotFoundError(f"{out / 'mesh.ply'}: run rpp mesh first")
    mesh = read_mesh(out / "mesh.ply")
    new_rt = None
    if rover_again:                                             # 1.0.8: the model step - the rover model of this code
        try:
            got = fresh_rover(out, mesh, json.loads((out / "mesh_report.json").read_text(encoding="utf-8")))
            if got is not None:
                mesh, new_rt = got
                log.info("mesh: the rover model taken again from this code - %d triangles", new_rt[1] - new_rt[0])
        except Exception as e:                                  # noqa: BLE001 - the mesh's own rover triangles
            log.warning("mesh: the rover model was not taken again (%s)", e)
    sphere = read_mesh(out / "far_sphere.ply") if (out / "far_sphere.ply").is_file() else None
    gp = out / "ground_plane.json"
    wall_rec = None
    if WALL_GATE:                                               # 3 Dec 2026: no wall the fused points do not hold
        try:
            mesh, wall_rec = gate_scene_walls(out, mesh, new_rt)
        except Exception as e:                                  # noqa: BLE001 - the mesh as it is
            log.warning("mesh: the wall gate was not applied (%s: %s)", type(e).__name__, e)
    seat_rec = None
    from . import wheel_seat as _ws
    if _ws.SEAT:                                                # 4 Dec 2026: the terrain below the model's wheels
        try:
            mesh, seat_rec = seat_scene_wheels(out, mesh, new_rt)
        except Exception as e:                                  # noqa: BLE001 - the mesh as it is
            log.warning("mesh: the terrain was not held below the rover's wheels (%s: %s)", type(e).__name__, e)
    if gp.is_file():
        plane = json.loads(gp.read_text(encoding="utf-8"))
        sc = Scene(mesh, sphere, plane=plane, sky=sphere is None)
    else:
        sc = Scene(mesh, sphere)
    mr = out / "mesh_report.json"                           # 0.97.0: which triangles are the rover model
    if mr.is_file():
        try:
            mrep = json.loads(mr.read_text(encoding="utf-8"))
            rt = mrep.get("rover_triangles")
            sc.mesh_is_terrain = mrep.get("rover") == "masked out"      # 0.97.15: a mesh of the rover-masked cloud
            if rt and int(rt[1]) > int(rt[0]) and int(rt[1]) <= len(mesh[1]):
                sc.rover_triangles = (int(rt[0]), int(rt[1]))
            tt = mrep.get("terrain_triangles")                  # 0.98.30: the measured surface (the normal map's)
            if tt and 0 <= int(tt[0]) < int(tt[1]) <= len(mesh[1]):
                sc.terrain_triangles = (int(tt[0]), int(tt[1]))
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    if new_rt is not None:
        sc.rover_triangles = (int(new_rt[0]), int(new_rt[1]))
    sc.wall_gate = wall_rec
    sc.wheel_seat = seat_rec
    return sc


def seat_scene_wheels(out_dir: PathLike, mesh, new_rt=None):
    """4 Dec 2026 (:mod:`rpp.ibr.wheel_seat`): the scene's terrain held below the rover model's wheels - the vertices of
    the mesh's terrain triangles (not the rover model's: the last ones, ``rover_triangles`` of the mesh report or
    ``new_rt``) inside a wheel of the model at the station's fitted pose (:func:`rpp.ibr.cli.fitted_rover_pose`) moved
    down onto it.  (mesh, record), or (mesh, None) without a pose."""
    from .cli import fitted_rover_pose
    from .wheel_seat import seat_wheels
    out = Path(out_dir)
    pose = fitted_rover_pose(out)
    if pose is None:
        return mesh, None
    V, F0 = mesh
    V, F = np.asarray(V, float), np.asarray(F0, np.int64)
    rt = new_rt
    if rt is None:
        try:
            rt = json.loads((out / "mesh_report.json").read_text(encoding="utf-8")).get("rover_triangles")
        except (OSError, ValueError):
            rt = None
    terr = np.ones(len(F), bool)
    if rt and 0 <= int(rt[0]) < int(rt[1]) <= len(F):
        terr[int(rt[0]):int(rt[1])] = False
    vt = np.zeros(len(V), bool)
    vt[F[terr].ravel()] = True
    vt[F[~terr].ravel()] = False                                # a vertex of the model is never moved
    idx = np.flatnonzero(vt)
    Vn, rec = seat_wheels(V[idx], pose)
    rec["pose"] = pose.get("source")
    if rec["vertices"]:
        V = V.copy()
        V[idx] = Vn
        log.info("mesh: the terrain held below the rover model's wheels - %d vertices moved down (at most %.0f mm)",
                 rec["vertices"], max(w["max_mm"] for w in rec["wheels"].values()))
    return (V, F0), rec


# 3 Dec 2026 (Christian, 08:33: "Take a very close look at the Spike-like triangles. If they aren't in the original mvs
# mesh, then they are not real and should NOT be added by any subsiquent processing step"; 11:11, Bell Island: "some
# really bad spikes"): THE WALL GATE.  The station mesh's top sheet keeps only what the fused points hold
# (rpp.ibr.station_mesh SUPPORT_GATE), but the scene - what the panoramas, their center depth and so the full 3D
# shell are rendered from - is mesh.ply as the mesh step left it: Poisson skins and harmonic fill stretched over gaps,
# among them steep walls standing where no fused point is (Sol0477: 474 spike-like triangles in mesh.ply, 345 of them
# fill 15-40 m out, none with a fused point).  When the scene is loaded, a terrain triangle that is steep (|n . up| <
# WALL_MAX_COS), large (longest edge over WALL_MIN_EDGE_M and WALL_MIN_EDGE_FRAC of its range) and held by the fused
# points at fewer than WALL_SUPPORT_SHARE of its sample points (within tau(range)) is made degenerate - indices kept,
# never hit by a ray - so a ray goes on to the surface behind it, the ground plane or the far field.  The rover
# model's triangles are never touched; level fill (under the rover) is not steep.
WALL_GATE = True
WALL_MAX_COS = 0.35
WALL_MIN_EDGE_M = 0.25
WALL_MIN_EDGE_FRAC = 0.01
WALL_SUPPORT_SHARE = 0.5
WALL_SUPPORT_RADIUS_M = 80.0          # the fused points within this of the mast axis are read (the mesh reaches 75 m)
WALL_FROM_M = 6.0                     # ... beyond this from the mast axis: nearer, the fill's rim under and around the rover
#                                       is steep by design (the top sheet, gated itself, draws the near ground)


def wall_candidates(V: np.ndarray, F: np.ndarray, pivot, up, skip: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Indices of the steep, large triangles (see WALL_GATE), the rover model's range ``skip`` left out."""
    P, u = np.asarray(pivot, float), np.asarray(up, float)
    u = u / np.linalg.norm(u)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    cos = np.abs(n @ u) / np.maximum(ln, 1e-15)
    longest = np.max(np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                               np.linalg.norm(a - c, axis=1)], axis=1), axis=1)
    v = (a + b + c) / 3.0 - P
    r = np.linalg.norm(v, axis=1)
    h = np.linalg.norm(v - (v @ u)[:, None] * u, axis=1)
    cand = (ln > 0) & (cos < WALL_MAX_COS) & (longest > np.maximum(WALL_MIN_EDGE_M, WALL_MIN_EDGE_FRAC * r)) & (h > WALL_FROM_M)
    if skip is not None and skip[1] > skip[0]:
        cand[int(skip[0]):int(skip[1])] = False
    return np.flatnonzero(cand)


def wall_support(V: np.ndarray, F: np.ndarray, idx: np.ndarray, points: np.ndarray, pivot) -> np.ndarray:
    """The share (0-1) of each triangle's sample points (centroid, edge midpoints, points a sixth in from the
    corners) with a fused point within tau(range)."""
    from scipy.spatial import cKDTree
    if not len(idx):
        return np.zeros(0)
    a, b, c = V[F[idx, 0]], V[F[idx, 1]], V[F[idx, 2]]
    cen = (a + b + c) / 3.0
    samp = np.stack([cen, (a + b) / 2, (b + c) / 2, (c + a) / 2,
                     a + (cen - a) / 3.0, b + (cen - b) / 3.0, c + (cen - c) / 3.0], axis=1)
    r = np.linalg.norm(samp - np.asarray(pivot, float), axis=2)
    tol = tau_m(r)
    tree = cKDTree(np.asarray(points, np.float64))
    d, _ = tree.query(samp.reshape(-1, 3), k=1, distance_upper_bound=float(tol.max()), workers=-1)
    return (d.reshape(tol.shape) <= tol).mean(axis=1)


def gate_scene_walls(out: Path, mesh, rover_range: Optional[Tuple[int, int]] = None):
    """(mesh with the unheld walls made degenerate, record) - see WALL_GATE.  The fused points are the cloud the
    mesh was made of (``mesh_report.json``: ``points_file``)."""
    from .station_mesh import load_support
    V, F = np.asarray(mesh[0], float), np.asarray(mesh[1])
    mr = out / "mesh_report.json"
    if not mr.is_file():
        return mesh, None
    mrep = json.loads(mr.read_text(encoding="utf-8"))
    rt = rover_range
    if rt is None and mrep.get("rover_triangles"):
        rt = tuple(int(x) for x in mrep["rover_triangles"])
    gp = out / "ground_plane.json"
    if gp.is_file():
        g = json.loads(gp.read_text(encoding="utf-8"))
        pivot, up = g["centre"], g["up"]
    elif mrep.get("pivot_block_m"):
        pivot, up = mrep["pivot_block_m"], (0.0, 0.0, 1.0)
    else:
        return mesh, None
    t0 = time.time()
    idx = wall_candidates(V, F, pivot, up, rt)
    if not len(idx):
        return mesh, {"candidates": 0}
    pts = load_support(out, pivot, up, WALL_SUPPORT_RADIUS_M)
    if pts is None or not len(pts):
        return mesh, {"candidates": int(len(idx)), "points": 0, "removed": 0, "note": "no fused points: not applied"}
    share = wall_support(V, F, idx, pts, pivot)
    bad = idx[share < WALL_SUPPORT_SHARE]
    F2 = np.array(F, copy=True)
    F2[bad] = F2[bad][:, :1]                                  # degenerate: the indices stay, no ray meets it
    r = np.linalg.norm(V[F[bad]].mean(axis=1) - np.asarray(pivot, float), axis=1) if len(bad) else np.zeros(0)
    rec = {"candidates": int(len(idx)), "points": int(len(pts)), "removed": int(len(bad)),
           "removed_by_range_m": {f"{lo}-{hi}": int(((r >= lo) & (r < hi)).sum()) for lo, hi in ((0, 6), (6, 15), (15, 40), (40, 80), (80, 10_000))},
           "max_cos": WALL_MAX_COS, "min_edge_m": WALL_MIN_EDGE_M, "support_share": WALL_SUPPORT_SHARE,
           "seconds": round(time.time() - t0, 1)}
    log.info("mesh: the wall gate - %d of %d steep large triangles held by no fused points left out of the scene (%s)",
             len(bad), len(idx), rec["removed_by_range_m"])
    return (mesh[0], F2) + tuple(mesh[2:]), rec


PREVIEW_HALF_WIDTH_M = 75.0          # the views from above of mesh_preview.png: +/- this, east and north


def mesh_preview(V: np.ndarray, F: np.ndarray, pivot: Sequence[float], out_png: PathLike, sphere: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                 radius_m: float = DEFAULT_RADIUS_M, scene=None, up=(0, 0, 1), north=(0, 1, 0), east=(1, 0, 0)) -> Path:
    """``mesh_preview.png``: two views from above - the vertices colored by height (left) and by range from the pivot
    (right), both linear, east to the right and north up, +/- ``PREVIEW_HALF_WIDTH_M`` - and under them the range
    panorama from the pivot (0.97.8, Christian 13 Nov 2026: "two subplots in the top looking down ... height linear
    on the left and range on the right.  The x and y limits should be +/- 50 meters")."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .raycast import Scene, panorama_range
    P = np.asarray(pivot, float)
    L = PREVIEW_HALF_WIDTH_M
    fig = plt.figure(figsize=(11, 10.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])
    ax_h, ax_r, ax_p = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    axes = [None, ax_p]
    if len(V):
        d = V - P
        e, n_, h = d @ np.asarray(east, float), d @ np.asarray(north, float), d @ np.asarray(up, float)
        box = (np.abs(e) <= L) & (np.abs(n_) <= L)
        idx = np.flatnonzero(box)
        if len(idx) > 300_000:
            idx = np.random.default_rng(0).choice(idx, size=300_000, replace=False)
        r = np.linalg.norm(d[idx], axis=1)
        ring = (np.hypot(e[idx], n_[idx]) > 3.0) & (np.hypot(e[idx], n_[idx]) < 10.0)
        h0 = float(np.median(h[idx][ring])) if ring.sum() > 50 else float(np.median(h[idx])) if len(idx) else 0.0
        hh = h[idx] - h0                                     # height above the ground 3 to 10 m from the mast
        lim = float(max(0.5, np.percentile(np.abs(hh), 98))) if len(idx) else 1.0
        order = np.argsort(hh)                               # the higher points drawn last
        sc = ax_h.scatter(e[idx][order], n_[idx][order], c=hh[order], s=0.3, cmap="turbo", vmin=-lim, vmax=lim, rasterized=True)
        plt.colorbar(sc, ax=ax_h, label="height above the ground near the rover (m)", shrink=0.85)
        sc = ax_r.scatter(e[idx], n_[idx], c=r, s=0.3, cmap="turbo", vmin=0, vmax=float(np.hypot(L, L)), rasterized=True)
        plt.colorbar(sc, ax=ax_r, label="range from the pivot (m)", shrink=0.85)
    for ax, title in ((ax_h, "height"), (ax_r, "range")):
        ax.plot(0, 0, "k+", ms=12)
        ax.set_aspect("equal")
        ax.set_xlim(-L, L)
        ax.set_ylim(-L, L)
        ax.set_xlabel("east of the pivot (m)")
        ax.set_ylabel("north of the pivot (m)")
        ax.set_title(f"from above: {title}" + (f" ({len(F)} triangles)" if title == "height" else ""))
    if scene is None:
        scene = Scene((V, F), sphere)
    pan = panorama_range(scene, P, width=1440, up=up, north=north, east=east)
    show = np.log10(np.clip(pan["range"], 0.5, 200))
    show = np.ma.masked_where(~np.isfinite(pan["range"]) | (pan["range"] <= 0), show)
    cmap = matplotlib.colormaps["turbo"].copy()
    cmap.set_bad("white")
    im = axes[1].imshow(show, cmap=cmap, aspect="auto", vmin=np.log10(0.5), vmax=np.log10(200))
    from .raycast import LABEL_PLANE
    if (pan["label"] == LABEL_PLANE).any():
        axes[1].contour((pan["label"] == LABEL_PLANE).astype(float), levels=[0.5], colors="k", linewidths=0.6)
    axes[1].set_title("range from the pivot (log10 m), equirect: mesh, ground plane (outlined), sky at infinity white; black = no data")
    axes[1].set_xticks([0, 360, 720, 1080, 1439])
    axes[1].set_xticklabels(["N", "E", "S", "W", "N"])
    axes[1].set_yticks([])
    plt.colorbar(im, ax=axes[1], label="log10 range (m)")
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return Path(out_png)
