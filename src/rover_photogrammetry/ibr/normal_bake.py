"""rover_photogrammetry.ibr.normal_bake - a normal map of the full 3D model's actual surface, in its own texture layout (1.1.0).

Christian, 30 Nov 2026: "The full-3d model should have a normal map of the actual mesh. this can extend into the sky."
(26 Nov: "the full 3D normal view should be an actual normal texture of the mesh".)

Until 1.0.9 the viewer's normal view of the full 3D model drew each triangle of the *simplified* model with its own
flat normal (a shader, no texture) and painted everything beyond 100 m black.  The simplified model has a few hundred
thousand triangles; the station's measured surface (``mesh.ply``, from the fused depth maps) has millions.  The
difference is the relief a scientist wants to see: the rock edges, the ripples, the bedding.

This module bakes that relief into a texture with the same texture coordinates as the model's color texture, the
classic high-to-low normal-map bake:

* every texel of the model's texture is put on its triangle of the simplified model (a ray cast in texture space:
  the texel's triangle and its barycentric coordinates), which gives its point ``P`` on the simplified surface;
* the measured surface's point nearest to ``P`` gives the normal (the measured triangle's vertex normals blended by
  the barycentric coordinates there, turned toward the viewer) - but only when that point is within
  ``max_offset_m + offset_per_m * range`` of ``P``: farther than that, the measured surface is not the surface the
  texel shows (a hole the fill closed, the far field beyond the measured mesh), and the simplified triangle's own
  normal is used;
* the sky: the texels no triangle covers inside the texture's disc are the sky (the full 3D texture holds the whole
  view from the pivot - the terrain to the skyline on the inner part of its disc, the sky to the zenith on the rest).
  A sky texel gets the normal of the sky dome there - the inward normal of a sphere about the pivot, i.e. the
  direction back toward the viewer - so the normal view shows a smooth, true-to-geometry gradient overhead in place
  of black.  The angle from straight down of each texel radius is read from the covered texels and carried on, at
  the same rate, to the zenith at the disc's rim.

Encoding (the panoramas' normal-map colors, :mod:`rover_photogrammetry.ibr.scales`): RGB = 255 (1 + [east, north, up]) / 2, an 8-bit
PNG (lossless: a JPEG's blocks would show as facets in the lighting).  Written as ``<stem>_normalmap.png`` beside
the model's ``<stem>.jpg``; :func:`rover_photogrammetry.ibr.station_mesh.skin_files` lists it under the view key ``normal``, so the
viewer wears it as the normal view's skin on the terrain (the rover keeps its per-triangle normals).

Cost: one ray per texel in texture space and one nearest-point query per covered texel (Open3D Embree); at the default
half resolution of a 16k texture (8192 px, the 20 Nov rule "normal and range maps at half the terrain resolution")
that is 67 M rays in chunks of 4 M - about a minute.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

log = logging.getLogger(__name__)
PathLike = Union[str, Path]

NORMAL_TAG = "normalmap"            # <stem>_normalmap.png
NORMAL_VIEW_KEY = "normal"          # the view key in panos.json (shown as "normal map")
BAKE_SCALE = 0.5                    # the normal map at half the color texture's size (20 Nov 2026 rule)
MAX_OFFSET_M = 0.05                 # the measured surface counts within this of the simplified one ...
OFFSET_PER_M = 0.01                 # ... plus this per meter of range from the pivot
CHUNK = 4_000_000


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def uv_raster(uv: np.ndarray, F: np.ndarray, size: int, chunk: int = CHUNK) -> Tuple[np.ndarray, np.ndarray]:
    """(triangle per texel (size, size) int32, -1 where none; barycentric (size, size, 2) float32 - the weights of the
    triangle's second and third corners) of the triangles ``F`` laid out at texture coordinates ``uv`` (n, 2; 0..1,
    v down from the top, as the station mesh parts and glTF have them)."""
    import open3d as o3d
    S = int(size)
    Vuv = np.zeros((len(uv), 3), np.float32)
    Vuv[:, 0] = np.asarray(uv[:, 0], np.float32) * S
    Vuv[:, 1] = np.asarray(uv[:, 1], np.float32) * S
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(Vuv), o3d.core.Tensor(np.asarray(F, np.uint32)))
    tri = np.full(S * S, -1, np.int32)
    bary = np.zeros((S * S, 2), np.float32)
    for i0 in range(0, S * S, chunk):
        idx = np.arange(i0, min(S * S, i0 + chunk))
        rays = np.zeros((len(idx), 6), np.float32)
        rays[:, 0] = idx % S + 0.5
        rays[:, 1] = idx // S + 0.5
        rays[:, 2] = 1.0
        rays[:, 5] = -1.0
        ans = sc.cast_rays(o3d.core.Tensor(rays))
        hit = np.isfinite(ans["t_hit"].numpy())
        tri[idx[hit]] = ans["primitive_ids"].numpy()[hit].astype(np.int32)
        bary[idx[hit]] = ans["primitive_uvs"].numpy()[hit]
    return tri.reshape(S, S), bary.reshape(S, S, 2)


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals (the winding's side)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])          # length = 2 x area: area-weighted
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    n = np.linalg.norm(vn, axis=1, keepdims=True)
    return np.where(n > 0, vn / np.maximum(n, 1e-30), np.array([0.0, 1.0, 0.0]))


def _toward(n: np.ndarray, P: np.ndarray, eye: np.ndarray) -> np.ndarray:
    """``n`` turned to the side of ``eye`` (the side the viewer sees)."""
    flip = ((eye - P) * n).sum(1) < 0
    n = n.copy()
    n[flip] *= -1
    return n


def theta_of_rho(rho: np.ndarray, theta: np.ndarray, rim_px: float, nbins: int = 256):
    """A monotonic map texel radius -> angle from straight down, from the covered texels (``rho`` px, ``theta`` rad),
    carried on beyond the outermost covered radius at its last rate up to pi (the zenith) at ``rim_px``: returns a
    function of rho."""
    rho = np.asarray(rho, float)
    theta = np.asarray(theta, float)
    if len(rho) < 16:
        return lambda r: np.clip(np.asarray(r, float) / rim_px, 0, 1) * np.pi
    edges = np.linspace(0, float(rho.max()) + 1e-6, nbins + 1)
    b = np.clip(np.digitize(rho, edges) - 1, 0, nbins - 1)
    cnt = np.bincount(b, minlength=nbins)
    med = np.full(nbins, np.nan)
    for k in np.flatnonzero(cnt >= 4):
        med[k] = np.median(theta[b == k])
    ok = np.isfinite(med)
    rc = (0.5 * (edges[:-1] + edges[1:]))[ok]
    tc = np.maximum.accumulate(med[ok]) if ok.any() else np.zeros(0)
    if len(rc) < 2:
        return lambda r: np.clip(np.asarray(r, float) / rim_px, 0, 1) * np.pi
    r_out, t_out = float(rc[-1]), float(tc[-1])

    def f(r):
        r = np.asarray(r, float)
        inside = np.interp(r, rc, tc)
        if rim_px > r_out:
            beyond = t_out + (np.pi - t_out) * np.clip((r - r_out) / (rim_px - r_out), 0, 1)
        else:
            beyond = np.full_like(r, t_out)
        return np.where(r <= r_out, inside, beyond)
    return f


def encode(n_enu: np.ndarray) -> np.ndarray:
    """Unit [east, north, up] -> uint8 RGB = 255 (1 + n) / 2."""
    return np.clip(np.rint(127.5 * (1.0 + np.asarray(n_enu, float))), 0, 255).astype(np.uint8)


def bake(V: np.ndarray, F: np.ndarray, uv: np.ndarray, size: int, hi: Optional[Tuple[np.ndarray, np.ndarray]] = None,
         eye: Sequence[float] = (0.0, 0.0, 0.0), max_offset_m: float = MAX_OFFSET_M, offset_per_m: float = OFFSET_PER_M,
         chunk: int = CHUNK) -> Dict[str, Any]:
    """The normal map of a textured mesh (V, F, uv) in the viewer's frame (x east, y up, z south; the pivot at the
    origin) at ``size`` px: {"rgb" (size, size, 3) uint8, "kind" (size, size) uint8 - 0 nothing, 1 measured surface,
    2 the simplified triangle's own normal, 3 sky, "record"}.  ``hi``: the measured surface (V, F) in the same frame."""
    S = int(size)
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    eye = np.asarray(eye, float)
    tri, bary = uv_raster(uv, F, S, chunk)
    cov = tri >= 0
    ti = tri[cov]
    w1, w2 = bary[cov, 0].astype(float), bary[cov, 1].astype(float)
    a, b, c = V[F[ti, 0]], V[F[ti, 1]], V[F[ti, 2]]
    P = (1 - w1 - w2)[:, None] * a + w1[:, None] * b + w2[:, None] * c
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    N = _toward(fn[ti], P, eye)
    kind = np.zeros((S, S), np.uint8)
    kc = np.full(len(P), 2, np.uint8)
    rec: Dict[str, Any] = {"size": S, "covered_texels": int(cov.sum())}
    if hi is not None and len(hi[1]):
        import open3d as o3d
        Vh = np.asarray(hi[0], float)
        Fh = np.asarray(hi[1], np.int64)
        vn = vertex_normals(Vh, Fh)
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.core.Tensor(Vh.astype(np.float32)), o3d.core.Tensor(Fh.astype(np.uint32)))
        rng = np.linalg.norm(P - eye, axis=1)
        tol = max_offset_m + offset_per_m * rng
        used = 0
        for i0 in range(0, len(P), chunk):
            sl = slice(i0, min(len(P), i0 + chunk))
            ans = sc.compute_closest_points(o3d.core.Tensor(P[sl].astype(np.float32)))
            Q = ans["points"].numpy().astype(float)
            pid = ans["primitive_ids"].numpy().astype(np.int64)
            uvw = ans["primitive_uvs"].numpy().astype(float)
            near = np.linalg.norm(Q - P[sl], axis=1) <= tol[sl]
            if not near.any():
                continue
            f3 = Fh[pid[near]]
            u1, u2 = uvw[near, 0], uvw[near, 1]
            nh = (1 - u1 - u2)[:, None] * vn[f3[:, 0]] + u1[:, None] * vn[f3[:, 1]] + u2[:, None] * vn[f3[:, 2]]
            nh /= np.maximum(np.linalg.norm(nh, axis=1, keepdims=True), 1e-30)
            j = np.arange(sl.start, sl.stop)[near]
            N[j] = _toward(nh, Q[near], eye)
            kc[j] = 1
            used += int(near.sum())
        rec["measured_texels"] = used
        rec["measured_share"] = round(used / max(len(P), 1), 4)
    kind[cov] = kc
    # the sky: the texels inside the disc no triangle covers - the dome's inward normal
    rr, cc = np.nonzero(~cov)
    cen = S / 2.0
    rho_all = np.hypot(np.arange(S)[None, :] + 0.5 - cen, cen - (np.arange(S)[:, None] + 0.5))
    D = P - eye
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
    th_cov = np.arccos(np.clip(-D[:, 1], -1, 1))                  # angle from straight down (viewer frame: y up)
    th_of = theta_of_rho(rho_all[cov], th_cov, rim_px=cen)
    sky = rho_all[rr, cc] <= cen
    rr, cc = rr[sky], cc[sky]
    th = th_of(rho_all[rr, cc])
    dx, dy = cc + 0.5 - cen, cen - (rr + 0.5)
    ph = np.arctan2(dx, dy)                                       # azimuth from north, east positive (north up, east right)
    s = np.sin(th)
    d_enu = np.stack([s * np.sin(ph), s * np.cos(ph), -np.cos(th)], axis=1)
    rgb = np.zeros((S, S, 3), np.uint8)
    n_enu = np.stack([N[:, 0], -N[:, 2], N[:, 1]], axis=1)       # viewer (x east, y up, z south) -> ENU
    rgb[cov] = encode(n_enu)
    rgb[rr, cc] = encode(-d_enu)
    kind[rr, cc] = 3
    rec["sky_texels"] = int(len(rr))
    return {"rgb": rgb, "kind": kind, "record": rec}


# ------------------------------------------------------------------------------------------- files
def _find_up(folder: Path, name: str, levels: int = 3) -> Optional[Path]:
    d = folder
    for _ in range(levels + 1):
        if (d / name).is_file():
            return d / name
        d = d.parent
    return None


def measured_surface(folder: PathLike, station: Optional[Dict[str, Any]] = None) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The station's measured surface (``mesh.ply`` of the station folder or a parent, without the rover model's
    triangles) in the viewer's frame, or None."""
    from .mesh import read_mesh
    from .station_mesh import page_frame
    d = Path(folder)
    f = _find_up(d, "mesh.ply")
    sj = _find_up(d, "station.json")
    if f is None or (station is None and sj is None):
        return None
    st = station or json.loads(sj.read_text(encoding="utf-8"))
    V, F = read_mesh(f)
    F = np.asarray(F, np.int64)
    rep = _find_up(d, "mesh_report.json")
    if rep is not None:
        try:
            rt = json.loads(rep.read_text(encoding="utf-8")).get("rover_triangles")
            if rt and int(rt[1]) > int(rt[0]):
                keep = np.ones(len(F), bool)
                keep[int(rt[0]):int(rt[1])] = False
                F = F[keep]
        except (OSError, ValueError, TypeError):
            pass
    X = page_frame(np.asarray(V, float), st["pivot_block_m"], st["east_block"], st["up_block"], st["north_block"])
    return X.astype(float), F


def bake_folder(folder: PathLike, scale: float = BAKE_SCALE, overwrite: bool = False) -> Dict[str, str]:
    """``<stem>_normalmap.png`` for every full 3D terrain part (``*station_scape_terrain.npz`` with its ``.jpg``) in
    ``folder``; {view key: file name} of what is there afterwards.  A part whose normal map is newer than the part is
    kept unless ``overwrite``."""
    import cv2
    from .station_mesh import PART
    d = Path(folder)
    out: Dict[str, str] = {}
    hi = None
    for npz in sorted(d.glob("*" + PART["scape"] + ".npz")):
        stem = npz.name[:-4]
        jpg = d / (stem + ".jpg")
        png = d / f"{stem}_{NORMAL_TAG}.png"
        if png.is_file() and not overwrite and png.stat().st_mtime >= npz.stat().st_mtime:
            out[NORMAL_VIEW_KEY] = png.name
            continue
        z = np.load(npz)
        if "uv" not in z or not jpg.is_file():
            continue
        img = cv2.imread(str(jpg), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        size = max(256, int(round(img.shape[1] * float(scale))))
        if hi is None:
            try:
                hi = measured_surface(d) or (np.zeros((0, 3)), np.zeros((0, 3), np.int64))
            except Exception as e:                               # noqa: BLE001 - the simplified normals alone
                log.warning("normal map: no measured surface (%s) - the simplified triangles' normals alone", e)
                hi = (np.zeros((0, 3)), np.zeros((0, 3), np.int64))
        res = bake(z["V"], z["F"], z["uv"], size, hi=hi if len(hi[1]) else None)
        cv2.imwrite(str(png), np.ascontiguousarray(res["rgb"][..., ::-1]))
        (d / f"{stem}_{NORMAL_TAG}.json").write_text(json.dumps(dict(res["record"], encoding="RGB = 255 (1 + [east, north, up]) / 2",
                                                                       source=npz.name), indent=1), encoding="utf-8")
        log.info("normal map: %s (%d px; %.0f %% of the texels from the measured surface, %d sky texels)", png.name, size,
                 100 * res["record"].get("measured_share", 0.0), res["record"]["sky_texels"])
        out[NORMAL_VIEW_KEY] = png.name
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m rover_photogrammetry.ibr.normal_bake", description="Bake the full 3D model's normal map "
                                 "(the measured surface, the sky dome beyond) into its texture layout.")
    ap.add_argument("folders", nargs="+", help="station product folders holding *station_scape_terrain.npz")
    ap.add_argument("--scale", type=float, default=BAKE_SCALE, help="normal map size / color texture size (0.5)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for f in a.folders:
        print(f, bake_folder(f, a.scale, a.overwrite))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
