"""
The crop loop (7 Dec 2026; Christian, 6 Dec: "A loop of minutes. Re-render one crop of one station ... so a fix is seen
the same day rather than after the heavy pass").

Stage 1 (this file): a station's existing full-3D model (``<label>_station_scape_terrain.npz`` + its texture, and the
shell) seen from the pivot, in seconds, without the heavy pass.  Every pixel carries the face it shows, the part
(terrain / shell), whether the face is textured from the disc or from a cell, its distance and the texel it reads, so a
crop answers "which triangles draw this, and from where do they take their color".  ``patch`` hooks change the model
(drop faces, recolor cells, move vertices) before the render, so a candidate fix is seen at once.

Stage 2 (next): the panorama crop re-rendered from the station's depth maps and frames (``rpp.ibr.ods`` rays on a
window), for the panorama-side artifacts.

Coordinates: the model files are meters about the pivot, x east, y up, z south.  Views are (az, el) in degrees, az from
north through east.

    python scripts/dev/crop_loop/crop_loop.py <station_dir> --view equirect --az 0 360 --el -60 10 --dpp 0.1 --out x.png
    python scripts/dev/crop_loop/crop_loop.py <station_dir> --view persp --az 45 --el -20 --hfov 60 --size 1600 900
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

GUTTER_PX = 4          # rpp.ibr.station_mesh.GUTTER_PX (the disc's radius is size/2 - GUTTER_PX - 2 + GUTTER_PX)


def _img(path: Path) -> np.ndarray:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    return np.asarray(Image.open(path))


def load_scape(station_dir, label: Optional[str] = None, texture: bool = True, normalmap: bool = False) -> Dict[str, Any]:
    """The full-3D model of a station folder: {"V", "F", "uv" (terrain), "shell": {"V", "F", "uv"}, "tex" (S, S, 3)
    uint8, "normalmap" (optional), "record", "disc_radius_uv", "in_disc" (per terrain face)}."""
    d = Path(station_dir)
    label = label or d.name
    z = np.load(d / f"{label}_station_scape_terrain.npz")
    rec = json.loads((d / f"{label}_station_scape_terrain.json").read_text(encoding="utf-8"))
    m: Dict[str, Any] = {"V": z["V"].astype(np.float64), "F": z["F"].astype(np.int64), "uv": z["uv"].astype(np.float64),
                         "record": rec, "label": label}
    if "shell_V" in z.files:
        m["shell"] = {"V": z["shell_V"].astype(np.float64), "F": z["shell_F"].astype(np.int64), "uv": z["shell_uv"].astype(np.float64)}
    size = int(rec.get("texture_px", 8192))
    rpx = size / 2.0 - GUTTER_PX - 2
    m["size"] = size
    m["disc_radius_uv"] = (rpx + GUTTER_PX) / size
    fuv = m["uv"][m["F"]].mean(1)
    m["in_disc"] = np.hypot(fuv[:, 0] - 0.5, fuv[:, 1] - 0.5) <= m["disc_radius_uv"]
    if texture:
        m["tex"] = _img(d / f"{label}_station_scape_terrain.jpg")
    if normalmap and (d / f"{label}_station_scape_terrain_normalmap.png").is_file():
        m["normalmap"] = _img(d / f"{label}_station_scape_terrain_normalmap.png")
    return m


def directions(V: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(az deg from north through east, el deg, range m) of points in (x east, y up, z south)."""
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    h = np.hypot(x, z)
    return np.degrees(np.arctan2(x, -z)) % 360.0, np.degrees(np.arctan2(y, h)), np.sqrt(h * h + y * y)


class View:
    """A pixel grid: ``equirect`` (az0..az1, el0..el1, dpp degrees per pixel) or ``persp`` (az, el, hfov, w, h)."""

    def __init__(self, kind: str = "equirect", az=(0.0, 360.0), el=(-60.0, 10.0), dpp: float = 0.1,
                 hfov: float = 60.0, size=(1600, 900)):
        self.kind = kind
        if kind == "equirect":
            self.az0, self.az1 = float(az[0]), float(az[1])
            self.el0, self.el1 = float(el[0]), float(el[1])
            self.dpp = float(dpp)
            self.w = int(round((self.az1 - self.az0) / dpp))
            self.h = int(round((self.el1 - self.el0) / dpp))
        else:
            self.az, self.el = float(az if np.isscalar(az) else az[0]), float(el if np.isscalar(el) else el[0])
            self.w, self.h = int(size[0]), int(size[1])
            self.f = 0.5 * self.w / np.tan(np.radians(hfov) / 2.0)
            a, e = np.radians(self.az), np.radians(self.el)
            fwd = np.array([np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
            right = np.array([np.cos(a), 0.0, np.sin(a)])
            up = np.cross(right, fwd)
            self.R = np.stack([right, -up, fwd])            # camera x right, y down, z forward

    def project(self, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(pixel xy (n, 2) float, depth (n,), ok (n,))."""
        if self.kind == "equirect":
            az, el, r = directions(V)
            az = (az - self.az0) % 360.0
            xy = np.stack([az / self.dpp, (self.el1 - el) / self.dpp], 1)
            return xy, r, np.isfinite(r)
        c = V @ self.R.T
        ok = c[:, 2] > 0.05
        z = np.where(ok, c[:, 2], 1.0)
        xy = np.stack([self.f * c[:, 0] / z + self.w / 2.0, self.f * c[:, 1] / z + self.h / 2.0], 1)
        return xy, np.linalg.norm(V, axis=1), ok


def raster(view: View, V: np.ndarray, F: np.ndarray, id_offset: int = 0, out=None) -> Dict[str, np.ndarray]:
    """Face ids (``id_offset`` + index, -1 none) and depth per pixel, nearest face first (painter's order by the face's
    mean range, per pixel the last written = the nearest)."""
    import cv2
    xy, dep, ok = view.project(V)
    w, h = view.w, view.h
    if out is None:
        out = {"face": np.full((h, w), -1, np.int32), "depth": np.full((h, w), np.inf, np.float32)}
    P = xy[F]
    fdep = dep[F].mean(1)
    good = ok[F].all(1)
    if view.kind == "equirect":                             # faces across the 360 seam: drawn twice, shifted
        span = P[:, :, 0].max(1) - P[:, :, 0].min(1)
        seam = span > (180.0 / view.dpp)
        Pw = P.copy()
        Pw[seam] = np.where(P[seam][:, :, 0:1] < 180.0 / view.dpp, P[seam] + [360.0 / view.dpp, 0], P[seam])
        P = Pw
    inb = good & (P[:, :, 0].max(1) >= 0) & (P[:, :, 0].min(1) < w) & (P[:, :, 1].max(1) >= 0) & (P[:, :, 1].min(1) < h)
    idx = np.flatnonzero(inb)
    idx = idx[np.argsort(-fdep[idx])]                       # far first
    fb = np.full((h, w), -1, np.int32)
    S = 4
    Pi = np.round(P * (1 << S)).astype(np.int32)
    for i in idx:
        cv2.fillPoly(fb, [Pi[i]], int(i), lineType=cv2.LINE_8, shift=S)
        if view.kind == "equirect" and P[i, :, 0].max() >= w:
            cv2.fillPoly(fb, [Pi[i] - [int((360.0 / view.dpp) * (1 << S)), 0]], int(i), shift=S)
    m = fb >= 0
    d = np.full((h, w), np.inf, np.float32)
    d[m] = fdep[fb[m]]
    near = m & (d < out["depth"])
    out["face"][near] = fb[near] + id_offset
    out["depth"][near] = d[near]
    return out


def barycentric(view: View, V: np.ndarray, F: np.ndarray, face: np.ndarray) -> np.ndarray:
    """Barycentric weights (h, w, 3) of each pixel's center in its face's projected triangle (clipped)."""
    xy, _, _ = view.project(V)
    h, w = face.shape
    yy, xx = np.mgrid[0:h, 0:w]
    px, py = xx + 0.5, yy + 0.5
    W = np.zeros((h, w, 3))
    m = face >= 0
    p = xy[F[face[m]]]
    if view.kind == "equirect":
        p = p.copy()
        ref = px[m][:, None]
        p[:, :, 0] += np.round((ref - p[:, :, 0]) / (360.0 / view.dpp)) * (360.0 / view.dpp)
    x, y = px[m], py[m]
    d = (p[:, 1, 1] - p[:, 2, 1]) * (p[:, 0, 0] - p[:, 2, 0]) + (p[:, 2, 0] - p[:, 1, 0]) * (p[:, 0, 1] - p[:, 2, 1])
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    w0 = ((p[:, 1, 1] - p[:, 2, 1]) * (x - p[:, 2, 0]) + (p[:, 2, 0] - p[:, 1, 0]) * (y - p[:, 2, 1])) / d
    w1 = ((p[:, 2, 1] - p[:, 0, 1]) * (x - p[:, 2, 0]) + (p[:, 0, 0] - p[:, 2, 0]) * (y - p[:, 2, 1])) / d
    b = np.clip(np.stack([w0, w1, 1 - w0 - w1], 1), 0, 1)
    W[m] = b / np.maximum(b.sum(1), 1e-9)[:, None]
    return W


def render(model: Dict[str, Any], view: View, parts: Sequence[str] = ("terrain", "shell"),
           patch: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None) -> Dict[str, Any]:
    """The model seen in ``view``: {"rgb" (h, w, 3) uint8, "face" (terrain face index or -1), "shell_face", "part"
    (0 none, 1 terrain, 2 shell), "depth", "in_disc" (bool per pixel; terrain only), "uvpx" (h, w, 2) texel read,
    "normal" (h, w, 3) the face's geometric normal (up-facing), "model"}.  ``patch(model) -> model`` runs first."""
    if patch is not None:
        model = patch(dict(model))
    out = None
    nt = len(model["F"])
    if "terrain" in parts:
        out = raster(view, model["V"], model["F"], 0, out)
    if "shell" in parts and model.get("shell") is not None:
        out = raster(view, model["shell"]["V"], model["shell"]["F"], nt, out)
    face = out["face"]
    h, w = face.shape
    part = np.where(face < 0, 0, np.where(face < nt, 1, 2)).astype(np.uint8)
    size = model["size"]
    uvpx = np.full((h, w, 2), np.nan)
    rgb = np.zeros((h, w, 3), np.uint8)
    nrm = np.zeros((h, w, 3))
    for k, (VV, FF, UV, off) in enumerate([(model["V"], model["F"], model["uv"], 0)] +
                                          ([(model["shell"]["V"], model["shell"]["F"], model["shell"]["uv"], nt)] if model.get("shell") else [])):
        m = part == (k + 1)
        if not m.any():
            continue
        fl = np.where(m, face - off, -1)
        B = barycentric(view, VV, FF, fl)
        fi = fl[m]
        u = np.einsum("nk,nkj->nj", B[m], UV[FF[fi]]) * size
        uvpx[m] = u
        if "tex" in model:
            x = np.clip(u[:, 0].astype(int), 0, size - 1)
            y = np.clip(u[:, 1].astype(int), 0, size - 1)
            rgb[m] = model["tex"][y, x, :3]
        t = VV[FF[fi]]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        n *= np.where(n[:, 1:2] < 0, -1.0, 1.0)
        nrm[m] = n
    in_disc = np.zeros((h, w), bool)
    mt = part == 1
    in_disc[mt] = model["in_disc"][face[mt]]
    return {"rgb": rgb, "face": np.where(part == 1, face, -1), "shell_face": np.where(part == 2, face - nt, -1),
            "part": part, "depth": out["depth"], "in_disc": in_disc, "uvpx": uvpx, "normal": nrm, "model": model}


def normalmap_view(model: Dict[str, Any], r: Dict[str, Any]) -> np.ndarray:
    """What the viewer's normal skin shows at each pixel: the normal-map texture read at the pixel's uv (half size)."""
    nm = model.get("normalmap")
    if nm is None:
        return np.zeros_like(r["rgb"])
    s = nm.shape[0] / model["size"]
    u = r["uvpx"] * s
    ok = np.isfinite(u[..., 0])
    out = np.zeros(r["rgb"].shape, np.uint8)
    x = np.clip(np.nan_to_num(u[..., 0]).astype(int), 0, nm.shape[1] - 1)
    y = np.clip(np.nan_to_num(u[..., 1]).astype(int), 0, nm.shape[0] - 1)
    out[ok] = nm[y[ok], x[ok], :3]
    return out


def moved(eye) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """A ``patch`` for :func:`render`: the model seen from ``eye`` (x east, y up, z south about the pivot, m)."""
    e = np.asarray(eye, float)

    def p(mm):
        mm["V"] = mm["V"] - e
        if mm.get("shell"):
            mm["shell"] = dict(mm["shell"], V=mm["shell"]["V"] - e)
        return mm
    return p


def load_glb(path) -> Tuple[Dict[str, Dict[str, np.ndarray]], list, Dict[str, Any]]:
    """The viewer's file (``<label>_station_scape.glb``): {mesh name: {V, uv, F}}, its images, its json."""
    import io
    import struct
    from PIL import Image
    b = Path(path).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + n])
    off = 20 + n
    ln = struct.unpack("<I", b[off:off + 4])[0]
    bin_ = b[off + 8:off + 8 + ln]

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        o = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a["componentType"]]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        x = np.frombuffer(bin_, dt, a["count"] * k, o)
        return x.reshape(a["count"], k) if k > 1 else x
    out = {}
    for me in j["meshes"]:
        pr = me["primitives"][0]
        out[me["name"]] = {"V": acc(pr["attributes"]["POSITION"]).astype(np.float64),
                           "uv": acc(pr["attributes"]["TEXCOORD_0"]).astype(np.float64),
                           "F": acc(pr["indices"]).reshape(-1, 3).astype(np.int64)}
    imgs = []
    for im in j.get("images", []):
        bv = j["bufferViews"][im["bufferView"]]
        o = bv.get("byteOffset", 0)
        imgs.append(np.asarray(Image.open(io.BytesIO(bin_[o:o + bv["byteLength"]])).convert("RGB")))
    return out, imgs, j


def model_from_glb(path, disc_radius_uv: Optional[float] = None) -> Dict[str, Any]:
    """A :func:`render` model from the viewer's file: its terrain on img0 (the disc), its horizon as the shell."""
    meshes, imgs, _ = load_glb(path)
    t, h = meshes["terrain"], meshes.get("horizon")
    tex = imgs[0]
    size = tex.shape[0]
    r = disc_radius_uv if disc_radius_uv is not None else (size / 2 - 2) / size
    fuv = t["uv"][t["F"]].mean(1)
    return {"V": t["V"], "F": t["F"], "uv": t["uv"], "tex": tex, "size": size, "disc_radius_uv": r,
            "in_disc": np.hypot(fuv[:, 0] - 0.5, fuv[:, 1] - 0.5) <= r, "record": {}, "label": Path(path).stem,
            "shell": ({"V": h["V"], "F": h["F"], "uv": h["uv"]} if h is not None else None)}


def hole_pixels(model: Dict[str, Any], eyes=((0, 0, 0), (0.3, 0, 0.3), (0, 0, 0.6), (-0.5, 0, 0.2)),
                dpp: float = 0.08, el=(-60.0, -3.0)) -> Dict[str, Any]:
    """z110 frozen case metric: the background seen through the terrain from each ``eye`` (deg^2 and pixels of an
    equirect band, ``dpp`` deg per pixel, elevations ``el``) - what the viewer shows black."""
    view = View("equirect", (0.0, 360.0), el, dpp)
    out = []
    for e in eyes:
        r = render(model, view, patch=moved(e))
        hole = r["part"] == 0
        rows = np.arange(hole.shape[0])
        elr = np.radians(el[1] - (rows + 0.5) * dpp)
        sa = (np.cos(elr)[:, None] * hole).sum() * dpp * dpp
        out.append({"eye": list(map(float, e)), "px": int(hole.sum()), "deg2": round(float(sa), 3)})
    return {"eyes": out, "deg2_max": max(o["deg2"] for o in out)}


def boundary_loops(V: np.ndarray, F: np.ndarray, weld_m: float = 1e-4) -> list:
    """The sheet's open rims (edges of one triangle, vertices welded): per loop its edges, length (m), span (m) and
    horizontal range (m) from the pivot."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    q = np.round(np.asarray(V, float) / weld_m).astype(np.int64)
    _, idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    Vw, Fw = np.asarray(V, float)[idx], inv.ravel()[F]
    E = np.sort(np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), 1)
    u, c = np.unique(E, axis=0, return_counts=True)
    b = u[c == 1]
    if not len(b):
        return []
    n = len(Vw)
    _, lab = connected_components(coo_matrix((np.ones(len(b)), (b[:, 0], b[:, 1])), shape=(n, n)), directed=False)
    el = np.linalg.norm(Vw[b[:, 0]] - Vw[b[:, 1]], axis=1)
    comp = lab[b[:, 0]]
    out = []
    for ci in np.unique(comp):
        m_ = comp == ci
        P = Vw[np.unique(b[m_])]
        rh = np.hypot(P[:, 0], P[:, 2])
        out.append({"edges": int(m_.sum()), "length_m": float(el[m_].sum()), "span_m": float(np.linalg.norm(P.max(0) - P.min(0))),
                    "rh_min_m": float(rh.min()), "rh_max_m": float(rh.max())})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("station_dir")
    ap.add_argument("--label")
    ap.add_argument("--view", default="equirect", choices=["equirect", "persp"])
    ap.add_argument("--az", type=float, nargs="+", default=[0.0, 360.0])
    ap.add_argument("--el", type=float, nargs="+", default=[-60.0, 10.0])
    ap.add_argument("--dpp", type=float, default=0.1)
    ap.add_argument("--hfov", type=float, default=60.0)
    ap.add_argument("--size", type=int, nargs=2, default=[1600, 900])
    ap.add_argument("--out", default="crop.png")
    a = ap.parse_args(argv)
    m = load_scape(a.station_dir, a.label)
    v = View(a.view, a.az, a.el, a.dpp, a.hfov, a.size) if a.view == "equirect" else View("persp", a.az[0], a.el[0], hfov=a.hfov, size=a.size)
    r = render(m, v)
    from PIL import Image
    Image.fromarray(r["rgb"]).save(a.out)
    print(json.dumps({"pixels": int((r["part"] > 0).sum()), "terrain_px": int((r["part"] == 1).sum()),
                      "cell_px": int(((r["part"] == 1) & ~r["in_disc"]).sum()), "shell_px": int((r["part"] == 2).sum())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
