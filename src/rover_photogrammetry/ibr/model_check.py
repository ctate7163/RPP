"""1.0.7: a check of a station's full 3D model against its finished panorama, and of how it holds up off the pivot.

Christian, 24 Nov 2026: "While building continuously test for quality and consistency in the ods and full 3d outputs."

The model's terrain and shell are drawn as the viewer draws them (the shell behind, the terrain over it, fading out
over ``fade_m``) by casting rays - no graphics card:

* **from the pivot** (:func:`compare_with_panorama`): the picture against the panorama's left eye, direction for
  direction - the mean and the 95th percentile of the color difference (8-bit levels) and the share of pixels more
  than ``BAD_LEVELS`` off, for the near terrain, the shell and the sky; and the two skylines against each other;
* **off the pivot** (:func:`off_pivot`): from eyes above and beside it, the share of directions that meet nothing
  (holes) and the share that meet a triangle seen almost edge on across a depth step (a curtain).

``python -m rover_photogrammetry.ibr.model_check FOLDER [PREFIX]`` writes ``<prefix>_model_check.json`` (and with ``--images`` the
pictures side by side) into the station's terrain-only folder; :func:`check_folder` is what the station run calls.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

PathLike = Union[str, Path]
log = logging.getLogger("rover_photogrammetry.ibr")

BAD_LEVELS = 24.0               # a pixel this far from the panorama (mean over the channels, 8-bit levels) is "off"
EL_RANGE = (-35.0, 35.0)
TERRAIN_SMOOTH_DEG = 1.0
WIDTH = 4096
CURTAIN_COS = 0.035             # a triangle seen at under 2 deg from its plane ...
CURTAIN_NEAR_M = 150.0          # ... within this distance: a curtain's pixel
OFF_EYES = ((0.0, 1.0, 0.0), (0.0, 0.5, 0.0), (0.5, 0.3, 0.0), (0.0, 0.3, 0.5))    # x east, y up, z south (m) - until 1.0.8
# 1.0.9: the eyes the viewer allows (index.html HOLD_SIDE_M 2, HOLD_DOWN_M 1, HOLD_UP_M 0.10): the eyes 0.3 - 1 m UP of
# 1.0.7 - 1.0.8 saw over every crest, where no viewer can stand, and gave most of the "curtains off the pivot" flags
VIEW_EYES = ((2.0, 0.1, 0.0), (-2.0, 0.1, 0.0), (0.0, 0.1, 2.0), (0.0, 0.1, -2.0), (1.41, 0.1, 1.41), (-1.41, 0.1, -1.41),
             (0.0, -1.0, 0.0), (1.41, -1.0, -1.41))
VIEW_EL_RANGE = (-80.0, 60.0)   # ... the whole view but the nadir (the rover) and the zenith (no surface)
DRIVE_SPOTS = ((6.0, 0.0), (0.0, 6.0), (-6.0, 0.0), (0.0, -6.0))   # the drive (sixth mode): the mast at these (x, z) over the ground
DRIVE_LIMITS = {"holes": 0.01, "curtains": 0.01}
LIMITS = {"shell_mean": 4.0, "shell_bad": 0.02, "terrain_mean": 6.0, "holes": 0.002, "curtains": 0.004, "wrong_deg2": 5.0,
          "rover_m": 3.0}
LOCAL_LEVELS = 40.0


def rover_offset_m(folder: PathLike) -> Optional[float]:
    """The level distance (m) of the rover model's middle from the pivot, as the full 3D file puts it (the rover part of
    ``with_rover``); about 0.7 m at a sound station.  None without one."""
    from .station_mesh import _part_files
    try:
        pf = _part_files(Path(folder) / "with_rover", "rover")
        if pf is None:
            return None
        with np.load(pf[0]) as z:
            V = z["V"].astype(np.float64)
    except Exception:                                            # noqa: BLE001
        return None
    c = (V.min(axis=0) + V.max(axis=0)) / 2.0
    return float(np.hypot(c[0], c[2]))


def load_parts(folder: PathLike, prefix: str, old_shell: bool = False) -> List[Dict[str, Any]]:
    """The terrain and the shell of ``folder``: [{"name", "V", "F", "uv", "tex" (BGR uint8)}].  The shell of
    :mod:`rover_photogrammetry.ibr.shell` when it is there (``old_shell``: the one on the terrain's texture, as until 1.0.6)."""
    import cv2
    d = Path(folder)
    p = f"{prefix + '_' if prefix else ''}"
    z = np.load(d / f"{p}station_scape_terrain.npz")
    tex = cv2.imread(str(d / f"{p}station_scape_terrain.jpg"), cv2.IMREAD_COLOR)
    tF = z["F"]
    if not old_shell:                                            # as the model is put together (1.0.7)
        from .station_mesh import terrain_faces
        tF, _ = terrain_faces(d, p, z["V"], tF)
    parts = [{"name": "terrain", "V": z["V"].astype(np.float32), "F": tF.astype(np.uint32), "uv": z["uv"].astype(np.float32), "tex": tex}]
    f = d / f"{p}station_scape_shell.npz"
    fd = d / f"{p}station_scape_disc.jpg"
    if f.is_file() and not old_shell:
        s = np.load(f)
        if "terrain_uv" in s.files and fd.is_file() and len(s["terrain_uv"]) == len(z["V"]):   # 1.0.9: on the disc
            disc = cv2.imread(str(fd), cv2.IMREAD_COLOR)
            parts[0].update(uv=s["terrain_uv"].astype(np.float32), tex=disc)
            from . import shell as _sh                            # 1.2.1: what the model shows - the far part of the one surface
            one = None
            if _sh.ONE_SURFACE:
                land, line, _ = _sh.land_only(d, p, parts[0]["V"], parts[0]["F"])
                one = _sh.far_part(parts[0]["V"], land, parts[0]["uv"], s, line)
            if one is not None:
                parts[0].update(zip(("V", "F", "uv"), _sh.sky_behind_ledges(parts[0]["V"], land, parts[0]["uv"], one, s, line)))
                parts.append({"name": "horizon", "V": one["V"], "F": one["F"], "uv": one["uv"], "tex": disc, "one_surface": one["record"]})
            else:
                parts.append({"name": "horizon", "V": s["V"].astype(np.float32), "F": s["F"].astype(np.uint32),
                              "uv": s["uv"].astype(np.float32), "tex": disc})
        else:
            parts.append({"name": "horizon", "V": s["V"].astype(np.float32), "F": s["F"].astype(np.uint32), "uv": s["uv"].astype(np.float32),
                          "tex": cv2.imread(str(d / f"{p}station_scape_shell.jpg"), cv2.IMREAD_COLOR)})
    elif "shell_V" in z:
        parts.append({"name": "horizon", "V": z["shell_V"].astype(np.float32), "F": z["shell_F"].astype(np.uint32),
                      "uv": z["shell_uv"].astype(np.float32), "tex": tex})
    return parts


def one_surface_of(folder: PathLike, prefix: str) -> Optional[Dict[str, Any]]:
    """The one-surface record of a station's full 3D model (``<prefix>_station_scape.json``: the join and its check,
    or the error that left the shell in), None without one."""
    d = Path(folder)
    p = prefix if prefix.endswith("_") or not prefix else prefix + "_"
    try:
        return json.loads((d / f"{p}station_scape.json").read_text(encoding="utf-8")).get("one_surface")
    except (OSError, ValueError):
        return None


class Caster:
    """One part ready for rays (open3d)."""

    def __init__(self, part: Dict[str, Any], bilinear: bool = False):
        import open3d as o3d
        self.o3d = o3d
        self.part = part
        self.bilinear = bool(bilinear)       # 3 Dec 2026: the frame renders read the texture between texels (sample_texture)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(part["V"], np.float32)),
                                 o3d.core.Tensor(np.ascontiguousarray(part["F"], np.uint32)))
        V, F = part["V"].astype(np.float64), part["F"]
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        self.normal = n / np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]
        tv = V[F]
        r = np.linalg.norm(tv, axis=2)
        self.depth_ratio = r.max(axis=1) / np.maximum(r.min(axis=1), 1e-6)

    def cast(self, o: np.ndarray, d: np.ndarray) -> Dict[str, np.ndarray]:
        rays = np.concatenate([np.broadcast_to(o, d.shape), d], axis=1).astype(np.float32)
        h = self.scene.cast_rays(self.o3d.core.Tensor(rays))
        t = h["t_hit"].numpy()
        hit = np.isfinite(t)
        prim = np.where(hit, h["primitive_ids"].numpy().astype(np.int64), 0)
        bc = h["primitive_uvs"].numpy()
        F, uv = self.part["F"], self.part["uv"]
        w0 = 1.0 - bc[:, 0] - bc[:, 1]
        tuv = uv[F[prim, 0]] * w0[:, None] + uv[F[prim, 1]] * bc[:, :1] + uv[F[prim, 2]] * bc[:, 1:2]
        col = sample_texture(self.part["tex"], tuv, self.bilinear)
        col[~hit] = 0
        cosv = np.abs((self.normal[prim] * d).sum(axis=1))
        return {"t": t, "hit": hit, "rgb": col, "cos": np.where(hit, cosv, 1.0), "ratio": np.where(hit, self.depth_ratio[prim], 1.0)}


def sample_texture(tex: np.ndarray, uv: np.ndarray, bilinear: bool = False, wrap_u: bool = True) -> np.ndarray:
    """Float colors (n, c) of ``tex`` at texture coordinates ``uv`` (n, 2): u across (wrapped when ``wrap_u``), v down.
    Nearest texel, or - ``bilinear`` (3 Dec 2026, the renders: "make the rendered images look as much like the
    originals as possible") - between the four nearest texel centers, leaving out black (unpainted) texels so a
    chart's gutter is not blended in; where all four are black, black."""
    th, tw = tex.shape[:2]
    u = np.asarray(uv[:, 0], np.float64)
    u = (u % 1.0) if wrap_u else u
    v = np.asarray(uv[:, 1], np.float64)
    if not bilinear:
        x = np.floor(u * tw).astype(np.int64)
        x = x % tw if wrap_u else np.clip(x, 0, tw - 1)
        y = np.clip(np.floor(v * th).astype(np.int64), 0, th - 1)
        return tex[y, x].astype(np.float32).reshape(len(u), -1)
    fx, fy = u * tw - 0.5, v * th - 0.5
    x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    ax, ay = (fx - x0).astype(np.float32), (fy - y0).astype(np.float32)
    out = np.zeros((len(u), tex.shape[2] if tex.ndim == 3 else 1), np.float32)
    wsum = np.zeros(len(u), np.float32)
    for dy, wy in ((0, 1.0 - ay), (1, ay)):
        yy = np.clip(y0 + dy, 0, th - 1)
        for dx, wx in ((0, 1.0 - ax), (1, ax)):
            xx = (x0 + dx) % tw if wrap_u else np.clip(x0 + dx, 0, tw - 1)
            c = tex[yy, xx].astype(np.float32).reshape(len(u), -1)
            w = (wy * wx) * (c.max(axis=1) > 0)
            out += c * w[:, None]
            wsum += w
    return np.where(wsum[:, None] > 0, out / np.maximum(wsum, 1e-12)[:, None], 0.0).astype(np.float32)


def directions(width: int, el_range: Tuple[float, float], azimuth0_deg: float = 0.0):
    ppd = width / 360.0
    h = int(round((el_range[1] - el_range[0]) * ppd))
    el = el_range[1] - (np.arange(h) + 0.5) / ppd
    az = azimuth0_deg + (np.arange(width) + 0.5) / ppd
    E, A = np.meshgrid(np.radians(el), np.radians(az), indexing="ij")
    d = np.stack([np.cos(E) * np.sin(A), np.sin(E), -np.cos(E) * np.cos(A)], axis=-1).reshape(-1, 3)
    return d, h, el


def draw(casters: Sequence[Caster], eye, width: int = WIDTH, el_range: Tuple[float, float] = EL_RANGE, azimuth0_deg: float = 0.0,
         fade_m: Tuple[float, float] = (18.0, 20.0)) -> Dict[str, np.ndarray]:
    """The model seen from ``eye`` (m about the pivot) as an equirectangular band: {"rgb" (h, w, 3) BGR float, "hit"
    (h, w) 0 nothing / 1 terrain / 2 shell, "t", "curtain" (h, w) bool, "alpha" the terrain's share}.  The terrain is drawn over the
    shell and fades out over ``fade_m``; of one surface (1.2.1) the nearer part is seen and nothing fades, as the viewer draws it."""
    d, h, el = directions(width, el_range, azimuth0_deg)
    o = np.asarray(eye, np.float32)[None]
    by = {c.part["name"]: c for c in casters}
    out = np.zeros((len(d), 3), np.float32)
    hitk = np.zeros(len(d), np.uint8)
    tt = np.full(len(d), np.inf, np.float32)
    curtain = np.zeros(len(d), bool)
    alpha = np.zeros(len(d), np.float32)
    if "horizon" in by:
        r = by["horizon"].cast(o, d)
        out[r["hit"]] = r["rgb"][r["hit"]]
        hitk[r["hit"]] = 2
        tt = np.where(r["hit"], r["t"], tt)
        curtain |= r["hit"] & (r["cos"] < CURTAIN_COS) & (r["ratio"] > 1.5) & (r["t"] < CURTAIN_NEAR_M)
    if "terrain" in by:
        r = by["terrain"].cast(o, d)
        X = o + d * np.where(r["hit"], r["t"], 0.0)[:, None]
        hd = np.hypot(X[:, 0], X[:, 2])
        a = np.where(r["hit"], 1.0 - np.clip((hd - fade_m[0]) / max(fade_m[1] - fade_m[0], 1e-6), 0.0, 1.0), 0.0).astype(np.float32)
        if "horizon" in by and by["horizon"].part.get("one_surface") is not None:
            a = (r["hit"] & (r["t"] <= tt)).astype(np.float32)
        out = out * (1.0 - a[:, None]) + r["rgb"] * a[:, None]
        hitk = np.where(a > 0.5, 1, hitk).astype(np.uint8)
        hitk = np.where((a > 0) & (hitk == 0), 1, hitk).astype(np.uint8)
        tt = np.where(a > 0.5, r["t"], tt)
        curtain = np.where(a > 0.5, False, curtain)
        alpha = a
    return {"rgb": out.reshape(h, width, 3), "hit": hitk.reshape(h, width), "t": tt.reshape(h, width),
            "curtain": curtain.reshape(h, width), "alpha": alpha.reshape(h, width), "el": el}


def pano_band(eye_img: np.ndarray, width: int = WIDTH, el_range: Tuple[float, float] = EL_RANGE) -> np.ndarray:
    """The panorama's eye (row 0 the zenith) on the grid of :func:`draw` (same first azimuth as the eye's column 0)."""
    import cv2
    H, W = eye_img.shape[:2]
    r0, r1 = int(round((90.0 - el_range[1]) / 180.0 * H)), int(round((90.0 - el_range[0]) / 180.0 * H))
    ppd = width / 360.0
    return cv2.resize(eye_img[r0:r1], (width, int(round((el_range[1] - el_range[0]) * ppd))), interpolation=cv2.INTER_AREA).astype(np.float32)


def compare_with_panorama(pic: Dict[str, np.ndarray], pano: np.ndarray, sky_t_m: float = 2900.0) -> Dict[str, Any]:
    """The pivot's picture ``pic`` (:func:`draw`) against the panorama band ``pano`` (:func:`pano_band`)."""
    import cv2
    # a little smoothing first: the model's picture is sampled texel by texel, the panorama's band is an area mean - on
    # bright stones the two differ by tens of levels a pixel without being a pixel apart
    diff = np.abs(cv2.GaussianBlur(pic["rgb"], (0, 0), 1.5) - cv2.GaussianBlur(pano, (0, 0), 1.5)).mean(axis=2)
    seen = pano.max(axis=2) > 0
    # the near terrain is seen by the left eye from 3 cm beside the pivot: its rocks stand up to a degree off, so it is
    # compared smoothed over TERRAIN_SMOOTH_DEG (tone and color, not the place of every stone)
    sig = TERRAIN_SMOOTH_DEG * pano.shape[1] / 360.0
    diff_s = np.abs(cv2.GaussianBlur(pic["rgb"], (0, 0), sig) - cv2.GaussianBlur(pano, (0, 0), sig)).mean(axis=2)
    zones = {"terrain": (pic["hit"] == 1), "shell": (pic["hit"] == 2) & (pic["t"] < sky_t_m), "sky": (pic["hit"] == 2) & (pic["t"] >= sky_t_m)}
    rec: Dict[str, Any] = {"nothing": round(float((pic["hit"] == 0).mean()), 5)}
    for k, m in zones.items():
        m = m & seen
        if m.sum() < 100:
            rec[k] = None
            continue
        v = (diff_s if k == "terrain" else diff)[m]
        rec[k] = {"share": round(float(m.mean()), 4), "mean": round(float(v.mean()), 2), "p95": round(float(np.percentile(v, 95)), 2),
                  "bad": round(float((v > BAD_LEVELS).mean()), 4)}
    # 1.0.7: the largest piece that is plainly wrong - nothing drawn, or LOCAL_LEVELS off the panorama - in square
    # degrees: a patch of a few degrees is lost in the means above (Wildcat Ridge: a blurred patch with black holes)
    wrong = (((pic["hit"] == 0) | ((pic["hit"] == 2) & (diff > LOCAL_LEVELS))) & seen).astype(np.uint8)   # not the near terrain: the left eye's parallax
    wrong = cv2.morphologyEx(wrong, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nw, _, stw, _ = cv2.connectedComponentsWithStats(wrong, connectivity=8)
    rec["largest_wrong_deg2"] = round(float(stw[1:, 4].max()) / (pano.shape[1] / 360.0) ** 2, 3) if nw > 1 else 0.0
    far = (pic["hit"] == 2) & seen
    if far.sum() > 100:
        # the color difference by direction around the compass (30 deg sectors), where it is largest
        w = diff.shape[1]
        sect = [float(diff[:, i * w // 12:(i + 1) * w // 12][far[:, i * w // 12:(i + 1) * w // 12]].mean()) if far[:, i * w // 12:(i + 1) * w // 12].any() else 0.0
                for i in range(12)]
        rec["shell_mean_by_30deg"] = [round(x, 1) for x in sect]
    return rec


def terrain_fade(folder: PathLike, prefix: str) -> Tuple[float, float]:
    """1.1.0: the terrain part's fade (m from the mast axis) as the viewer draws it: over the last tenth of its radius
    (station_mesh.FADE_M, 36-40 m, for the 40 m parts of 1.1.0; 18-20 m for the 20 m parts of 1.0.x).  Until 3 Dec 2026
    the check faded every terrain at 18-20 m: a 1.1.0 terrain (shell from 35 m) left 20-35 m undrawn - Sol0461 "a piece
    of 397 square degrees is not drawn", holes 1.3 %, and Hippo Pools alike - in the check only, not in the model."""
    p = f"{prefix + '_' if prefix else ''}"
    try:
        r = float(json.loads((Path(folder) / f"{p}station_scape_terrain.json").read_text(encoding="utf-8")).get("radius_m"))
        if r > 0:
            return (0.9 * r, r)
    except (OSError, ValueError, TypeError):
        pass
    from .station_mesh import FADE_M
    return tuple(float(x) for x in FADE_M)


def off_pivot(casters: Sequence[Caster], eyes: Sequence[Sequence[float]] = VIEW_EYES, width: int = 2048,
              el_range: Tuple[float, float] = VIEW_EL_RANGE, fade_m: Tuple[float, float] = (18.0, 20.0)) -> Dict[str, Any]:
    rec = {}
    for e in eyes:
        pic = draw(casters, e, width=width, el_range=el_range, fade_m=fade_m)
        rec["%+.1f,%+.1f,%+.1f" % tuple(e)] = {"holes": round(float((pic["hit"] == 0).mean()), 5),
                                              "curtains": round(float(pic["curtain"].mean()), 5)}
    rec["worst_holes"] = max(v["holes"] for v in rec.values())
    rec["worst_curtains"] = max(v["curtains"] for k, v in rec.items() if isinstance(v, dict))
    return rec


# 1.1.4 (Christian, 12 Dec 2026: "A new layers check in the model check: from the mast and a few off-mast points, measure
# the share of pixels with a second surface within 3 cm.  More than 0.5 % is a flag"): the zones' overlapping sheets
# (42-60 % of the pixels on the zone circles of Sol0052) and the shell over the terrain's rim passed every other check
LAYER_GAP_M = 0.03
LAYER_LIMIT = 0.005
LAYER_EYES = ((0.0, 0.0, 0.0), (2.0, 0.1, 0.0), (-1.41, 0.1, -1.41), (0.0, -1.0, 0.0))
LAYER_EL_RANGE = (-60.0, 5.0)
LAYER_RINGS_M = (0.0, 4.0, 12.0, 20.0, 30.0, 40.0, 100.0)


def layers(casters: Sequence[Caster], eyes: Sequence[Sequence[float]] = LAYER_EYES, width: int = 2048,
           el_range: Tuple[float, float] = LAYER_EL_RANGE, gap_m: float = LAYER_GAP_M) -> Dict[str, Any]:
    """The share of the drawn pixels behind whose surface a second one lies within ``gap_m`` along the ray (any part:
    a second terrain sheet, or the shell under the terrain), per eye and - from the mast - per ring of distance."""
    import open3d as o3d
    sc = o3d.t.geometry.RaycastingScene()
    for c in casters:
        sc.add_triangles(o3d.core.Tensor(np.ascontiguousarray(c.part["V"], np.float32)),
                         o3d.core.Tensor(np.ascontiguousarray(c.part["F"], np.uint32)))
    d, _, _ = directions(width, el_range)
    rec: Dict[str, Any] = {}
    worst = 0.0
    for k, e in enumerate(eyes):
        o = np.broadcast_to(np.asarray(e, np.float32), d.shape)
        t = sc.cast_rays(o3d.core.Tensor(np.concatenate([o, d], axis=1).astype(np.float32)))["t_hit"].numpy()
        hit = np.isfinite(t)
        if not hit.any():
            continue
        X = o[hit] + d[hit] * (t[hit] + 2e-3)[:, None]
        t2 = sc.cast_rays(o3d.core.Tensor(np.concatenate([X, d[hit]], axis=1).astype(np.float32)))["t_hit"].numpy()
        two = np.isfinite(t2) & (t2 <= gap_m)
        share = float(two.mean())
        worst = max(worst, share)
        rec["%+.1f,%+.1f,%+.1f" % tuple(e)] = round(share, 5)
        if k == 0:
            hd = np.hypot(X[:, 0], X[:, 2])
            rec["mast_by_ring_m"] = {f"{lo:g}-{hi:g}": round(float(two[(hd >= lo) & (hd < hi)].mean()), 5)
                                     for lo, hi in zip(LAYER_RINGS_M[:-1], LAYER_RINGS_M[1:]) if ((hd >= lo) & (hd < hi)).any()}
    rec["worst"] = round(worst, 5)
    rec["gap_m"], rec["limit"] = gap_m, LAYER_LIMIT
    return rec


def drive_eyes(casters: Sequence[Caster], spots=DRIVE_SPOTS) -> List[Tuple[float, float, float]]:
    """1.0.9: the mast's place on the drive at each (x, z): as high over the ground there as the pivot is over the
    ground beside the rover."""
    tc = [c for c in casters if c.part["name"] == "terrain"]
    if not tc:
        return []

    def ground(x, z):
        r = tc[0].cast(np.array([[x, 50.0, z]], np.float32), np.array([[0.0, -1.0, 0.0]], np.float32))
        return 50.0 - float(r["t"][0]) if r["hit"][0] else None
    g0 = ground(0.3, 0.3)
    if g0 is None:
        return []
    out = []
    for x, z in spots:
        g = ground(x, z)
        if g is not None:
            out.append((float(x), round(g - g0, 3), float(z)))
    return out


def terrain_support(folder: PathLike, prefix: str) -> Optional[int]:
    """The dense cloud's points under the station's terrain, from its record (``mvs_support_points`` of
    ``<prefix>_station_scape_terrain.json``, else the one-sheet terrain's): 0 when the record has none (a terrain
    built without a cloud); None without a record made by 1.1.1 or later (no ``top_sheet``)."""
    p = f"{prefix + '_' if prefix else ''}"
    for name in ("station_scape_terrain.json", "station_mesh_terrain.json"):
        try:
            t = json.loads((Path(folder) / f"{p}{name}").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if "top_sheet" not in t:
            return None
        return int(t.get("mvs_support_points") or ((t.get("top_sheet") or {}).get("mvs_support") or {}).get("points") or 0)
    return None


# 1.1.2 z83 (Christian, 5 Dec 2026: "Take the most straight forward improvements and deliver a new rpv process version
# that the run can pick up"; the 1.1.1 audit: one version, many code states; failures that leave no trace; the model
# check does not look at the sky or the opposition surge): beside the flags, which alone decide publishing, the record
# now says which code, camera models and sky model made the station (``provenance``) and what the flags do not see
# (``watch``: warnings that publish anyway - the steps that fell back, a rover fit without Hazcam points although Hazcam
# frames were given, a rover shadow not relit, the sky model's record, the brightness of the terrain against its phase
# angle about the antisolar point).  Nothing here changes a pixel or the publishing gate.
WATCH_VERSION = 2
PLANE_SHARE_WARN = 0.0005     # z98: a 0.99.20 ground plane ends with the mesh; any panorama share drawn on it is the bug
PHASE_BINS_DEG = (2.0, 5.0, 10.0, 15.0, 25.0, 40.0, 60.0)
WALLS_WARN = 150                 # 1.1.2 z84: unsupported walls left after the sheet's wall guard (Sol0474 near the rock: 48)
OPPOSITION_WARN = 1.30           # median brightness at 2-10 deg phase over that at 25-40 deg (the opposition surge left)
FALLBACK_FILES = ("ods.json", "mesh_report.json", "maps_report.json", "photometry_report.json", "frame_views.json",
                  "lr_sway.json", "post_display.json", "station.json")


def _git_commit(start: Path) -> Optional[Dict[str, str]]:
    """The commit of the checkout holding ``start`` (a worktree too), read from its git files - no git program."""
    for d in [start, *start.parents]:
        g = d / ".git"
        if not g.exists():
            continue
        try:
            gitdir = g if g.is_dir() else (d / g.read_text(encoding="utf-8").split("gitdir:", 1)[1].strip()).resolve()
            head = (gitdir / "HEAD").read_text(encoding="utf-8").strip()
            if not head.startswith("ref:"):
                return {"commit": head[:12], "ref": "detached", "checkout": str(d)}
            ref = head.split(":", 1)[1].strip()
            common = gitdir
            if (gitdir / "commondir").is_file():
                common = (gitdir / (gitdir / "commondir").read_text(encoding="utf-8").strip()).resolve()
            for base in (gitdir, common):
                if (base / ref).is_file():
                    return {"commit": (base / ref).read_text(encoding="utf-8").strip()[:12], "ref": ref, "checkout": str(d)}
            packed = common / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if line.endswith(" " + ref):
                        return {"commit": line.split()[0][:12], "ref": ref, "checkout": str(d)}
        except (OSError, IndexError, ValueError):
            return None
        return None
    return None


def _file_sha(f: Path, n: int = 12) -> Optional[str]:
    import hashlib
    try:
        return hashlib.sha256(f.read_bytes()).hexdigest()[:n]
    except OSError:
        return None


def provenance() -> Dict[str, Any]:
    """Which code, camera models and sky model the run used: {"rpp", "git", "cmods": {"dir", "json_files", "hash",
    "rig_files"}, "sky_model": {"file", "sha256", "RPP_SKY_MODEL"}}.  The camera models' hash covers every .json under
    RPP_CMODS (name and content), so a promoted rig or law shows as another hash."""
    import hashlib
    from .. import __version__
    from .. import env as rpp_env
    rec: Dict[str, Any] = {"rpp": __version__, "git": _git_commit(Path(__file__).resolve().parent)}
    cm = rpp_env.get("RPP_CMODS")
    if cm and Path(cm).is_dir():
        files = sorted(Path(cm).rglob("*.json"))[:5000]
        h = hashlib.sha1()
        for f in files:
            try:
                h.update(str(f.relative_to(cm)).replace("\\", "/").encode() + f.read_bytes())
            except OSError:
                pass
        rec["cmods"] = {"dir": str(cm), "json_files": len(files), "hash": h.hexdigest()[:12],
                        "rig_files": {f.name: _file_sha(f) for f in files if f.name.lower().endswith("_rig.json")}}
    else:
        rec["cmods"] = {"dir": cm, "note": "RPP_CMODS not set or not a folder: the packaged models"}
    try:
        from .sky_model import model_file
        mf = model_file()
        rec["sky_model"] = {"file": mf.name, "sha256": _file_sha(mf), "RPP_SKY_MODEL": rpp_env.get("RPP_SKY_MODEL")}
    except Exception as e:                                       # noqa: BLE001
        rec["sky_model"] = {"failed": f"{type(e).__name__}: {e}"}
    return rec


def _fallbacks(folder: Path) -> List[str]:
    """Steps whose records say they failed or fell back: a "failed", "error" or "skipped" key at the top of a record or
    one level down (``ods.json``'s ``station_scape`` {"failed": ...}, a color product's {"error": ...})."""
    out: List[str] = []
    for name in FALLBACK_FILES:
        try:
            rec = json.loads((folder / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict):
            continue
        items = [("", rec)] + [(k, v) for k, v in rec.items() if isinstance(v, dict)]
        for k, v in items:
            for bad in ("failed", "error"):
                if v.get(bad):
                    out.append(f"{name}{':' + k if k else ''}: {bad} - {str(v[bad])[:160]}")
    return out


def _sun_enu(folder: Path) -> Optional[np.ndarray]:
    """The mean direction to the Sun (east, north, up) over the station's primary frames, from the block's project."""
    from .station_table import _read, primary_set, project_rows
    st, step = _read(folder / "station.json"), _read(folder / "step_ods.json")
    argv = step.get("argv") or []
    if len(argv) < 2:
        return None
    rows = project_rows(str(argv[1]))
    images = list(st.get("images") or [])
    import re
    m = re.match(r"Sol(\d+)", folder.name)
    prim = primary_set(images, rows, int(m.group(1)) if m else None) or images
    v = [rows[n]["sun_enu"] for n in prim if n in rows and rows[n].get("sun_enu") is not None]
    if not v:
        return None
    s = np.mean(np.array(v, float), axis=0)
    nrm = float(np.linalg.norm(s))
    return s / nrm if nrm > 0 else None


def opposition_profile(eye_bgr: np.ndarray, sun_enu: Sequence[float], azimuth0_deg: float = 0.0,
                       el_range: Tuple[float, float] = (-75.0, -3.0), bins: Sequence[float] = PHASE_BINS_DEG) -> Dict[str, Any]:
    """The terrain's median brightness (mean of the channels, 8-bit) in bins of phase angle - the angle between the view
    direction and the antisolar direction, which for a surface seen from the pivot is the phase angle - over the
    panorama's eye (row 0 the zenith, column 0 at ``azimuth0_deg``), below the horizon.  A surge left in the images
    shows as the near bins brighter than the far: ``ratio`` = median(2-10 deg) / median(25-40 deg)."""
    H, W = eye_bgr.shape[:2]
    el = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    az = azimuth0_deg + (np.arange(W) + 0.5) / W * 360.0
    rows = (el >= el_range[0]) & (el <= el_range[1])
    E, A = np.meshgrid(np.radians(el[rows]), np.radians(az), indexing="ij")
    d = np.stack([np.cos(E) * np.sin(A), np.cos(E) * np.cos(A), np.sin(E)], axis=-1)
    a = -np.asarray(sun_enu, float)
    a = a / np.linalg.norm(a)
    g = np.degrees(np.arccos(np.clip(d @ a, -1.0, 1.0)))
    L = eye_bgr[rows].astype(np.float32).mean(axis=2)
    seen = eye_bgr[rows].max(axis=2) > 0
    out: Dict[str, Any] = {"antisolar_az_deg": round(float(np.degrees(np.arctan2(a[0], a[1])) % 360.0), 1),
                           "antisolar_el_deg": round(float(np.degrees(np.arcsin(np.clip(a[2], -1, 1)))), 1), "bins": []}
    med = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        k = seen & (g >= lo) & (g < hi)
        n = int(k.sum())
        m = float(np.median(L[k])) if n >= 200 else None
        med[(lo, hi)] = L[k] if n >= 200 else None
        out["bins"].append({"phase_deg": [lo, hi], "pixels": n, "median": None if m is None else round(m, 1)})
    near = seen & (g >= 2.0) & (g < 10.0)
    far = seen & (g >= 25.0) & (g < 40.0)
    if near.sum() >= 200 and far.sum() >= 200:
        out["ratio"] = round(float(np.median(L[near]) / max(np.median(L[far]), 1e-3)), 3)
    else:
        out["ratio"] = None
        out["note"] = "the antisolar point is outside the terrain the eye sees (too few pixels near it)"
    return out


def watch(folder: PathLike, prefix: str, eye_path: Optional[PathLike] = None, azimuth0_deg: float = 0.0) -> Dict[str, Any]:
    """What the flags do not see (:data:`WATCH_VERSION`): {"warnings": [...], "fallbacks": [...], "rover_fit",
    "shadow_relit", "sky", "opposition"}.  Warnings never stop a station from being published."""
    import cv2
    d = Path(folder)
    rec: Dict[str, Any] = {"version": WATCH_VERSION}
    warn: List[str] = []
    rec["fallbacks"] = _fallbacks(d)
    warn += [f"fell back: {x}" for x in rec["fallbacks"]]
    try:
        fit = json.loads((d / "with_rover" / "rover_fit.json").read_text(encoding="utf-8"))
        hp = fit.get("hazcam_points") or {}
        rec["rover_fit"] = {"hazcam_frames": len(hp.get("frames") or []), "hazcam_points": hp.get("points")}
        if hp.get("frames") and not hp.get("points"):
            warn.append(f"the rover fit has 0 Hazcam points although {len(hp['frames'])} Hazcam frame(s) were given")
    except (OSError, ValueError):
        rec["rover_fit"] = None
    try:
        od = json.loads((d / "ods.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        od = {}
    try:                                                         # z98: the ground plane beyond the mesh (should draw nothing)
        gp = json.loads((d / "ground_plane.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        gp = {}
    cov = ((od.get("eyes") or {}).get("left") or {}).get("coverage") or {}
    rim = (od.get("far_field") or {}).get("mesh_rim") or {}
    rec["beyond_mesh"] = {"plane_share": cov.get("plane"), "plane_tilt_deg": gp.get("tilt_deg"), "plane_rms_m": gp.get("rms_m"),
                          "mesh_rim_plane": gp.get("fit_radius_m") is not None, "rim_ground_share": rim.get("rim_ground_share")}
    if gp.get("fit_radius_m") is not None and (cov.get("plane") or 0.0) > PLANE_SHARE_WARN:
        warn.append(f"the ground plane draws {100 * cov['plane']:.2f} % of the panorama beyond the mesh (tilt {gp.get('tilt_deg', 0):.1f} deg):"
                    " streaks or slabs above the crests")
    sr = (od.get("shadow_relit") or {}).get("frames") if isinstance(od.get("shadow_relit"), dict) else None
    if sr:
        relit = [f for f in sr if not f.get("skipped") and f.get("tiles")]
        rec["shadow_relit"] = {"frames": len(sr), "relit": len(relit)}
        if not relit:
            warn.append(f"the rover's shadow was relit in none of the {len(sr)} frames (all skipped)")
    sky = {}
    for eye, er in (od.get("eyes") or {}).items():
        sm = er.get("sky_model") if isinstance(er, dict) else None
        if isinstance(sm, dict):
            sky[eye] = {k: sm.get(k) for k in ("model", "feature_version", "sure_sky_share", "sure_taken_share", "restored_share", "skipped")}
            if sm.get("skipped"):
                warn.append(f"the sky model was skipped in the {eye} eye: {sm['skipped']}")
            elif sm.get("feature_version") not in (None, 2):
                warn.append(f"the {eye} eye's sky came from features {sm.get('feature_version')}, not the model of 5 Dec")
            if str(sm.get("verdict") or "").startswith("fail"):
                warn.append(f"the sky model's verdict failed in the {eye} eye")
    rec["sky"] = sky or None
    try:                                                         # 1.1.2 z84: the walls no MVS point carries
        tr = json.loads((d / f"{prefix}_station_mesh_terrain.json").read_text(encoding="utf-8"))
        wg = (tr.get("top_sheet") or {}).get("wall_guard")
        rec["wall_guard"] = wg
        if isinstance(wg, dict) and wg.get("walls_after") is not None and int(wg["walls_after"]) > WALLS_WARN:
            warn.append(f"{wg['walls_after']} steep triangles no MVS point carries are left in the terrain (were {wg.get('walls_before')})")
    except (OSError, ValueError, TypeError):
        rec["wall_guard"] = None
    try:
        sun = _sun_enu(d)
        if sun is None:
            rec["opposition"] = {"note": "no Sun direction for the primary frames"}
        elif eye_path is not None:
            eye = cv2.imread(str(eye_path), cv2.IMREAD_REDUCED_COLOR_4)
            if eye is not None:
                rec["opposition"] = opposition_profile(eye, sun, azimuth0_deg)
                r = rec["opposition"].get("ratio")
                if r is not None and r > OPPOSITION_WARN:
                    warn.append(f"the terrain near the antisolar point is {r:.2f} x as bright as at 25-40 deg phase (opposition surge?)")
    except Exception as e:                                       # noqa: BLE001
        rec["opposition"] = {"failed": f"{type(e).__name__}: {e}"}
    rec["warnings"] = warn
    return rec


def check_folder(folder: PathLike, prefix: str, images: bool = False, old_shell: bool = False, out_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """The model of the terrain-only ``folder`` checked; the record is written to ``<prefix>_model_check.json``."""
    import cv2
    from .sky import _left_eye
    t0 = time.time()
    d = Path(folder)
    od = Path(out_dir) if out_dir else d
    p = f"{prefix + '_' if prefix else ''}"
    parts = load_parts(d, prefix, old_shell=old_shell)
    casters = [Caster(q) for q in parts]
    az0 = 0.0
    try:
        az0 = float(json.loads((d / "ods.json").read_text(encoding="utf-8")).get("azimuth_of_column_0_deg") or 0.0)
    except (OSError, ValueError):
        pass
    eye_f = _left_eye(d, prefix)
    rec: Dict[str, Any] = {"station": prefix, "shell": "1.0.6 (on the terrain's texture)" if (old_shell or not (d / f"{p}station_scape_shell.npz").is_file()) else
                              ("1.0.9 (on the terrain's disc)" if (d / f"{p}station_scape_disc.jpg").is_file() else "1.0.7 (the panorama's)")}
    fade = terrain_fade(d, prefix)
    pic = draw(casters, (0.0, 0.0, 0.0), azimuth0_deg=az0, fade_m=fade)
    pano = None
    if eye_f is not None:
        pano = pano_band(cv2.imread(str(eye_f), cv2.IMREAD_COLOR))
        rec["pivot"] = compare_with_panorama(pic, pano)
    rec["fade_m"] = None if any(q.get("one_surface") is not None for q in parts) else [round(x, 2) for x in fade]
    rec["off_pivot"] = off_pivot(casters, fade_m=fade)
    rec["off_pivot"]["eyes"] = "the viewer's volume: 2 m to the side at 10 cm up, 1 m down; elevation %g to %g deg" % VIEW_EL_RANGE
    de = drive_eyes(casters)
    if de:
        rec["drive"] = off_pivot(casters, eyes=de, width=1024, fade_m=fade)
    pv = rec.get("pivot") or {}
    flags = []
    if pv.get("shell") and pv["shell"]["mean"] > LIMITS["shell_mean"]:
        flags.append(f"the shell is {pv['shell']['mean']} levels off the panorama (limit {LIMITS['shell_mean']})")
    if pv.get("shell") and pv["shell"]["bad"] > LIMITS["shell_bad"]:
        flags.append(f"{100 * pv['shell']['bad']:.1f} % of the shell's pixels are off the panorama")
    if pv.get("sky") and pv["sky"]["mean"] > LIMITS["shell_mean"]:
        flags.append(f"the sky is {pv['sky']['mean']} levels off the panorama")
    if pv.get("terrain") and pv["terrain"]["mean"] > LIMITS["terrain_mean"]:
        flags.append(f"the near terrain is {pv['terrain']['mean']} levels off the panorama")
    if (pv.get("largest_wrong_deg2") or 0) > LIMITS["wrong_deg2"]:
        flags.append(f"a piece of {pv['largest_wrong_deg2']} square degrees is not drawn or far off the panorama, from the pivot")
    if rec["off_pivot"]["worst_holes"] > LIMITS["holes"]:
        flags.append(f"holes off the pivot: {100 * rec['off_pivot']['worst_holes']:.2f} % of the view")
    if rec["off_pivot"]["worst_curtains"] > LIMITS["curtains"]:
        flags.append(f"curtains off the pivot: {100 * rec['off_pivot']['worst_curtains']:.2f} % of the view")
    dv = rec.get("drive") or {}
    if dv and dv["worst_holes"] > DRIVE_LIMITS["holes"]:
        flags.append(f"holes on the drive (6 m out): {100 * dv['worst_holes']:.2f} % of the view")
    if dv and dv["worst_curtains"] > DRIVE_LIMITS["curtains"]:
        flags.append(f"curtains on the drive (6 m out): {100 * dv['worst_curtains']:.2f} % of the view")
    try:                                                         # 1.1.4: one surface, not layers
        rec["layers"] = layers(casters)
        if rec["layers"]["worst"] > LAYER_LIMIT:
            flags.append(f"layers: a second surface within {100 * LAYER_GAP_M:g} cm behind {100 * rec['layers']['worst']:.1f} % of the "
                         f"view (limit {100 * LAYER_LIMIT:g} %)")
    except Exception as e:                                       # noqa: BLE001 - recorded, the other checks stand
        rec["layers"] = {"failed": f"{type(e).__name__}: {e}"}
    try:                                                         # 1.2.1: the model is one surface, without the shell
        from . import one_surface as _os, shell as _sh
        if _sh.ONE_SURFACE and not old_shell:
            one = (one_surface_of(od, p) if od != d else None) or one_surface_of(d, p)   # a model put together elsewhere (out_dir)
            rec["one_surface"] = one
            ck = (one or {}).get("check") or {}
            if not one or one.get("error"):
                flags.append("one surface: the model still carries the shell (" + ((one or {}).get("error") or "its record has no join") + ")")
            elif not ck.get("ok"):
                flags.append(f"one surface: {ck.get('open_edges_outside_terrain')} open edges at the join or in the far land (must be 0), "
                             f"{ck.get('over_terrain_m2')} m2 of the terrain under another surface (limit {_os.OVER_TERRAIN_M2:g})")
            sc = ((one or {}).get("skyline") or {}).get("check")
            if sc and not sc.get("ok"):                          # 1.2.1.dev3: cut along the skyline
                flags.append(f"skyline: {sc.get('across_skyline')} triangles run across it, {sc.get('land_above_skyline')} of the "
                             f"land reach above it, {sc.get('sky_below_skyline')} of the sky below it (all must be 0)")
    except Exception as e:                                       # noqa: BLE001 - recorded, the other checks stand
        rec["one_surface"] = {"failed": f"{type(e).__name__}: {e}"}
        flags.append(f"one surface: not checked ({type(e).__name__})")
    rov = rover_offset_m(d)                                      # 1.0.9 (Christian, 28 Nov: Sol1635 "the rover itself is away
    if rov is not None:                                          # from the station"): the rover model about the pivot
        rec["rover_from_pivot_m"] = round(rov, 2)
        if rov > LIMITS["rover_m"]:
            flags.append(f"the rover model is {rov:.1f} m from the pivot (its station was made in another frame of the block)")
    # 1.1.1 (5 Dec 2026, Bell Island Sol1454: a station built from a block without a dense cloud - a ground plane -
    # passed every check, the plane agreeing with the panorama projected on it): the terrain's own record
    sup = terrain_support(d, prefix)
    if sup is not None:
        rec["terrain_support_points"] = sup
        if sup == 0:
            flags.append("the terrain has no measured surface (0 points of the dense cloud): a fitted ground plane")
    try:                                                         # 1.1.3: the surface itself against the block mesh
        from . import surface_checks
        sf = surface_checks.check_folder(d, prefix)
        rec["surface"] = sf
        flags += [f"surface: {x}" for x in sf.get("flags") or []]
    except Exception as e:                                       # noqa: BLE001 - recorded, the other checks stand
        rec["surface"] = {"failed": f"{type(e).__name__}: {e}"}
    try:                                                         # 1.1.3 (11 Dec 2026, from rpi): measured checks of the images
        from . import image_checks                               # themselves - a patch hanging in the sky, 16-bit clipping
        ic = image_checks.check_folder(d, prefix)
        rec["images"] = ic
        flags += [f"image: {x}" for x in ic.get("flags") or []]
    except Exception as e:                                       # noqa: BLE001 - recorded, the other checks stand
        rec["images"] = {"failed": f"{type(e).__name__}: {e}"}
    rec["flags"] = flags
    try:                                                         # 1.1.2 z83: records only - never a flag (see WATCH_VERSION)
        rec["provenance"] = provenance()
    except Exception as e:                                       # noqa: BLE001
        rec["provenance"] = {"failed": f"{type(e).__name__}: {e}"}
    try:
        rec["watch"] = watch(d, prefix, eye_f, az0)
    except Exception as e:                                       # noqa: BLE001
        rec["watch"] = {"failed": f"{type(e).__name__}: {e}", "warnings": []}
    rec["warnings"] = list((rec.get("watch") or {}).get("warnings") or [])
    rec["warnings"] += [f"image: {x}" for x in (rec.get("images") or {}).get("warnings") or []]
    rec["seconds"] = round(time.time() - t0, 1)
    tag = "_old" if old_shell else ""
    (od / f"{p}model_check{tag}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    if images:
        rows = [pic["rgb"]]
        if pano is not None:
            rows += [pano, np.repeat(np.clip(np.abs(pic["rgb"] - pano).mean(axis=2) * 4, 0, 255)[..., None], 3, axis=2)]
        up = draw(casters, VIEW_EYES[2], azimuth0_deg=az0, fade_m=fade)
        cur = up["rgb"].copy()
        cur[up["curtain"]] = (0, 0, 255)
        cur[up["hit"] == 0] = (255, 0, 255)
        rows.append(cur)
        cv2.imwrite(str(od / f"{p}model_check{tag}.jpg"), np.clip(np.concatenate(rows, axis=0), 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])
    log.info("model check %s: %s", prefix, "; ".join(flags) or "no flag")
    if rec.get("warnings"):
        log.info("model check %s - warnings (published anyway): %s", prefix, "; ".join(rec["warnings"]))
    return rec


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("prefix", nargs="?", default=None)
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--old-shell", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    prefix = a.prefix
    if prefix is None:
        f = sorted(Path(a.folder).glob("*station_scape_terrain.npz"))
        if not f:
            print("no full 3D terrain in", a.folder)
            return 1
        prefix = f[0].name[:-len("_station_scape_terrain.npz")]
    rec = check_folder(a.folder, prefix, images=a.images, old_shell=a.old_shell, out_dir=a.out)
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
