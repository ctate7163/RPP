"""
rover_photogrammetry.ibr.frame_views - the station's full 3D model seen through the cameras of its own frames (1.1.0).

Christian, 2 Dec 2026, the photometry pictures: "I'd like to render the full-3d model through that virtual camera."

For every frame of the station's photometric cube (``photometry/<frame>.npz``, which since 1.1.0 carries the frame's
camera, rotation and center): the model as the viewer puts it together - the horizon shell behind, the terrain over it
fading out between :data:`rover_photogrammetry.ibr.station_mesh.FADE_M`, the rover model in front where it is nearer - drawn by casting
the frame's own pixel rays (its camera model, distortion included, at the maps' scale), so that the picture lies pixel
for pixel on ``<frame>_rad.jpg``.  Rays that meet nothing take the station's panorama (left eye) in their direction.
Written as ``photometry_jpg/<frame>_render.jpg``, with the mean color difference from the frame in ``frame_views.json``,
and for every stereo pair ``photometry_jpg/<left frame>_pair_vs_model.jpg``: the two frames above, the model through
the same two cameras below (half size) - the before and after of the blended, projected reconstruction.

    python -m rover_photogrammetry.ibr.frame_views STATION_FOLDER [PREFIX]

The same casting draws any virtual camera: :func:`render` takes a camera, a rotation and a center, which is what the
left-right sway of a stereo pair (claude/study ... left-right sway) needs.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

log = logging.getLogger("rover_photogrammetry.ibr")
PathLike = Union[str, Path]
MODEL_SUFFIX = "_render.jpg"     # Christian, 2 Dec 22:11: "rename _rad_render with just _render" (20:54: _rad_render)
RECORD = "frame_views.json"
SKY_RANGE_M = 1.0e4
# 3 Dec 2026 (Christian: "Include the wind sensor boom in the photometry renderings so that we accurately account for
# that shape instead of just letting it fade in and out"): the renders draw the mast's wind-sensor booms
# (rover_photogrammetry.ibr.rover_model.booms_in_block, at the station's fitted rover pose) in front of whatever the ray meets behind
# them, in a flat white - they are not in the full 3D model, whose texture had them blended away
RENDER_BOOMS = True
# 3 Dec 2026 (Christian: "for the photometry images like this one, please render the missing terrain in the bottom half
# the frame that was not captured" - NRF_1965_0841395295, a subframe whose lower half is the padding): the render covers
# every pixel the camera model has a ray for, the frame's no-data area too, and a frame with more than FILLED_FROM_SHARE
# of it gets <frame>_filled.jpg - the frame where it has data, the model's render where it has none.  The render's
# difference from the frame is still measured over the frame's own pixels.
RENDER_NO_DATA = True
FILLED_SUFFIX = "_filled.jpg"
FILLED_FROM_SHARE = 0.05
BOOM_BGR = (205, 205, 210)
BILINEAR = True                 # 3 Dec 2026 (deferred item 2 of the frame-vs-render study, after the eye parallax): texels
#                                 read between texel centers (model_check.sample_texture); the model check stays nearest


def station_frame(folder: PathLike) -> Dict[str, np.ndarray]:
    """{"pivot", "up", "north", "east"} of the station (block frame) from its ``station.json``."""
    d = json.loads((Path(folder) / "station.json").read_text(encoding="utf-8"))
    return {"pivot": np.asarray(d["pivot_block_m"], float), "up": np.asarray(d["up_block"], float),
            "north": np.asarray(d["north_block"], float), "east": np.asarray(d["east_block"], float)}


def to_viewer(d_block: np.ndarray, fr: Dict[str, np.ndarray]) -> np.ndarray:
    """Block-frame directions -> the viewer's frame (x east, y up, z south)."""
    d = np.asarray(d_block, float)
    e, u, n = (fr[k] / np.linalg.norm(fr[k]) for k in ("east", "up", "north"))
    return np.stack([d @ e, d @ u, -(d @ n)], axis=-1)


class Model:
    """The station's full 3D model ready for rays: the terrain and the shell (:func:`rover_photogrammetry.ibr.model_check.load_parts`)
    and the rover part of ``with_rover`` when there is one, with the panorama for the rays that meet nothing."""

    def __init__(self, folder: PathLike, prefix: str):
        import cv2
        from .model_check import Caster, load_parts
        from .station_mesh import _part_files
        d = Path(folder)
        self.folder, self.prefix = d, prefix
        from .model_check import terrain_fade
        self.fade_m = terrain_fade(d, prefix)                    # 1.1.0: the station's own terrain's fade
        self.casters = {q["name"]: Caster(q, bilinear=BILINEAR) for q in load_parts(d, prefix)}
        pf = _part_files(d / "with_rover", "rover")
        if pf is not None:
            z = np.load(pf[0])
            tex = cv2.imread(str(pf[1]), cv2.IMREAD_COLOR)
            if tex is not None:
                self.casters["rover"] = Caster({"name": "rover", "V": z["V"].astype(np.float32), "F": z["F"].astype(np.uint32),
                                                "uv": z["uv"].astype(np.float32), "tex": tex}, bilinear=BILINEAR)
        self.frame = station_frame(d)
        self.booms = None
        if RENDER_BOOMS:                                         # 3 Dec 2026: the mast's wind-sensor booms as geometry
            try:
                from . import rover_model
                from .cli import fitted_rover_pose
                from .station_mesh import page_frame
                pose = fitted_rover_pose(d)
                if pose is not None and rover_model.available():
                    Vb, Fb = rover_model.booms_in_block(pose)
                    if len(Fb):
                        fr = self.frame
                        Vv = page_frame(np.asarray(Vb, float), fr["pivot"], fr["east"], fr["up"], fr["north"])
                        self.casters["booms"] = Caster({"name": "booms", "V": Vv.astype(np.float32), "F": Fb.astype(np.uint32),
                                                        "uv": np.zeros((len(Vv), 2), np.float32),
                                                        "tex": np.full((1, 1, 3), BOOM_BGR, np.uint8)})
                        self.booms = int(len(Fb))
            except Exception as e:                               # noqa: BLE001 - the renders without them, as before
                log.warning("frame views: the wind-sensor booms not drawn (%s: %s)", type(e).__name__, e)
        self.pano, self.az0 = None, 0.0
        try:
            from .sky import _left_eye                       # 1.1.4: its home (shell.py only re-exports it)
            ef = _left_eye(d, prefix)
            if ef is not None:
                self.pano = cv2.imread(str(ef), cv2.IMREAD_COLOR)
            self.az0 = float(json.loads((d / "ods.json").read_text(encoding="utf-8")).get("azimuth_of_column_0_deg") or 0.0)
        except Exception:                                        # noqa: BLE001 - the misses stay black
            pass

    def parts(self) -> List[str]:
        return sorted(self.casters)

    def draw_rays(self, origin_block: np.ndarray, dirs_block: np.ndarray, with_range: bool = False):
        """BGR float colors (n, 3) of the unit rays ``dirs_block`` from ``origin_block`` (block frame).  ``with_range``:
        also the range along each ray (m, block frame) of the surface whose color it shows (:data:`SKY_RANGE_M` for a
        ray that meets nothing) - (colors, range)."""
        from .station_mesh import page_frame
        fr = self.frame
        o = page_frame(np.asarray(origin_block, float)[None], fr["pivot"], fr["east"], fr["up"], fr["north"])[0].astype(np.float32)
        dv = to_viewer(dirs_block, fr).astype(np.float32)
        n = len(dv)
        out = np.zeros((n, 3), np.float32)
        have = np.zeros(n, bool)
        t_front = np.full(n, np.inf, np.float32)
        t_show = np.full(n, np.inf, np.float32)
        if "horizon" in self.casters:
            r = self.casters["horizon"].cast(o[None], dv)
            out[r["hit"]] = r["rgb"][r["hit"]]
            have |= r["hit"]
            t_show = np.where(r["hit"], r["t"], t_show)
        if "terrain" in self.casters:
            r = self.casters["terrain"].cast(o[None], dv)
            X = o + dv * np.where(r["hit"], r["t"], 0.0)[:, None]
            hd = np.hypot(X[:, 0], X[:, 2])
            a = np.where(r["hit"], 1.0 - np.clip((hd - self.fade_m[0]) / max(self.fade_m[1] - self.fade_m[0], 1e-6), 0.0, 1.0), 0.0)
            a = a.astype(np.float32)
            out = np.where(have[:, None], out * (1.0 - a[:, None]) + r["rgb"] * a[:, None], r["rgb"])
            have |= r["hit"]
            t_front = np.where(a > 0.5, r["t"], t_front)
            t_show = np.where((a > 0.5) | (r["hit"] & ~np.isfinite(t_show)), r["t"], t_show)
        if "rover" in self.casters:
            r = self.casters["rover"].cast(o[None], dv)
            front = r["hit"] & (r["t"] < t_front)
            out[front] = r["rgb"][front]
            have |= r["hit"]
            t_show = np.where(front, r["t"], t_show)
        if "booms" in self.casters:                              # nearer than whatever the ray shows: in front
            r = self.casters["booms"].cast(o[None], dv)
            front = r["hit"] & (r["t"] < np.minimum(t_front, np.where(have, t_show, np.inf)))
            out[front] = r["rgb"][front]
            have |= front
            t_show = np.where(front, r["t"], t_show)
        if self.pano is not None and (~have).any():
            out[~have] = self.sky(dv[~have])
        if with_range:
            # the viewer's frame is the block frame turned about the pivot (station_mesh.page_frame): ranges are the same
            return out, np.where(np.isfinite(t_show), t_show, SKY_RANGE_M).astype(np.float32)
        return out

    def sky(self, dv: np.ndarray) -> np.ndarray:
        """The panorama's colors in the viewer-frame directions ``dv``."""
        H, W = self.pano.shape[:2]
        az = np.degrees(np.arctan2(dv[:, 0], -dv[:, 2]))
        el = np.degrees(np.arcsin(np.clip(dv[:, 1], -1.0, 1.0)))
        from .model_check import sample_texture
        uv = np.stack([((az - self.az0) % 360.0) / 360.0, (90.0 - el) / 180.0], axis=1)
        return sample_texture(self.pano, uv, BILINEAR)


def camera_of(meta_cam: Dict[str, Any]):
    """A pycolmap camera from the record ``{"model", "width", "height", "params"}``."""
    import pycolmap
    return pycolmap.Camera(model=meta_cam["model"], width=int(meta_cam["width"]), height=int(meta_cam["height"]),
                           params=np.asarray(meta_cam["params"], float))


def render(model: Model, camera, R_cam_from_block: np.ndarray, C_block: np.ndarray, scale: float = 1.0,
           chunk: int = 1_000_000) -> np.ndarray:
    """The model through one virtual camera: an 8-bit BGR picture at ``scale`` of the camera's size."""
    from .raycast import pixel_rays
    _, d_world, valid = pixel_rays(camera, np.asarray(R_cam_from_block, float), scale)
    H, W = valid.shape
    dw = d_world.reshape(-1, 3)
    out = np.zeros((len(dw), 3), np.float32)
    for a in range(0, len(dw), chunk):
        out[a:a + chunk] = model.draw_rays(np.asarray(C_block, float), dw[a:a + chunk])
    out[~valid.reshape(-1)] = 0
    return np.clip(np.rint(out), 0, 255).astype(np.uint8).reshape(H, W, 3)


def frame_model_views(folder: PathLike, prefix: str, frames: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """``photometry_jpg/<frame>_render.jpg`` for the frames of the station's photometric cube; the record."""
    import cv2
    from .photometry import load_photometry
    from .raycast import JPEG_QUALITY, PREVIEW_DIR, no_data_mask
    t0 = time.time()
    d = Path(folder)
    model = Model(d, prefix)
    rows = []
    want = {Path(f).stem for f in frames} if frames else None
    for f in sorted((d / "photometry").glob("*.npz")):
        if want is not None and f.stem not in want:
            continue
        pm = load_photometry(f)
        meta = pm.get("meta") or {}
        if not meta.get("camera") or meta.get("R_cam_from_block") is None:
            rows.append({"image": f.stem, "skipped": "the cube was made before 1.1.0 (no camera in it)"})
            continue
        pic = render(model, camera_of(meta["camera"]), np.asarray(meta["R_cam_from_block"], float),
                     np.asarray(meta["C_block"], float), float(meta.get("scale", 1.0)))
        name = meta.get("image") or f.stem
        rad = d / PREVIEW_DIR / f"{f.stem}_rad.jpg"
        nd = no_data_mask(rad, pic.shape[:2]) if rad.is_file() else None
        if nd is not None and not RENDER_NO_DATA:
            pic[nd] = 0
        out = d / PREVIEW_DIR / f"{f.stem}{MODEL_SUFFIX}"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), pic, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        row = {"image": name, "picture": out.name, "size": [int(pic.shape[1]), int(pic.shape[0])]}
        if rad.is_file():
            frame = cv2.imread(str(rad), cv2.IMREAD_COLOR)
            pic_cmp = pic.copy()
            if nd is not None:
                pic_cmp[nd] = 0                                  # the comparison over the frame's own pixels only
            row["levels_off_frame"] = levels_off(frame, pic_cmp)
            if nd is not None and frame is not None and frame.shape == pic.shape and nd.mean() > FILLED_FROM_SHARE:
                filled = frame.copy()                            # 3 Dec 2026: the frame, the model where it has no data
                filled[nd] = pic[nd]
                fo = d / PREVIEW_DIR / f"{f.stem}{FILLED_SUFFIX}"
                cv2.imwrite(str(fo), filled, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                row["filled"] = {"picture": fo.name, "no_data_share": round(float(nd.mean()), 4)}
        rows.append(row)
    rec = {"station": prefix, "made": time.strftime("%Y-%m-%dT%H:%M:%S"), "parts": model.parts(), "boom_faces": model.booms,
           "fade_m": list(model.fade_m), "seconds": round(time.time() - t0, 1), "frames": rows}
    rec["pairs"] = pair_pictures(d, [r["image"] for r in rows if "picture" in r]) if PAIR_PICTURES else []
    (d / RECORD).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def levels_off(frame: np.ndarray, pic: np.ndarray) -> Optional[float]:
    """The mean color difference (8-bit levels, mean over the channels) between the frame and the model's picture of
    it, over the pixels both have (the frame not black, the picture not black)."""
    if frame is None:
        return None
    import cv2
    if frame.shape[:2] != pic.shape[:2]:
        frame = cv2.resize(frame, (pic.shape[1], pic.shape[0]), interpolation=cv2.INTER_AREA)
    both = (frame.max(axis=2) > 8) & (pic.max(axis=2) > 0)
    if not both.any():
        return None
    return round(float(np.abs(frame.astype(np.float32) - pic.astype(np.float32)).mean(axis=2)[both].mean()), 2)


def _pair_key(name: str):
    n = Path(name).name
    return (n[:1].upper(), n[4:24]) if len(n) > 24 else None


# 1.1.0 (Christian, 2 Dec 2026: "rendering the left and right images from the full-3d so that there is a before and after
# comparison of the original image and its blended and projected reconstruction"): for every stereo pair of the cube one
# picture - the frames on top (left eye, right eye), the model through the same two cameras below - at half size.
PAIR_SUFFIX = "_pair_vs_model.jpg"
PAIR_PICTURES = False           # 4 Dec 2026 (Christian: "no need to generate the _pair_vs_model.jpg products")
PAIR_SHRINK = 2


def pair_pictures(folder: PathLike, names: Sequence[str], shrink: int = PAIR_SHRINK) -> List[Dict[str, Any]]:
    """``photometry_jpg/<left frame>_pair_vs_model.jpg`` for the pairs among ``names``; [{"left", "right", "picture"}]."""
    import cv2
    from .raycast import JPEG_QUALITY, PREVIEW_DIR
    d = Path(folder) / PREVIEW_DIR
    by = {}
    for n in names:
        k = _pair_key(n)
        if k is not None:
            by.setdefault(k, {})[Path(n).name[1:2].upper()] = Path(n).stem
    out = []
    for k, eyes in sorted(by.items()):
        if "L" not in eyes or "R" not in eyes:
            continue
        tiles = []
        for e in ("L", "R"):
            f, m = d / f"{eyes[e]}_rad.jpg", d / f"{eyes[e]}{MODEL_SUFFIX}"
            a, b = cv2.imread(str(f), cv2.IMREAD_COLOR), cv2.imread(str(m), cv2.IMREAD_COLOR)
            if a is None or b is None:
                tiles = []
                break
            h, w = b.shape[:2]
            a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA) if a.shape[:2] != (h, w) else a
            sz = (max(1, w // shrink), max(1, h // shrink))
            tiles.append((cv2.resize(a, sz, interpolation=cv2.INTER_AREA), cv2.resize(b, sz, interpolation=cv2.INTER_AREA)))
        if len(tiles) != 2 or tiles[0][0].shape != tiles[1][0].shape:
            continue
        gap = 8
        top = np.concatenate([tiles[0][0], np.full((tiles[0][0].shape[0], gap, 3), 255, np.uint8), tiles[1][0]], axis=1)
        bot = np.concatenate([tiles[0][1], np.full((tiles[0][1].shape[0], gap, 3), 255, np.uint8), tiles[1][1]], axis=1)
        pic = np.concatenate([top, np.full((gap, top.shape[1], 3), 255, np.uint8), bot], axis=0)
        fs = max(0.6, pic.shape[1] / 2400.0)
        for txt, y in (("frames (left eye | right eye)", 0), ("full 3D model through the same cameras", top.shape[0] + gap)):
            cv2.putText(pic, txt, (12, y + int(36 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), int(4 * fs) + 2, cv2.LINE_AA)
            cv2.putText(pic, txt, (12, y + int(36 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), int(2 * fs) + 1, cv2.LINE_AA)
        p = d / f"{eyes['L']}{PAIR_SUFFIX}"
        cv2.imwrite(str(p), pic, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        out.append({"left": eyes["L"], "right": eyes["R"], "picture": p.name})
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="The station's full 3D model through the cameras of its frames.")
    ap.add_argument("folder")
    ap.add_argument("prefix", nargs="?", default=None)
    a = ap.parse_args(argv)
    prefix = a.prefix
    if prefix is None:
        from .single_sites import _scape_prefix
        prefix = _scape_prefix(Path(a.folder))
    rec = frame_model_views(a.folder, prefix)
    print(json.dumps({k: v for k, v in rec.items() if k != "frames"}), f"{sum(1 for r in rec['frames'] if 'picture' in r)} pictures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
