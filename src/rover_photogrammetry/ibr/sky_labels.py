"""
rover_photogrammetry.ibr.sky_labels - sky / terrain labels painted on a station's horizon strip, carried to the full 3D model's
texture and back into the original frames (1.0.9; Christian, 30 Nov 2026: "These annotations should be applicable to
the full 3d texture and be able to be projected back into the original images").

The strip is the panorama unrolled: a direction from the pivot per pixel (elevation ``STRIP_EL_DEG`` top to bottom,
the full circle of azimuths left to right, the panorama's own column 0).  A label is therefore a label of a
DIRECTION from the pivot, and goes

* to the shell's texture (the terrain's disc, :mod:`rover_photogrammetry.ibr.shell`): the disc is a map of directions from the same
  pivot, so every texel reads its direction's label (:func:`labels_on_disc`);
* to a frame (:func:`labels_in_frame`): each pixel's ray is followed to the panorama's depth along it (the camera
  stands off the pivot: 0.7 deg of parallax at the shell's 17 m), and the direction of that point from the pivot
  reads the label.  The same call carries a trained model's sky probability into the frames.

Codes: 0 not labeled, 1 sky, 2 terrain.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

STRIP_EL_DEG = (30.0, -8.0)      # top and bottom of the strip
STRIP_WIDTH = 8192               # the panorama's columns (22.8 a degree)
SKY, TERRAIN = 1, 2
PAINT_BGR = {SKY: (255, 0, 0), TERRAIN: (0, 255, 255)}        # blue marker, yellow marker
FAR_M = 1.0e5                    # the sky's and the unmeasured far land's distance for the parallax
SWEEPS = 4                       # passes of the depth along a frame's ray (see labels_in_frame)


def strip_rows(height: int) -> Tuple[int, int]:
    """First and one-past-last row of the strip in an equirect picture ``height`` rows tall."""
    r0 = int(round((90.0 - STRIP_EL_DEG[0]) / 180.0 * height))
    return r0, r0 + int(round((STRIP_EL_DEG[0] - STRIP_EL_DEG[1]) / 180.0 * height))


def strip_shape(width: int = STRIP_WIDTH) -> Tuple[int, int]:
    """(rows, columns) of a strip ``width`` columns wide."""
    r0, r1 = strip_rows(width // 2)
    return r1 - r0, width


def cut_strip(eye: np.ndarray, width: int = STRIP_WIDTH) -> np.ndarray:
    """The strip of an equirect picture (float32, the picture's units), ``width`` columns wide."""
    import cv2
    r0, r1 = strip_rows(eye.shape[0])
    s = eye[r0:r1, :, :3] if eye.ndim == 3 else eye[r0:r1]
    rows, _ = strip_shape(width)
    if s.shape[:2] == (rows, width):
        return s.astype(np.float32)
    return cv2.resize(s.astype(np.float32), (width, rows), interpolation=cv2.INTER_AREA if s.shape[1] >= width else cv2.INTER_LINEAR)


def read_paint(png) -> np.ndarray:
    """The label codes of a painted strip: 1 where blue (sky), 2 where yellow or green (terrain), 0 elsewhere."""
    import cv2
    a = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(png)
    a = a[..., :3].astype(np.int32)
    b, g, r = a[..., 0], a[..., 1], a[..., 2]
    y = np.zeros(a.shape[:2], np.uint8)
    y[(b > 230) & (g < 40) & (r < 40)] = SKY
    y[(g > 230) & (b < 40)] = TERRAIN
    return y


def lookup(strip: np.ndarray, el_deg: np.ndarray, az_deg: np.ndarray, azimuth0_deg: float = 0.0, fill=0) -> np.ndarray:
    """The strip's values (nearest pixel) at elevations and azimuths (deg, east of north); ``fill`` outside it."""
    rows, W = strip.shape[:2]
    el, az = np.asarray(el_deg, float), np.asarray(az_deg, float)
    r = np.floor((STRIP_EL_DEG[0] - el) / (STRIP_EL_DEG[0] - STRIP_EL_DEG[1]) * rows).astype(np.int64)
    c = np.floor(((az - azimuth0_deg) % 360.0) / 360.0 * W).astype(np.int64) % W
    ok = (r >= 0) & (r < rows)
    out = np.full(el.shape + strip.shape[2:], fill, strip.dtype)
    out[ok] = strip[r[ok], c[ok]]
    return out


def disc_frame(shell_record: Dict[str, Any], terrain_record: Dict[str, Any]) -> Dict[str, Any]:
    """The disc's map of directions from a shell's record (``..._station_scape_shell.json``) and its terrain's
    (``..._station_scape_terrain.json``): {"size", "rpx", "fr", "table" (rad from straight down, over the azimuth)}."""
    from .shell import _old_knee
    t = shell_record.get("texture") or {}
    if shell_record.get("texture_kind") != "disc" or not t.get("knee_table_deg"):
        raise ValueError("the shell is not on the terrain's disc")
    S = int(t["texture_px"])
    rpx, _, fr = _old_knee(terrain_record, S)
    return {"size": S, "rpx": rpx, "fr": fr, "table": np.radians(90.0 + np.asarray(t["knee_table_deg"], float))}


def disc_directions(frame: Dict[str, Any], rows: Optional[Tuple[int, int]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(elevation deg, azimuth deg, inside the disc) of the disc's texels in ``rows`` (all by default)."""
    from .shell import theta_of_rho
    S, rpx = frame["size"], frame["rpx"]
    r0, r1 = rows or (0, S)
    c = S / 2.0
    x, y = np.meshgrid(np.arange(S) + 0.5 - c, c - (np.arange(r0, r1) + 0.5))
    rho, ph = np.hypot(x, y), np.arctan2(x, y)
    th = theta_of_rho(rho, ph, rpx, frame["table"], frame["fr"])
    return np.degrees(th) - 90.0, np.degrees(ph) % 360.0, rho <= rpx


def labels_on_disc(strip: np.ndarray, frame: Dict[str, Any], azimuth0_deg: float = 0.0, fill=0, band: int = 1024) -> np.ndarray:
    """The strip's values on the disc (size x size [, channels]): every texel its direction's; ``fill`` outside the
    strip's elevations and outside the disc (the cells, the border)."""
    S = frame["size"]
    out = np.full((S, S) + strip.shape[2:], fill, strip.dtype)
    for r0 in range(0, S, band):
        el, az, inside = disc_directions(frame, (r0, min(S, r0 + band)))
        v = lookup(strip, el, az, azimuth0_deg, fill)
        v[~inside] = fill
        out[r0:r0 + band] = v
    return out


def _el_az(d: np.ndarray, east, north, up) -> Tuple[np.ndarray, np.ndarray]:
    e, n, u = d @ np.asarray(east, float), d @ np.asarray(north, float), d @ np.asarray(up, float)
    return np.degrees(np.arcsin(np.clip(u, -1.0, 1.0))), np.degrees(np.arctan2(e, n)) % 360.0


def _range_at(rng: np.ndarray, el: np.ndarray, az: np.ndarray, azimuth0_deg: float) -> np.ndarray:
    H, W = rng.shape
    r = np.clip(np.floor((90.0 - el) / 180.0 * H).astype(np.int64), 0, H - 1)
    c = np.floor(((az - azimuth0_deg) % 360.0) / 360.0 * W).astype(np.int64) % W
    v = rng[r, c].astype(np.float64)
    return np.where(np.isfinite(v) & (v > 0), v, FAR_M)


def frame_directions(camera, R: np.ndarray, C: Sequence[float], pivot: Sequence[float], east, north, up,
                     rng: Optional[np.ndarray] = None, azimuth0_deg: float = 0.0, scale: float = 1.0,
                     rows: Optional[Tuple[int, int]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(elevation, azimuth) from the pivot (deg) of what each pixel of a frame shows: the pixel's ray (``camera`` a
    pycolmap camera, ``R`` its rotation from the block, ``C`` its center) to the panorama's depth ``rng`` (the center
    depth image: m from the pivot, inf sky, 0 none) along it.  ``scale`` < 1 for a reduced frame; ``rows`` for a part.

    The depth is not known before the direction is: ``SWEEPS`` passes, each taking the depth at the direction the
    last one found (from the ray's own direction at first - the far answer); they agree at once where the depth
    changes slowly, and at a depth step the pixel settles on one side of it."""
    W, H = max(1, int(round(camera.width * scale))), max(1, int(round(camera.height * scale)))
    r0, r1 = rows or (0, H)
    x, y = np.meshgrid((np.arange(W) + 0.5) / scale, (np.arange(r0, r1) + 0.5) / scale)
    n = np.asarray(camera.cam_from_img(np.stack([x.ravel(), y.ravel()], axis=1)), float)[:, :2]
    d = np.concatenate([n, np.ones((len(n), 1))], axis=1)
    d /= np.linalg.norm(d, axis=1)[:, None]
    d = d @ np.asarray(R, float)                              # R^T d: the block's frame
    c = np.asarray(C, float) - np.asarray(pivot, float)
    b, cc = d @ c, float(c @ c)
    el, az = _el_az(d, east, north, up)
    if rng is not None:
        for _ in range(SWEEPS):
            r = np.maximum(_range_at(rng, el, az, azimuth0_deg), np.sqrt(cc) * 1.001)
            t = -b + np.sqrt(np.maximum(b * b - (cc - r * r), 0.0))        # |c + t d| = r, ahead of the camera
            X = c + t[:, None] * d
            el, az = _el_az(X / np.linalg.norm(X, axis=1)[:, None], east, north, up)
    return el.reshape(r1 - r0, W), az.reshape(r1 - r0, W)


def labels_in_frame(strip: np.ndarray, camera, R, C, pivot, east, north, up, rng: Optional[np.ndarray] = None,
                    azimuth0_deg: float = 0.0, scale: float = 1.0, fill=0, band: int = 512) -> np.ndarray:
    """The strip's values in a frame's own pixels (see :func:`frame_directions`); ``fill`` where the frame looks
    outside the strip's elevations."""
    W, H = max(1, int(round(camera.width * scale))), max(1, int(round(camera.height * scale)))
    out = np.full((H, W) + strip.shape[2:], fill, strip.dtype)
    for r0 in range(0, H, band):
        el, az = frame_directions(camera, R, C, pivot, east, north, up, rng, azimuth0_deg, scale, (r0, min(H, r0 + band)))
        out[r0:r0 + band] = lookup(strip, el, az, azimuth0_deg, fill)
    return out


def strip_record(ods_record: Dict[str, Any], width: int = STRIP_WIDTH) -> Dict[str, Any]:
    """What a painted strip needs beside it to be read later, from the panorama's record (``ods.json``)."""
    st = ods_record.get("station") or {}
    rows, _ = strip_shape(width)
    R = np.asarray(st.get("R_block_from_enu") or np.eye(3), float)
    return {"station": st.get("station"), "width": int(width), "rows": int(rows), "elevation_deg": list(STRIP_EL_DEG),
            "azimuth_of_column_0_deg": float(ods_record.get("azimuth_of_column_0_deg") or 0.0),
            "direction": "pixel (row, column) centers: elevation = 30 - (row + 0.5) / rows * 38 deg; azimuth = "
                         "azimuth_of_column_0 + (column + 0.5) / width * 360 deg east of north; from the pivot",
            "pivot_block_m": st.get("pivot_block_m"), "east_block": st.get("east_block") or R[:, 0].tolist(),
            "north_block": st.get("north_block") or R[:, 1].tolist(), "up_block": st.get("up_block") or R[:, 2].tolist(),
            "images": list(st.get("images") or []), "codes": {"0": "not labeled", "1": "sky", "2": "terrain"}}
