"""
rpp.ibr.lr_sway - the left-right sway of a stereo pair: a looping video whose camera swings from the left frame to the
right frame and back (1.1.0).

Christian, 2 Dec 2026: "render a 2x downsampled [video] of the perspective oscillating between the left and right frames
of a stereo pair ... starts in the left frame and follows a simple harmonic oscillator's motion to the right frame's
perspective and back to make a loop ... The virtual camera on the left and right extremes would be the exact projection
of the left frame and the same with the right ... a linear interpolation between the camera params."  MP4, not GIF
(Christian, 2 Dec 20:44).  The study: claude/study-2026-12-02-left-right-sway-....

**The motion.**  Frame k of N is at s = (1 - cos(2 pi k / N)) / 2: s = 0 is the left camera, s = 1 (k = N/2) the right
one.  The camera at s: center (1 - s) C_L + s C_R, rotation slerp(R_L, R_R, s), every camera parameter (1 - s) p_L + s p_R
(the two eyes share the camera model type, so the parameter vectors line up).

**How a frame is drawn (the study's way 3, done by warping).**  Each eye's pixels at the video's size are cast once on
the station's full 3D model (terrain, horizon shell, rover; :class:`rpp.ibr.frame_views.Model`): every pixel becomes a
point with the frame's own color.  A video frame projects the two eyes' points through the virtual camera (a z-buffer:
the nearest surface at each pixel wins, the points within :data:`SAME_SURFACE` of it are averaged) and blends the eyes
(1 - s) : s, each eye's weight falling to 0 at its frame's edge (:data:`FEATHER`).  Cracks one pixel wide are closed from
their neighbors; what neither frame sees is taken from the model (way 1) for those pixels only.  So the model is cast
twice per pair, not once per video frame - the warping is what makes way 3 cheaper than ways 1 and 2, which cast every
pixel of every frame.  At s = 0 and s = 1 the frame is the eye's own picture (downsampled), exactly.  The frames'
black padding (subframes, reduced frames) stays black, its edge moving in a straight line from the left frame's place to
the right frame's (Christian, 2 Dec 21:17 / 21:37; :func:`padding_at`: the frames' data regions as convex polygons).

**Brightness.**  The eyes' levels can differ (their exposures and the radiance scaling); a ratio k per channel (right
over left, from the pixels both frames see) brings both to a common level that moves from the left's at s = 0 to the
right's at s = 1, so the video does not flicker and the ends stay the frames' own colors.

    python -m rpp.ibr.lr_sway STATION_FOLDER [PREFIX] [--frames 96] [--fps 24] [--shrink 2] [--loops 1] [--only LEFT_STEM]

writes ``photometry_jpg/<left frame>_lr_sway.mp4`` for every stereo pair of the station's photometric cube (the cube's
cameras, 1.1.0) and the record ``lr_sway.json``.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

log = logging.getLogger("rpp.ibr")
PathLike = Union[str, Path]

SWAY_SUFFIX = "_lr_sway.mp4"
RECORD = "lr_sway.json"
FRAMES = 96                     # video frames in one period (one swing out and back) ...
FPS = 24                        # ... at this rate: a 4 s period (Christian, 2 Dec 22:12; 3 s at 21:25 and 21:46)
SHRINK = 2                      # the video at 1/SHRINK of the frame's size (Christian: "2x downsampled")
# An MP4 has no "loop forever" flag (a GIF or animated WebP has): looping is the player's (VLC's repeat, the Windows
# player's repeat, <video loop> in a page).  The file holds one period, seamless: its last frame leads into its first.
LOOPS = 1                       # periods written into the file (more for a player that cannot repeat)
SAME_SURFACE = (0.03, 0.02)     # points within (relative, absolute m) of the nearest at a pixel are the same surface
OCCLUDE_PX = 1                  # a point is hidden by a surface within this many pixels of it ...
OCCLUDE_RATIO = 1.15            # ... nearer by this factor (ground seen at a low angle changes range by a few % a pixel)
EDGE_PX = 3                     # an eye's pixels within this of a depth edge ...
EDGE_RATIO = 1.15               # ... (a range step of this factor) ...
EDGE_WEIGHT = 0.01              # ... count this much (see Eye)
FEATHER = 0.04                  # an eye's weight rises from 0 at its frame's edge over this share of the frame's width
GAP_FILL_SHARE = 0.5            # an eye's empty pixel with this share of its 5 x 5 neighbors filled is a gap (see
GAP_FILL_PASSES = 2             # _close_gaps), filled this many times over
BORDER_PX = 2                   # each frame's outermost pixels are not used
# 3 Dec 2026 (Christian: "for the videos, render and fill the non-valid pixels. Make this option easy to turn off"): the
# frames' padding (subframes, reduced frames, the corners cut off) is drawn from the station's full 3D model like any
# pixel neither frame sees, at the ends too.  Off (--keep-padding, or FILL_PADDING = False): black, its edge moving in a
# straight line from the left frame's place to the right frame's, as before.  Pixels the camera model has no ray for
# stay black either way.
FILL_PADDING = True
END_RING_LIKE_THE_REST = True   # 3 Dec 2026: ... at the two end frames either (their rim as the next frame has it)
CRACK_MIN_NEIGHBORS = 4         # an empty pixel with at least this many of its 8 neighbors filled takes their mean
LEVEL_RANGE = (12, 243)         # pixels used for the eyes' level ratio: neither dark nor near white in any channel
CRF = 23                        # H.264 quality (ffmpeg's libx264); 1.1.4.dev17 (Christian, 14 Dec 2026): 23, was 18 - 2.5 MB instead of 6.1 for a 1280x960 sway


# ------------------------------------------------------------------------------------------- the camera
def sway_s(k: int, n: int) -> float:
    """The position of frame ``k`` of ``n`` between the left (0) and the right (1) camera: simple harmonic."""
    return float((1.0 - np.cos(2.0 * np.pi * k / n)) / 2.0)


def virtual_camera(cam_l, R_l: np.ndarray, C_l: np.ndarray, cam_r, R_r: np.ndarray, C_r: np.ndarray, s: float):
    """(camera, R_cam_from_block, C_block) at ``s`` between the left (0) and right (1) eye."""
    import pycolmap
    from scipy.spatial.transform import Rotation, Slerp
    if str(cam_l.model) != str(cam_r.model):
        raise ValueError(f"the eyes have different camera models: {cam_l.model} and {cam_r.model}")
    p = (1.0 - s) * np.asarray(cam_l.params, float) + s * np.asarray(cam_r.params, float)
    cam = pycolmap.Camera(model=cam_l.model, width=int(cam_l.width), height=int(cam_l.height), params=p)
    if s <= 0.0:
        return cam, np.asarray(R_l, float), np.asarray(C_l, float)
    if s >= 1.0:
        return cam, np.asarray(R_r, float), np.asarray(C_r, float)
    rot = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([np.asarray(R_l, float), np.asarray(R_r, float)])))([s])
    C = (1.0 - s) * np.asarray(C_l, float) + s * np.asarray(C_r, float)
    return cam, rot.as_matrix()[0], C


def _project(cam, R: np.ndarray, C: np.ndarray, X: np.ndarray, scale: float):
    """Pixel coordinates (at ``scale``) and ranges of the block points ``X``; ok = in front of the camera."""
    Xc = (np.asarray(X, float) - np.asarray(C, float)) @ np.asarray(R, float).T
    z = Xc[:, 2]
    ok = z > 1e-6
    uv = np.full((len(X), 2), -1.0)
    if ok.any():
        uv[ok] = np.asarray(cam.img_from_cam(Xc[ok] / z[ok, None]), float) * scale       # as rpp.ibr.ods does
    ok &= np.all(np.isfinite(uv), axis=1)
    return uv, np.linalg.norm(Xc, axis=1), ok


# ------------------------------------------------------------------------------------------- an eye
class Eye:
    """One frame of the pair at the video's size: its colors, its pixels' points on the model, its edge weights."""

    def __init__(self, model, camera, R: np.ndarray, C: np.ndarray, image: np.ndarray, scale: float,
                 no_data: Optional[np.ndarray] = None, chunk: int = 1_000_000):
        import cv2
        from .raycast import pixel_rays
        self.camera, self.R, self.C, self.scale = camera, np.asarray(R, float), np.asarray(C, float), float(scale)
        _, d_world, valid = pixel_rays(camera, self.R, scale)
        H, W = valid.shape
        self.shape = (H, W)
        self.image = cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA) if image.shape[:2] != (H, W) else image.copy()
        ok = valid.copy()
        nd = np.zeros((H, W), bool)
        if no_data is not None:
            nd = no_data if no_data.shape == (H, W) else cv2.resize(no_data.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 1e-3
            ok &= ~nd
        self.frame_ok = ok.copy()                       # the frame's own pixels (the ends of the sway show them all)
        b = BORDER_PX                                   # the frame's outermost rows and columns are dark or blurred:
        if b > 0:                                       # they drew lines where they were warped into the picture
            ok[:b] = ok[-b:] = False
            ok[:, :b] = ok[:, -b:] = False
        self.ok = ok
        # the frame's data region as a convex polygon (its padding cuts straight edges off the frame): the sway's
        # padding is drawn from the two polygons, its edges moving as straight lines (Christian, 2 Dec 21:37)
        self.data_polygon = data_polygon(~nd) if nd.any() else None
        dw = d_world.reshape(-1, 3)
        rng = np.zeros(len(dw), np.float32)
        for a in range(0, len(dw), chunk):
            _, rng[a:a + chunk] = model.draw_rays(self.C, dw[a:a + chunk], with_range=True)
        self.X = (self.C[None] + dw * rng[:, None].astype(float))[ok.reshape(-1)]
        self.colors = self.image.reshape(-1, 3)[ok.reshape(-1)].astype(np.float32)
        dist = cv2.distanceTransform(np.pad(ok, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
        weight = np.clip(dist / max(FEATHER * W, 1.0), 0.0, 1.0)
        # Pixels by a depth edge (the rover's outline against the ground, a rock's top against what is behind it) mix
        # the two surfaces' colors and sit on one of them in depth: warped, they draw a line of the other surface's
        # color.  They count little wherever the other eye sees the place.
        z = np.where(ok, rng.reshape(H, W), np.nan).astype(np.float32)
        zz = np.where(ok, z, 0.0).astype(np.float32)
        ker = np.ones((2 * EDGE_PX + 1, 2 * EDGE_PX + 1), np.uint8)
        zlo = cv2.erode(np.where(ok, z, 1e9).astype(np.float32), ker)
        zhi = cv2.dilate(zz, ker)
        edge = ok & ((zz > zlo * EDGE_RATIO) | (zhi > zz * EDGE_RATIO))
        weight[edge] *= EDGE_WEIGHT
        self.edge_share = float(edge.mean())
        self.weight = weight.reshape(-1)[ok.reshape(-1)].astype(np.float32)


def splat(eye: Eye, cam, R: np.ndarray, C: np.ndarray, scale: float, shape: Tuple[int, int]):
    """The eye's points through a camera: per pixel (mean color (n, 3), mean edge weight (n,), nearest range (n,) - inf
    where the eye has nothing)."""
    H, W = shape
    uv, rng, ok = _project(cam, R, C, eye.X, scale)
    col = np.floor(uv[:, 0]).astype(np.int64)
    row = np.floor(uv[:, 1]).astype(np.int64)
    ok &= (col >= 0) & (col < W) & (row >= 0) & (row < H)
    pix = (row * W + col)[ok]
    r = rng[ok]
    zmin = np.full(H * W, np.inf)
    np.minimum.at(zmin, pix, r)
    # A near surface seen more closely than by its eye spreads its points apart; the farther surface behind it shows
    # through the gaps.  The nearest range within OCCLUDE_PX around each pixel decides what is behind.
    import cv2
    zf = cv2.erode(np.where(np.isfinite(zmin), zmin, 1e9).astype(np.float32).reshape(H, W),
                   np.ones((2 * OCCLUDE_PX + 1, 2 * OCCLUDE_PX + 1), np.uint8)).reshape(-1)
    near = (r <= zmin[pix] * (1.0 + SAME_SURFACE[0]) + SAME_SURFACE[1]) & (r <= zf[pix] * OCCLUDE_RATIO)
    p, c, w = pix[near], eye.colors[ok][near], eye.weight[ok][near]
    n = np.bincount(p, minlength=H * W).astype(np.float32)
    have = n > 0
    out = np.zeros((H * W, 3), np.float32)
    for ch in range(3):
        out[:, ch] = np.bincount(p, weights=c[:, ch], minlength=H * W)
    out[have] /= n[have, None]
    wm = np.zeros(H * W, np.float32)
    wm[have] = np.bincount(p, weights=w, minlength=H * W)[have] / n[have]
    zmin[~have] = np.inf
    return _close_gaps(out, wm, zmin, have, H, W)


def _close_gaps(col: np.ndarray, wm: np.ndarray, z: np.ndarray, have: np.ndarray, H: int, W: int):
    """A surface seen more closely than by its eye leaves gaps of a pixel or two between its points.  An empty pixel
    with at least GAP_FILL_SHARE of its 5 x 5 neighborhood filled takes the neighbors' mean color, edge weight and
    nearest range (twice); the edge of a real hole (a place this eye does not see) has under half of it filled."""
    import cv2
    ker = np.ones((5, 5), np.float32)
    f = have.reshape(H, W).astype(np.float32)
    c = col.reshape(H, W, 3).copy()
    w = wm.reshape(H, W).copy()
    zz = np.where(np.isfinite(z), z, 1e9).astype(np.float32).reshape(H, W)
    for _ in range(GAP_FILL_PASSES):
        nb = cv2.filter2D(f, -1, ker, borderType=cv2.BORDER_CONSTANT)
        gap = (f == 0) & (nb >= GAP_FILL_SHARE * 25.0)
        if not gap.any():
            break
        for ch in range(3):
            sm = cv2.filter2D(c[..., ch] * f, -1, ker, borderType=cv2.BORDER_CONSTANT)
            c[..., ch][gap] = sm[gap] / nb[gap]
        sw = cv2.filter2D(w * f, -1, ker, borderType=cv2.BORDER_CONSTANT)
        w[gap] = sw[gap] / nb[gap]
        zz[gap] = cv2.erode(zz, np.ones((5, 5), np.uint8))[gap]
        f[gap] = 1.0
    z2 = np.where(f > 0, zz, np.inf).reshape(-1).astype(float)
    return c.reshape(-1, 3), w.reshape(-1), z2


def level_ratio(left: Eye, right: Eye) -> np.ndarray:
    """k (3,): the right eye's level over the left's (per channel), from the pixels both see - the right eye's points
    through the left camera against the left frame."""
    H, W = left.shape
    cr, wr, zr = splat(right, left.camera, left.R, left.C, left.scale, left.shape)
    zl = np.full(H * W, np.inf)
    zl[left.ok.reshape(-1)] = np.linalg.norm(left.X - left.C, axis=1)
    cl = left.image.reshape(-1, 3).astype(np.float32)
    both = np.isfinite(zr) & np.isfinite(zl)
    same = both & (wr > 0.5)
    same[both] &= np.abs(zr[both] - zl[both]) <= zl[both] * SAME_SURFACE[0] + SAME_SURFACE[1]
    lo, hi = LEVEL_RANGE
    same &= np.all((cl > lo) & (cl < hi), axis=1) & np.all((cr > lo) & (cr < hi), axis=1)
    if same.sum() < 1000:
        return np.ones(3)
    return np.clip(cr[same].sum(axis=0) / np.maximum(cl[same].sum(axis=0), 1e-6), 0.25, 4.0)


def _end_off(e: "Eye", frame: np.ndarray) -> Optional[float]:
    """The end frame against the eye's own picture, over the pixels the end shows as they are (inside the rim)."""
    from .frame_views import levels_off
    a, b = e.image.copy(), frame.copy()
    a[~e.ok] = 0
    b[~e.ok] = 0
    return levels_off(a, b)


# ------------------------------------------------------------------------------------------- a video frame
def draw(model, left: Eye, right: Eye, s: float, k: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, float]]:
    """The video frame at ``s``: 8-bit BGR at the eyes' size, and its shares {"left", "right", "both", "crack", "model"}."""
    import cv2
    H, W = left.shape
    k = np.ones(3) if k is None else np.asarray(k, float)
    gl = (1.0 - s) + s * k                          # each eye brought to the level (1 - s) left + s right
    gr = (1.0 - s) / k + s
    if s <= 0.0 or s >= 1.0:                        # the ends: the frame itself (its own pixels, at its own level)
        e = left if s <= 0.0 else right
        img = e.image.copy()
        if END_RING_LIKE_THE_REST:
            # 3 Dec 2026 (Christian: "when the videos reach there half way mark and loop back to the beginning a border
            # appears just for those frames then goes back to full frame"): the products' outermost rows and columns
            # are dark (0-6 of 255 on the Navcams) and the frame's no-data mask takes them in; the frames between
            # black only the padding polygon (padding_at, which the 2-pixel rim does not move) and fill the rim from
            # the eyes and the model - so the two end frames alone showed a dark border.  The ends now black the same
            # polygon and take what lies inside it but outside the frame's used pixels (the rim, BORDER_PX) from the
            # frame drawn a hair off the end (the same eye, the same camera); the rest is the frame exactly
            pad = padding_at(left, right, 0.0 if s <= 0.0 else 1.0)
            fill = ~pad & ~e.ok
            if fill.any():
                mid, _ = draw(model, left, right, 1e-6 if s <= 0.0 else 1.0 - 1e-6, k)
                img[fill] = mid[fill]
            if FILL_PADDING and pad.any():               # 3 Dec 2026: the padding rendered from the model too
                img[pad] = _model_fill(model, e.camera, e.R, e.C, e.scale, np.flatnonzero(pad.reshape(-1)), W)
            else:
                img[pad] = 0
        else:
            fill = np.zeros(e.ok.shape, bool)
            img[~e.frame_ok] = 0                        # the frame's padding and the pixels its model cannot undistort
        return img, {"left": float(s <= 0.0), "right": float(s >= 1.0), "both": 0.0, "crack": 0.0, "model": 0.0,
                     "padding": round(float((img.max(axis=2) == 0).mean()), 4), "rim_from_the_next_frame": int(fill.sum())}
    cam, R, C = virtual_camera(left.camera, left.R, left.C, right.camera, right.R, right.C, s)
    cl, wl, zl = splat(left, cam, R, C, left.scale, (H, W))
    cr, wr, zr = splat(right, cam, R, C, right.scale, (H, W))
    near = np.minimum(zl, zr)
    use_l = np.isfinite(zl) & (zl <= near * (1.0 + SAME_SURFACE[0]) + SAME_SURFACE[1])
    use_r = np.isfinite(zr) & (zr <= near * (1.0 + SAME_SURFACE[0]) + SAME_SURFACE[1])
    a = np.where(use_l, (1.0 - s) * np.maximum(wl, 1e-4), 0.0)
    b = np.where(use_r, s * np.maximum(wr, 1e-4), 0.0)
    tot = a + b
    have = tot > 0
    out = np.zeros((H * W, 3), np.float32)
    out[have] = (a[have, None] * cl[have] * gl + b[have, None] * cr[have] * gr) / tot[have, None]
    img = out.reshape(H, W, 3)
    filled = have.reshape(H, W).astype(np.float32)
    crack = np.zeros((H, W), bool)
    if (~have).any():
        ker = np.ones((3, 3), np.float32)
        nb = cv2.filter2D(filled, -1, ker, borderType=cv2.BORDER_CONSTANT)
        crack = (filled == 0) & (nb >= CRACK_MIN_NEIGHBORS)
        if crack.any():
            sums = np.stack([cv2.filter2D(img[..., ch] * filled, -1, ker, borderType=cv2.BORDER_CONSTANT) for ch in range(3)], axis=-1)
            img[crack] = sums[crack] / nb[crack, None]
    pad = padding_at(left, right, s)                   # Christian, 2 Dec 21:17: the padding's edge moves linearly
    if FILL_PADDING:
        pad = np.zeros_like(pad)                       # 3 Dec 2026: ... and is now filled from the model (FILL_PADDING)
    miss = (filled == 0) & ~crack & ~pad
    if miss.any():
        img[miss] = _model_fill(model, cam, R, C, left.scale, np.flatnonzero(miss.reshape(-1)), W)
    img[pad] = 0
    n = float(H * W)
    shares = {"left": round(float((use_l & ~use_r).sum()) / n, 4), "right": round(float((use_r & ~use_l).sum()) / n, 4),
              "both": round(float((use_l & use_r).sum()) / n, 4), "crack": round(float(crack.sum()) / n, 4),
              "model": round(float(miss.sum()) / n, 4), "padding": round(float(pad.sum()) / n, 4)}
    return np.clip(np.rint(img), 0, 255).astype(np.uint8), shares


def data_polygon(data: np.ndarray, tol_px: float = 1.5) -> Optional[np.ndarray]:
    """The convex polygon (n, 2) of x, y pixel corners around the largest data region of a frame (True = data)."""
    import cv2
    cnts, _ = cv2.findContours(data.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    poly = cv2.approxPolyDP(hull, tol_px, True).reshape(-1, 2).astype(np.float64)
    H, W = data.shape
    poly[:, 0] = np.where(poly[:, 0] <= 3, 0.0, np.where(poly[:, 0] >= W - 4, float(W), poly[:, 0] + 0.5))
    poly[:, 1] = np.where(poly[:, 1] <= 3, 0.0, np.where(poly[:, 1] >= H - 4, float(H), poly[:, 1] + 0.5))
    return poly                                         # corners on the frame's border snapped to it


def _edge_normals(poly: np.ndarray) -> np.ndarray:
    e = np.roll(poly, -1, axis=0) - poly
    n = np.stack([e[:, 1], -e[:, 0]], axis=1)
    L = np.linalg.norm(n, axis=1)
    return n[L > 1e-9] / L[L > 1e-9, None]


def padding_at(left: Eye, right: Eye, s: float) -> np.ndarray:
    """The video frame's padding (black) at ``s``.  Each frame's data region is a convex polygon; the region at ``s`` is
    the one whose support (its farthest reach in each direction) is (1 - s) of the left's + s of the right's, in the
    directions of both polygons' edges - so each straight padding edge moves as a straight line from the left frame's
    place (s = 0) to the right frame's (s = 1).  When the two polygons have the same corners, the corners themselves
    move in straight lines (one straight edge between two corners, Christian 21:37).  An eye without padding counts as
    the whole frame."""
    import cv2
    H, W = left.shape
    pl, pr = left.data_polygon, right.data_polygon
    if pl is None and pr is None:
        return np.zeros((H, W), bool)
    rect = np.array([[0.0, 0.0], [W, 0.0], [W, H], [0.0, H]])
    pl = rect if pl is None else pl
    pr = rect if pr is None else pr
    if len(pl) == len(pr):
        # the same corners in both frames: each corner moves straight, so does each edge between two corners
        shifts = [np.roll(pr, -k, axis=0) for k in range(len(pr))]
        cost = [float(np.linalg.norm(pl - q, axis=1).mean()) for q in shifts]
        k = int(np.argmin(cost))
        if cost[k] < 0.1 * float(np.hypot(H, W)):
            poly = (1.0 - s) * pl + s * shifts[k]
            data = np.zeros((H, W), np.uint8)
            cv2.fillPoly(data, [np.rint((poly - 0.5) * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)   # to pixel centers
            return data == 0
    dirs = []
    for n in np.concatenate([_edge_normals(pl), _edge_normals(pr)]):
        if all(float(n @ m) < np.cos(np.radians(0.5)) for m in dirs):
            dirs.append(n)
    xs = np.arange(W) + 0.5
    ys = np.arange(H) + 0.5
    pad = np.zeros((H, W), bool)
    for n in dirs:
        h = (1.0 - s) * float((pl @ n).max()) + s * float((pr @ n).max())
        pad |= (xs[None, :] * n[0] + ys[:, None] * n[1]) > h
    return pad


def _model_fill(model, cam, R: np.ndarray, C: np.ndarray, scale: float, idx: np.ndarray, W: int) -> np.ndarray:
    """The model's colors (way 1) for the pixels ``idx`` (flat, image width ``W``) of the camera at ``scale``."""
    uv = np.stack([(idx % W + 0.5) / scale, (idx // W + 0.5) / scale], axis=1)
    xy = np.asarray(cam.cam_from_img(uv), float)
    d = np.concatenate([xy, np.ones((len(xy), 1))], axis=1)
    bad = ~np.all(np.isfinite(d), axis=1)
    d[bad] = [0, 0, 1]
    d /= np.linalg.norm(d, axis=1)[:, None]
    col = model.draw_rays(np.asarray(C, float), d @ np.asarray(R, float))
    col[bad] = 0
    return col


# ------------------------------------------------------------------------------------------- the video
def ffmpeg_exe() -> Optional[str]:
    """ffmpeg on the PATH, else the one imageio-ffmpeg brings, else None."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:                                            # noqa: BLE001
        return None


class Mp4Writer:
    """Frames (BGR) streamed into an MP4 as they are drawn - none kept in memory: H.264 with ffmpeg when there is one
    (plays in any browser), else OpenCV's MPEG-4 part 2.  ``close(loops)`` repeats the finished period ``loops`` times
    by copying it (no new encoding: N periods are N times the size of one)."""

    def __init__(self, path: PathLike, width: int, height: int, fps: int = FPS):
        import cv2
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.W, self.H, self.fps = width - width % 2, height - height % 2, int(fps)   # yuv420p needs even sizes
        self.exe = ffmpeg_exe()
        self.p = self.vw = None
        if self.exe:
            self.tmp = self.path.with_name(self.path.stem + ".period.mp4")
            cmd = [self.exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{self.W}x{self.H}",
                   "-r", str(self.fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(CRF),
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.tmp)]
            self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            self.codec = "h264"
        else:
            self.tmp = self.path
            self.vw = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), float(self.fps), (self.W, self.H))
            self.codec = "mp4v"
        self.frames: List[np.ndarray] = []              # kept only for OpenCV's writer, which cannot copy a period

    def write(self, frame: np.ndarray) -> None:
        f = np.ascontiguousarray(frame[:self.H, :self.W])
        if self.p is not None:
            self.p.stdin.write(f.tobytes())
        else:
            self.vw.write(f)

    def close(self, loops: int = 1) -> str:
        loops = max(1, int(loops))
        if self.p is not None:
            self.p.stdin.close()
            if self.p.wait() != 0:
                raise RuntimeError(f"ffmpeg failed writing {self.tmp}")
            if loops == 1:
                self.tmp.replace(self.path)
            else:
                cmd = [self.exe, "-y", "-loglevel", "error", "-stream_loop", str(loops - 1), "-i", str(self.tmp),
                       "-c", "copy", "-movflags", "+faststart", str(self.path)]
                rc = subprocess.run(cmd).returncode
                self.tmp.unlink(missing_ok=True)
                if rc != 0:
                    raise RuntimeError(f"ffmpeg failed repeating the period into {self.path}")
        else:
            self.vw.release()
        return self.codec


def write_mp4(frames: Sequence[np.ndarray], path: PathLike, fps: int = FPS, loops: int = LOOPS) -> str:
    """Write the BGR frames (one period) as an MP4, the period ``loops`` times.  Returns the codec used."""
    w = Mp4Writer(path, frames[0].shape[1], frames[0].shape[0], fps)
    reps = 1 if w.p is not None else max(1, int(loops))
    for _ in range(reps):
        for f in frames:
            w.write(f)
    return w.close(loops if w.p is not None else 1)


def sway(model, left: Eye, right: Eye, n: int = FRAMES, writer: Optional["Mp4Writer"] = None,
         keep: bool = False) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """The period's frames - streamed into ``writer`` as they are drawn, kept only with ``keep`` - and a record (level
    ratio, shares, the ends against the frames, seconds per frame)."""
    t0 = time.time()
    k = level_ratio(left, right)
    frames, shares, ends = [], [], {}
    for i in range(n):
        img, sh = draw(model, left, right, sway_s(i, n), k)
        if writer is not None:
            writer.write(img)
        if keep:
            frames.append(img)
        if i in (0, n // 2):
            ends[i] = img
        shares.append(sh)
    mid = shares[1:n // 2] + shares[n // 2 + 1:]
    rec = {"frames": n, "padding_filled_from_the_model": bool(FILL_PADDING), "level_ratio_right_over_left": [round(float(x), 4) for x in k],
           "share_mean": {key: round(float(np.mean([q[key] for q in mid])), 4) for key in mid[0]} if mid else {},
           "model_share_max": round(float(max(q["model"] for q in shares)), 4),
           "end_levels_off": [_end_off(left, ends[0]), _end_off(right, ends[n // 2])],
           "seconds_per_frame": round((time.time() - t0) / n, 2)}
    return frames, rec


def pair_sway(model, eyes: Dict[str, Dict[str, Any]], out: PathLike, n: int = FRAMES, fps: int = FPS,
              shrink: int = SHRINK, loops: int = LOOPS) -> Dict[str, Any]:
    """The sway of one pair.  ``eyes``: {"L"/"R": {"camera", "R", "C", "image" (BGR, any size), "no_data" (optional)}};
    the video's scale is the image's size over the camera's, over ``shrink``."""
    t0 = time.time()
    built = {}
    for e in ("L", "R"):
        q = eyes[e]
        scale = q["image"].shape[1] / float(q["camera"].width) / max(1, shrink)
        built[e] = Eye(model, q["camera"], q["R"], q["C"], q["image"], scale, q.get("no_data"))
    if built["L"].shape != built["R"].shape:
        raise ValueError(f"the eyes differ in size: {built['L'].shape} and {built['R'].shape}")
    cast_s = time.time() - t0
    w = Mp4Writer(out, built["L"].shape[1], built["L"].shape[0], fps)
    if w.p is None:                                 # OpenCV cannot copy a period: keep the frames to write it again
        frames, rec = sway(model, built["L"], built["R"], n, w, keep=loops > 1)
        for _ in range(max(1, loops) - 1):
            for f in frames:
                w.write(f)
        rec["codec"] = w.close(1)
    else:
        _, rec = sway(model, built["L"], built["R"], n, w)
        rec["codec"] = w.close(loops)
    rec.update({"video": Path(out).name, "size": [built["L"].shape[1], built["L"].shape[0]], "fps": fps, "loops": loops,
                "period_s": round(n / float(fps), 3),
                "cast_seconds": round(cast_s, 1), "seconds": round(time.time() - t0, 1),
                "baseline_m": round(float(np.linalg.norm(built["L"].C - built["R"].C)), 4)})
    return rec


# ------------------------------------------------------------------------------------------- a station
def station_sways(folder: PathLike, prefix: str, n: int = FRAMES, fps: int = FPS, shrink: int = SHRINK,
                  only: Optional[Sequence[str]] = None, model=None, loops: int = LOOPS) -> Dict[str, Any]:
    """``photometry_jpg/<left frame>_lr_sway.mp4`` for the stereo pairs of the station's photometric cube."""
    import cv2
    from .frame_views import Model, _pair_key, camera_of
    from .photometry import load_photometry
    from .raycast import PREVIEW_DIR, no_data_mask
    t0 = time.time()
    d = Path(folder)
    by: Dict[Any, Dict[str, Path]] = {}
    for f in sorted((d / "photometry").glob("*.npz")):
        key = _pair_key(f.stem)
        if key is not None:
            by.setdefault(key, {})[f.stem[1:2].upper()] = f
    want = {Path(x).stem for x in only} if only else None
    rows = []
    for key, pair in sorted(by.items()):
        if "L" not in pair or "R" not in pair:
            continue
        if want is not None and pair["L"].stem not in want and pair["R"].stem not in want:
            continue
        eyes, why = {}, None
        for e in ("L", "R"):
            meta = (load_photometry(pair[e]).get("meta") or {})
            img_f = d / PREVIEW_DIR / f"{pair[e].stem}_rad.jpg"
            img = cv2.imread(str(img_f), cv2.IMREAD_COLOR)
            if not meta.get("camera") or meta.get("R_cam_from_block") is None:
                why = "the cube was made before 1.1.0 (no camera in it)"
            elif img is None:
                why = f"no {img_f.name}"
            if why:
                break
            eyes[e] = {"camera": camera_of(meta["camera"]), "R": np.asarray(meta["R_cam_from_block"], float),
                       "C": np.asarray(meta["C_block"], float), "image": img, "no_data": no_data_mask(img_f)}
        if why:
            rows.append({"left": pair["L"].stem, "right": pair["R"].stem, "skipped": why})
            continue
        if model is None:
            model = Model(d, prefix)
        out = d / PREVIEW_DIR / f"{pair['L'].stem}{SWAY_SUFFIX}"
        try:
            row = pair_sway(model, eyes, out, n, fps, shrink, loops)
        except ValueError as exc:
            rows.append({"left": pair["L"].stem, "right": pair["R"].stem, "skipped": str(exc)})
            continue
        rows.append({"left": pair["L"].stem, "right": pair["R"].stem, **row})
        log.info("lr sway %s: %s s", pair["L"].stem, row["seconds"])
    rec = {"station": prefix, "made": time.strftime("%Y-%m-%dT%H:%M:%S"), "frames": n, "fps": fps, "shrink": shrink,
           "seconds": round(time.time() - t0, 1), "pairs": rows}
    (d / RECORD).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="The left-right sway (MP4) of every stereo pair of a station's photometric cube.")
    ap.add_argument("folder")
    ap.add_argument("prefix", nargs="?", default=None)
    ap.add_argument("--frames", type=int, default=FRAMES, help="frames in one period (default %(default)s: 4 s at 24 fps)")
    ap.add_argument("--fps", type=int, default=FPS)
    ap.add_argument("--shrink", type=int, default=SHRINK, help="the video at 1/SHRINK of the frame's size")
    ap.add_argument("--loops", type=int, default=LOOPS, help="periods written into the file (default %(default)s; players repeat it)")
    ap.add_argument("--only", nargs="*", default=None, help="only the pairs with these frames (stems)")
    ap.add_argument("--keep-padding", action="store_true", help="leave the frames' padding black (default: drawn from "
                    "the station's full 3D model, FILL_PADDING)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if a.keep_padding:
        global FILL_PADDING
        FILL_PADDING = False
    prefix = a.prefix
    if prefix is None:
        from .single_sites import _scape_prefix
        prefix = _scape_prefix(Path(a.folder))
    rec = station_sways(a.folder, prefix, a.frames, a.fps, a.shrink, a.only, loops=a.loops)
    done = [r for r in rec["pairs"] if "video" in r]
    print(json.dumps({"station": prefix, "videos": len(done), "skipped": len(rec["pairs"]) - len(done), "seconds": rec["seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
