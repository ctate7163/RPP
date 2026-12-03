"""3 Dec 2026 (Christian: "Put hazcam texture on the ground. Should they get different color params to ensure they
blend well?"): the ground in the rover's own shadow, colored from the frames that see it, relit.

The rover masks take the rover's shadow out of every frame together with the rover (the mask model was taught "not
terrain" for both).  The ground next to the rover - in front of the wheels, where the front Hazcams look - is then
colored by no frame, and the full 3D texture fills it from the edges (a smooth, featureless patch; the frame-vs-render
study of 2 Dec, Sol0477's FLF render).

What is done here, after the texture's own pass, for the texels no frame colored near the rover:

* each of the station's Navcam and front Hazcam frames lets back what its mask took away that is terrain - the
  frame's photometric cube (``photometry/<frame>.npz``, made before the panoramas) says per pixel what the ray meets
  (``surface``: terrain or the rover model, the arm posed) and whether the Sun reaches it (``shadow_all``, the rover
  casting; ``shadow``, the terrain alone).  The rover model's pixels, grown by ``ROVER_GROW_PX``, stay out;
* the rover's shadow in the frame (shadow_all says shadow, shadow does not) is relit by ONE gain per frame and color
  channel: the ratio of the lit ground just outside the modeled shadow's outline to the shadowed ground just inside
  it, median over tiles along the outline (each tile compares neighbors on the same ground).  A shadowed pixel is
  lit by the sky only, so the ratio is (sun + sky) / sky: it differs per channel (the sky's light is not the Sun's
  color), and it is measured in the frame's own linear units, where a ratio means the same at any brightness.  The
  relit shadow is soft across ``EDGE_PX`` of the outline, which the model places within a few pixels;
* the texels are rendered again from those frames only (the texture's own blend and the Hazcam's color match to the
  Navcams, ``fill_colour_match``, both apply), without the hidden-view fallback.

What it cannot give back: the relit ground has the sky's flat light - no Sun-side shading of its ripples - and a rock's
own shadow inside the rover's shadow stays as dark as the gain leaves it."""

from __future__ import annotations

import copy
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger("rpp.ibr")

SHADOW_FILL = True              # the pass is made (station_mesh.terrain_part)
FAMILIES = "NF"                 # the frames that may color the rover's shadow: the Navcams and the front Hazcams
FILL_RADIUS_M = 8.0             # the texels it colors: within this of the mast axis (and every hidden-triangle cell)
ROVER_GROW_PX = 20              # the rover model's pixels in a frame, grown by this (at the frame's full size)
RING_PX = (20, 80)              # the gain's rings: this far inside and outside the modeled shadow's outline
TILE_PX = 160                   # ... compared tile by tile along the outline
TILE_MIN_PX = 300               # a tile counts with this many pixels on each side
MIN_TILES = 6                   # a frame's gain needs this many tiles (else the frame's shadow stays out)
GAIN_RANGE = (1.0, 12.0)        # the gains are kept within this (a Martian rover shadow: about 2-5 in linear units)
EDGE_PX = 24                    # the relit shadow's soft edge (across the modeled outline)
MIN_ADMIT = 0.01                # a frame takes part when this share of its pixels comes back
MAX_FRAMES = 8                  # ... the frames giving back the most, at most this many (each relit copy is held in memory)


def _resize(a: np.ndarray, W: int, H: int) -> np.ndarray:
    import cv2
    if a.shape[1] == W and a.shape[0] == H:
        return a
    return cv2.resize(a, (W, H), interpolation=cv2.INTER_NEAREST)


def shadow_gain(img: np.ndarray, shadow: np.ndarray, lit: np.ndarray, keep_out: np.ndarray, scale: float = 1.0
                ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """The per-channel gain (lit / shadowed) across the outline of ``shadow`` in ``img`` (H, W, 3), from rings
    RING_PX inside and outside it (``lit`` outside; ``keep_out`` never), tile by tile; (None, record) when fewer
    than MIN_TILES tiles hold both sides."""
    import cv2
    r1, r2 = (max(2, int(round(r * scale))) for r in RING_PX)
    T = max(16, int(round(TILE_PX * scale)))
    mn = max(20, int(round(TILE_MIN_PX * scale * scale)))
    sh8 = shadow.astype(np.uint8)
    dI = cv2.distanceTransform(sh8, cv2.DIST_L2, 5)
    dO = cv2.distanceTransform((1 - sh8).astype(np.uint8), cv2.DIST_L2, 5)
    ring_s = shadow & (dI > r1) & (dI < r2) & ~keep_out
    ring_l = lit & ~shadow & (dO > r1) & (dO < r2) & ~keep_out
    H, W = shadow.shape
    rat = []
    for y in range(0, H, T):
        for x in range(0, W, T):
            s1, s2 = ring_s[y:y + T, x:x + T], ring_l[y:y + T, x:x + T]
            if s1.sum() < mn or s2.sum() < mn:
                continue
            p = img[y:y + T, x:x + T].astype(np.float32)
            a, b = np.median(p[s2], axis=0), np.median(p[s1], axis=0)
            if np.all(a > 0) and np.all(b > 0):
                rat.append(a / b)
    rec: Dict[str, Any] = {"tiles": len(rat)}
    if len(rat) < MIN_TILES:
        return None, rec
    lr = np.log(np.asarray(rat, np.float64))
    g = np.exp(np.median(lr, axis=0))
    rec["spread_log"] = [round(float(x), 3) for x in (np.percentile(lr, 75, axis=0) - np.percentile(lr, 25, axis=0))]
    g = np.clip(g, *GAIN_RANGE)
    rec["gain_rgb"] = [round(float(x), 3) for x in g]
    return g.astype(np.float32), rec


def relit_source(src, pm: Dict[str, Any]) -> Tuple[Optional[Any], Dict[str, Any]]:
    """A copy of the source ``src`` that may give the terrain its mask took away (the rover model's pixels still
    out), with the rover's shadow relit; (None, record) when it gives back too little or its gain is not measured.
    ``pm``: the frame's photometric cube (rpp.ibr.photometry.load_photometry)."""
    import cv2
    from .photometry import SHADOW_LIT, SHADOW_SHADOW, SURFACE_ROVER, SURFACE_TERRAIN
    W, H = int(src.W), int(src.H)
    rec: Dict[str, Any] = {"frame": src.name}
    if "shadow_all" not in pm or "surface" not in pm:
        rec["skipped"] = "the photometric cube has no rover shadow (made before 1.1.0)"
        return None, rec
    surf = _resize(np.asarray(pm["surface"]), W, H)
    sh_all = _resize(np.asarray(pm["shadow_all"]), W, H)
    sh_ter = _resize(np.asarray(pm["shadow"]), W, H)
    scale = W / float(pm["surface"].shape[1])
    ter = surf == SURFACE_TERRAIN
    g = max(1, int(round(ROVER_GROW_PX * scale)))
    rov = cv2.dilate((surf == SURFACE_ROVER).astype(np.uint8), np.ones((2 * g + 1, 2 * g + 1), np.uint8)) > 0
    net = src.mask()                                             # True = the mask's terrain
    pad = src.padding()
    usable = ~pad if net is None else (net & ~pad)
    admit = ter & ~rov & ~usable & ~pad
    if src.extra_mask is not None:
        admit &= ~_resize(src.extra_mask.astype(np.uint8), W, H).astype(bool)
    rec["admit_share"] = round(float(admit.mean()), 4)
    if admit.mean() < MIN_ADMIT:
        rec["skipped"] = "its mask took away almost no terrain"
        return None, rec
    rover_shadow = (sh_all == SHADOW_SHADOW) & (sh_ter != SHADOW_SHADOW) & ter
    lit = (sh_all == SHADOW_LIT) & ter
    img = src.rgb()
    gain, grec = shadow_gain(img, rover_shadow, lit, rov | pad, scale)
    rec.update(grec)
    if gain is None:
        rec["skipped"] = "too little lit and shadowed ground side by side to measure the shadow's gain"
        return None, rec
    e = max(2.0, EDGE_PX * scale)
    rs8 = rover_shadow.astype(np.uint8)
    sd = cv2.distanceTransform(rs8, cv2.DIST_L2, 5) - cv2.distanceTransform((1 - rs8).astype(np.uint8), cv2.DIST_L2, 5)
    w = np.clip((sd + e / 2.0) / e, 0.0, 1.0).astype(np.float32)
    w[~admit] = 0.0                                              # only what comes back is relit (the rest as it was)
    f = 1.0 + (gain[None, None, :] - 1.0) * w[..., None]
    if img.dtype == np.uint8:
        new = np.clip(np.rint(img.astype(np.float32) * f), 0, 255).astype(np.uint8)
    else:
        new = (img.astype(np.float32) * f).astype(np.float32)
    s2 = copy.copy(src)
    s2._rgb = np.ascontiguousarray(new)
    s2._low = None
    ok = (usable | admit).astype(np.uint8)
    if src.extra_mask is not None:
        ok &= (~_resize(src.extra_mask.astype(np.uint8), W, H).astype(bool)).astype(np.uint8)
    padded = np.zeros((H + 2, W + 2), np.uint8)
    padded[1:-1, 1:-1] = ok
    s2._dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1].astype(np.float32)
    s2._adopted = False
    s2.shadow_relit = True
    rec["relit_share"] = round(float((w > 0).mean()), 4)
    return s2, rec


def fill_sources(sources: Sequence[Any], photometry_dir: Optional[Path]) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """The relit copies (:func:`relit_source`) of the station's own Navcam and front Hazcam frames."""
    from .photometry import load_photometry
    out, recs = [], []
    if photometry_dir is None:
        return out, recs
    for s in sources:
        if len(out) >= 4 * MAX_FRAMES:
            break
        if getattr(s, "context", False) or s.name[:1] not in FAMILIES:
            continue
        f = Path(photometry_dir) / (Path(s.name).stem + ".npz")
        if not f.is_file():
            continue
        try:
            s2, r = relit_source(s, load_photometry(f))
        except Exception as e:                                  # noqa: BLE001 - that frame left out
            s2, r = None, {"frame": s.name, "failed": f"{type(e).__name__}: {e}"}
        recs.append(r)
        if s2 is not None:
            out.append(s2)
        s.release()                                              # the original's pixels (the texture's pass is done)
    if len(out) > MAX_FRAMES:
        share = {r["frame"]: r.get("admit_share", 0.0) for r in recs}
        out.sort(key=lambda x: -share.get(x.name, 0.0))
        for x in out[MAX_FRAMES:]:
            x._rgb = x._dist = x._low = None
            for r in recs:
                if r["frame"] == x.name:
                    r["skipped"] = f"not among the {MAX_FRAMES} frames giving back the most"
        out = out[:MAX_FRAMES]
    return out, recs


def near_texels(size: int, rpx: float, theta_max: float, knee, C, P, up, cells: Dict[str, Any]) -> np.ndarray:
    """(size, size) bool: the disc's texels whose ray from C meets level ground within FILL_RADIUS_M of the mast
    axis (at the ground's depth below C), and every texel of the hidden triangles' cells."""
    from .station_mesh import _rho_of_theta
    h = max(0.5, float((np.asarray(C, float) - np.asarray(P, float)) @ np.asarray(up, float)) + 2.0)
    th = np.arctan2(FILL_RADIUS_M, h)                            # from straight down
    r_lim = float(_rho_of_theta(np.array([th]), rpx, theta_max, knee)[0])
    ax = (np.arange(size, dtype=np.float32) + 0.5 - size / 2.0) ** 2
    m = (ax[None, :] + ax[:, None]) <= np.float32(r_lim ** 2)
    for (x, y), (w, hh) in zip(cells.get("pos", ()), cells.get("wh", ())):
        m[int(y):int(y + hh), int(x):int(x + w)] = True
    return m


def shadow_fill(scene, sources, args: Dict[str, Any], rgb: np.ndarray, have: np.ndarray, want: np.ndarray,
                photometry_dir: Optional[Path], rows_per_chunk: int = 128) -> Dict[str, Any]:
    """Colors ``want & ~have`` (in place in ``rgb``, ``have``) from the relit frames; the record."""
    from .station_mesh import render_texture
    t0 = time.time()
    todo = want & ~have
    rec: Dict[str, Any] = {"texels_wanted": int(todo.sum())}
    if not todo.any():
        return rec
    srcs, frames = fill_sources(sources, photometry_dir)
    rec["frames"] = frames
    if not srcs:
        rec["texels_colored"] = 0
        return rec
    tex = render_texture(scene, srcs, dict(args, only=todo), None, rows_per_chunk)
    got = todo & (tex["source"] >= 0) & ~tex.get("hidden", np.zeros_like(todo))
    rgb[got] = np.asarray(tex["rgb"])[got].astype(rgb.dtype)
    have |= got
    rec["texels_colored"] = int(got.sum())
    rec["share_of_wanted"] = round(float(got.sum()) / max(1, int(todo.sum())), 4)
    rec["seconds"] = round(time.time() - t0, 1)
    for s in srcs:
        s._rgb = s._low = s._dist = None
    log.info("station mesh: the rover's shadow - %d of %d uncolored texels near the rover colored by %d relit frames (%s) in %.0f s",
             rec["texels_colored"], rec["texels_wanted"], len(srcs),
             ", ".join(f"{f['frame'][:3]} {f.get('gain_rgb')}" for f in frames if "gain_rgb" in f), rec["seconds"])
    return rec
