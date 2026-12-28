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

log = logging.getLogger("rover_photogrammetry.ibr")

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

# 4 Dec 2026, evening (Christian: "Use the comparison of the original and rendered images to know if the process is
# really working and how to improve it"): Sol0474's renders against its frames.  Where the rover's shadow lies by
# Betty's Rock the full 3D ground and the panorama were smeared streaks: the station's masks take the shadow out,
# and 68 context frames of four other stations, 10 - 20 m off and at grazing angles, colored that ground before the
# relit pass above came (it found 17 texels left to color).  The frame's own pixels, relit, are far better - but one
# gain per frame left bright rims along the modeled outline (it is a few pixels off, and the 24 px soft edge put the
# gain on lit pixels), dark rims of half-lit penumbra, and patches lighter or darker than their lit neighbors (the
# sky the shadowed ground sees is not the same by the rover and in the open).  RELIGHT (relight_factors):
SNAP_BAND_PX = 16               # the modeled outline is snapped to the frame's own within this: a pixel of the band is
SNAP_RING_PX = 48               #   shadow when its log brightness is under the middle of the shadowed and lit levels
SNAP_SIGMA_PX = 40              #   of the rings this wide beyond the band, smoothed over this
GAIN_FIELD = True               # the gain varies over the shadow: Laplace's equation in log gain from the outline's
GAIN_RING_PX = (6, 30)          #   local lit / shadowed ratio (rings this far either side of the snapped outline,
GAIN_RING_SIGMA_PX = 24         #   smoothed over this; outline points with less support than GAIN_MIN_SUPPORT on
GAIN_MIN_SUPPORT = 0.12         #   either side are no boundary), solved on a grid of GAIN_FIELD_STEP px and held
GAIN_FIELD_STEP = 8             #   within GAIN_FIELD_CLAMP x the outline's median gain
GAIN_FIELD_CLAMP = (0.8, 1.25)
PENUMBRA_PX = 3.0               # within this of the snapped outline the gain is the local lit level over the pixel's
#                                 own (smoothed over 1 px; within 1 and the field's gain): the half-lit penumbra
SMALL = 4                       # the smooth levels are taken at 1 / SMALL of the frame (memory: a Hazcam is 5120 px)
GIVE_BACK_CHROMA = 0.25         # a pixel the mask took away comes back only with its log(R / B) within this of the
#                                 shadowed regolith's by the outline: rover hardware the model lacks or misplaces (a
#                                 wheel of an unposed suspension) is near neutral.  Sol0474 FLF: regolith R / B 1.45;
#                                 3 % of the shadow's pixels and 57 % of the dark rover pixels beyond it
# Sol0474 NLF_0474_0709026308, relit ground just inside the outline over lit ground just outside, per 128 px tile:
# one gain (3 Dec) median 1.04 - 1.05, a quarter of the tiles more than 12 - 15 % off; RELIGHT 0.97 - 0.98, 5 - 8 %.
RELIGHT_SOURCES = True          # the station's own Navcam and front Hazcam frames are relit as the panorama's sources
#                                 (rover_photogrammetry.ibr.ods.render_station, the rover masked out): the panorama, the full 3D texture
#                                 and the frame renders all take the relit ground; the pass above is then not made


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


def _masked_blur(v: np.ndarray, m: np.ndarray, sigma: float) -> Tuple[np.ndarray, np.ndarray]:
    """(the mean of ``v`` over the pixels ``m``, Gaussian-weighted by ``sigma``; the weight)."""
    import cv2
    mf = m.astype(np.float32)
    w = cv2.GaussianBlur(mf, (0, 0), sigma)
    if v.ndim == 3:
        a = cv2.GaussianBlur(v * mf[..., None], (0, 0), sigma)
        if a.ndim == 2:
            a = a[..., None]
        return a / np.maximum(w, 1e-6)[..., None], w
    a = cv2.GaussianBlur(v * mf, (0, 0), sigma)
    return a / np.maximum(w, 1e-6), w


def _sample(small: np.ndarray, ys: np.ndarray, xs: np.ndarray, f: float) -> np.ndarray:
    """Bilinear samples of a map made at 1 / ``f`` of the frame (area-averaged) at the frame's pixels (ys, xs)."""
    from scipy.ndimage import map_coordinates
    cy = (ys.astype(np.float32) + 0.5) / f - 0.5
    cx = (xs.astype(np.float32) + 0.5) / f - 0.5
    if small.ndim == 2:
        return map_coordinates(small, [cy, cx], order=1, mode="nearest")
    return np.stack([map_coordinates(small[..., c], [cy, cx], order=1, mode="nearest") for c in range(small.shape[2])], axis=1)


def _down(a: np.ndarray, H: int, W: int, f: int) -> np.ndarray:
    import cv2
    return cv2.resize(a.astype(np.float32), (max(1, W // f), max(1, H // f)), interpolation=cv2.INTER_AREA)


def _signed_distance(m: np.ndarray) -> np.ndarray:
    """Positive inside ``m``, negative outside (pixels)."""
    import cv2
    m8 = m.astype(np.uint8)
    return cv2.distanceTransform(m8, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m8, cv2.DIST_L2, 5)


def _harmonic(inside: np.ndarray, fixed: np.ndarray, values: np.ndarray, pull: np.ndarray) -> np.ndarray:
    """Laplace's equation on the cells ``inside`` (bool grid), held (strongly) at ``values`` on the cells ``fixed``,
    with a faint pull to ``pull`` (3,) everywhere; per channel.  (cells, 3) for np.nonzero(inside)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    ci, cj = np.nonzero(inside)
    n = len(ci)
    idx = -np.ones(inside.shape, np.int64)
    idx[ci, cj] = np.arange(n)
    rows, cols, vals = [], [], []
    diag = np.zeros(n)
    h0, w0 = inside.shape
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ni, nj = ci + di, cj + dj
        inb = (ni >= 0) & (ni < h0) & (nj >= 0) & (nj < w0)
        ni_, nj_ = np.clip(ni, 0, h0 - 1), np.clip(nj, 0, w0 - 1)
        unk = inb & inside[ni_, nj_]
        diag += unk
        rows.append(np.flatnonzero(unk))
        cols.append(idx[ni_[unk], nj_[unk]])
        vals.append(-np.ones(int(unk.sum())))
    wf = np.where(fixed[ci, cj], 50.0, 0.0)
    M = coo_matrix((np.concatenate(vals + [diag + wf + 1e-3]), (np.concatenate(rows + [np.arange(n)]),
                                                               np.concatenate(cols + [np.arange(n)]))), shape=(n, n)).tocsc()
    out = np.zeros((n, values.shape[-1]))
    for c in range(values.shape[-1]):
        out[:, c] = spsolve(M, wf * values[ci, cj, c] + 1e-3 * float(pull[c]))
    return out


def relight_factors(img: np.ndarray, pm: Dict[str, Any], usable: np.ndarray, keep_out: np.ndarray
                    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """4 Dec 2026, evening (see RELIGHT above): the factors that relight the rover's shadow in the frame ``img``
    (H, W, 3) - the modeled outline snapped to the frame's own, the gain a harmonic field from the outline's local
    ratios, the penumbra pixel by pixel.  ``usable``: the mask's terrain; ``keep_out``: never (padding, head hardware).
    ({"shape", "core" packed bits, "field" (h, w, 3) gains on a grid of "step" px, "pen_idx", "pen_f",
    "admit" packed bits: the pixels given back}, record) or (None, record)."""
    import cv2
    from .photometry import SHADOW_LIT, SHADOW_SHADOW, SURFACE_ROVER, SURFACE_TERRAIN
    H, W = img.shape[:2]
    rec: Dict[str, Any] = {}
    if "shadow_all" not in pm or "surface" not in pm:
        rec["skipped"] = "the photometric cube has no rover shadow (made before 1.1.0)"
        return None, rec
    scale = W / float(np.asarray(pm["surface"]).shape[1])
    surf = _resize(np.asarray(pm["surface"]), W, H)
    sh_all = _resize(np.asarray(pm["shadow_all"]), W, H)
    sh_ter = _resize(np.asarray(pm["shadow"]), W, H)
    ter = surf == SURFACE_TERRAIN
    g = max(1, int(round(ROVER_GROW_PX * scale)))
    rov = cv2.dilate((surf == SURFACE_ROVER).astype(np.uint8), np.ones((2 * g + 1, 2 * g + 1), np.uint8)) > 0
    del surf
    model = (sh_all == SHADOW_SHADOW) & (sh_ter != SHADOW_SHADOW) & ter
    lit = (sh_all == SHADOW_LIT) & ter
    del sh_all, sh_ter
    out_ = rov | keep_out
    if not model.any():
        rec["skipped"] = "no rover shadow in the frame"
        return None, rec
    gain0, grec = shadow_gain(img, model, lit, out_, scale)
    rec.update(grec)
    if gain0 is None:
        rec["skipped"] = "too little lit and shadowed ground side by side to measure the shadow's gain"
        return None, rec
    f = max(1, int(round(SMALL * scale))) if scale >= 1 else SMALL
    f = max(1, min(f, 8))
    lum = img.astype(np.float32).mean(axis=2)
    l_full = np.log(np.maximum(lum, 1e-3))
    del lum
    small_rgb = cv2.resize(img.astype(np.float32), (max(1, W // f), max(1, H // f)), interpolation=cv2.INTER_AREA)
    logi_s = np.log(np.maximum(small_rgb, 1e-3))
    l_s = np.log(np.maximum(small_rgb.mean(axis=2), 1e-3))
    del small_rgb
    # 1. the outline snapped to the frame's own within SNAP_BAND_PX
    sd = _signed_distance(model)
    B = SNAP_BAND_PX * scale
    Rg = SNAP_RING_PX * scale
    inner = model & (sd > B) & (sd < B + Rg) & ~out_
    outer = lit & (sd < -B) & (sd > -(B + Rg)) & ~out_
    Ls, ws = _masked_blur(l_s, _down(inner, H, W, f) > 0.5, SNAP_SIGMA_PX * scale / f)
    Ll, wl = _masked_blur(l_s, _down(outer, H, W, f) > 0.5, SNAP_SIGMA_PX * scale / f)
    band = (np.abs(sd) <= B) & ter & ~out_
    by, bx = np.nonzero(band)
    refined = model.copy()
    if len(by):
        ls_b, ll_b = _sample(Ls, by, bx, f), _sample(Ll, by, bx, f)
        ok_b = (_sample(ws, by, bx, f) > 0.02) & (_sample(wl, by, bx, f) > 0.02)
        cls = np.zeros((H, W), np.uint8)
        cls[by, bx] = (l_full[by, bx] < 0.5 * (ls_b + ll_b)).astype(np.uint8)
        cls = cv2.morphologyEx(cls, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cls = cv2.morphologyEx(cls, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        refined[by[ok_b], bx[ok_b]] = cls[by[ok_b], bx[ok_b]]
        del cls
    refined &= ter
    del sd, inner, outer, band, Ls, Ll, ws, wl
    rec["snapped_px"] = int((refined != model).sum())
    del model
    # 2. the gain: harmonic in log, from the local ratios across the snapped outline
    sd = _signed_distance(refined)
    r1, r2 = GAIN_RING_PX[0] * scale, GAIN_RING_PX[1] * scale
    ring_s = refined & (sd > r1) & (sd < r2) & ~out_
    ring_l = lit & ~refined & (sd < -r1) & (sd > -r2) & ~out_
    sig = GAIN_RING_SIGMA_PX * scale / f
    L3, wl3 = _masked_blur(logi_s, _down(ring_l, H, W, f) > 0.5, sig)
    S3, ws3 = _masked_blur(logi_s, _down(ring_s, H, W, f) > 0.5, sig)
    del ring_s, ring_l, logi_s
    step = max(1, int(round(GAIN_FIELD_STEP * scale)))
    k = max(1, step // f)                                        # the field's grid: k cells of the small maps
    hs, wsz = L3.shape[0] // k, L3.shape[1] // k
    if hs < 2 or wsz < 2:
        k, hs, wsz = 1, L3.shape[0], L3.shape[1]

    def grid(a):
        a = a[:hs * k, :wsz * k]
        return a.reshape(hs, k, wsz, k, *a.shape[2:]).mean(axis=(1, 3))
    lr = L3 - S3
    good = (wl3 > GAIN_MIN_SUPPORT) & (ws3 > GAIN_MIN_SUPPORT)
    edge_s = _down((np.abs(sd) <= 2.5) & refined, H, W, f) > 0
    bnd = edge_s & good
    g_med = np.median(lr[bnd], axis=0) if bnd.sum() >= 8 else np.log(gain0)
    cnt = grid(bnd.astype(np.float32))
    val = grid(np.where(bnd[..., None], lr, 0.0)) / np.maximum(cnt, 1e-6)[..., None]
    fixed = cnt > 0
    in_g = (grid(_down(refined, H, W, f)) > 0.5) | fixed        # (a cell the outline crosses holds its value wherever
    #                                                             the grid cuts it: half the edges were lost otherwise)
    field = np.tile(np.exp(g_med).astype(np.float32), (hs, wsz, 1))
    if GAIN_FIELD and in_g.any() and (fixed & in_g).any():
        try:
            sol = _harmonic(in_g, fixed, val, g_med)
            ci, cj = np.nonzero(in_g)
            field[ci, cj] = np.exp(sol).astype(np.float32)
        except Exception as e:                                   # noqa: BLE001 - one gain then
            rec["field"] = f"{type(e).__name__}: {e}"
    lo, hi = np.exp(g_med) * GAIN_FIELD_CLAMP[0], np.exp(g_med) * GAIN_FIELD_CLAMP[1]
    field = np.clip(np.clip(field, lo, hi), GAIN_RANGE[0], GAIN_RANGE[1]).astype(np.float32)
    rec["gain_rgb"] = [round(float(x), 3) for x in np.exp(g_med)]
    rec["gain_field_p10_p90"] = [[round(float(x), 3) for x in np.percentile(field[in_g], q, axis=0)] for q in (10, 90)] if in_g.any() else None
    # 3. what is relit: the snapped shadow (the field) and its penumbra (pixel by pixel)
    P = PENUMBRA_PX * scale
    terr = ter & ~out_
    core = refined & (sd > P) & terr
    pen = (np.abs(sd) <= P) & terr
    py, px = np.nonzero(pen)
    pen_f = np.zeros((len(py), 3), np.float32)
    if len(py):
        gpen = _sample(field, py, px, f * k)
        tl = np.exp(_sample(L3, py, px, f))
        sup = _sample(wl3, py, px, f) > GAIN_MIN_SUPPORT
        xb = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0) if img.shape[0] * img.shape[1] <= 6_000_000 else None
        if xb is not None:
            xv = xb[py, px]
            del xb
        else:                                                    # a large frame: the blur tile by tile
            xv = np.empty((len(py), 3), np.float32)
            T = 512
            for y0 in range(0, H, T):
                for x0 in range(0, W, T):
                    sel = (py >= y0) & (py < y0 + T) & (px >= x0) & (px < x0 + T)
                    if not sel.any():
                        continue
                    ya, xa = max(0, y0 - 4), max(0, x0 - 4)
                    tile = cv2.GaussianBlur(img[ya:y0 + T + 4, xa:x0 + T + 4].astype(np.float32), (0, 0), 1.0)
                    xv[sel] = tile[py[sel] - ya, px[sel] - xa]
        ramp = np.clip((sd[py, px] + P) / (2.0 * P), 0.0, 1.0)[:, None]
        pen_f = np.where(sup[:, None], np.clip(tl / np.maximum(xv, 1e-3), 1.0, gpen), 1.0 + (gpen - 1.0) * ramp)
    del sd, L3, S3, wl3, ws3, l_full
    admit = (core | pen) & ~usable
    if GIVE_BACK_CHROMA and admit.any():
        rb = np.log(np.maximum(img[..., 0].astype(np.float32), 1e-3) / np.maximum(img[..., 2].astype(np.float32), 1e-3))
        sd2 = _signed_distance(refined)
        ring = refined & (sd2 > GAIN_RING_PX[0] * scale) & (sd2 < GAIN_RING_PX[1] * scale) & terr
        del sd2
        if ring.sum() >= 500:
            ref = float(np.median(rb[ring]))
            off = admit & (np.abs(rb - ref) > GIVE_BACK_CHROMA)
            rec["give_back_chroma_out"] = round(float(off.sum() / max(1, int(admit.sum()))), 4)
            admit &= ~off
        del rb, ring
    rec["relit_share"] = round(float((core.sum() + len(py)) / float(H * W)), 4)
    rec["admit_share"] = round(float(admit.mean()), 4)
    params = {"shape": (H, W), "core": np.packbits(core, axis=None), "field": field, "step": float(f * k),
              "pen_idx": (py.astype(np.int64) * W + px).astype(np.int64), "pen_f": pen_f.astype(np.float16),
              "admit": np.packbits(admit, axis=None)}
    return params, rec


def _unpack(bits: np.ndarray, shape) -> np.ndarray:
    n = int(shape[0]) * int(shape[1])
    return np.unpackbits(bits, count=n).astype(bool).reshape(shape)


def apply_relight(img: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """``img`` (H, W, 3; float32 or uint8) relit by :func:`relight_factors`' ``params`` (a new array)."""
    H, W = params["shape"]
    if img.shape[0] != H or img.shape[1] != W:
        return img
    out = img.astype(np.float32, copy=True)
    flat = out.reshape(-1, 3)
    core = _unpack(params["core"], (H, W))
    cy, cx = np.nonzero(core)
    if len(cy):
        flat[cy.astype(np.int64) * W + cx] *= _sample(params["field"], cy, cx, params["step"])
    if len(params["pen_idx"]):
        flat[params["pen_idx"]] *= params["pen_f"].astype(np.float32)
    if img.dtype == np.uint8:
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return out


def relight_source_in_place(src, pm: Dict[str, Any]) -> Dict[str, Any]:
    """The source ``src`` relit (``src.relight``, applied by ``SourceImage.rgb`` and ``edge_distance``); the record."""
    rec: Dict[str, Any] = {"frame": src.name}
    img = src.rgb()
    pad = src.padding()
    net = src.mask()
    usable = ~pad if net is None else (net & ~pad)
    keep = pad.copy()
    if src.extra_mask is not None:
        keep |= _resize(src.extra_mask.astype(np.uint8), int(src.W), int(src.H)).astype(bool)
    params, r = relight_factors(img, pm, usable, keep)
    rec.update(r)
    src.release()
    if params is not None:
        src.relight = params
        src.shadow_relit = True
    return rec


def _shadow_cube(path: Path) -> Dict[str, Any]:
    """The three maps of a photometric cube the relighting reads (uint8; the cube's float maps are not loaded: a
    5120 px Hazcam cube holds 550 MB of them)."""
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in ("shadow", "shadow_all", "surface") if k in z}


def relight_sources(sources: Sequence[Any], photometry_dir: Optional[Path]) -> Dict[str, Any]:
    """The station's own Navcam and front Hazcam frames relit in place (RELIGHT_SOURCES); the record."""
    t0 = time.time()
    out: Dict[str, Any] = {"frames": []}
    if not RELIGHT_SOURCES or photometry_dir is None or not Path(photometry_dir).is_dir():
        out["note"] = "no photometric cubes" if RELIGHT_SOURCES else "off"
        return out
    for s in sources:
        if getattr(s, "context", False) or s.name[:1] not in FAMILIES:
            continue
        f = Path(photometry_dir) / (Path(s.name).stem + ".npz")
        if not f.is_file():
            continue
        try:
            out["frames"].append(relight_source_in_place(s, _shadow_cube(f)))
        except Exception as e:                                  # noqa: BLE001 - that frame as it was
            out["frames"].append({"frame": s.name, "failed": f"{type(e).__name__}: {e}"})
            s.relight = None
    out["relit"] = int(sum(1 for s in sources if getattr(s, "relight", None) is not None))
    out["seconds"] = round(time.time() - t0, 1)
    log.info("ods: the rover's shadow relit in %d of the station's frames (%.0f s)", out["relit"], out["seconds"])
    return out


def relit_in_sources(sources: Sequence[Any]) -> bool:
    return any(getattr(s, "relight", None) is not None for s in sources)


def relit_source(src, pm: Dict[str, Any]) -> Tuple[Optional[Any], Dict[str, Any]]:
    """A copy of the source ``src`` that may give the terrain its mask took away (the rover model's pixels still
    out), with the rover's shadow relit; (None, record) when it gives back too little or its gain is not measured.
    ``pm``: the frame's photometric cube (rover_photogrammetry.ibr.photometry.load_photometry)."""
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
