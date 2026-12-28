"""
rover_photogrammetry.ibr.pair_depth - a stereo pair's own per-pixel range, refined from the station's model (1.1.4.dev18).

Christian, 14 Dec 2026 (the Mastcam-Z sway of Sol0518_Z34 had "a distracting wrinkle motion"; "can we set this up to use
the frame's depth map?"): the sway warped each eye's pixels by the range of the station's model, a mesh whose facets are
coarser than a 34 mm Mastcam-Z pixel.  Every patch moved with the facet under it, so neighboring patches slid by
different amounts and the ground rippled.  The per-frame depth maps (``rpp depthmaps``) are cast from the same mesh, so
they would ripple too.

**The method.**  The model's range r0 of each pixel is the starting guess.  For each relative step t in
[-:data:`BAND`, +:data:`BAND`] the pixel's point at r0 (1 + t) is projected into the other eye, which is sampled there;
the zero-mean normalized cross-correlation of a :data:`WINDOW` x :data:`WINDOW` patch scores the step (a plane sweep
along each pixel's own ray, so any camera model works and nothing is rectified).  The best step (to a fraction, by a
parabola) wins where the match is clear: the score at least :data:`MIN_SCORE`, the patch textured, the best step not at
the band's edge, and the two eyes agreeing on the point (:data:`LR_TOL`).  Elsewhere - the sky, the frames' edges, what
only one eye sees, blank sand - the correction is spread in from the matched pixels around (a normalized Gaussian of
:data:`FILL_SIGMA_PX`) and falls back to the model.  The result is the model's range times (1 + t): what the model got
right stays, and the facets are replaced by what the two frames say.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import numpy as np

log = logging.getLogger("rover_photogrammetry.ibr")

BAND = 0.10              # the relative range searched about the model's (+-10 %)
STEPS = 41               # range steps across the band (0.5 % apart; the parabola finds the fraction)
WINDOW = 7               # matching patch, pixels (at the video's size)
MIN_SCORE = 0.6          # a match's ZNCC at least this ...
MIN_STD = 2.0            # ... on a patch with at least this standard deviation (gray levels) ...
LR_TOL = 0.01            # ... and the two eyes' ranges for the point within this share of each other
MAX_RANGE_M = 60.0       # beyond, parallax is under the noise: the model's range as it is
FILL_SIGMA_PX = 4.0      # the correction spread into unmatched pixels
SMOOTH_PX = 3            # median of the matched correction (removes single-pixel mismatches)


def _gray(img: np.ndarray) -> np.ndarray:
    import cv2
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return g.astype(np.float32)


def _box(x: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.boxFilter(x, cv2.CV_32F, (WINDOW, WINDOW), normalize=True, borderType=cv2.BORDER_REFLECT)


def _project(cam, R, C, X, scale):
    from .lr_sway import _project as proj
    return proj(cam, R, C, X, scale)


def sweep(a: Dict[str, Any], b: Dict[str, Any], scale: float) -> Tuple[np.ndarray, np.ndarray]:
    """Eye ``a``'s best relative correction t (H, W) and its score, matched against eye ``b``.  Each eye: ``camera``,
    ``R``, ``C``, ``image`` (at the video's size), ``rays`` (H, W, 3, world), ``range0`` (H, W; nan where none)."""
    import cv2
    H, W = a["range0"].shape
    A = _gray(a["image"])
    mA = _box(A)
    sA = np.sqrt(np.maximum(_box(A * A) - mA * mA, 0.0))
    Bg = _gray(b["image"])
    r0 = a["range0"]
    use = np.isfinite(r0) & (r0 > 0) & (r0 < MAX_RANGE_M)
    idx = np.flatnonzero(use)
    d = a["rays"].reshape(-1, 3)[idx]
    rr = r0.reshape(-1)[idx].astype(float)
    ts = np.linspace(-BAND, BAND, STEPS)
    cost = np.full((STEPS, H * W), -2.0, np.float32)
    for k, t in enumerate(ts):
        X = a["C"][None] + d * (rr * (1.0 + t))[:, None]
        uv, _, ok = _project(b["camera"], b["R"], b["C"], X, scale)
        mx = np.full(H * W, -1.0, np.float32)
        my = np.full(H * W, -1.0, np.float32)
        mx[idx[ok]] = uv[ok, 0] - 0.5            # pixel centers: uv counts from the pixel's corner (as splat floors it)
        my[idx[ok]] = uv[ok, 1] - 0.5
        Bw = cv2.remap(Bg, mx.reshape(H, W), my.reshape(H, W), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        inb = np.isfinite(Bw)
        Bw = np.where(inb, Bw, 0.0).astype(np.float32)
        mB = _box(Bw)
        sB = np.sqrt(np.maximum(_box(Bw * Bw) - mB * mB, 0.0))
        ncc = (_box(A * Bw) - mA * mB) / np.maximum(sA * sB, 1e-3)
        full = _box(inb.astype(np.float32)) > 0.999            # the whole patch inside the other frame
        c = np.where(full & use.reshape(H, W), ncc, -2.0)
        cost[k] = c.reshape(-1)
    best = np.argmax(cost, axis=0)
    score = cost[best, np.arange(H * W)]
    # the fraction of a step by a parabola through the best and its neighbors
    k0 = np.clip(best, 1, STEPS - 2)
    cm, c0, cp = cost[k0 - 1, np.arange(H * W)], cost[k0, np.arange(H * W)], cost[k0 + 1, np.arange(H * W)]
    den = cm - 2 * c0 + cp
    frac = np.where(np.abs(den) > 1e-6, 0.5 * (cm - cp) / den, 0.0)
    frac = np.clip(frac, -0.5, 0.5)
    step = ts[1] - ts[0]
    t = ts[k0] + frac * step
    edge = (best == 0) | (best == STEPS - 1)
    good = (score >= MIN_SCORE) & ~edge & (sA.reshape(-1) >= MIN_STD) & use.reshape(-1)
    t = np.where(good, t, np.nan).reshape(H, W).astype(np.float32)
    return t, score.reshape(H, W)


def _consistent(a, b, ta, tb, scale) -> np.ndarray:
    """Pixels of ``a`` whose refined point, seen from ``b``, has ``b``'s refined range there (within LR_TOL)."""
    H, W = ta.shape
    ok = np.isfinite(ta)
    idx = np.flatnonzero(ok)
    X = a["C"][None] + a["rays"].reshape(-1, 3)[idx] * (a["range0"].reshape(-1)[idx] * (1.0 + ta.reshape(-1)[idx]))[:, None]
    uv, rng, pok = _project(b["camera"], b["R"], b["C"], X, scale)
    rb = b["range0"] * (1.0 + tb)
    rb = np.where(np.isfinite(rb), rb, np.nan).astype(np.float32)
    col = np.floor(uv[:, 0]).astype(np.int64)
    row = np.floor(uv[:, 1]).astype(np.int64)
    inside = pok & (col >= 0) & (col < W) & (row >= 0) & (row < H)
    s = np.full(len(idx), np.nan, np.float32)
    s[inside] = rb[row[inside], col[inside]]
    agree = pok & np.isfinite(s) & (np.abs(rng - s) <= LR_TOL * np.maximum(s, 1e-6))
    out = np.zeros(H * W, bool)
    out[idx[agree]] = True
    return out.reshape(H, W)


def _fill(t: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """The matched correction, median-cleaned, spread into the unmatched pixels; 0 (the model) far from any match."""
    import cv2
    tv = np.where(valid, t, 0.0).astype(np.float32)
    if SMOOTH_PX > 1:
        med = cv2.medianBlur(tv, SMOOTH_PX if SMOOTH_PX % 2 else SMOOTH_PX + 1)
        tv = np.where(valid, med, 0.0).astype(np.float32)
    w = valid.astype(np.float32)
    num = cv2.GaussianBlur(tv * w, (0, 0), FILL_SIGMA_PX)
    den = cv2.GaussianBlur(w, (0, 0), FILL_SIGMA_PX)
    spread = num / np.maximum(den, 1e-3) * np.clip(den / 0.25, 0.0, 1.0)     # fades to the model where matches are sparse
    return np.where(valid, tv, spread).astype(np.float32)


def refine_pair(left: Dict[str, Any], right: Dict[str, Any], scale: float) -> Dict[str, Any]:
    """Both eyes' refined range (H, W) and a record: the share of pixels matched, the correction's spread."""
    tl, sl = sweep(left, right, scale)
    tr, sr = sweep(right, left, scale)
    gl = _consistent(left, right, tl, tr, scale)
    gr = _consistent(right, left, tr, tl, scale)
    out: Dict[str, Any] = {}
    rec: Dict[str, Any] = {"band": BAND, "steps": STEPS, "window_px": WINDOW}
    for e, eye, t, g in (("L", left, tl, gl), ("R", right, tr, gr)):
        tf = _fill(t, g)
        r0 = eye["range0"]
        r = np.where(np.isfinite(r0) & (r0 < MAX_RANGE_M), r0 * (1.0 + tf), r0)
        out[e] = r.astype(np.float32)
        have = np.isfinite(r0) & (r0 < MAX_RANGE_M)
        rec[e] = {"matched_share": round(float(g[have].mean()) if have.any() else 0.0, 3),
                  "correction_p5_p50_p95": [round(float(v), 4) for v in np.percentile(tf[have], [5, 50, 95])] if have.any() else None}
    out["record"] = rec
    return out
