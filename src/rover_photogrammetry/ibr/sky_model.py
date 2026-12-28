"""
rover_photogrammetry.ibr.sky_model - where the far land ends and the sky begins, learned from painted strips (1.0.9).

Christian, 30 Nov 2026: red marks "where large parts of the terrain was smoothed out like it was part of the sky", and
"The distant hills to sky boundary can be very soft, so there should be a smooth transition from terrain to the sky
where the sky keeps its original color and cleaning fades in gradually."

The sky steps of the render (``fill_sky``, ``even_sky``, ``heal_sky``, ``skyline_sky`` in :mod:`rover_photogrammetry.ibr.ods`) find
the skyline from the measured surface and the brightness; on hazy far hills, which no depth reaches, they put it too
low and paint the hills over with the smooth sky.  This module gives each eye a CLEANING WEIGHT on its horizon strip
(:mod:`rover_photogrammetry.ibr.sky_labels`: el +30 .. -8 deg):

* a small tree model (:data:`MODEL_FILE`, trained on painted strips by ``scripts/dev/sky_model/train_sky_model.py``)
  gives the chance that a pixel is sky, from the strip as the frames colored it BEFORE the sky steps;
* per column, the land is what stands on the ground: climbing from the strip's foot while the model says terrain
  (short gaps bridged) - a dark patch afloat in the sky is not reached;
* the weight is 0 on and under the land's top and grows smoothly to 1 over ``FADE_DEG`` above it (and with the
  model's own sky chance), so near a soft skyline the sky keeps the frames' colors and the cleaning fades in.

:func:`restore` applies it: the cleaned eye where the weight is 1, the frames' pixels (the strip before the sky
steps) where it is 0, a blend between.  The eye's sky weight (``<prefix>_ods_sky_weight.png``, which the later sky
cleaning of the display and the enhanced views follow) is multiplied by the same weight.

The model is pure numpy here (the trees exported from scikit-learn's HistGradientBoostingClassifier): the run needs
no scikit-learn.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

MODEL_FILE = Path(__file__).resolve().parents[1] / "data" / "terrain_sky_model.npz"
# 1.1.1 (5 Dec 2026): the model trained on every processing state of the painted strips, with features 2 (see
# :func:`features`).  Used only when RPP_SKY_MODEL is 2 (the environment or rover_photogrammetry.env's file) until Christian makes it
# the model in use: a new model changes every station's sky.
MODEL_FILE_2 = MODEL_FILE.with_name("terrain_sky_model_v2.npz")


def model_file() -> Path:
    """The model in use: MODEL_FILE_2 (1.1.2; Christian, 5 Dec 2026: "Sky model v2: promote because it looks better"),
    or MODEL_FILE - the model of 1 Dec - when RPP_SKY_MODEL is 1 or the new file is not there."""
    from .. import env as rpp_env                                # 1.1.2 z83: through rover_photogrammetry.env only (the env-variable rule)
    want = str(rpp_env.get("RPP_SKY_MODEL") or "").strip()
    return MODEL_FILE if want == "1" or not MODEL_FILE_2.is_file() else MODEL_FILE_2


ENABLED = True
W, NR = 4096, 432                # the features' grid: the strip at 4096 x 432 (11 px a degree)
DEG = 38.0 / NR
LAND_P = 0.5                     # terrain where the sky chance is below this
LAND_GAP_DEG = 0.4               # gaps in the land up to this tall are bridged on the climb
FADE_FROM_DEG, FADE_DEG = 0.3, 4.0    # the cleaning starts this far above the land's top and is whole this far above it
SMOOTH_AZ_DEG = 0.4              # the land's top smoothed around the strip (a median, then a Gaussian of this)
MIN_WIDTH = 2048                 # narrower eyes (previews, the tests' small renders) keep the cleaned sky
EDGE_DEG = 1.0                   # at the strip's top and foot the weight goes to the cleaned eye over this (no seam)
DROP = ("elevation", "L_vs_row", "label", "far_label", "far_label_s6", "sky_weight")
# 1.1.1 (Christian, 5 Dec 2026: Bell Island's "pale sky patches should be smoothed" and "the sky does not need to be
# tracible to the radiometric source images"): the model called the patches sky (P 1.00 from 2 to 28 deg, its land top
# at 0.5 deg) but could only LOWER the eye's sky weight, and the sky steps took the seams between frames for a skyline
# (up to 19 deg).  Where the model is sure of sky - SURE_ABOVE_DEG and more above its land top, its smoothed sky chance
# SURE_P and more - the sky steps now take the pixel for sky whatever edges it has (:func:`sure_sky`).  Below that
# the steps' own skylines stand, and :func:`restore` fades the frames' colors in as before - but not a sure-sky pixel
# that is far from the cleaned sky (a slab's foot or a seam at the horizon: more than KEEP_FROM_LOG off, whole from
# KEEP_MAX_LOG; hazy far hills differ from the sky by a few percent and keep their fade).
# Only with a model of features 2 (SURE_MIN_FEATURES): the model of 1 Dec, asked about the strip before the sky steps,
# called far ground sky where the frames end low (Sol0052: every painted terrain pixel it was asked about; 54 % of
# them "sure sky").  SURE_ABOVE_DEG 2 and SURE_P 0.97: leaving one station out, the model of 5 Dec put no painted
# terrain pixel in the sure sky at Sol0474, Sol0477, Sol1454, Sol1965 and Sol2009 with these (0.5 deg and 0.9: 0.9 %
# at Sol0474 - a far hilltop at az 220-240 - and 0.6 % at Sol1965), and 64-84 % of the painted sky.
# The 2 deg left the slabs' feet as a band along the horizon with a hard upper edge (Sol2009, Sol1965: the sky's steps
# larger than before).  So the sure sky grows down each column to SURE_GROW_DEG above the land top, as far as the
# chance holds and the strip's brightness has no step of SURE_STEP_LOG over two rows (a frame's own sky is smooth; the
# far hilltop the model missed at Sol0474 is a step): leaving one station out, no painted terrain pixel in it at the
# five stations and 86-96 % of the painted sky (without the step rule: 165 px of Sol0474's hilltop).
SURE = True
SURE_MIN_FEATURES = 2
SURE_ABOVE_DEG = 2.0
SURE_P = 0.97
SURE_GROW_DEG = 0.5
SURE_STEP_LOG = 0.02
KEEP_FROM_LOG, KEEP_MAX_LOG = 0.06, 0.12

# 1.1.3 (Christian, 10 Dec 2026, Sol2022 az 120-150: "the skyline still has a double appearance"): the frames' colors
# come back whole up to FADE_FROM_DEG over the land's top and the sure sky takes the cleaned sky from its own edge on -
# between the two the frames' OWN sky came back, 5-20 % darker and a little pinker than the cleaned sky: a second
# skyline 0.3-0.6 deg over a far ridge, stepped on the grid.  The frames are now brought to the cleaned sky before they
# come back (GAIN): their offset against it (log, each channel) is read inside the sure sky, smoothed over
# GAIN_SIGMA_DEG and carried straight down each column, as is the cleaned sky itself.  A pixel whose color, the offset
# out, is the cleaned sky's (GAIN_SKY_LOG) is the frames' sky and loses the offset; land keeps the frames' colors as
# they are (the first form, 13:20, also gave the offset to everything above the land's top line: light rectangles on
# far land where that line ran low, and a 12 % rim on a ridge's top row - Sol2022 on the PC, 15:41); never on the
# measured surface.  The sky steps' own edge is a mix with the frames as they were, so it kept a 1-2 px dark line
# along the old band's top: where the cleaned strip is darker than the frames' sky brought up, it takes that.
GAIN = True
GAIN_MAX_LOG = 0.35              # a sure-sky pixel farther than this from the cleaned sky is no sample
GAIN_SIGMA_DEG = (1.0, 0.3)      # azimuth, elevation
GAIN_INSIDE_DEG = 0.3            # samples: this far inside the sure sky (the sky steps' own edge is a mix)
GAIN_SKY_LOG = (0.04, 0.10)      # the offset out, a pixel within the first of the cleaned sky is the frames' sky (the whole
#                                  offset), beyond the second it is land (none of it); between them a smooth step
GAIN_MIX_LOG = 0.015             # the cleaned strip darker than the frames' sky brought up by twice this: it takes that

def frame_gain(pre_g: np.ndarray, cleaned_g: np.ndarray, sure: np.ndarray, imaged: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """On the grid: the log offset of the frames against the cleaned sky and the cleaned sky itself (both (NR, W, 3)
    float32, each read where the sky is sure - the inside of it: the sky steps' own edge is a mix -, smoothed and
    carried straight down the columns), and that edge ((NR, W), 1 on it).  None without samples.  See GAIN.
    ``pre_g`` and ``cleaned_g``: the strip before and after the sky steps on the grid."""
    import cv2
    d = np.log(np.maximum(pre_g, 1e-6) / np.maximum(cleaned_g, 1e-6)).astype(np.float32)
    k = max(1, int(round(GAIN_INSIDE_DEG / DEG)))
    inside = cv2.erode((sure > 0).astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
    s = inside & (imaged > 0.5) & (np.abs(d).max(axis=2) < GAIN_MAX_LOG)
    if s.sum() < 50:
        return None
    sx, sy = GAIN_SIGMA_DEG[0] / 360.0 * W, GAIN_SIGMA_DEG[1] / DEG
    pad = int(4 * sx)

    def blur(x, sx=sx, sy=sy):
        x = np.concatenate([x[:, -pad:], x, x[:, :pad]], axis=1)
        return cv2.GaussianBlur(x, (0, 0), sigmaX=sx, sigmaY=sy, borderType=cv2.BORDER_REPLICATE)[:, pad:-pad]

    den = blur(s.astype(np.float32))
    ok = den > 0.05
    cols = np.arange(W)[None]
    idx = np.maximum.accumulate(np.where(ok, np.arange(NR)[:, None], -1), axis=0)              # carried down ...
    up = np.minimum.accumulate(np.where(ok, np.arange(NR)[:, None], NR)[::-1], axis=0)[::-1]    # ... and up
    row = np.where(idx >= 0, idx, np.minimum(up, NR - 1))
    none = (idx < 0) & (up >= NR)                                # a column without a sample: its neighbors' (the blur)
    out = []
    for v in (d, np.log(np.maximum(cleaned_g, 1e-6)).astype(np.float32)):
        f = (blur(v * s[..., None]) / np.maximum(den, 1e-6)[..., None])[row, cols]
        wgt = (~none).astype(np.float32)
        f = blur(f * wgt[..., None], sy=1.0) / np.maximum(blur(wgt, sy=1.0), 1e-6)[..., None]   # no step between columns
        out.append(f.astype(np.float32))
    return out[0], np.exp(out[1]), ((sure > 0) & ~inside).astype(np.float32)
_MODEL: Dict[str, Any] = {}


# ------------------------------------------------------------------------------------------------- features
def _wrapblur(a: np.ndarray, k: int) -> np.ndarray:
    import cv2
    p = k // 2
    b = np.concatenate([a[:, -p:], a, a[:, :p]], 1)
    return cv2.blur(b, (k, 1))[:, p:-p]


def _g(a: np.ndarray, s: float) -> np.ndarray:
    import cv2
    return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REPLICATE)


def strip_grid(rgb_bgr: np.ndarray, measured: np.ndarray, rng: np.ndarray, imaged: np.ndarray) -> Dict[str, np.ndarray]:
    """The model's inputs on its grid from a strip at any size: colors (BGR, any linear units), the measured surface
    (bool), the range (m; anything where not measured) and the pixels a frame colored (bool)."""
    import cv2
    rgb = cv2.resize(rgb_bgr.astype(np.float32), (W, NR), interpolation=cv2.INTER_AREA)
    cnt = cv2.resize(measured.astype(np.float32), (W, NR), interpolation=cv2.INTER_AREA)
    rr = np.where(measured, np.log10(np.maximum(np.nan_to_num(rng, nan=0.1, posinf=0.1), 0.1)), 0).astype(np.float32)
    rr = cv2.resize(rr, (W, NR), interpolation=cv2.INTER_AREA)
    lr = np.where(cnt > 0.01, rr / np.maximum(cnt, 1e-3), 0).astype(np.float32)
    im = cv2.resize(imaged.astype(np.float32), (W, NR), interpolation=cv2.INTER_AREA)
    return {"rgb": rgb, "cnt": cnt, "lr": lr, "imaged": im}


FEATURE_VERSION = 2              # what :func:`features` makes by default; a model file says which it was trained on


def features(x: Dict[str, np.ndarray], version: int = FEATURE_VERSION) -> Tuple[np.ndarray, list]:
    """(NR, W, n) float32 features and their names (the colors against the strip's own sure sky: no units).

    ``version`` 2 (1.1.1, 5 Dec 2026): the same features on any processing state of the strip.  The model of 1 Dec
    was trained on finished panoramas (the sky above the frames filled in) and asked about the strip before the sky
    steps, where the pixels no frame colored are black: every feature that looks around or above a pixel met a
    black edge it had never seen (Sol1965: far ground and hills at az 196-247 called sky at P 0.99).  Now a pixel
    no frame colored takes the reference sky color before anything is computed, and a strip whose frames end below
    20 deg takes its reference from its highest imaged far pixels (before: from black, Sol0052).  1: as trained on
    1 Dec."""
    import cv2
    rgb, cnt, lr, im = x["rgb"], x["cnt"], x["lr"], x["imaged"]
    rows = np.arange(NR, dtype=np.float32)[:, None]
    el = 30.0 - (rows + 0.5) * DEG
    sure = (im > 0.99) & (cnt < 0.01) & (el > 20.0)
    if sure.sum() < 2000:
        far_im = (im > 0.99) & (cnt < 0.01)
        if version >= 2 and far_im.sum() >= 2000:            # the frames end low: their highest tenth of far pixels
            rr = np.nonzero(far_im)[0]
            sure = far_im & (rows <= np.percentile(rr, 10.0))
        else:
            sure = (cnt < 0.01) & (el > 20.0)
    ref = np.median(rgb[sure], axis=0) if sure.sum() > 100 else np.percentile(rgb.reshape(-1, 3), 90, axis=0)
    ref = np.maximum(ref, 1e-6)
    if version >= 2:                                         # no frame: the reference sky, in every processing state
        rgb = rgb * im[..., None] + ref[None, None, :] * (1.0 - im[..., None])
    lc = np.clip(np.log(np.maximum(rgb / ref, 1e-3)), -4, 1.5)
    L = lc.mean(2); c1 = lc[..., 2] - lc[..., 1]; c2 = lc[..., 0] - lc[..., 1]      # B G R
    F, N = [], []

    def add(n, a):
        N.append(n); F.append(np.asarray(a, np.float32))
    add("L", L); add("c_rg", c1); add("c_bg", c2)
    for s in (3, 12, 48):
        Ls = _g(L, s); add(f"L_s{s}", Ls); add(f"c_rg_s{s}", _g(c1, s)); add(f"c_bg_s{s}", _g(c2, s))
        add(f"L_std{s}", np.sqrt(np.maximum(_g(L * L, s) - Ls * Ls, 0)))
        add(f"L_dy{s}", cv2.Sobel(Ls, cv2.CV_32F, 0, 1, ksize=3) * s); add(f"L_dx{s}", np.abs(cv2.Sobel(Ls, cv2.CV_32F, 1, 0, ksize=3)) * s)
    top = np.median(L[:40], axis=0)[None, :]
    add("L_vs_top", L - _wrapblur(top, 41))
    add("L_vs_az", L - _wrapblur(L, 301))
    add("measured", cnt); add("log_range", lr); add("measured_s3", _g(cnt, 3)); add("measured_s12", _g(cnt, 12))
    has = cnt > 0.5
    first = np.where(has.any(0), has.argmax(0), NR).astype(np.float32)
    first = _wrapblur(first[None, :], 15)[0]
    add("above_measured_deg", (first[None, :] - rows) * DEG)
    add("imaged", im); add("imaged_s12", _g(im, 12))
    add("L_min_above", np.minimum.accumulate(_g(L, 3), axis=0)); add("std_max_above", np.maximum.accumulate(F[N.index("L_std3")], axis=0))
    add("L_max_below", np.maximum.accumulate(_g(L, 3)[::-1], axis=0)[::-1])
    return np.stack(F, -1), N


# ------------------------------------------------------------------------------------------------- the trees
def export_trees(model, names, path: Path, meta: Optional[Dict[str, Any]] = None) -> None:
    """A fitted binary HistGradientBoostingClassifier (classes 1 sky, 2 terrain) -> ``path`` (npz)."""
    import json
    trees = [p[0].nodes for p in model._predictors]
    n = max(len(t) for t in trees)
    keys = ("feature_idx", "num_threshold", "missing_go_to_left", "left", "right", "is_leaf", "value")
    arr = {k: np.zeros((len(trees), n), np.float64 if k in ("num_threshold", "value") else np.int32) for k in keys}
    for i, t in enumerate(trees):
        for k in keys:
            arr[k][i, :len(t)] = t[k]
    np.savez_compressed(path, **arr, baseline=np.asarray(model._baseline_prediction, np.float64).ravel(),
                        classes=np.asarray(model.classes_), names=np.array(names),
                        meta=np.array(json.dumps(meta or {})))


def load(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    p = Path(path or model_file())
    if str(p) in _MODEL:
        return _MODEL[str(p)]
    if not p.is_file():
        return None
    z = np.load(p, allow_pickle=False)
    m = {k: z[k] for k in z.files}
    m["names"] = [str(n) for n in m["names"]]
    try:                                                     # the features it was trained on (1: the model of 1 Dec)
        import json
        m["feature_version"] = int(json.loads(str(m["meta"])).get("feature_version", 1))
    except Exception:                                        # noqa: BLE001
        m["feature_version"] = 1
    _MODEL[str(p)] = m
    return m


def sky_chance(m: Dict[str, Any], F: np.ndarray, names: list, chunk: int = 1 << 18) -> np.ndarray:
    """P(sky) of every feature row (F: (..., n) in ``names`` order)."""
    idx = [names.index(n) for n in m["names"]]
    X = F.reshape(-1, F.shape[-1])[:, idx].astype(np.float64)
    out = np.empty(len(X), np.float32)
    fi, th, ml, le, ri, lf, va = (m[k] for k in ("feature_idx", "num_threshold", "missing_go_to_left", "left", "right", "is_leaf", "value"))
    for a in range(0, len(X), chunk):
        x = X[a:a + chunk]
        ar = np.arange(len(x))
        raw = np.full(len(x), float(m["baseline"][0]))
        for t in range(fi.shape[0]):
            node = np.zeros(len(x), np.int64)
            for _ in range(64):
                leaf = lf[t, node].astype(bool)
                if leaf.all():
                    break
                v = x[ar, fi[t, node]]
                go = np.where(np.isnan(v), ml[t, node].astype(bool), v <= th[t, node])
                node = np.where(leaf, node, np.where(go, le[t, node], ri[t, node]))
            raw += va[t, node]
        p2 = 1.0 / (1.0 + np.exp(-raw))                          # the second class (terrain)
        out[a:a + chunk] = (1.0 - p2) if int(m["classes"][1]) == 2 else p2
    return out.reshape(F.shape[:-1])


# ------------------------------------------------------------------------------------------------- the weight
def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def land_top(p_sky: np.ndarray, imaged: np.ndarray) -> np.ndarray:
    """Per column, the row (on the grid) of the land's top: the climb from the foot while the model says terrain
    (gaps of LAND_GAP_DEG bridged, an unimaged pixel ends it); NR where the foot is sky."""
    from scipy.ndimage import gaussian_filter1d, median_filter
    terr = (p_sky < LAND_P) & (imaged > 0.5)
    gmax = max(1, int(round(LAND_GAP_DEG / DEG)))
    alive = np.ones(W, bool); gap = np.zeros(W, np.int64); top = np.full(W, NR, np.int64)
    for r in range(NR - 1, -1, -1):
        t = terr[r]
        gap = np.where(t, 0, gap + 1)
        alive &= gap <= gmax
        top = np.where(alive & t, r, top)
        if not alive.any():
            break
    k = max(3, int(round(SMOOTH_AZ_DEG / 360.0 * W * 2)) | 1)
    top = median_filter(top.astype(np.float64), size=k, mode="wrap")
    return gaussian_filter1d(top, SMOOTH_AZ_DEG / 360.0 * W, mode="wrap")


def clean_weight(p_sky: np.ndarray, imaged: np.ndarray) -> np.ndarray:
    """(NR, W) float32: how much of the cleaned sky each pixel takes - 0 on the land and up to FADE_FROM_DEG over
    it, 1 from FADE_DEG over it (smoothly), times the model's own sky chance (from LAND_P up); 1 where no frame
    colored the pixel."""
    top = land_top(p_sky, imaged)
    rows = np.arange(NR, dtype=np.float64)[:, None]
    above = (top[None, :] - rows - 0.5) * DEG                       # degrees above the land's top
    w = _smoothstep((above - FADE_FROM_DEG) / (FADE_DEG - FADE_FROM_DEG))
    w = w * _smoothstep((_g(p_sky.astype(np.float32), 2.0) - LAND_P) / (1.0 - LAND_P) * 1.5)
    w = np.where(above > FADE_DEG, np.maximum(w, _smoothstep((above - FADE_DEG) / FADE_DEG)), w)   # well above: clean
    w = np.where(imaged > 0.5, w, 1.0)
    e = max(1, int(round(EDGE_DEG / DEG)))
    ramp = _smoothstep(np.arange(e, dtype=np.float64) / e)
    w[:e] = 1.0 - (1.0 - w[:e]) * ramp[:, None]                    # the strip's top: the cleaned eye
    w[NR - e:] = 1.0 - (1.0 - w[NR - e:]) * ramp[::-1][:, None]     # ... and its foot
    return np.clip(w, 0.0, 1.0).astype(np.float32)


def judge(pre: Dict[str, Any], label: np.ndarray, rng: np.ndarray) -> Dict[str, Any]:
    """The model's verdict on the strip ``pre`` (:func:`rover_photogrammetry.ibr.ods.render_eye`'s snapshot before the sky steps:
    {"rows", "rgb", "source"}) of an eye with the surface ``label`` and range ``rng``: {"p" (NR, W) the sky chance
    (0 on the measured surface, 1 where no frame and no surface), "w" :func:`clean_weight`, "top" :func:`land_top`,
    "imaged" (the grid's), "sure" :func:`sure_sky`} - or {"skipped": why}."""
    m = load()
    if m is None or not ENABLED:
        return {"skipped": "no model" if m is None else "off"}
    if label.shape[1] < MIN_WIDTH:
        return {"skipped": f"narrower than {MIN_WIDTH} px"}
    from .raycast import LABEL_MESH, LABEL_PLANE
    r0, r1 = pre["rows"]
    lab = label[r0:r1]
    measured = (lab == LABEL_MESH) | (lab == LABEL_PLANE)
    imaged = pre["source"] >= 0
    x = strip_grid(pre["rgb"][..., ::-1], measured, rng[r0:r1], imaged)
    F, names = features(x, m.get("feature_version", 1))
    p = np.zeros((NR, W), np.float32)                         # the measured surface is land: the trees where it is not
    ask = (x["cnt"] < 0.5) & (x["imaged"] > 0.5)
    if ask.any():
        p[ask] = sky_chance(m, F[ask][:, None, :], names)[:, 0]
    p[~ask & (x["cnt"] < 0.5)] = 1.0                           # no frame and no surface: the cleaned sky
    del F
    top = land_top(p, x["imaged"])
    sure = sure_sky(p, top, x["cnt"], x["rgb"], x["imaged"]) if int(m.get("feature_version", 1)) >= SURE_MIN_FEATURES else None
    return {"p": p, "w": clean_weight(p, x["imaged"]), "top": top, "imaged": x["imaged"], "sure": sure,
            "rows": (int(r0), int(r1)), "model": Path(model_file()).name, "feature_version": int(m.get("feature_version", 1))}


def sure_sky(p_sky: np.ndarray, top: np.ndarray, measured: Optional[np.ndarray] = None,
             rgb: Optional[np.ndarray] = None, imaged: Optional[np.ndarray] = None) -> np.ndarray:
    """(NR, W) bool: the pixels the model is sure are sky (see SURE): SURE_ABOVE_DEG and more above the land's top
    with a smoothed sky chance of SURE_P and more; never on the measured surface.  With the strip's colors ``rgb``
    (the grid's; any channel order) and its ``imaged`` share: grown down each column from there to SURE_GROW_DEG
    above the land's top, as far as the sky chance holds and the strip's brightness has no step (SURE_STEP_LOG over
    two rows): the foot of a slab is the same frame's sky, a far hilltop the model missed is a step."""
    import cv2
    rows = np.arange(NR, dtype=np.float64)[:, None]
    top = np.asarray(top, np.float64)
    above = (top[None, :] - rows - 0.5) * DEG
    ps = _g(p_sky.astype(np.float32), 2.0)
    free = np.ones((NR, W), bool) if measured is None else np.asarray(measured) < 0.5
    s = (above >= SURE_ABOVE_DEG) & (ps >= SURE_P) & free
    if rgb is None or SURE_GROW_DEG >= SURE_ABOVE_DEG:
        return s
    L = cv2.GaussianBlur(np.log(np.maximum(np.asarray(rgb, np.float32).mean(axis=2), 1.0)), (0, 0), 1.0)
    step = np.zeros((NR, W), bool)
    step[1:-1] = np.abs(L[2:] - L[:-2]) > SURE_STEP_LOG
    if imaged is not None:                                    # where a frame ends is no step of the scene
        im = np.asarray(imaged) > 0.5
        both = np.zeros((NR, W), bool)
        both[1:-1] = im[2:] & im[:-2]
        step &= both
    cols = np.arange(W)
    rb = np.floor(top - 0.5 - SURE_ABOVE_DEG / DEG).astype(int)   # the lowest row of the sure sky in each column
    has = rb >= 0
    rbc = np.clip(rb, 0, NR - 1)
    has &= s[rbc, cols]
    below = rows > rbc[None, :]
    blocked = (~((above >= SURE_GROW_DEG) & (ps >= SURE_P) & free) | step) & below
    return s | (below & (np.cumsum(blocked, axis=0) == 0) & has[None, :])


def sure_eye(judged: Optional[Dict[str, Any]], shape: Tuple[int, int]) -> Optional[np.ndarray]:
    """:func:`judge`'s sure sky on an eye of ``shape`` (H, W) - False outside the strip; None without a verdict or
    with SURE off."""
    import cv2
    if not SURE or not judged or judged.get("sure") is None:
        return None
    H, Wf = shape
    r0, r1 = judged["rows"]
    out = np.zeros((H, Wf), bool)
    out[r0:r1] = cv2.resize(judged["sure"].astype(np.uint8), (Wf, r1 - r0), interpolation=cv2.INTER_NEAREST) > 0
    return out


def restore(rgb: np.ndarray, pre: Dict[str, Any], label: np.ndarray, rng: np.ndarray,
            sky_weight: Optional[np.ndarray] = None, judged: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """In place on the eye ``rgb`` (H, W, 3, RGB, after the sky steps): the strip ``pre`` (:func:`rover_photogrammetry.ibr.ods.
    render_eye`'s snapshot before them: {"rows", "rgb", "source"}) back where :func:`clean_weight` keeps the frames'
    colors.  ``sky_weight`` (the eye's, same grid as ``rgb`` or smaller) is multiplied by the weight in place.
    ``judged``: :func:`judge`'s verdict when the render already asked for it (1.1.1: before the sky steps).
    Returns the record (and "weight", the strip's weight at the eye's width)."""
    import cv2
    if judged is None:
        judged = judge(pre, label, rng)
    if judged.get("skipped"):
        return {"skipped": judged["skipped"]}
    r0, r1 = pre["rows"]
    H, Wf = label.shape
    imaged = pre["source"] >= 0
    w = judged["w"]
    sure = judged.get("sure") if SURE else None
    taken = 0.0
    if sure is not None and sure.any():                     # 1.1.1: sure sky far from the cleaned sky takes it (see SURE)
        a = cv2.resize(pre["rgb"].astype(np.float32), (W, NR), interpolation=cv2.INTER_AREA)
        b = cv2.resize(rgb[r0:r1].astype(np.float32), (W, NR), interpolation=cv2.INTER_AREA)
        far = np.abs(np.log(np.maximum(a, 1.0) / np.maximum(b, 1.0))).max(axis=2)
        t = _smoothstep((far - KEEP_FROM_LOG) / (KEEP_MAX_LOG - KEEP_FROM_LOG)) * sure
        t = np.clip(_g(cv2.dilate(t.astype(np.float32), np.ones((5, 5), np.uint8)), 1.5), 0.0, 1.0) * _g(sure.astype(np.float32), 1.0)
        taken = float(np.mean((t > 0.5) & (w < 0.5)))
        w = np.maximum(w, t.astype(np.float32))
    wf = cv2.resize(w, (Wf, r1 - r0), interpolation=cv2.INTER_LINEAR)
    wf = np.where(imaged, wf, 1.0).astype(np.float32)
    cleaned = rgb[r0:r1].astype(np.float32)
    frames = pre["rgb"].astype(np.float32)
    gain_rec = None
    if GAIN and sure is not None and sure.any():                # 1.1.3: the frames brought to the cleaned sky first
        gn = frame_gain(cv2.resize(frames, (W, NR), interpolation=cv2.INTER_AREA), cv2.resize(cleaned, (W, NR), interpolation=cv2.INTER_AREA),
                        sure, judged.get("imaged", np.ones((NR, W), np.float32)))
        if gn is not None:
            from .raycast import LABEL_MESH, LABEL_PLANE
            o = cv2.resize(gn[0], (Wf, r1 - r0), interpolation=cv2.INTER_LINEAR)
            ref = cv2.resize(gn[1], (Wf, r1 - r0), interpolation=cv2.INTER_LINEAR)            # the cleaned sky, carried down
            # how much a pixel is the frames' sky: its color, the offset out, against the cleaned sky (1 to 0, no step)
            dev = np.abs(np.log(np.maximum(frames * np.exp(-o), 1e-6) / np.maximum(ref, 1e-6))).max(axis=2)
            g = 1.0 - _smoothstep((cv2.blur(dev, (3, 3)) - GAIN_SKY_LOG[0]) / (GAIN_SKY_LOG[1] - GAIN_SKY_LOG[0]))
            lab = label[r0:r1]
            g = np.where((lab == LABEL_MESH) | (lab == LABEL_PLANE), 0.0, g).astype(np.float32)
            frames = frames * np.exp(-o * g[..., None])
            # the sky steps' own edge is a mix with the frames as they were: where the cleaned strip is still darker
            # than the frames' sky brought up, it takes that
            lum = lambda x: np.log(np.maximum(x, 1e-6)).mean(axis=2)     # noqa: E731
            edge = np.clip(cv2.resize(cv2.dilate(gn[2], np.ones((3, 3), np.uint8)), (Wf, r1 - r0), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
            mix = _smoothstep((lum(frames) - lum(cleaned) - GAIN_MIX_LOG) / GAIN_MIX_LOG) * g * edge     # on that edge only
            cleaned = cleaned * (1.0 - mix[..., None]) + frames * mix[..., None]
            nz = g > 0.5
            om = o.mean(axis=2)
            gain_rec = {"log_median": round(float(np.median(om[nz])), 4) if nz.any() else 0.0,
                        "log_p5_p95": [round(float(v), 4) for v in np.percentile(om[nz], [5, 95])] if nz.any() else [0.0, 0.0],
                        "sky_share": round(float(np.mean(nz)), 4), "mix_share": round(float(np.mean(mix > 0.5)), 4)}
    out = wf[..., None] * cleaned + (1.0 - wf[..., None]) * frames
    changed = float(np.mean(np.abs(out - cleaned).max(axis=2) > (2.0 if rgb.dtype != np.uint8 else 1.0)))
    rgb[r0:r1] = out.astype(rgb.dtype) if np.issubdtype(rgb.dtype, np.floating) else np.clip(np.rint(out), 0, 255).astype(rgb.dtype)
    if sky_weight is not None:
        sh, sw = sky_weight.shape[:2]
        q0, q1 = int(round(r0 / H * sh)), int(round(r1 / H * sh))
        if q1 > q0:
            sky_weight[q0:q1] *= cv2.resize(w, (sw, q1 - q0), interpolation=cv2.INTER_AREA).astype(sky_weight.dtype)
    top = judged["top"]
    land_el = 30.0 - top * DEG
    return {"model": judged.get("model", MODEL_FILE.name), "feature_version": judged.get("feature_version", 1), "frame_gain": gain_rec, "sure_sky_share": round(float(np.mean(sure)), 4) if sure is not None else None,
            "sure_taken_share": round(taken, 4),
            "sure_rule": (f"sky for the sky steps from {SURE_ABOVE_DEG} deg over the land top where the smoothed sky chance is {SURE_P} or more"
                          if sure is not None else "off (the model's features are older than 2)" if SURE else "off"), "rows": [int(r0), int(r1)], "restored_share": round(changed, 4),
            "kept_share": round(float(np.mean(wf < 0.5)), 4),
            "land_top_el_deg": {"median": round(float(np.median(land_el)), 2), "max": round(float(land_el.max()), 2)},
            "fade_deg": [FADE_FROM_DEG, FADE_DEG], "rule": "the frames' colors under the model's land top, the cleaned sky "
            f"from {FADE_FROM_DEG} deg over it, whole from {FADE_DEG} deg (smoothstep, times the model's sky chance)",
            "weight": wf}
