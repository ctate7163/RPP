"""1.0.7: a finished panorama's sky side cleaned - the mesh that hangs in the sky found and taken out of the depth
image, the full 3D model and the pictures.

Christian, 23-24 Nov 2026: "the floating artifact in wildcat ridge is still there ... Try something new"; (a picture of
stretched white triangles along a ridge) "here is one of those artifacts" - "I think olifants".  At Olifants (sol 1883)
the masked mesh has skins that reach from the rock ridge 10 m away up into the sky.  The frames saw sky there, so the
skins are painted with sky: nothing shows in the panorama, drawn from the pivot, but in the full 3D model they are
white curtains as soon as the eye leaves the pivot, and the rock-colored slivers at their far ends are the dark
dashes that float over the ridge.

From the panorama's own center depth and its left eye (16-bit where it is there), nothing rendered:

* the **background** - the pixels without a surface that the render's sky weight (well above the skyline) reaches
  through pixels of the sky's own color down to the skyline: the sky, and the hazy hills beyond every surface;
* **painted** - surface pixels within :data:`REACH_DEG` of the background that have its color (every channel within
  :data:`PAINT_TOL` of the background's local mean) and are joined to it: a surface that shows what is behind it is
  not there;
* **hanging** - what is then left of the near surface without a way down to the ground under the pivot
  (:func:`rpp.ibr.shell.ground_joined`): the slivers.

:func:`clean_range` gives the depth without both (kept in ``<prefix>_ods_depth_clean.npz``); the shell is built from
it (:mod:`rpp.ibr.shell`), the terrain's triangles that lie in those pixels at that depth are left out of the model
(:func:`drop_faces`), and the hanging pixels are painted with what surrounds them in every eye when the 8-bit views are
made from the 16-bit ones (:func:`paint_eye`, :func:`rpp.ibr.linear16.retone`) - when the station's
``post_display.json`` says so (:func:`settings`).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

PathLike = Union[str, Path]
log = logging.getLogger("rpp.ibr")

CLEAN_VERSION = 1
CLEAN_NAME = "ods_depth_clean.npz"
SETTINGS_FILE = "post_display.json"
ROWS_DEG = (45.0, -20.0)        # the rows looked at: elevation from / to
SEED_WEIGHT = 0.5               # the render's sky weight above this is sky for certain
BACK_TOL = 0.15                 # background: within this (log) of its column's sky, every channel
PAINT_TOL = 0.05                # painted: within this (log) of the local background, every channel
PAINT_PASSES = 8
REACH_DEG = 1.0                 # the local background: a Gaussian of this sigma over the background's pixels
RIM_RINGS = 2                   # drop_faces: the rings of rim triangles that go with a skin
LOOSE_MAX_FACES = 2000          # ... and the pieces of fewer triangles that the cut leaves loose
PAINT_GROW_DEG = 0.25           # the hanging pixels grown by this before they are painted (an eye's parallax)


def _wrap_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    import cv2
    pad = int(3 * sigma) + 1
    w = np.concatenate([a[:, -pad:], a, a[:, :pad]], axis=1)
    return cv2.GaussianBlur(w, (0, 0), sigma)[:, pad:-pad]


def _joined(mask: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """The pieces of ``mask`` (8-connected, the seam closed) that hold a pixel of ``seed``."""
    import cv2
    W = mask.shape[1]
    n, lab = cv2.connectedComponents(np.concatenate([mask, mask[:, :1]], axis=1).astype(np.uint8), connectivity=8)
    lab = lab[:, :W]
    ids = np.unique(lab[seed & mask])
    ids = ids[ids > 0]
    if not len(ids):
        return np.zeros_like(mask)
    hit = np.zeros(n, bool)
    hit[ids] = True
    # the seam: a piece that ends at column W - 1 beside a piece that holds the seed at column 0, and back
    for _ in range(2):
        a, b = lab[:, 0], lab[:, -1]
        both = (a > 0) & (b > 0)
        t = hit[a] | hit[b]
        hit[a[both & t]] = True
        hit[b[both & t]] = True
    return hit[lab] & mask


def find(rng: np.ndarray, eye: np.ndarray, weight: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """The painted and the hanging pixels of a center depth ``rng`` (H x W, m; inf / nan = no surface) with the eye
    panorama ``eye`` (any size, 3 channels, linear 16-bit or 8-bit) and the render's sky ``weight`` (small, 0-255 or
    0-1; None: the sky is what has no surface above 20 deg).  {"painted", "hanging": H x W bool, "background": the
    share of the rows looked at, ...}."""
    import cv2
    from .shell import ground_joined
    H, W = rng.shape
    r0, r1 = max(0, int(H * (90.0 - ROWS_DEG[0]) / 180.0)), min(H, int(np.ceil(H * (90.0 - ROWS_DEG[1]) / 180.0)))
    R = rng[r0:r1]
    eh = eye.shape[0]
    E = eye[int(round(r0 * eh / H)):int(round(r1 * eh / H)), :, :3]
    if E.shape[:2] != R.shape:
        E = cv2.resize(E, (W, r1 - r0), interpolation=cv2.INTER_AREA)
    E = np.maximum(E.astype(np.float32), 1.0)
    surf = np.isfinite(R) & (R > 0)
    el = 90.0 - (np.arange(r0, r1) + 0.5) / H * 180.0
    if weight is not None:
        w = np.asarray(weight, np.float32)
        w = w / (255.0 if w.max() > 1.5 else 1.0)
        wf = cv2.resize(w, (W, H), interpolation=cv2.INTER_LINEAR)[r0:r1]
        seed = (wf > SEED_WEIGHT) & ~surf
    else:
        seed = ~surf & (el > 20.0)[:, None]
    out = {"painted": np.zeros((H, W), bool), "hanging": np.zeros((H, W), bool), "background": 0.0, "rows": [r0, r1]}
    if seed.sum() < 1000:
        return out
    # each column's sky: its lowest degree of seed pixels, evened over 2 deg of azimuth
    deg = max(2, int(round(H / 180.0)))
    last = (seed.shape[0] - 1) - np.argmax(seed[::-1], axis=0)             # the lowest seed row of a column
    has = seed.any(axis=0)
    rows = np.arange(R.shape[0])[:, None]
    band = seed & (rows > (last - deg)[None, :]) & (rows <= last[None, :])
    num = (E * band[..., None]).sum(axis=0)
    den = band.sum(axis=0).astype(np.float32)
    sg = 2.0 * W / 360.0
    col = _wrap_blur(num[None].astype(np.float32), sg)[0] / np.maximum(_wrap_blur((den * has)[None], sg)[0][:, None], 1e-6)
    like = np.abs(np.log(E / np.maximum(col[None], 1.0))).max(axis=2) < BACK_TOL
    back = _joined((~surf) & (like | seed), seed)
    out["background"] = float(back.mean())
    # the local background color, and the surface that has it
    sg = REACH_DEG * W / 360.0
    painted = np.zeros_like(surf)
    for _ in range(PAINT_PASSES):                                # a wide skin is found from its rim inward
        known = back | painted
        bden = _wrap_blur(known.astype(np.float32), sg)
        ext = np.dstack([_wrap_blur(E[..., k] * known, sg) for k in range(3)]) / np.maximum(bden[..., None], 1e-6)
        cand = surf & (bden > 0.02) & (np.abs(np.log(E / np.maximum(ext, 1.0))).max(axis=2) < PAINT_TOL)
        new = _joined(cand | back, back) & cand
        grown = int((new & ~painted).sum())
        painted |= new
        if grown < 0.01 * (W / 360.0) ** 2:
            break
    out["painted"][r0:r1] = painted
    r2 = np.where(out["painted"], np.inf, rng)
    j = ground_joined(r2)
    out["hanging"] = np.isfinite(r2) & (r2 > 0) & ~np.isfinite(j)
    return out


def _stamp(*files: Path) -> list:
    return [f"{f.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}" for f in files if f.is_file()]


def _pre(prefix: str) -> str:
    return f"{prefix}_" if prefix else ""


def clean_masks(folder: PathLike, prefix: str, force: bool = False) -> Optional[Dict[str, Any]]:
    """{"painted", "hanging": bool masks of the folder's center depth, "record"} - found once and kept in
    ``<prefix>_ods_depth_clean.npz``.  None when the folder lacks the depth or a left eye."""
    import cv2
    d, p = Path(folder), _pre(prefix)
    dep = d / f"{p}ods_centre_depth.npz"
    eye_f = next((f for f in (d / f"{p}ods_left_16.png", d / f"{p}ods_left.png") if f.is_file()), None)
    if not dep.is_file() or eye_f is None:
        return None
    # the 8-bit eye is written again by the display step: the stamp is the depth's and the 16-bit eye's
    stamp = _stamp(dep) + (_stamp(eye_f) if eye_f.name.endswith("_16.png") else [eye_f.name])
    out = d / f"{p}{CLEAN_NAME}"
    if out.is_file() and not force:
        try:
            with np.load(out, allow_pickle=False) as z:
                rec = json.loads(str(z["record"]))
                if rec.get("version") == CLEAN_VERSION and rec.get("made_from") == stamp:
                    shape = tuple(int(x) for x in z["shape"])
                    n = shape[0] * shape[1]
                    return {"painted": np.unpackbits(z["painted"])[:n].reshape(shape).astype(bool),
                            "hanging": np.unpackbits(z["hanging"])[:n].reshape(shape).astype(bool), "record": rec}
        except Exception:                                        # noqa: BLE001 - found again
            pass
    with np.load(dep) as z:
        rng = z["range"].astype(np.float32)
    eye = cv2.imread(str(eye_f), cv2.IMREAD_UNCHANGED)
    wf = d / f"{p}ods_sky_weight.png"
    weight = cv2.imread(str(wf), cv2.IMREAD_GRAYSCALE) if wf.is_file() else None
    r = find(rng, eye, weight)
    H, W = rng.shape
    px_deg2 = (W / 360.0) ** 2
    rec = {"version": CLEAN_VERSION, "made_from": stamp, "eye": eye_f.name, "sky_weight": wf.name if weight is not None else None,
           "painted_deg2": round(float(r["painted"].sum()) / px_deg2, 3), "hanging_deg2": round(float(r["hanging"].sum()) / px_deg2, 4),
           "painted_near_deg2": round(float((r["painted"] & (rng < 30.0)).sum()) / px_deg2, 3),
           "background_share": round(r["background"], 4),
           "rule": f"background: no surface, within {BACK_TOL} (log) of the column's sky, joined to the render's sky; painted: "
                   f"surface within {PAINT_TOL} (log) of the background's local mean (sigma {REACH_DEG} deg), joined to it; "
                   f"hanging: near surface then left without a way to the ground"}
    np.savez_compressed(out, painted=np.packbits(r["painted"]), hanging=np.packbits(r["hanging"]), shape=np.array([H, W]),
                        record=json.dumps(rec))
    log.info("sky: %s - %.2f deg2 of surface painted with the background (%.2f within 30 m), %.3f deg2 hanging",
             d.name, rec["painted_deg2"], rec["painted_near_deg2"], rec["hanging_deg2"])
    return {"painted": r["painted"], "hanging": r["hanging"], "record": rec}


def clean_range(folder: PathLike, prefix: str, rng: Optional[np.ndarray] = None) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """The folder's center depth without the painted and the hanging pixels (inf there), and the record.  The depth as
    it is (and {}) when nothing can be found."""
    d = Path(folder)
    if rng is None:
        dep = d / f"{_pre(prefix)}ods_centre_depth.npz"
        if not dep.is_file():
            return None, {}
        with np.load(dep) as z:
            rng = z["range"].astype(np.float32)
    try:
        m = clean_masks(d, prefix)
    except Exception as e:                                       # noqa: BLE001 - the depth as rendered
        log.warning("sky: the depth of %s was not cleaned (%s: %s)", d.name, type(e).__name__, e)
        m = None
    if m is None or m["painted"].shape != rng.shape:
        return rng, {}
    out = rng.copy()
    out[m["painted"] | m["hanging"]] = np.inf
    return out, m["record"]


def drop_faces(V: np.ndarray, F: np.ndarray, rng: np.ndarray, gone: np.ndarray, azimuth0_deg: float = 0.0,
               tol: float = 0.2) -> np.ndarray:
    """The triangles of a terrain part (``V`` in the model's frame about the pivot: x east, y up, z south) to keep:
    False for one whose center lies in a pixel of ``gone`` (the painted and hanging pixels of the center depth ``rng``)
    and is the surface seen there (its range within ``tol`` of the depth's)."""
    c = V[F].mean(axis=1)
    r = np.linalg.norm(c, axis=1)
    H, W = rng.shape
    el = np.degrees(np.arcsin(np.clip(c[:, 1] / np.maximum(r, 1e-9), -1.0, 1.0)))
    az = (np.degrees(np.arctan2(c[:, 0], -c[:, 2])) - azimuth0_deg) % 360.0
    yy = np.clip(((90.0 - el) / 180.0 * H).astype(int), 0, H - 1)
    xx = np.clip((az / 360.0 * W).astype(int), 0, W - 1)
    d = rng[yy, xx]
    seen = np.isfinite(d) & (np.abs(r - d) < tol * np.maximum(d, 1e-6))
    drop = gone[yy, xx] & seen
    if not drop.any():
        return ~drop
    # the skins' rims (their centers lie on the darker pixels of a skin's edge): a triangle with two corners on
    # triangles left out goes too, twice over; then the small pieces that this cut loose
    for _ in range(RIM_RINGS):
        vd = np.zeros(len(V), bool)
        vd[F[drop].ravel()] = True
        drop |= vd[F].sum(axis=1) >= 2
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        K = F[~drop]
        e = np.concatenate([K[:, [0, 1]], K[:, [1, 2]]])
        n, lab = connected_components(coo_matrix((np.ones(len(e), bool), (e[:, 0], e[:, 1])), shape=(len(V), len(V))), directed=False)
        size = np.bincount(lab[K[:, 0]], minlength=n)
        vd = np.zeros(len(V), bool)
        vd[F[drop].ravel()] = True
        cut = np.zeros(n, bool)
        cut[np.unique(lab[vd])] = True
        loose = cut & (size < LOOSE_MAX_FACES)
        drop[~drop] = loose[lab[K[:, 0]]]
    except Exception:                                            # noqa: BLE001 - the pieces stay
        pass
    return ~drop


# ----------------------------------------------------------------------------------------------- the display step
def base_folder(out: PathLike) -> Path:
    d = Path(out)
    return d.parent if d.name == "with_rover" else d


def settings(out: PathLike) -> Dict[str, Any]:
    """The station's display settings (``post_display.json`` of its folder; {} when it has none):
    {"gain": the 8-bit standard and original-color views' gain on the linear values, "paint": 1 - the hanging pixels
    painted, ...}."""
    try:
        return json.loads((base_folder(out) / SETTINGS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def display_gain(out: PathLike) -> float:
    try:
        g = float(settings(out).get("gain") or 1.0)
    except (TypeError, ValueError):
        g = 1.0
    return g if 0.5 <= g <= 2.0 else 1.0


_PAINT: Dict[str, Any] = {}


def _paint_mask(out: Path) -> Optional[np.ndarray]:
    """The hanging pixels of the station (its terrain-only folder's), grown; without the rover's pixels in the
    rover's folder.  Kept for the folder being worked on."""
    import cv2
    key = str(out.resolve())
    if _PAINT.get("key") == key:
        return _PAINT.get("mask")
    base = base_folder(out)
    f = next(iter(sorted(base.glob("*" + CLEAN_NAME))), None)
    mask = None
    if f is not None:
        try:
            with np.load(f, allow_pickle=False) as z:
                shape = tuple(int(x) for x in z["shape"])
                h = np.unpackbits(z["hanging"])[:shape[0] * shape[1]].reshape(shape)
            if h.any():
                k = max(1, int(round(PAINT_GROW_DEG * shape[1] / 360.0)))
                mask = cv2.dilate(h, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
                if out != base:
                    dep = next(iter(sorted(out.glob("*ods_centre_depth.npz"))), None)
                    if dep is not None:
                        with np.load(dep) as z:
                            if "rover" in z.files and z["rover"].shape == mask.shape:
                                kr = max(1, int(round(3.0 * shape[1] / 360.0)))
                                rov = cv2.dilate(z["rover"].astype(np.uint8), np.ones((2 * kr + 1, 2 * kr + 1), np.uint8)) > 0
                                mask &= ~rov
        except Exception as e:                                   # noqa: BLE001 - nothing painted
            log.warning("sky: no paint mask for %s (%s)", out, e)
            mask = None
    _PAINT.update(key=key, mask=mask)
    return mask


def paint_eye(out: PathLike, eye: np.ndarray) -> np.ndarray:
    """An eye panorama of the folder ``out`` (uint16 or uint8, 3 channels) with the station's hanging pixels painted
    with what surrounds them (each piece inpainted, Telea) - when the station's settings say "paint".  The array
    itself, changed in place, or as it is."""
    import cv2
    out = Path(out)
    if not settings(out).get("paint"):
        return eye
    mask = _paint_mask(out)
    if mask is None or not mask.any():
        return eye
    H, W = eye.shape[:2]
    m = mask if mask.shape == (H, W) else cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    pad = max(8, int(round(0.5 * W / 360.0)))
    for i in range(1, n):
        x, y, w, h = (int(v) for v in st[i, :4])
        x0, x1, y0, y1 = max(0, x - pad), min(W, x + w + pad), max(0, y - pad), min(H, y + h + pad)
        mm = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        for c in range(3):
            eye[y0:y1, x0:x1, c] = cv2.inpaint(np.ascontiguousarray(eye[y0:y1, x0:x1, c]), mm, 3, cv2.INPAINT_TELEA)
    return eye
