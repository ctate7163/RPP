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
  (:func:`ground_joined`): the slivers.

:func:`clean_range` gives the depth without both (kept in ``<prefix>_ods_depth_clean.npz``); the shell is built from
it (:mod:`rover_photogrammetry.ibr.shell`), the terrain's triangles that lie in those pixels at that depth are left out of the model
(:func:`drop_faces`), and the hanging pixels are painted with what surrounds them in every eye when the 8-bit views are
made from the 16-bit ones (:func:`paint_eye`, :func:`rover_photogrammetry.ibr.linear16.retone`) - when the station's
``post_display.json`` says so (:func:`settings`).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

PathLike = Union[str, Path]
log = logging.getLogger("rover_photogrammetry.ibr")

CLEAN_VERSION = 5
CLEAN_NAME = "ods_depth_clean.npz"
SETTINGS_FILE = "post_display.json"
ROWS_DEG = (45.0, -20.0)        # the rows looked at: elevation from / to
SEED_WEIGHT = 0.5               # the render's sky weight above this is sky for certain
BACK_TOL = 0.15                 # background: within this (log) of its column's sky, every channel
PAINT_TOL = 0.05                # painted: within this (log) of the local background, every channel
PAINT_PASSES = 8
SMOOTH_MIN, SMOOTH_X_SKY = 0.015, 4.0   # a painted piece's median local contrast (log, sigma 2 px): at most this, or x the sky's
PAINT_MAX_M = 16.0              # painted pixels count within this distance over the ground (the terrain part's)
# (z110 prune: FLOAT_PIECES, off - off_terrain finds what stands in front of the terrain part - is gone; in_front stays.)
OFF_RADIUS_M, OFF_FRONT, OFF_MIN_DEG2, OFF_MIN_EL_DEG = 19.0, 0.75, 0.1, -60.0
FLOAT_ROWS_DEG = (60.0, -75.0)
FLOAT_STEP, FLOAT_BEHIND, FLOAT_SHARE = 1.12, 1.3, 0.92
FLOAT_MIN_DEG2, FLOAT_MAX_DEG2, FLOAT_MAX_M = 0.02, 400.0, 60.0
REACH_DEG = 1.0                 # the local background: a Gaussian of this sigma over the background's pixels
RIM_RINGS = 2                   # drop_faces: the rings of rim triangles that go with a skin
LOOSE_MAX_FACES = 2000          # ... and the pieces of fewer triangles that the cut leaves loose
PAINT_SMALL_DEG2 = 2.0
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
    out = {"painted": np.zeros((H, W), bool), "hanging": np.zeros((H, W), bool), "floating": np.zeros((H, W), bool), "background": 0.0, "rows": [r0, r1]}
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
    # only where the terrain part is (PAINT_MAX_M over the ground): a skin farther off stays a surface of the shell,
    # painted with sky as it is - taken out, the crest's own picture was left on the far shell behind it (Wildcat Ridge)
    painted &= (R * np.cos(np.radians(el))[:, None] < PAINT_MAX_M)
    # ... and only a piece as smooth as the sky: the frames' sky has no texture, the ground has.  Pale ground beside a
    # hazy far slope has the background's color too (Taylorfjellet, 12 to 15 m off and under the horizon: 40 square
    # degrees of real ground were taken, and the model had holes) - its local contrast is ten times the sky's
    if painted.any():
        Lm = np.log(E.mean(axis=2))
        bl = lambda q: cv2.GaussianBlur(q, (0, 0), 2.0)          # noqa: E731
        sd = np.sqrt(np.maximum(bl(Lm * Lm) - bl(Lm) ** 2, 0.0))
        lim = max(SMOOTH_MIN, SMOOTH_X_SKY * float(np.median(sd[back]))) if back.any() else SMOOTH_MIN
        npc, labp = cv2.connectedComponents(painted.astype(np.uint8), connectivity=8)
        if npc > 1:
            idx = labp[painted]
            order = np.argsort(idx, kind="stable")
            cuts = np.flatnonzero(np.diff(idx[order])) + 1
            meds = np.array([np.median(g) for g in np.split(sd[painted][order], cuts)])
            ids = idx[order][np.concatenate([[0], cuts])]
            ok = np.zeros(npc, bool)
            ok[ids] = meds <= lim
            painted &= ok[labp]
        out["smooth_limit"] = round(lim, 4)
    out["painted"][r0:r1] = painted
    r2 = np.where(out["painted"], np.inf, rng)
    j = ground_joined(r2)
    out["hanging"] = np.isfinite(r2) & (r2 > 0) & ~np.isfinite(j)
    r2[out["hanging"]] = np.inf
    out["floating"] = np.zeros((H, W), bool)
    return out


def terrain_depth(V: np.ndarray, F: np.ndarray, shape: Tuple[int, int], azimuth0_deg: float = 0.0, step: int = 4) -> Optional[np.ndarray]:
    """The terrain part (``V``, ``F``: m about the pivot, x east, y up, z south) seen from the pivot as a depth image of
    ``shape`` (H, W; equirectangular, row 0 the zenith; inf where no triangle is) - rays every ``step`` pixels (open3d).
    None without open3d."""
    import cv2
    try:
        import open3d as o3d
    except Exception:                                            # noqa: BLE001
        return None
    H, W = shape
    h, w = max(2, H // step), max(4, W // step)
    el = np.radians(90.0 - (np.arange(h) + 0.5) / h * 180.0)[:, None]
    az = np.radians((np.arange(w) + 0.5) / w * 360.0 + azimuth0_deg)[None, :]
    d = np.stack([np.cos(el) * np.sin(az), np.sin(el) * np.ones_like(az), -np.cos(el) * np.cos(az)], axis=-1).astype(np.float32)
    rays = np.concatenate([np.zeros_like(d), d], axis=-1).reshape(-1, 6)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
    t = sc.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(h, w)
    return cv2.resize(t, (W, H), interpolation=cv2.INTER_NEAREST)


def off_terrain(rng: np.ndarray, td: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """1.0.7 (Wildcat Ridge - Christian: "the floating artifact in wildcat ridge is still there ... Try something new"):
    the near surface of the center depth ``rng`` that is NOT the terrain part (``td``, :func:`terrain_depth`) - within
    OFF_RADIUS_M of the pivot over the ground, and either in front of the terrain part (nearer than OFF_FRONT x its
    depth) or where the terrain part has nothing.  The terrain part is the one sheet of ground within 20 m; a wall of
    mesh that stands on it (Wildcat Ridge: 4 to 8 m from the pivot, from the ground to 7 deg over the horizon, painted
    with the ground and sky the frames saw behind it) is in the masked mesh and so in the panorama's depth, but not in
    that sheet.  Such pixels (pieces of OFF_MIN_DEG2 or more) take the terrain part's depth where it has one, else the
    depth of what surrounds them (:func:`fill_behind`).  (the depth cleaned, the mask, a record)."""
    import cv2
    H, W = rng.shape
    el = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    surf = np.isfinite(rng) & (rng > 0)
    hit = np.isfinite(td)
    on = hit & (rng >= OFF_FRONT * td)
    x = surf & ~on & (rng * np.cos(np.radians(el))[:, None] < OFF_RADIUS_M) & (el > OFF_MIN_EL_DEG)[:, None]
    x = cv2.morphologyEx(x.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(x, connectivity=8)
    px_deg2 = (W / 360.0) ** 2
    big = np.zeros(n, bool)
    big[1:] = st[1:, 4] >= OFF_MIN_DEG2 * px_deg2
    m = big[lab]
    rec = {"off_terrain_deg2": round(float(m.sum()) / px_deg2, 3), "pieces": int(big.sum()),
           "largest_deg2": round(float(st[1:, 4].max()) / px_deg2, 3) if n > 1 else 0.0}
    if not m.any():
        return rng, m, rec
    m = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0     # with the pieces' edge pixels
    m &= surf
    out = rng.astype(np.float32).copy()
    front = m & hit
    out[front] = td[front]
    out = fill_behind(out, m & ~hit)
    return out, m, rec


def in_front(rng: np.ndarray) -> np.ndarray:
    """The pieces of a center depth that float: a piece of smooth depth (no step over FLOAT_STEP between neighbors)
    that is nearer than everything just beyond its edge - sky, or a surface FLOAT_BEHIND times farther - on
    FLOAT_SHARE of its rim.  A rock on the ground meets the ground at its foot; a sheet of mesh in the air meets nothing
    (Wildcat Ridge: a sheet 6 m from the pivot, 1 m wide, painted with the ground and the sky the frames saw behind
    it).  The piece that holds the bottom rows (the ground under the pivot) and the large ones are never taken."""
    import cv2
    H, W = rng.shape
    r0, r1 = max(0, int(H * (90.0 - FLOAT_ROWS_DEG[0]) / 180.0)), min(H, int(np.ceil(H * (90.0 - FLOAT_ROWS_DEG[1]) / 180.0)))
    R = rng[r0:r1]
    surf = np.isfinite(R) & (R > 0)
    L = np.where(surf, np.log(np.maximum(R, 1e-3)), np.float32(20.0)).astype(np.float32)
    k = np.float32(np.log(FLOAT_STEP))
    brk = np.zeros_like(surf)
    for ax in (0, 1):                                            # a step to the next pixel, down or to the right (the seam too)
        d = np.abs(L - np.roll(L, -1, axis=ax)) > k
        if ax == 0:
            d[-1] = False
        brk |= d | np.roll(d, 1, axis=ax)
    n, lab, st, _ = cv2.connectedComponentsWithStats((surf & ~brk).astype(np.uint8), connectivity=4)
    out = np.zeros((H, W), bool)
    px_deg2 = (W / 360.0) ** 2
    lo, hi = max(12, int(FLOAT_MIN_DEG2 * px_deg2)), int(FLOAT_MAX_DEG2 * px_deg2)
    bottom = set(np.unique(lab[-3:]).tolist())
    kb, ke = 9, 5
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if area < lo or area > hi or i in bottom or x == 0 or x + w >= W:
            continue
        m = 10
        y0, y1, x0, x1 = max(0, y - m), min(R.shape[0], y + h + m), max(0, x - m), min(W, x + w + m)
        C = (lab[y0:y1, x0:x1] == i)
        if float(np.median(R[y0:y1, x0:x1][C])) > FLOAT_MAX_M:
            continue
        c8 = C.astype(np.uint8)
        ring = (cv2.dilate(c8, np.ones((kb, kb), np.uint8)) > 0) & ~(cv2.dilate(c8, np.ones((ke, ke), np.uint8)) > 0)
        if ring.sum() < 8:
            continue
        Lc = cv2.dilate(np.where(C, L[y0:y1, x0:x1], np.float32(-20.0)), np.ones((2 * kb + 1, 2 * kb + 1), np.uint8))   # the piece's farthest depth nearby
        far = L[y0:y1, x0:x1] > Lc + np.float32(np.log(FLOAT_BEHIND))
        if float(far[ring].mean()) >= FLOAT_SHARE:
            out[r0 + y0:r0 + y1, x0:x1] |= cv2.dilate(c8, np.ones((ke, ke), np.uint8)) > 0     # with its edge pixels
    return out & np.isfinite(rng)


def fill_behind(rng: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``rng`` with the pixels of ``mask`` (floating pieces) given the depth of what surrounds them (each piece
    inpainted in log depth; sky where the surroundings are sky).  A copy."""
    import cv2
    out = rng.astype(np.float32).copy()
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    H, W = rng.shape
    for i in range(1, n):
        x, y, w, h = (int(v) for v in st[i, :4])
        m = 12
        y0, y1, x0, x1 = max(0, y - m), min(H, y + h + m), max(0, x - m), min(W, x + w + m)
        blk = out[y0:y1, x0:x1]
        Lb = np.where(np.isfinite(blk) & (blk > 0), np.log(np.maximum(blk, 1e-3)), np.float32(np.log(1e5))).astype(np.float32)
        f = cv2.inpaint(Lb, (lab[y0:y1, x0:x1] == i).astype(np.uint8), 5, cv2.INPAINT_TELEA)
        mm = lab[y0:y1, x0:x1] == i
        v = np.exp(f[mm])
        blk[mm] = np.where(v > 3e4, np.inf, v)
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
                            "hanging": np.unpackbits(z["hanging"])[:n].reshape(shape).astype(bool),
                            "floating": np.unpackbits(z["floating"])[:n].reshape(shape).astype(bool), "record": rec}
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
           "floating_deg2": round(float(r["floating"].sum()) / px_deg2, 3),
           "background_share": round(r["background"], 4),
           "rule": f"background: no surface, within {BACK_TOL} (log) of the column's sky, joined to the render's sky; painted: "
                   f"surface within {PAINT_TOL} (log) of the background's local mean (sigma {REACH_DEG} deg), joined to it; "
                   f"hanging: near surface then left without a way to the ground"}
    # what the views paint over: the hanging pixels, and the SMALL painted pieces - a small one may stand before the
    # terrain, not the sky (Wildcat Ridge: the top of the wall, a pale square on the ridge's foot); a large one is sky on sky
    npc, labp, stp, _ = cv2.connectedComponentsWithStats(r["painted"].astype(np.uint8), connectivity=8)
    smallp = np.zeros(npc, bool)
    smallp[1:] = stp[1:, 4] <= PAINT_SMALL_DEG2 * px_deg2
    r["paint"] = r["hanging"] | smallp[labp]
    np.savez_compressed(out, painted=np.packbits(r["painted"]), hanging=np.packbits(r["hanging"]), floating=np.packbits(r["floating"]), paint=np.packbits(r["paint"]), shape=np.array([H, W]),
                        record=json.dumps(rec))
    log.info("sky: %s - %.2f deg2 of near surface painted with the background, %.3f deg2 hanging, %.2f deg2 floating",
             d.name, rec["painted_deg2"], rec["hanging_deg2"], rec["floating_deg2"])
    return {"painted": r["painted"], "hanging": r["hanging"], "floating": r["floating"], "record": rec}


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
    out = fill_behind(rng, m["floating"]) if m["floating"].any() else rng.copy()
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
                h = np.unpackbits(z["paint" if "paint" in z.files else "hanging"])[:shape[0] * shape[1]].reshape(shape)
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
    eye = clean_sky(out, eye)
    if not settings(out).get("paint"):
        return eye
    if _SKY.get("key") == str(out.resolve()) and _SKY.get("got") is not None and _SKY["got"][3] is not None:
        return eye                                               # 1.2.1: above the skyline is only sky; below it nothing is painted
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


# ------------------------------------------------------------------------------------------------- the sky itself
SKY_NAME = "ods_sky_clean.npz"
SKY_VERSION = 12                 # 12: in glare, clipped red and green follow the blue (haze_under); 11 (1.2.1.dev9): never white, and far land follows its sky (under_white, haze_under); 10 (1.2.1.dev6): the station's one skyline says where the land ends (SKY_BY_LINE); 9 (1.1.5.dev24 bundle f): the dark-slab rule never takes far hills in the haze (Van Zyl, Seitah Overlook); 8 (1.1.5.dev24 bundle e / dev26): dark slabs (DARK_SLAB), zero_sky_deg2, clean_sky fills 0 holes; 7 (1.1.5.dev24 bundle c): the bright-sky rule never takes textured far land (Bell Island); 6 (1.1.4.dev4): the fill over a thin band of imaged sky fades toward its dark part; 5 (1.0.8): the model from the imaged sky alone (no flat fill at the pole); 3 (1.1.0): KEPT_MAX_ABOVE_DEG; 4: the bright-sky widening stops at land darker than the sky (Rockytop's ridge crest)
SKY_ALPHA_SHAPE = (1024, 2048)
SKY_OFF = 0.04                   # a sky pixel this far (log, any channel) from the smooth sky is "something there"
SKY_EDGE_WEIGHT = 0.6            # ... and it is kept when it is joined to the skyline side (the render's weight under this)
KEPT_MAX_ABOVE_DEG = 3.0         # 1.1.0: ... and no higher than this above the land's edge in its column (see station_sky)
LAND_PAINTED_WARN_DEG2 = 5.0      # 1.1.0: above this the self-check warns (Rockytop under the 1 Dec rule: 71; fixed: 0.5)
ZERO_SKY_WARN_DEG2 = 1.0         # 1.1.5.dev26: above this the self-check warns of sky rendered as 0 (Sol0797: 1,173)
LAND_DARKER_LOG = 0.15             # 1.1.0: the self-check's "clearly darker than the sky" (log)
BRIGHT_BELOW_EDGE_DEG = 0.5      # 1.1.0: sky brighter than the smooth sky is cleaned down to this far below the measured land's top
# 1.1.5.dev24 bundle c (Christian, 16 Dec 2026: "Bell island still has a sky terrain confusion for the East high standing
# horizon"): the bright-sky rule below rests on "far land under the hazy horizon sky is darker than the sky, never
# brighter".  At Sol1454 the land east of the mast rises to 15-19 deg, the smooth sky up there is dark, and the sunlit
# far slope beyond the mesh is brighter than it: 272 deg2 of far land under the sky model's own land top was painted
# with sky in the display step (the 16-bit eye had it right; the sky model had it right).  Sky is smooth and land has
# detail: the rule now leaves a pixel alone when its surroundings are textured - at least BRIGHT_TEXTURE_SHARE of the
# pixels within BRIGHT_TEXTURE_WINDOW_DEG differ from their own neighborhood (a Gaussian of BRIGHT_TEXTURE_FINE_DEG) by
# BRIGHT_TEXTURE_LOG or more.  A share, not an rms: the edge of a frame's bright slab in the sky is one step, a thin
# band of such pixels, and stays under the share, so the slab is still cleaned to its rim.  Measured at 8192 px on
# Sol1454 with these values: the far land the rule painted has a share of 0.47 (1st percentile) to 0.56 (5th) and
# more; the sky a degree off the land 0.02 (99th); a straight step of 25 % 0.23, its corner 0.40 (a few pixels).
# On an eye narrower than about 4096 px a step is too wide a part of the window: a slab's rim may stay (previews).
BRIGHT_TEXTURE_LOG = 0.010
BRIGHT_TEXTURE_FINE_DEG = 0.10
BRIGHT_TEXTURE_WINDOW_DEG = 1.5
BRIGHT_TEXTURE_SHARE = 0.35
BRIGHT_TEXTURE_WIDTH = 8192      # the measure is made on the eye at this width (or its own, when narrower)


def textured_share(eye: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """(shape) float32, 0-1: around each pixel of an equirectangular eye, the share of pixels with fine detail (see
    BRIGHT_TEXTURE_LOG).  0 in smooth sky, near 1 on land, low along a single step."""
    import cv2
    H, W = eye.shape[:2]
    w = min(W, BRIGHT_TEXTURE_WIDTH)
    h = max(1, int(round(H * w / W)))
    ppd = w / 360.0
    out = np.zeros((h, w), np.float32)
    pad = int(np.ceil(4 * max(1.0, BRIGHT_TEXTURE_FINE_DEG * ppd))) + 1    # (a narrow eye: a pixel at the least)
    for r0 in range(0, h, 1024):                               # in strips: a 16k eye as float is too much at once
        r1 = min(h, r0 + 1024)
        a0, a1 = max(0, r0 - pad), min(h, r1 + pad)
        s0, s1 = int(round(a0 * H / h)), int(round(a1 * H / h))
        blk = eye[s0:s1, :, :3].astype(np.float32).mean(axis=2)
        if w != W:
            blk = cv2.resize(blk, (w, a1 - a0), interpolation=cv2.INTER_AREA)
        L = np.log(np.maximum(blk, 1.0))
        hp = np.abs(L - cv2.GaussianBlur(L, (0, 0), max(1.0, BRIGHT_TEXTURE_FINE_DEG * ppd), borderType=cv2.BORDER_REFLECT))
        out[r0:r1] = (hp[r0 - a0:r1 - a0] >= BRIGHT_TEXTURE_LOG) & (blk[r0 - a0:r1 - a0] > 1.0)
    k = max(3, int(round(BRIGHT_TEXTURE_WINDOW_DEG * ppd)) | 1)
    out = cv2.blur(np.hstack([out[:, -k:], out, out[:, :k]]), (k, k))[:, k:-k]
    return cv2.resize(out, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


# 1.2.1 (Christian, 22 Dec 2026, 12:08: "Yes to all three"): one skyline and one sky.  The rules below (the kept, the bright and the
# dark-slab rule, the fringe, the gain) told sky from land by color, pixel by pixel; they took far hills in the haze for a frame's
# dark slab (eight stations on bundle f), or left slabs standing.  A station's line (rover_photogrammetry.ibr.skyline: hand points, the measured
# surface, the orbital terrain, the edge inside single frames) says once where the land ends: above it the smooth sky alone, below
# it every pixel as rendered.  The older rules stay for a station without the strip of its frames (made before 1.0.9) or without the
# orbital terrain, and for all with SKY_BY_LINE = False.
SKY_BY_LINE = True
LINE_FIT_DEG = 0.5               # the smooth sky is fitted on what the frames saw from this far above the line
LINE_BLEND_DEG = 0.25            # ... and comes in over this much above it
LINE_FOOT_DEG = (0.3, 0.9)       # the frames' own sky this far above the line: its color against the smooth sky's is taken out of the
LINE_FOOT_SIGMA_DEG = 0.5        # blend (evened over this much azimuth), so no light or dark outline follows a crest
LINE_FOOT_MAX_LOG = 0.6
# 1.2.1.dev9 (Christian, 24 Dec 2026, 17:05: "Investigate the other seven").  Two faults toward the Sun, at 4 of 62 stations by themselves
# and at about ten more beside others: the smooth sky passed the brightness from which the view fades to white, and stood there as a white
# patch with an edge (Sol0090_Z34, Sol1889_Z34); and the sky is held at SKY_THIN_MAX_RATIO while the far land under it kept all the glare
# of its frame, so that a hazy hill came out whiter than the sky (Sol0369_Z34) and the valley beside another frame's as a pale block.
SKY_WHITE_FROM, SKY_WHITE_TOP = 450.0, 580.0     # the view's 8-bit units (linear16.PIPELINE_FADE_FROM: 600): bent from the first, never over the second
HAZE_DEG = 5.0                   # far land this far below the line follows its sky, in full down to 0.6 of it
HAZE_FROM_M = 150.0              # ... and only land at least this far off, or whose distance nobody measured
HAZE_SHARE = (0.55, 0.8)         # what is darker than this part of its frame's sky, and of the smooth sky, stays as it is
HAZE_GLARE = (1.05, 1.2)         # ... from a frame's sky this much brighter than the smooth sky on, in full from the second
HAZE_BEHIND = (0.28, 0.42)       # in haze green and red are up to 0.3 of the way behind the blue (6 stations, 95 % of the cells); farther, they are clipped
HAZE_LAG = 0.10                  # ... and come to be this much behind it
CREST_SKY = (0.80, 0.95)         # over the crest, in glare: a pixel whose blue has this part of the smooth sky's is sky, in full at the second
HAZE_MAX_LOG = 1.5
SKY_COLOR_MAX_LOG = 0.04         # a channel of the smooth sky leaves the sky's median color by no more than this (log)
SKY_DARK_OUT = 0.25              # 1.0.8: a sky cell this much (log) darker than its row's median is left out of the model
PROVENANCE_NAME = "provenance.png"
PROVENANCE_SKY_FILL_BGR = (230, 200, 160)   # rover_photogrammetry.ibr.ods: the provenance color of the sky filled above the frames


def imaged_sky(folder: PathLike) -> Optional[np.ndarray]:
    """1.0.8 (Christian, 26 Nov 2026: "Sometimes the top pole has a dark color"): where the folder's panorama was
    colored by a frame - False where the render filled the sky above the frames (one flat color up to the zenith: the
    panorama's median sky, gray or blue under a sky the frames show white) - from its provenance picture.  None
    without it."""
    import cv2
    f = Path(folder) / PROVENANCE_NAME
    if not f.is_file():
        return None
    a = cv2.imread(str(f), cv2.IMREAD_COLOR)
    if a is None:
        return None
    return ~(a == np.array(PROVENANCE_SKY_FILL_BGR, np.uint8)).all(axis=2)


def sky_model_sym(eye: np.ndarray, weight: np.ndarray, imaged: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """The sky of a linear eye panorama as a smooth picture, (180, 360, 3) at one degree in the eye's units: where the
    render's ``weight`` is 1, the sky folded about the Sun's azimuth (the axis about which it is most alike) - where
    the two sides agree their mean, where they differ the brighter (a frame's dark edge or vignette is on one side
    only) - then smoothed (2 deg up, 6 deg around)."""
    import cv2
    from scipy import ndimage as ndi
    e = cv2.resize(eye[..., :3].astype(np.float32), (1440, 720), interpolation=cv2.INTER_AREA)
    w = cv2.resize(np.asarray(weight, np.float32), (1440, 720), interpolation=cv2.INTER_LINEAR)
    w = w / (255.0 if w.max() > 1.5 else 1.0)
    full = (w > 0.98).astype(np.float32)
    n_fill = 0
    if imaged is not None:                                       # 1.0.8: the sky the frames saw alone - the render's fill
        im = cv2.resize(np.asarray(imaged, np.float32), (1440, 720), interpolation=cv2.INTER_AREA) > 0.99   # above them is
        n_fill = int(((full > 0) & ~im).sum())                   # made here from the seen sky around it, not kept
        if ((full > 0) & im).sum() >= 4000:
            full = full * im
        else:
            n_fill = 0
    den = cv2.resize(full, (360, 180), interpolation=cv2.INTER_AREA)
    cell = cv2.resize(e * full[..., None], (360, 180), interpolation=cv2.INTER_AREA) / np.maximum(den[..., None], 1e-6)
    ok = den > 0.9
    if ok.sum() < 500:
        raise ValueError("too little sky")
    lb = np.where(ok, np.log(np.maximum(cell.mean(axis=2), 1.0)), np.nan)
    n_dark = 0
    if imaged is not None and n_fill:                            # 1.0.8: no dark blot (a frame's black corner, a blown Sun)
        import warnings                                          # is carried up to the pole
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # rows without sky
            dark = ok & (lb < np.nanmedian(lb, axis=1)[:, None] - SKY_DARK_OUT)
        n_dark = int(dark.sum())
        if n_dark and (ok & ~dark).sum() >= 500:
            ok = ok & ~dark
            lb = np.where(ok, lb, np.nan)
        else:
            n_dark = 0
    best, az0 = None, 0
    for a in range(180):                                         # the axis: mirror az -> 2a - az
        m = lb[:, (2 * a - np.arange(360)) % 360]
        dlt = np.abs(lb - m)
        v = np.isfinite(dlt)
        if v.sum() < 500:
            continue
        sc = float(np.mean(np.minimum(dlt[v], 0.3)))           # (the mean: half the sky is the fitted fill, alike about any axis)
        if best is None or sc < best:
            best, az0 = sc, a
    idx = (2 * az0 - np.arange(360)) % 360
    mc, mok = cell[:, idx], ok[:, idx]
    lm = lb[:, idx]
    both = ok & mok
    sdiff = np.clip((np.abs(lb - lm) - 0.02) / 0.04, 0.0, 1.0)
    bright = np.where((lm > lb)[..., None], mc, cell)
    val = np.where(both[..., None], (1.0 - sdiff[..., None]) * 0.5 * (cell + mc) + sdiff[..., None] * bright,
                   np.where(ok[..., None], cell, mc))
    have = ok | mok
    wgt = have.astype(np.float64)
    sig = (2.0, 6.0)
    for _ in range(6):                                           # the cells without sky: from those around, wider each time
        num = ndi.gaussian_filter(np.where(have[..., None], val, 0.0) * 1.0, sigma=(sig[0], sig[1], 0), mode=("nearest", "wrap", "nearest"))
        dn = ndi.gaussian_filter(wgt, sigma=sig, mode=("nearest", "wrap"))
        fill = num / np.maximum(dn[..., None], 1e-9)
        newly = ~have & (dn > 0.05)
        val = np.where(newly[..., None], fill, val)
        have = have | newly
        wgt = have.astype(np.float64)
        sig = (sig[0] * 2, sig[1] * 2)
        if have.all():
            break
    val = np.where(have[..., None], val, np.nanmedian(np.where(ok[..., None], cell, np.nan), axis=(0, 1)))
    thin = _thin_band(val, ok | mok)
    if thin.get("applied"):
        val = thin.pop("val")
    model = ndi.gaussian_filter(val, sigma=(2.0, 6.0, 0), mode=("nearest", "wrap", "nearest")).astype(np.float32)
    return model, {"axis_azimuth_deg": int(az0), "asymmetry_log_median": round(float(best or 0.0), 4), "sky_cells": int(ok.sum()),
                   "fill_deg2": round(n_fill / 16.0, 1), "dark_cells_out": n_dark, "thin_band": thin}


# 1.1.4.dev4 (Christian, 11 Dec 2026, Sol0369_Z34: "a white dome over most of the sky"): a Mastcam-Z pan sees the sky
# only in a band a few degrees over the land (Sol0369_Z34: 603 one-degree cells, the band's top at about 5 deg).  The fill
# above carried each column's band straight up to the pole, and the band is the sky's brightest part - toward the Sun
# and along the hazy horizon - so a third of the sky went as bright as the horizon toward the Sun (2-2.5 times its
# darkest part, over display white), with steps where the widening fill doubled its reach.  The sky over a thin band
# now fades, above the band's top in its column, toward the band's darkest part (its SKY_THIN_ZENITH_PCT percentile of
# brightness, in its own color): one SKY_THIN_FADE_DEG e-folding.  A sky the frames saw higher up keeps the fill as it
# was (it reaches only a few degrees there).
SKY_THIN_TOP_DEG = 15.0          # a band whose top lies under this (median over the azimuth) is thin
SKY_THIN_FADE_DEG = 12.0
SKY_THIN_ZENITH_PCT = 20.0
SKY_THIN_MAX_RATIO = 1.5         # the thin band's sky is at most this times its dark part's brightness


def _thin_band(val: np.ndarray, seen: np.ndarray) -> Dict[str, Any]:
    """The fill above a thin band of imaged sky faded toward the band's dark part (see SKY_THIN_TOP_DEG).  ``val``:
    the filled model (180 x 360 x 3, row 0 at +90 deg; on ``seen`` the sky as folded), ``seen``: the cells the frames
    saw (or their mirror about the Sun's axis)."""
    H, W = seen.shape
    cols = seen.any(axis=0)
    if cols.sum() < 10:
        return {"applied": False, "reason": "too few columns with sky"}
    top = np.where(cols, seen.argmax(axis=0), -1).astype(np.float64)     # the highest seen row in each column
    xs = np.flatnonzero(cols)
    top = np.interp(np.arange(W), xs, top[xs], period=W)                 # columns without sky: from their neighbors
    top_el = 90.0 - (top + 0.5) * 180.0 / H
    med = float(np.median(top_el))
    if med >= SKY_THIN_TOP_DEG:
        return {"applied": False, "band_top_deg_median": round(med, 1)}
    lum = val.mean(axis=2)
    lv = lum[seen]
    cut = np.percentile(lv, SKY_THIN_ZENITH_PCT)
    zen = np.median(val[seen & (lum <= cut)], axis=0)
    rows = (np.arange(H) + 0.5)[:, None]
    d = np.clip(top[None, :] - rows + 0.5, 0.0, None) * 180.0 / H     # degrees above the band's top
    w = (1.0 - np.exp(-d / SKY_THIN_FADE_DEG))[..., None]
    out = val * (1.0 - w) + zen[None, None, :] * w
    # the band itself is capped at SKY_THIN_MAX_RATIO times the dark part's brightness (its own color kept): a Mastcam-Z
    # frame's sky toward the Sun, or with stray light, was up to 3 times the band's dark part on Sol0369_Z34 (54k
    # against 18k, display white) - capped, the frames' sky over the cap is "bright" (station_sky) and painted with
    # the capped sky, so neither the glow nor a frame's brighter block stays white
    zl = float(zen.mean())
    lo = out.mean(axis=2)
    cap = SKY_THIN_MAX_RATIO * zl
    k = np.where(lo > cap, cap / np.maximum(lo, 1e-9), 1.0)[..., None]
    n_cap = int((k[..., 0] < 1.0).sum())
    out = out * k
    return {"applied": True, "val": out, "capped_cells": n_cap, "max_ratio": SKY_THIN_MAX_RATIO, "band_top_deg_median": round(med, 1), "fade_deg": SKY_THIN_FADE_DEG,
            "toward": [round(float(v), 1) for v in zen], "band_brightness_p20_p95": [round(float(cut), 1),
                                                                               round(float(np.percentile(lv, 95)), 1)]}


def _model_at(model: np.ndarray, shape: Tuple[int, int], rows: slice = slice(None)) -> np.ndarray:
    import cv2
    H, W = shape
    pad = np.concatenate([model[:, -1:], model, model[:, :1]], axis=1)
    ys = (np.arange(H)[rows] + 0.5) / H * 180.0 - 0.5
    xs = (np.arange(W) + 0.5) / W * 360.0 - 0.5 + 1.0
    return cv2.remap(pad, np.repeat(xs[None].astype(np.float32), len(ys), 0), np.repeat(ys[:, None].astype(np.float32), W, 1),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


SKY_WEIGHT_FULL = 1.0            # the render's sky weight at which the clean sky is taken in full (1.0: the weight as it is)
SKY_WEIGHT_NONE = 0.0            # ... and under which none of it is


def _steep(w: np.ndarray) -> np.ndarray:
    """The render's sky weight (0 at the skyline, 1 about 2.5 deg above it) as the clean sky's share: none under
    SKY_WEIGHT_NONE, all from SKY_WEIGHT_FULL up, a smooth step between."""
    if SKY_WEIGHT_FULL >= 1.0 and SKY_WEIGHT_NONE <= 0.0:
        return w
    t = np.clip((w - SKY_WEIGHT_NONE) / max(SKY_WEIGHT_FULL - SKY_WEIGHT_NONE, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


SKY_FRINGE_DEG = None            # (from, full) deg above the render's skyline: the clean sky's least share rises from 0 to 1
#                                  between them, except over what is clearly darker than the smooth sky (far land the
#                                  sky model missed).  None: off (the 1.1.2 behavior)
SKY_FRINGE_SKYLINE_W = 0.05      # the skyline: the top of the render's sky weight under this, joined to the ground
SKY_FRINGE_DOWN_DEG = 1.5        # the margin under the skyline searched for a contrasty crest
SKY_FRINGE_CREST_LOG = 0.30      # ... clear land: this much (log) darker than the smooth sky
SKY_FRINGE_SMOOTH_DEG = 0.5      # ... smoothed over this much azimuth (the weight picture is 0.35 deg a pixel: no steps)


def _fringe_floor(w: np.ndarray, lr: np.ndarray, surface: np.ndarray) -> np.ndarray:
    """1.1.3 (Christian, 10 Dec 2026: "hippo pools and some others have a dark outline around the sky-terrain boundary.
    Please shorten this"): the band the cleaning left as rendered above the skyline was the weight's own ramp (0 at the
    skyline, 0.55 one degree up, 1 at 2.5 deg) plus what was "kept" up to 3 deg above the weight's 0.6 line - 1 to 4 deg
    of the frames' darker horizon sky tracing every crest, ending in steps (the 1 deg azimuth reach of the limit).
    Here the clean sky's least share by height above the skyline: 0 up to SKY_FRINGE_DEG[0], 1 from SKY_FRINGE_DEG[1],
    a smooth step between - on no measured surface, and not over a pixel LAND_DARKER_LOG darker than the smooth sky."""
    import cv2
    ah, aw = w.shape
    if not SKY_FRINGE_DEG:
        return np.zeros((ah, aw), np.float32)
    low = w < SKY_FRINGE_SKYLINE_W
    seed = np.zeros_like(low)
    seed[-1] = low[-1]
    land = _joined(low, seed)
    top = np.where(land.any(axis=0), np.argmax(land, axis=0), ah).astype(np.float32)
    k = SKY_FRINGE_SMOOTH_DEG * aw / 360.0
    n = int(3 * k) + 1
    pad = np.concatenate([top[-n:], top, top[:n]])
    sm = cv2.GaussianBlur(pad[None], (0, 0), k, borderType=cv2.BORDER_REPLICATE)[0, n:-n]
    top = np.minimum(top, sm)                                    # never under a crest: the smoothing only lifts the valleys
    hgt = (top[None] - np.arange(ah, dtype=np.float32)[:, None]) * 180.0 / ah          # deg above the skyline
    f0, f1 = float(SKY_FRINGE_DEG[0]), float(SKY_FRINGE_DEG[1])
    t = np.clip((hgt - f0) / max(f1 - f0, 1e-6), 0.0, 1.0)
    floor = t * t * (3.0 - 2.0 * t)
    floor[surface | (lr < -LAND_DARKER_LOG)] = 0.0
    # down to a contrasty crest: the sky model's land (the weight's 0) starts SKY_MODEL_MARGIN_DEG above a crest in cells
    # of 0.35 deg, and the frames' own sky left in that margin is the outline.  In a column where clear land
    # (SKY_FRINGE_CREST_LOG darker than the smooth sky) lies within SKY_FRINGE_DOWN_DEG under the skyline, the pixels
    # from the skyline down to the first one LAND_DARKER_LOG darker are sky too.  A faint far hill in the haze has no
    # such land under it and stays as it is
    n = max(1, int(round(SKY_FRINGE_DOWN_DEG * ah / 180.0)))
    rows = np.arange(ah, dtype=np.float32)[:, None]
    under = (rows >= top[None]) & (rows < top[None] + n)
    dark = (lr < -LAND_DARKER_LOG) | surface
    crest = (under & (lr < -SKY_FRINGE_CREST_LOG)).any(axis=0)
    first_dark = np.where((under & dark).any(axis=0), np.argmax(under & dark, axis=0), 0).astype(np.float32)
    ext = under & (rows < first_dark[None]) & crest[None] & ~dark
    floor = np.maximum(floor, ext.astype(np.float32))
    return cv2.GaussianBlur(floor.astype(np.float32), (0, 0), 0.7)


def _under_edge(edge: np.ndarray, above_deg: float, az_reach_deg: float = 1.0) -> np.ndarray:
    """1.1.0: the pixels of an equirectangular grid (row 0 at the zenith) no more than ``above_deg`` above the top of
    the land's edge in their column - the edge's part joined to the bottom row, its top taken as the highest over
    +-``az_reach_deg`` of azimuth.  A column without the edge: none."""
    import cv2
    ah, aw = edge.shape
    seed = np.zeros_like(edge)
    seed[-1] = edge[-1]
    land = _joined(edge, seed)
    rows = np.arange(ah)[:, None]
    top = np.where(land.any(axis=0), np.argmax(land, axis=0), ah).astype(np.float32)        # first land row from the top
    k = max(1, int(round(az_reach_deg * aw / 360.0)))
    pad = np.concatenate([top[-k:], top, top[:k]])
    top = -cv2.dilate(-pad[None], np.ones((1, 2 * k + 1), np.uint8), borderType=cv2.BORDER_REPLICATE)[0, k:-k]   # the highest (least row)
    return rows >= (top[None] - above_deg * ah / 180.0)


# 1.1.3 (Christian, 10 Dec 2026, Hippo Pools: "a dark outline around the sky-terrain boundary. Please shorten this so
# that it is less noticeable. Make sure that shortening this buffer does not make it worse"): the outline is the
# frames' own sky, 5-20 % darker than the smooth sky, showing where the alpha is under 1 - the margin over the skyline
# and whatever was kept as "something there".  Moving the alpha's edge only moved the step (the first tries, held).
# The frames' sky is now brought to the smooth sky BEFORE the blend: its offset (log, the channels' mean) is read where
# the picture is surely sky, smoothed over SKY_GAIN_SIGMA_DEG, carried straight down each column, and taken out of
# everything above the column's first measured surface - sky and the far land under it alike, so a far hill keeps its
# contrast against its own sky and no edge is made (the field is smooth in azimuth and constant down a column); it
# fades out over SKY_GAIN_FADE_DEG into the measured terrain.  Sol2022: sky zone darker than the smooth sky by 4 %
# 580 -> 11 deg2, the band 0.2-1 deg over the skyline -0.03 -> 0.000 (median), the largest steps in the sky smaller.
SKY_GAIN = True
SKY_GAIN_SAMPLE_WEIGHT = 0.6     # surely sky: the render's weight over this, on no surface
SKY_GAIN_MAX_LOG = 0.30          # ... and within this of the smooth sky (a hill in the sky zone is not a sample)
SKY_GAIN_SIGMA_DEG = (2.0, 0.7)  # the offset's smoothing: azimuth, elevation
SKY_GAIN_FADE_DEG = 0.4          # the fade into the measured terrain


def _sky_gain(lr: np.ndarray, w: np.ndarray, surface: np.ndarray) -> np.ndarray:
    """The log offset to take out of the picture (float32, the alpha's shape; 0 = nothing): see SKY_GAIN."""
    import cv2
    ah, aw = lr.shape
    ppd = aw / 360.0
    s = (w > SKY_GAIN_SAMPLE_WEIGHT) & ~surface & (np.abs(lr) < SKY_GAIN_MAX_LOG)
    if not s.any():
        return np.zeros((ah, aw), np.float32)
    sx, sy = SKY_GAIN_SIGMA_DEG[0] * ppd, SKY_GAIN_SIGMA_DEG[1] * ppd
    pad = int(4 * sx)

    def blur(x, sx, sy):
        x = np.hstack([x[:, -pad:], x, x[:, :pad]])
        return cv2.GaussianBlur(x, (0, 0), sigmaX=sx, sigmaY=sy)[:, pad:-pad]

    den = blur(s.astype(np.float32), sx, sy)
    o = np.where(den > 0.02, blur((lr * s).astype(np.float32), sx, sy) / np.maximum(den, 1e-6), np.nan)
    cols = np.arange(aw)[None]
    idx = np.maximum.accumulate(np.where(np.isfinite(o), np.arange(ah)[:, None], -1), axis=0)          # carried down
    o = np.where(idx >= 0, o[np.maximum(idx, 0), cols], np.nan)
    idx = np.minimum.accumulate(np.where(np.isfinite(o), np.arange(ah)[:, None], ah)[::-1], axis=0)[::-1]   # ... and up
    o = np.where(idx < ah, o[np.minimum(idx, ah - 1), cols], 0.0).astype(np.float32)
    o = blur(o, 0.5 * sx, 1.0)
    above = np.cumsum(surface, axis=0) == 0                      # above the column's first measured surface
    k = max(1, int(round(3 * SKY_GAIN_FADE_DEG * ppd)))
    down = cv2.dilate(above.astype(np.uint8), np.ones((2 * k + 1, 1), np.uint8), anchor=(0, 0))
    g = np.maximum(cv2.GaussianBlur(down.astype(np.float32), (0, 0), sigmaX=0.5 * ppd, sigmaY=SKY_GAIN_FADE_DEG * ppd), above)
    return (o * g).astype(np.float32)


def line_at(line: np.ndarray, columns: int) -> np.ndarray:
    """The line (one value per column of any width) at the centers of ``columns`` columns; where they are wider than its own, the
    highest of it inside each."""
    n = len(line)
    if n > columns and n % columns == 0:
        return np.asarray(line, np.float32).reshape(columns, n // columns).max(axis=1)
    return np.interp((np.arange(columns) + 0.5) * n / columns, np.arange(n) + 0.5, line, period=n).astype(np.float32)


def line_at_all(v: np.ndarray, columns: int) -> np.ndarray:
    """:func:`line_at` for each channel of ``v`` (n x k), linear only."""
    n = len(v)
    x = (np.arange(columns) + 0.5) * n / columns
    return np.stack([np.interp(x, np.arange(n) + 0.5, v[:, k], period=n) for k in range(v.shape[1])], axis=1).astype(np.float32)


def line_share(line: np.ndarray, shape: Tuple[int, int], rows: slice = slice(None), from_deg: float = 0.0,
               over_deg: float = LINE_BLEND_DEG) -> np.ndarray:
    """How much of the smooth sky each pixel of an equirectangular picture takes: 0 up to ``from_deg`` above the line, 1 from
    ``over_deg`` more, a smooth step between."""
    H, W = shape
    el = 90.0 - (np.arange(H, dtype=np.float32)[rows] + 0.5) * 180.0 / H
    t = np.clip((el[:, None] - line_at(line, W)[None] - from_deg) / max(over_deg, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def even_color(model: np.ndarray, line: np.ndarray) -> Tuple[np.ndarray, float]:
    """The smooth sky with its color held near the sky's own (the median above the line), its brightness as it was: beside the Sun the
    frames are overexposed, and what is clipped in every channel comes out violet (Sol0052: twice as blue as the rest of the sky).
    (model, the largest log step taken out)."""
    lum = np.maximum(model.mean(axis=2, keepdims=True), 1e-3)
    c = np.log(np.maximum(model, 1e-3) / lum)
    up = line_share(line, model.shape[:2], over_deg=0.01) > 0.5
    up[: model.shape[0] // 6] = False                            # not the pole's few cells, as wide as all the others together
    if not up.any():
        return model, 0.0
    med = np.median(c[up], axis=0)
    dev = c - med
    held = SKY_COLOR_MAX_LOG * np.tanh(dev / SKY_COLOR_MAX_LOG)
    out = np.exp(med + held)
    return (out * lum / out.mean(axis=2, keepdims=True)).astype(np.float32), round(float(np.abs(dev - held)[up].max()), 3)


def under_white(model: np.ndarray, unit: float) -> Tuple[np.ndarray, float]:
    """The smooth sky kept under the brightness from which the view fades to white (``unit``: the linear value of one of the view's 8-bit
    units): bent from SKY_WHITE_FROM on, its color kept.  (model, the share of its cells above the horizon that were bent)."""
    m = model.max(axis=2) / max(float(unit), 1e-6)
    room = SKY_WHITE_TOP - SKY_WHITE_FROM
    held = np.where(m > SKY_WHITE_FROM, SKY_WHITE_FROM + room * (1.0 - np.exp(-(m - SKY_WHITE_FROM) / room)), m)
    up = slice(0, model.shape[0] // 2)
    area = np.cos(np.radians(90.0 - (np.arange(model.shape[0]) + 0.5) * 180.0 / model.shape[0]))[:, None] * np.ones_like(m)
    share = float((area * (m > SKY_WHITE_FROM))[up].sum() / area[up].sum())
    return (model * (held / np.maximum(m, 1e-6))[..., None]).astype(np.float32), round(share, 4)


def _glare(ratio: np.ndarray) -> np.ndarray:
    """How surely (0 to 1) something this many times as bright as the smooth sky is a frame's glare (HAZE_GLARE)."""
    return np.clip((ratio - HAZE_GLARE[0]) / (HAZE_GLARE[1] - HAZE_GLARE[0]), 0.0, 1.0).astype(np.float32)


def _frame_glare(frame_sky: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """The same for a frame's sky (w x 3: blue, green, red), by its brightness or by its blue, the last to be clipped."""
    M = np.maximum(sky, 1.0)
    return _glare(np.maximum(frame_sky.mean(axis=1) / M.mean(axis=1), frame_sky[:, 0] / M[:, 0]))


def haze_under(px: np.ndarray, below_deg: np.ndarray, frame_sky: np.ndarray, sky: np.ndarray, far: np.ndarray) -> np.ndarray:
    """Far land under a frame's glare: what lies between a dark enough land (HAZE_SHARE) and the frame's own sky comes to lie between that
    and the smooth sky, so land is never brighter than the sky over it and keeps its order from dark to light.  ``px`` h x w x 3,
    ``below_deg`` h x w (how far under the line; nothing above it changes), ``frame_sky`` and ``sky`` w x 3 at the line, ``far`` h x w (0
    to 1).  Where the frame's sky is not brighter than the smooth one by HAZE_GLARE nothing changes.

    Toward the Sun the detector's red and green stand still at their top while the blue still climbs (rover_photogrammetry.ibr.linear16), so where these two
    are farther behind the blue than a haze's color puts them (HAZE_BEHIND) they are brought to HAZE_LAG behind it: each channel by itself,
    the land came out in violet shreds (Sol0477, az 224 to 245).  Where the red leads it is the ground's own color and stays.  Channels are blue, green, red.  And land brighter than the smooth sky by HAZE_GLARE in every channel is glare whatever sky
    stands over it: at a frame's border the sky is another frame's (Sol0484_Z34, az 230 to 232)."""
    t = np.clip((HAZE_DEG - below_deg) / (0.4 * HAZE_DEG), 0.0, 1.0)
    w = t * t * (3.0 - 2.0 * t) * (below_deg >= 0.0) * far
    if not (w > 0).any():
        return px
    S, M = np.maximum(frame_sky, 1.0)[None], np.maximum(sky, 1.0)[None]
    under = (w * _frame_glare(frame_sky, sky)[None])[..., None]
    p0 = np.minimum(HAZE_SHARE[0] * S, HAZE_SHARE[1] * M)
    way = np.clip((px - p0) / np.maximum(S - p0, 1.0), 0.0, 1.0)
    behind = way[..., :1] - way
    clipped = np.clip((behind - HAZE_BEHIND[0]) / (HAZE_BEHIND[1] - HAZE_BEHIND[0]), 0.0, 1.0)
    way = way + clipped * np.maximum(behind - HAZE_LAG, 0.0)
    y = np.minimum(px, p0)
    y = y + way * (M - y)
    out = np.where(under > 0, px * (1.0 - under) + y * under, px)
    white = (w * _glare((out / M).min(axis=2)))[..., None]
    return np.where(white > 0, out * (1.0 - white) + M * white, out)


def far_land(range_m: Optional[np.ndarray], rows: Tuple[int, int], shape: Tuple[int, int] = SKY_ALPHA_SHAPE) -> np.ndarray:
    """1 where no surface nearer than HAZE_FROM_M fills a cell of ``shape``; ``range_m``: the depth over ``rows`` (from, of how many)."""
    import cv2
    out = np.ones(shape, np.float32)
    if range_m is None:
        return out
    near = (np.isfinite(range_m) & (range_m > 0) & (range_m < HAZE_FROM_M)).astype(np.float32)
    a, b = (int(round(v * shape[0] / rows[1])) for v in (rows[0], rows[0] + len(range_m)))
    if b > a:
        out[a:b] = cv2.resize(near, (shape[1], b - a), interpolation=cv2.INTER_AREA) < 0.99
    return out


def foot_offset(eye: np.ndarray, model: np.ndarray, line: np.ndarray, columns: int = 2048, most: float = LINE_FOOT_MAX_LOG) -> np.ndarray:
    """Per column (``columns`` x 3), how far (log) the frames' own sky just above the line is off the smooth sky, evened along the
    line, at most ``most``; 0 where no frame looked."""
    import cv2
    H, W = eye.shape[:2]
    lo = line_at(line, columns)
    r0 = max(0, int((90.0 - float(lo.max()) - LINE_FOOT_DEG[1]) / 180.0 * H) - 1)
    r1 = min(H, int(np.ceil((90.0 - float(lo.min()) - LINE_FOOT_DEG[0]) / 180.0 * H)) + 1)
    e = cv2.resize(eye[r0:r1, :, :3].astype(np.float32), (columns, r1 - r0), interpolation=cv2.INTER_AREA)
    up = (90.0 - (np.arange(r0, r1) + 0.5) * 180.0 / H)[:, None] - lo[None]
    k = (up >= LINE_FOOT_DEG[0]) & (up <= LINE_FOOT_DEG[1]) & (e.max(axis=2) > 0)
    o = np.log(np.maximum(e, 1.0) / np.maximum(_model_at(model, (H, columns), slice(r0, r1)), 1.0))
    s, sg = 0.5 * LINE_FOOT_SIGMA_DEG, LINE_FOOT_SIGMA_DEG * columns / 360.0
    num = _wrap_blur((o * k[..., None]).sum(axis=0)[None].astype(np.float32), sg)[0]
    den = _wrap_blur(k.sum(axis=0)[None].astype(np.float32), sg)[0]
    return np.clip(num / np.maximum(den, s)[:, None], -most, most).astype(np.float32)


# Below the line "as rendered" is not yet "as the frames saw it": the render's own sky steps (rover_photogrammetry.ibr.ods, fill_sky to skyline_sky) had
# painted pieces of land before the 16-bit eyes were written - the end of a hill at Sol0009, a patch in a hillside of Sol1947, a ghost
# over 10 deg of Sol0286's ground.  The left eye's strip is kept from before those steps, and everywhere else the two are the same
# pixel for pixel; so what differs below the line is paint, and it is taken back from the strip.
BACK_COLUMNS = 4096              # paint is looked for at this width ...
BACK_LOG = 0.02                  # ... where the left eye is off its own strip by more than this (log brightness)
BACK_OTHER_LOG = 0.05            # another eye is mended there too, and in every patch that is off the left eye's land by more than this ...
BACK_NEAR_DEG = 1.0              # ... and comes this near to such a place: each eye was painted by itself ...
BACK_FROM_M = 25.0               # ... but only land at least this far off: nearer things hide other things from the other eye
BACK_GROW_DEG = 0.15


def _grown(mask: np.ndarray, deg: float) -> np.ndarray:
    """A mask of a strip grown by ``deg`` on all sides (the azimuths go round)."""
    import cv2
    k = max(2, int(round(deg * mask.shape[1] / 360.0)))
    m = np.concatenate([mask[:, -k:], mask, mask[:, :k]], axis=1).astype(np.uint8)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))[:, k:-k] > 0


def _no_specks(mask: np.ndarray) -> np.ndarray:
    """A mask without what is only one cell wide (sharpening, a rock's edge); what is left keeps its corners."""
    import cv2
    a = mask.astype(np.uint8)
    return mask & (cv2.dilate(cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), np.ones((3, 3), np.uint8)) > 0)


def _reduced(part: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """The log brightness of a strip (h x w x 3) at ``shape``."""
    import cv2
    return np.log(np.maximum(cv2.resize(part[..., :3], (shape[1], shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32).mean(axis=2), 1.0))


def _strip_land(strip: np.ndarray, line: np.ndarray, columns: int = BACK_COLUMNS) -> np.ndarray:
    """Where a frame saw land in the strip: below the left eye's ``line``, at ``columns`` columns or its own fewer."""
    import cv2

    from .sky_labels import STRIP_EL_DEG
    h, w = strip.shape[:2]
    n = min(columns, w)
    m = int(round(h * n / w))
    seen = cv2.resize((strip.max(axis=2) > 0).astype(np.float32), (n, m), interpolation=cv2.INTER_AREA) > 0.99
    el = STRIP_EL_DEG[0] - (np.arange(m) + 0.5) * (STRIP_EL_DEG[0] - STRIP_EL_DEG[1]) / m
    return seen & (el[:, None] < line_at(line, n)[None] - 0.05)


def painted_land(eye: np.ndarray, strip: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Where (rows of the strip x BACK_COLUMNS) land of the left ``eye`` is not what its ``strip`` was before the render's sky steps."""
    from .sky_labels import strip_rows
    r0 = strip_rows(eye.shape[0])[0]
    land = _strip_land(strip, line)
    if eye.shape[1] != strip.shape[1] or r0 + strip.shape[0] > eye.shape[0]:
        return np.zeros(land.shape, bool)
    return _no_specks(land & (np.abs(_reduced(eye[r0:r0 + strip.shape[0]], land.shape) - _reduced(strip, land.shape)) > BACK_LOG))


def _left_columns(range_m: np.ndarray, ipd_m: float, share: float) -> np.ndarray:
    """The column of the left eye that shows what each pixel of another eye shows (``share`` 1: the right eye, 0.5: the panorama from the
    pivot): what is ``range_m`` off lies 2 asin(ipd / 2 / range) farther right there."""
    h, w = range_m.shape
    far = np.where(np.isfinite(range_m) & (range_m > 0), range_m, 1e6)
    step = share * 2.0 * np.arcsin(np.clip(0.5 * ipd_m / np.maximum(far, 0.5), 0.0, 0.5)) * w / (2.0 * np.pi)
    return np.rint(np.arange(w)[None] + step).astype(np.int32) % w


def give_land_back(eye: np.ndarray, painted: np.ndarray, strip: np.ndarray, line: np.ndarray, range_m: Optional[np.ndarray] = None,
                   ipd_m: float = 0.064, cover: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """(``eye``, changed in place; a record): the land under ``painted`` (:func:`painted_land` of the left eye) as the ``strip`` has it.
    Which eye it is, is read off the picture itself: the left one is the strip, pixel for pixel, where nothing was painted; for another
    the strip's land is moved by the parallax of ``range_m`` (the panorama's depth, the strip's rows), and what is off beside such a
    place is mended with it (each eye was painted by itself).  ``cover``: 0 where nothing may change (over the rover)."""
    import cv2

    from .sky_labels import strip_rows
    H, W = eye.shape[:2]
    h, w = strip.shape[:2]
    r0 = strip_rows(H)[0]
    rec: Dict[str, Any] = {"eye": None, "deg2": 0.0}
    if w != W or r0 + h > H or not painted.any():
        return eye, rec
    part = eye[r0:r0 + h, :, :3]
    land = _strip_land(strip, line)
    m, n = land.shape
    y, x = np.nonzero(land & ~_grown(painted, BACK_NEAR_DEG))
    if not len(y):
        return eye, rec
    k = np.linspace(0, len(y) - 1, min(len(y), 200000)).astype(np.int64)                                # full-size pixels all over the land
    y, x = (y[k] * h) // m, (x[k] * w) // n
    own = float((part[y, x] == strip[y, x]).all(axis=1).mean()) > 0.5
    if own:
        src, want, far, rec["eye"] = strip, painted, np.ones(land.shape, bool), "left"
    else:
        if range_m is None or range_m.shape != (h, w):
            return eye, rec
        near = (range_m[y, x] > 5.0) & (range_m[y, x] < BACK_FROM_M)                                     # land close enough to tell the eyes apart
        y, x = y[near], x[near]
        if len(y) < 100:
            return eye, rec
        at = {name: _left_columns(range_m, ipd_m, s) for name, s in (("left", 0.0), ("center", 0.5), ("right", 1.0))}

        def off_by(name: str) -> float:
            a, b = (np.log(np.maximum(v.astype(np.float32).mean(axis=1), 1.0)) for v in (part[y, x], strip[y, at[name][y, x]]))
            return float(np.median(np.abs(a - b)))
        rec["eye"] = min(at, key=off_by)
        cols = at[rec["eye"]]
        src = np.take_along_axis(strip, cols[..., None], axis=1)
        there = cv2.resize(painted.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        there = cv2.resize(np.take_along_axis(there, cols, axis=1), (n, m), interpolation=cv2.INTER_NEAREST) > 0
        far = np.where(np.isfinite(range_m) & (range_m > 0), range_m, 1e6).astype(np.float32)
        far = cv2.resize(far, (n, m), interpolation=cv2.INTER_NEAREST) >= BACK_FROM_M
        off = _no_specks(land & far & (np.abs(_reduced(part, (m, n)) - _reduced(src, (m, n))) > BACK_OTHER_LOG))
        count, patch = cv2.connectedComponents(off.astype(np.uint8))
        keep = np.zeros(count, bool)
        keep[np.unique(patch[_grown(there, BACK_NEAR_DEG)])] = True                                      # the whole of a patch that reaches there
        want = (far & there) | (off & keep[patch])
    if not want.any():
        return eye, rec
    share = np.minimum(1.1 * cv2.GaussianBlur(_grown(want, BACK_GROW_DEG).astype(np.float32), (0, 0), 1.0), 1.0) * far
    if cover is not None:
        rows = ((r0 + (np.arange(m) + 0.5) / m * h) / H * cover.shape[0]).astype(np.int64)
        share *= cover[np.clip(rows, 0, cover.shape[0] - 1)][:, ((np.arange(n) + 0.5) / n * cover.shape[1]).astype(np.int64)]
    xs, top = ((np.arange(w) + 0.5) / w * n - 0.5).astype(np.float32), line_at(line, w)[None]
    for a in range(0, h, 256):
        b = min(h, a + 256)
        ys = ((np.arange(a, b) + 0.5) / h * m - 0.5).astype(np.float32)
        f = cv2.remap(share, np.repeat(xs[None], b - a, 0), np.repeat(ys[:, None], w, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        el = 90.0 - (r0 + np.arange(a, b) + 0.5) * 180.0 / H
        f = np.where((el[:, None] < top) & (src[a:b].max(axis=2) > 0), f, 0.0)[..., None]                # up to the line, and no farther
        if f.any():
            part[a:b] = np.clip(np.rint(part[a:b] * (1.0 - f) + src[a:b] * f), 0, 65535).astype(np.uint16)
    rec["deg2"] = round(float(want.sum()) * (360.0 / n) ** 2, 1)
    return eye, rec


def _kept_strip(d: Path) -> Optional[np.ndarray]:
    """The strip of the frames before the render's sky steps, with the land that another station of the same place lent it."""
    import cv2

    from .same_place import lent, with_lent
    f = next(iter(sorted(d.glob("*ods_left_presky_strip_16.png"))), None)
    a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED) if f is not None else None
    return with_lent(a[..., :3], lent(d)) if a is not None and a.ndim == 3 and a.dtype == np.uint16 else None


def _strip_range(d: Path, rows: int) -> Tuple[Optional[np.ndarray], float]:
    """(the panorama's depth over the strip's ``rows``, the eyes' distance)."""
    from .sky_labels import strip_rows
    try:
        ipd = float(json.loads((d / "ods.json").read_text(encoding="utf-8")).get("ipd_m") or 0.064)
    except (OSError, ValueError):
        ipd = 0.064
    f = next(iter(sorted(d.glob("*ods_centre_depth.npz"))), None)
    if f is None:
        return None, ipd
    with np.load(f) as z:
        r = z["range"]
        r0 = strip_rows(r.shape[0])[0]
        return np.array(r[r0:r0 + rows], np.float32), ipd


def _sky_by_line(d: Path, out: Path, stamp: List[str], eye: np.ndarray, line: Dict[str, Any]) -> Dict[str, Any]:
    """1.2.1: the station's clean sky from its skyline (see SKY_BY_LINE), written like :func:`station_sky`'s, with the line."""
    import cv2
    lo = np.asarray(line["both_eyes_el_deg"], np.float32)
    imaged = imaged_sky(d)
    strip, own = _kept_strip(d), np.asarray(line["el_deg"], np.float32)
    painted = painted_land(eye, strip, own) if strip is not None else np.zeros((1, 1), bool)
    if strip is not None:                                        # lent land (rover_photogrammetry.ibr.same_place) goes into every eye like land that was painted over
        from .same_place import lent, mark
        was = mark(strip.shape[:2], lent(d))
        if was.any():
            painted |= cv2.resize(was.astype(np.float32), painted.shape[::-1], interpolation=cv2.INTER_AREA) > 0
    model, rec = sky_model_sym(eye, line_share(lo, (720, 1440), from_deg=LINE_FIT_DEG, over_deg=0.01), imaged)
    model, rec["color_held_log"] = even_color(model, lo)
    from .linear16 import UNITS_PER_8BIT, _exposure16
    model, rec["under_white_share"] = under_white(model, UNITS_PER_8BIT * _exposure16(d) / display_gain(d))
    from .sky_labels import strip_rows
    rows = strip_rows(eye.shape[0])
    far = far_land(_strip_range(d, rows[1] - rows[0])[0], (rows[0], eye.shape[0]))
    ah, aw = SKY_ALPHA_SHAPE
    alpha = line_share(lo, (ah, aw))
    es = cv2.resize(eye[..., :3].astype(np.float32), (aw, ah), interpolation=cv2.INTER_AREA)
    lr = np.log(np.maximum(es, 1.0) / np.maximum(_model_at(model, (ah, aw)), 1.0)).mean(axis=2)
    seen = es.max(axis=2) >= 1.0
    if imaged is not None:
        seen &= cv2.resize(imaged.astype(np.float32), (aw, ah), interpolation=cv2.INTER_AREA) > 0.99
    px = (aw / 360.0) ** 2
    up = line_share(lo, (ah, aw), from_deg=LINE_FIT_DEG, over_deg=0.01) > 0.5
    foot = up & (line_share(lo, (ah, aw), from_deg=LINE_FIT_DEG + 1.0, over_deg=0.01) < 0.5) & seen
    dark = up & seen & (lr < -LAND_DARKER_LOG)
    held = np.array([w in "hmw" for w in line["witness"]], np.float32)            # columns whose line more than the picture holds
    held = line_at(held, aw) > 0.5
    blank = up & (es.max(axis=2) < 1.0)
    rec.update(version=SKY_VERSION, made_from=stamp, by="line", smoothed_deg2=round(float((alpha > 0.5).sum()) / px, 1),
               change_log_median=round(float(np.median(np.abs(lr[up & seen]))), 4) if (up & seen).any() else 0.0,
               foot_log_p5_p50_p95=[round(float(v), 3) for v in np.percentile(lr[foot], [5, 50, 95])] if foot.any() else None,
               dark_above_line_deg2=round(float(dark.sum()) / px, 1), land_painted_deg2=round(float((dark & ~held[None]).sum()) / px, 2),
               zero_sky_deg2=round(float(blank.sum()) / px, 1), land_taken_back_deg2=round(float(painted.sum()) * (360.0 / painted.shape[1]) ** 2, 1),
               line={k: line.get(k) for k in ("version", "witnesses", "look", "seat", "lent") if k != "lent" or k in line},
               rule=f"the smooth sky above the station's skyline (all of it from {LINE_BLEND_DEG} deg above it on), every pixel below it as "
                    f"the frames colored it; land_taken_back_deg2: the land an earlier sky step had painted, from the strip kept from "
                    f"before it; dark_above_line_deg2: what the frames saw darker than the smooth sky by {LAND_DARKER_LOG} (log) from "
                    f"{LINE_FIT_DEG} deg above the line on (a frame's slab, or a hill the line missed); land_painted_deg2: that part of it "
                    f"where neither the terrain nor the measured surface holds the line")
    a8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    np.savez_compressed(out, model=model, alpha=a8, gain=np.zeros((ah, aw), np.float16), line_el_deg=lo, left_el_deg=own,
                        painted=np.packbits(painted), painted_shape=np.array(painted.shape), far=np.packbits(far > 0.5),
                        bare=np.array([w in "us" for w in line["witness"]]), record=json.dumps(rec))
    log.info("sky: %s - the smooth sky above the station's skyline (%.0f deg2); at its foot the frames were %+.3f log off it (median); "
             "%.1f deg2 darker than it above the line; %.1f deg2 of land taken back from the strip", d.name, rec["smoothed_deg2"],
             (rec["foot_log_p5_p50_p95"] or [0, 0, 0])[1], rec["dark_above_line_deg2"], rec["land_taken_back_deg2"])
    if rec["land_painted_deg2"] > LAND_PAINTED_WARN_DEG2:
        log.warning("sky: %s - %.1f deg2 above the skyline are darker than the sky where only the picture holds the line: look at it",
                    d.name, rec["land_painted_deg2"])
    return {"model": model, "alpha": a8, "record": rec, "gain": None, "line": lo}


def the_line(folder: PathLike, prefix: str) -> Optional[Dict[str, Any]]:
    """The station's skyline (:func:`rover_photogrammetry.ibr.skyline.station_line`), or None, and the older rules hold: SKY_BY_LINE off, no strip of its
    frames, or no orbital terrain that fits the picture.  From the picture alone the line is not good enough: at the 61 stations it
    came down from far hills in the haze over 2,600 deg2 of land, where with the terrain it stays on them."""
    if not SKY_BY_LINE:
        return None
    from .skyline import station_line
    line = station_line(folder, prefix)
    if line is not None and not line["seat"].get("ok"):
        log.info("sky: %s - the skyline is not used, the older sky rules are: %s", Path(folder).name, line["seat"].get("why"))
        return None
    return line


def station_sky(folder: PathLike, prefix: str, force: bool = False) -> Optional[Dict[str, Any]]:
    """1.0.7 (Christian, 24 Nov 2026: each station gets "cleaning the sky without removing distant hill, Mt, and
    valleys"): the station's clean sky, found once from its terrain-only left 16-bit eye and kept in
    ``<prefix>_ods_sky_clean.npz`` - the smooth sky (:func:`sky_model_sym`) and an ALPHA, how much of it each pixel
    takes.  The alpha is the render's own sky weight (1 well above the skyline, 0 at it and under it), and it is 0

    * where the center depth has a surface;
    * where the picture is SKY_OFF from the smooth sky - something is there - and that something is joined to the
      skyline side (the weight under SKY_EDGE_WEIGHT): a distant hill, a mountain, the far rim of a valley, the haze
      over them.  They stay exactly as rendered, with a margin around them.

    So only what hangs free in the sky is smoothed away: a frame's dark edge, a seam, the step between the imaged and
    the fitted sky.  None without the 16-bit eye or the weight.

    1.2.1: a station with a skyline to rely on (:func:`the_line`) takes the smooth sky above it and keeps every pixel below it
    (:func:`_sky_by_line`); none of the above is asked."""
    import cv2
    d, p = Path(folder), _pre(prefix)
    eye_f, wf, dep = d / f"{p}ods_left_16.png", d / f"{p}ods_sky_weight.png", d / f"{p}ods_centre_depth.npz"
    if not eye_f.is_file() or not wf.is_file():
        return None
    out = d / f"{p}{SKY_NAME}"
    line = the_line(d, prefix)
    stamp = _stamp(eye_f, wf) + ([f"line {line['stamp']}"] if line else [])
    if out.is_file() and not force:
        try:
            with np.load(out, allow_pickle=False) as z:
                rec = json.loads(str(z["record"]))
                if rec.get("version") == SKY_VERSION and rec.get("made_from") == stamp:
                    return {"model": z["model"], "alpha": z["alpha"], "record": rec,
                            "gain": z["gain"].astype(np.float32) if "gain" in z.files else None,
                            "line": z["line_el_deg"] if "line_el_deg" in z.files else None}
        except Exception:                                        # noqa: BLE001 - found again
            pass
    eye = cv2.imread(str(eye_f), cv2.IMREAD_UNCHANGED)
    if line is not None:
        return _sky_by_line(d, out, stamp, eye, line)
    weight = cv2.imread(str(wf), cv2.IMREAD_GRAYSCALE)
    imaged = imaged_sky(d)                                       # 1.0.8: the model from the sky the frames saw
    model, rec = sky_model_sym(eye, weight, imaged)
    ah, aw = SKY_ALPHA_SHAPE
    w = cv2.resize(weight.astype(np.float32) / 255.0, (aw, ah), interpolation=cv2.INTER_LINEAR)
    es = cv2.resize(eye[..., :3].astype(np.float32), (aw, ah), interpolation=cv2.INTER_AREA)
    ms = _model_at(model, (ah, aw))
    dev = np.abs(np.log(np.maximum(es, 1.0) / np.maximum(ms, 1.0))).max(axis=2)
    thing = (dev > SKY_OFF) & (w > 0.02)
    if imaged is not None and rec.get("fill_deg2"):              # the render's fill is never "something there"
        thing &= cv2.resize(imaged.astype(np.float32), (aw, ah), interpolation=cv2.INTER_AREA) > 0.5
    edge = w < SKY_EDGE_WEIGHT
    kept = _joined(thing | edge, edge) & thing                   # joined to the skyline side: land, and its haze
    # 1.1.0 (Christian, 1 Dec 2026: Marble Mountain, Hippo Pools, Van Zyl - gray slabs and arcs in the sky over the
    # ridges): a frame's own sky that is a few percent off the smooth sky and touches the ridge was "joined to the
    # skyline side" and kept as a hill - 3,725 deg2 at Sol1968_Z34, up to 25 deg above a land top of 5 deg.  The land's
    # edge in each column (the weight under SKY_EDGE_WEIGHT, joined to the ground; the sky model's land top is in that
    # weight) bounds it now: what is kept reaches at most KEPT_MAX_ABOVE_DEG above it (the far hills the sky model
    # found are under the edge already)
    kept &= _under_edge(edge, KEPT_MAX_ABOVE_DEG)
    k = max(3, int(round(0.7 * aw / 360.0)) | 1)
    kept = cv2.dilate(kept.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
    surface = np.zeros((ah, aw), bool)
    if dep.is_file():
        with np.load(dep) as z:
            r = z["range"]
        surface = cv2.resize((np.isfinite(r) & (r > 0)).astype(np.uint8), (aw, ah), interpolation=cv2.INTER_AREA) > 0
        surface = cv2.dilate(surface.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    alpha = _steep(w) * (~kept) * (~surface)
    lr0 = np.log(np.maximum(es, 1.0) / np.maximum(ms, 1.0)).mean(axis=2)
    alpha = np.maximum(alpha, _fringe_floor(w, lr0, surface))
    # 1.1.0 (1 Dec 2026, Sol1968_Z34 az 290-350: a frame's overexposed sky over the ridge that the sky model took for
    # land, so the weight itself was low there): far land under the hazy horizon sky is darker than the sky, never
    # brighter - a pixel BRIGHTER than the smooth sky by SKY_OFF (the channels' mean), on no measured surface and above
    # the measured surface's top in its column less BRIGHT_BELOW_EDGE_DEG, is sky whatever the weight says
    lr = np.log(np.maximum(es, 1.0) / np.maximum(ms, 1.0)).mean(axis=2)
    bright = (lr > SKY_OFF) & ~surface & ~_under_edge(surface, -BRIGHT_BELOW_EDGE_DEG, 0.0)    # above the measured land's top
    share = textured_share(eye, (ah, aw))
    textured = share >= BRIGHT_TEXTURE_SHARE                              # SKY_VERSION 7: land has detail, sky has none
    rec["bright_textured_left_deg2"] = round(float((bright & textured).sum()) / (aw / 360.0) ** 2, 1)
    bright &= ~textured
    bright = cv2.dilate(bright.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
    bright &= ~textured                                                    # ... and the widening does not reach into it
    # 1.1.0 (SKY_VERSION 4; Christian, 1 Dec 15:01, Rockytop Sol0461: "blurring on the terrain" along the ridge): the
    # widening above reached 0.6-0.7 deg down into land the depth does not reach (the ridge's crest beyond 300 m, under a
    # horizon haze brighter than the smooth sky) and painted the crest over with sky.  It reaches now only what is not
    # darker than the smooth sky - the slab's own edge, never the land under it
    bright &= lr > -SKY_OFF
    alpha = np.where(bright & ~surface & ~(kept & (lr < 0.0)), 1.0, alpha)      # (never into a kept hill darker than the sky)
    slab = _dark_slabs(es, ms, lr, share, surface) if DARK_SLAB else np.zeros((ah, aw), bool)
    rec["dark_slab_deg2"] = round(float((slab & (alpha < 0.5)).sum()) / (aw / 360.0) ** 2, 1)
    # SKY_VERSION 9: what the slab rule cleans that is as dark as far land (a slab 40 % darker than the sky, or a hill it
    # took) - a number to look at on a station whose skyline looks wrong (Sol0052 142 -> 0, Sol0797 95 -> 81)
    rec["dark_slab_as_dark_as_land_deg2"] = round(float((slab & (alpha < 0.5) & (lr <= -DARK_SLAB_LAND_LOG)).sum()) / (aw / 360.0) ** 2, 1)
    alpha = np.where(slab, 1.0, alpha)
    alpha = np.minimum(alpha, cv2.GaussianBlur(alpha, (0, 0), 2.0))          # a soft edge, never more than the alpha itself
    rec["bright_sky_deg2"] = round(float((bright & (alpha > 0.5)).sum()) / (aw / 360.0) ** 2, 1)
    # 1.1.0 (after Rockytop's ridge crest, 1 Dec): a self-check - what the cleaning paints over that is clearly darker
    # than the smooth sky (land, by its color) under the render's skyline (its weight's edge joined to the ground); ~0
    # when it is right.  2 Dec (Sol0072, a clean panorama flagged with 30,505 deg2): the first form took the land's top
    # from the dark pixels themselves, and the render's fill over the frames' sky (never imaged, 0.2-0.3 log darker than
    # the smooth sky) and a frame's dark wedges hanging 2-13 deg up in the haze joined the ground through it - the very
    # things the cleaning is for.  Bounded by the skyline and the imaged sky: Sol0072 0.0, the crest test still caught
    dark = lr < -LAND_DARKER_LOG
    if imaged is not None and rec.get("fill_deg2"):
        dark &= cv2.resize(imaged.astype(np.float32), (aw, ah), interpolation=cv2.INTER_AREA) > 0.5
    rec["land_painted_deg2"] = round(float(((alpha > 0.5) & dark & ~slab & _under_edge(edge, 0.0)).sum()) / (aw / 360.0) ** 2, 2)   # (dark slabs apart: dark_slab_deg2)
    px_deg2 = (aw / 360.0) ** 2
    cleaned = alpha > 0.5
    rec.update(version=SKY_VERSION, made_from=stamp, kept_deg2=round(float((kept & (w > 0.02)).sum()) / px_deg2, 2),
               smoothed_deg2=round(float(cleaned.sum()) / px_deg2, 1),
               change_log_median=round(float(np.median(dev[cleaned])), 4) if cleaned.any() else 0.0,
               change_log_p99=round(float(np.percentile(dev[cleaned], 99)), 4) if cleaned.any() else 0.0,
               rule=f"alpha = the render's sky weight; 0 on a surface, and 0 where the picture is {SKY_OFF} (log) off the smooth sky "
                    f"and joined to the skyline side (weight under {SKY_EDGE_WEIGHT}) within {KEPT_MAX_ABOVE_DEG} deg above the land's "
                    f"edge in its column: distant hills, mountains and valleys stay as rendered")
    # 1.1.5.dev26: holes the render left at 0 in the sky zone (Sol0797's black ellipse) - 0 when the render is right;
    # clean_sky fills them with the smooth sky, and a station with any is to be looked at
    rec["zero_sky_deg2"] = round(float(((es.max(axis=2) < 1.0) & (w > 0.02) & ~surface).sum()) / px_deg2, 1)
    if rec["zero_sky_deg2"] > ZERO_SKY_WARN_DEG2:
        log.warning("sky: %s - %.1f deg2 of the sky rendered as 0 (filled with the smooth sky): check the sky fit",
                    d.name, rec["zero_sky_deg2"])
    if rec["land_painted_deg2"] > LAND_PAINTED_WARN_DEG2:
        log.warning("sky: %s - the cleaning paints %.1f deg2 of land over (more than %.0f): check its views",
                    d.name, rec["land_painted_deg2"], LAND_PAINTED_WARN_DEG2)
    a8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    gain = _sky_gain(lr0, w, surface) if SKY_GAIN else np.zeros((ah, aw), np.float32)
    zone = (w > 0.1) & ~surface
    after = lr0 - gain
    rec["gain"] = {"on": bool(SKY_GAIN), "log_median": round(float(np.median(gain[zone])), 4) if zone.any() else 0.0,
                   "log_p5_p95": [round(float(v), 4) for v in np.percentile(gain[zone], [5, 95])] if zone.any() else [0.0, 0.0],
                   "dark_sky_deg2_before": round(float(((lr0 * (1 - alpha) < -0.04) & zone).sum()) / px_deg2, 1),
                   "dark_sky_deg2_after": round(float(((after * (1 - alpha) < -0.04) & zone).sum()) / px_deg2, 1)}
    np.savez_compressed(out, model=model, alpha=a8, gain=gain.astype(np.float16), record=json.dumps(rec))
    log.info("sky: %s - %.0f deg2 smoothed (median change %.3f log), %.1f deg2 of land in the sky zone kept as rendered; axis %d deg",
             d.name, rec["smoothed_deg2"], rec["change_log_median"], rec["kept_deg2"], rec["axis_azimuth_deg"])
    return {"model": model, "alpha": a8, "record": rec, "gain": gain, "line": None}



# 1.1.5.dev24 bundle e (Christian, 17 Dec 2026: "fix the belva blemish at the 280 az skyline"): Sol0797 has gray slabs
# of a frame's own sky standing on the ridge at az 280-310, up to 11 deg (the measured land's top there is 4-5 deg),
# 40 % darker than the smooth sky.  Their sharp edges are what the render's sky weight takes for the skyline, so the
# weight is 0 under them and the clean sky never reached them; they are darker than the sky, so the bright rule did
# not either.  A DARK SLAB: a piece darker than the smooth sky by SKY_OFF, sky-colored (its red/blue no more than
# DARK_SLAB_RED_LOG redder than the smooth sky's; land is redder: Belva's hills 0.25-0.39), untextured
# (BRIGHT_TEXTURE_SHARE), on no measured surface, at least 0.5 deg above the measured land's top (the highest within
# +-1 deg of azimuth), rising DARK_SLAB_RISE_DEG or more above it - and only in columns where the measured land
# reaches within DARK_SLAB_TOP_MIN_DEG of the horizon (where the rover hides the land, the land's top is unknown:
# Bell Island's far hill).  From the slabs the clean sky reaches DARK_SLAB_REACH_DEG further through sky-colored
# pixels at least DARK_SLAB_ZONE_DEG above the measured land (the slab's textured outline).  Measured on the
# stations' own eyes: Sol0797 1,054 deg2 more sky cleaned (az 275-315 and the floaters), Van Zyl Sol0052 284 deg2
# (its gray floater at az 43-56, el 2-8; its hills kept), Bell Island Sol1454 0.
DARK_SLAB = True
DARK_SLAB_RED_LOG = 0.17
DARK_SLAB_RISE_DEG = 3.0
DARK_SLAB_TOP_MIN_DEG = -2.0
DARK_SLAB_REACH_DEG = 2.0
DARK_SLAB_ZONE_DEG = 1.0
# 1.1.5.dev24 bundle f (SKY_VERSION 9; Christian, 20 Dec 2026: "Fix this sky line effect in van zyl", "seitah overlook
# has the same issue", "all of the dev24 rpv sites have this issue"): far hills in the haze are sky-colored too (Van
# Zyl's red 0.09-0.16) and smooth, so bundle e took them for slabs - Van Zyl Sol0052 az 150-240 and Seitah Sol0116
# az 180-262 painted with sky in ragged blocks (142 deg2 of land more than 0.26 log darker than the sky at Sol0052).
# Three bounds, measured on Sol0052, Sol0116 and Sol0797:
#   * a piece as dark as far land (its mean DARK_SLAB_LAND_LOG or more under the smooth sky) that rises no more than
#     DARK_SLAB_LAND_RISE_DEG above the measured land is a hill, not a slab (Belva's slabs: mean 0.05-0.23 under the
#     sky, or 9-50 deg up; Van Zyl's and Seitah's hill pieces: 0.29-0.56 under it, 3-5 deg up);
#   * a piece under DARK_SLAB_MIN_DEG2 is not a slab (single pixels on a hill's crest seeded the reach);
#   * the growth and the reach never enter far land: pixels DARK_SLAB_LAND_LOG darker than the sky that are no slab
#     piece, at least DARK_SLAB_LAND_THICK_DEG thick and standing on the measured land (a slab's textured outline is
#     thinner, and is still taken).
# Not covered: a smooth hill whose piece is joined to a real slab's (one piece, the slab's mean and rise) is still taken;
# Belva Sol0797 keeps about 22 deg2 of slab foot (dark, thick, on the ridge: like a hill by every measure here).
DARK_SLAB_LAND_LOG = 0.26
DARK_SLAB_LAND_RISE_DEG = 6.0
DARK_SLAB_MIN_DEG2 = 0.5
DARK_SLAB_LAND_THICK_DEG = 2.5


def _dark_slabs(es: np.ndarray, ms: np.ndarray, lr: np.ndarray, share: np.ndarray, surface: np.ndarray) -> np.ndarray:
    """The pixels of the clean-sky grid that are a frame's dark slab of sky (see DARK_SLAB); ``es`` and ``ms`` BGR."""
    import cv2
    ah, aw = lr.shape
    el = 90.0 - (np.arange(ah) + 0.5) / ah * 180.0
    red = (np.log(np.maximum(es[..., 2], 1.0) / np.maximum(es[..., 0], 1.0))
           - np.log(np.maximum(ms[..., 2], 1.0) / np.maximum(ms[..., 0], 1.0)))
    top = np.where(surface.any(axis=0), np.argmax(surface, axis=0), ah).astype(np.float32)
    k = max(1, int(round(1.0 * aw / 360.0)))
    pad = np.concatenate([top[-k:], top, top[:k]])
    hi = -cv2.dilate(-pad[None], np.ones((1, 2 * k + 1), np.uint8))[0, k:-k]           # the highest top nearby (least row)
    lo = cv2.dilate(pad[None], np.ones((1, 2 * k + 1), np.uint8))[0, k:-k]             # the lowest
    known = (90.0 - (lo + 0.5) / ah * 180.0) >= DARK_SLAB_TOP_MIN_DEG
    hgt = (hi[None] - np.arange(ah, dtype=np.float32)[:, None]) * 180.0 / ah             # deg above the measured land
    skyc = red < DARK_SLAB_RED_LOG
    up = (el > 0.0)[:, None] & ~surface & known[None]
    base = (lr < -SKY_OFF) & skyc & (share < BRIGHT_TEXTURE_SHARE) & up & (hgt > 0.5)
    n, lab = cv2.connectedComponents(base.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros((ah, aw), bool)
    rise = np.zeros(n, np.float64)
    np.maximum.at(rise, lab.ravel(), hgt.ravel())
    seen = es.max(axis=2) >= 1.0                                   # (a 0 hole is no measure of darkness)
    tot, cnt = np.zeros(n, np.float64), np.zeros(n, np.float64)
    np.add.at(tot, lab[seen], lr[seen])
    np.add.at(cnt, lab[seen], 1.0)
    mean = np.where(cnt > 0, tot / np.maximum(cnt, 1.0), 0.0)
    land = (cnt > 0) & (mean <= -DARK_SLAB_LAND_LOG) & (rise <= DARK_SLAB_LAND_RISE_DEG)       # a far hill in the haze
    small = np.bincount(lab.ravel(), minlength=n) < DARK_SLAB_MIN_DEG2 * (aw / 360.0) ** 2
    keep = (rise >= DARK_SLAB_RISE_DEG) & ~land & ~small
    keep[0] = False
    base = keep[lab]
    dark = (lr <= -DARK_SLAB_LAND_LOG) & seen & ~base & ~surface
    t = max(3, int(round(DARK_SLAB_LAND_THICK_DEG * aw / 360.0)) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (t, t))
    body = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, ker) > 0
    body = _joined(body | surface, surface) & ~surface
    hill = (cv2.dilate(body.astype(np.uint8), ker) > 0) & dark         # far land: the slab never grows into it
    g = max(3, int(round(0.7 * aw / 360.0)) | 1)
    grown = cv2.dilate(base.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1))) > 0
    slab = (base | (grown & skyc & ~hill)) & up & (hgt > 0.5)
    zone = (up & skyc & (hgt > DARK_SLAB_ZONE_DEG) & ~hill).astype(np.uint8)
    cur = (slab & (zone > 0)).astype(np.uint8)
    ker = np.ones((3, 3), np.uint8)
    for _ in range(int(round(DARK_SLAB_REACH_DEG * aw / 360.0))):
        cur = cv2.dilate(cur, ker) & zone
    return slab | (cur > 0)

_SKY: Dict[str, Any] = {}


def clean_sky(out: PathLike, eye: np.ndarray) -> np.ndarray:
    """A 16-bit eye panorama of the folder ``out`` with the station's clean sky (:func:`station_sky`, the terrain-only
    folder's - one sky for both eyes and both variants; not over the rover) - when the station's settings say "sky".
    In place, in strips."""
    import cv2
    out = Path(out)
    if eye.dtype != np.uint16 or not settings(out).get("sky"):
        return eye
    key = str(out.resolve())
    if _SKY.get("key") != key:
        base = base_folder(out)
        f = next(iter(sorted(base.glob("*" + SKY_NAME))), None)
        got, back, far, bare = None, None, None, None
        if f is not None:
            try:
                with np.load(f, allow_pickle=False) as z:
                    line = z["line_el_deg"].astype(np.float32) if "line_el_deg" in z.files else None
                    if line is not None and "painted" in z.files:    # 1.2.1: land that an earlier sky step had painted
                        shape = tuple(int(v) for v in z["painted_shape"])
                        bad = np.unpackbits(z["painted"])[:shape[0] * shape[1]].reshape(shape) > 0
                        back = {"painted": bad, "line": z["left_el_deg"].astype(np.float32), "base": base} if bad.any() else None
                    got = (z["model"].astype(np.float32), z["alpha"].astype(np.float32) / 255.0 if line is None else np.ones(SKY_ALPHA_SHAPE, np.float32),
                           z["gain"].astype(np.float32) if line is None and "gain" in z.files else None, line)
                    if line is not None and "bare" in z.files and z["bare"].any():     # where no frame looked over the line
                        bare = z["bare"].astype(np.float32)
                    if line is not None and "far" in z.files:        # 1.2.1.dev9: where far land follows its sky (haze_under)
                        far = np.unpackbits(z["far"])[:SKY_ALPHA_SHAPE[0] * SKY_ALPHA_SHAPE[1]].reshape(SKY_ALPHA_SHAPE).astype(np.float32)
                if out != base:                                  # not over the rover
                    dep = next(iter(sorted(out.glob("*ods_centre_depth.npz"))), None)
                    if dep is not None:
                        with np.load(dep) as z:
                            if "rover" in z.files:
                                ah, aw = got[1].shape
                                rov = cv2.resize(z["rover"].astype(np.uint8), (aw, ah), interpolation=cv2.INTER_AREA) > 0
                                rov = cv2.dilate(rov.astype(np.uint8), np.ones((35, 35), np.uint8)) > 0
                                got = (got[0], got[1] * (~rov), None if got[2] is None else got[2] * (~rov), line)
            except Exception as e:                               # noqa: BLE001 - the sky as rendered
                log.warning("sky: no clean sky for %s (%s)", out, e)
                got, back = None, None
        _SKY.update(key=key, got=got, back=back, far=far, bare=bare)
    got, back, far, bare = _SKY.get("got"), _SKY.get("back"), _SKY.get("far"), _SKY.get("bare")
    if got is None:
        return eye
    model, alpha, gain, line = got
    if back is not None:                                         # 1.2.1: the land first, as the frames colored it
        try:
            if "strip" not in back:
                back["strip"] = _kept_strip(back["base"])
                back["range"], back["ipd"] = _strip_range(back["base"], len(back["strip"])) if back["strip"] is not None else (None, 0.064)
            if back["strip"] is not None:
                eye, mended = give_land_back(eye, back["painted"], back["strip"], back["line"], back["range"], back["ipd"], alpha)
                log.info("sky: %s - %s deg2 of land taken back in the %s eye", out.name, mended["deg2"], mended["eye"])
        except Exception as e:                                   # noqa: BLE001 - the land as rendered
            log.warning("sky: the land painted by an earlier step was not taken back in %s (%s: %s)", out, type(e).__name__, e)
    H, W = eye.shape[:2]
    ah, aw = alpha.shape
    if line is not None:                                         # 1.2.1: down to the line's lowest place; the alpha is 0 over the rover alone
        r_end = min(H, int(np.ceil((90.0 - float(line.min())) / 180.0 * H)) + 1)
    else:
        rows = np.flatnonzero((alpha.max(axis=1) > 0) | ((np.abs(gain).max(axis=1) > 1e-4) if gain is not None else False))
        if not len(rows):
            return eye
        r_end = min(H, int(np.ceil((rows.max() + 1) * H / ah)) + 1)
    foot = line_at_all(foot_offset(eye, model, line), W) if line is not None else None
    haze = None
    if line is not None and far is not None:                     # 1.2.1.dev9: the smooth sky and the frames' own at the line, per column
        at = line_at(line, W)
        ry = (90.0 - at - LINE_FOOT_DEG[0]) / 180.0 * len(model) - 0.5
        rx = (np.arange(W, dtype=np.float32) + 0.5) / W * model.shape[1] - 0.5
        sky_at = cv2.remap(np.concatenate([model, model[:, :1]], axis=1), rx[None].astype(np.float32), ry[None].astype(np.float32), cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)[0]
        own = sky_at * np.exp(line_at_all(foot_offset(eye, model, line, most=HAZE_MAX_LOG), W))
        haze = (at, own, sky_at, _frame_glare(own, sky_at))
        r_end = min(H, int(np.ceil((90.0 - float(line.min()) + HAZE_DEG) / 180.0 * H)) + 1)
    for r0 in range(0, r_end, 512):
        r1 = min(r_end, r0 + 512)
        ys = ((np.arange(r0, r1) + 0.5) / H * ah - 0.5).astype(np.float32)
        xs = ((np.arange(W) + 0.5) / W * aw - 0.5).astype(np.float32)
        a = cv2.remap(alpha, np.repeat(xs[None], r1 - r0, 0), np.repeat(ys[:, None], W, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[..., None]
        cover = a
        if line is not None:                                     # the edge from the line itself, at the picture's own size
            up = line_share(line, (H, W), slice(r0, r1))
            if bare is not None:                                 # no frame's sky there to come out of: the smooth one from the line on
                up = up + line_at(bare, W)[None] * (line_share(line, (H, W), slice(r0, r1), over_deg=1e-3) - up)
            a = a * up[..., None]
        m = _model_at(model, (H, W), slice(r0, r1))
        blk = eye[r0:r1, :, :3].astype(np.float32)
        seen = blk.max(axis=2, keepdims=True) > 0
        if haze is not None:
            under = haze[0][None] - (90.0 - (np.arange(r0, r1, dtype=np.float32) + 0.5) * 180.0 / H)[:, None]
            fr = cv2.remap(far * alpha, np.repeat(xs[None], r1 - r0, 0), np.repeat(ys[:, None], W, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            blk = haze_under(blk, under, haze[1], haze[2], fr)
        if foot is not None:                                     # what is left of the frames' own sky there: in the smooth sky's color
            near = line_share(line, (H, W), slice(r0, r1), from_deg=-180.0 / H, over_deg=360.0 / H)[..., None] * cover
            blk = blk * np.exp(-foot[None] * near)
            blk = np.where(near > 0.5, np.minimum(blk, m), blk)  # ... and never brighter: the pixel over a crest is, by the camera's sharpening
            if haze is not None:                                 # in glare its red and green may be clipped (haze_under): what the blue says is sky
                is_sky = np.clip((blk[..., :1] / np.maximum(m[..., :1], 1.0) - CREST_SKY[0]) / (CREST_SKY[1] - CREST_SKY[0]), 0.0, 1.0)
                blk = np.where(near > 0.5, blk + (m - blk) * is_sky * haze[3][None, :, None], blk)
        if gain is not None:                                     # 1.1.3: the frames' sky brought to the smooth sky first
            gg = cv2.remap(gain, np.repeat(xs[None], r1 - r0, 0), np.repeat(ys[:, None], W, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            blk = blk * np.exp(-gg)[..., None]
        # 1.1.5.dev26 (Belva Sol0797's black ellipse): a 0 pixel where the clean sky reaches is a hole the render's sky
        # fit left (see rover_photogrammetry.ibr.ods.SKY_FIT_RANGE), never land: it takes the smooth sky in full, not a share of it
        blank = ~seen & (a > 0)
        out_px = np.where(seen, blk * (1.0 - a) + m * a, np.where(blank, m, blk))
        eye[r0:r1, :, :3] = np.clip(np.rint(out_px), 0, 65535).astype(np.uint16)
    return eye


# ---------------------------------------------------------------------------------------------------------------------
# 1.1.4: from rover_photogrammetry.ibr.shell (the shell goes; these are the panorama's, not the shell's): the depth image without the
# pieces that hang in the sky, the panorama's left-eye file, and the station's skyline table
# ---------------------------------------------------------------------------------------------------------------------
def ground_joined(rng: np.ndarray, near_max_m: float = 120.0) -> np.ndarray:
    """The depth image without its near pieces that hang in the sky: a connected set of near pixels (finite, within
    ``near_max_m``) that is not joined to the image's bottom rows (the ground under the pivot) is set to infinity.
    Returns a copy."""
    import cv2
    near = (np.isfinite(rng) & (rng < near_max_m)).astype(np.uint8)
    H, W = near.shape
    pad = np.concatenate([near, near[:, :1]], axis=1)            # the seam: column W is column 0 again
    n, lab = cv2.connectedComponents(pad, connectivity=8)
    if n <= 2:
        return rng
    # labels of the two seam columns are one piece
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in zip(lab[:, 0], lab[:, W]):
        if a and b:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    root = np.array([find(i) for i in range(n)])
    ground = np.zeros(n, bool)
    ground[np.unique(root[lab[int(H * 0.9):].ravel()])] = True   # what reaches the lowest tenth (72 deg below the level)
    ground[0] = True
    keep = ground[root][lab[:, :W]]
    out = rng.copy()
    drop = (near > 0) & ~keep
    out[drop] = np.inf
    return out


def _left_eye(folder: Path, prefix: str) -> Optional[Path]:
    p = f"{prefix + '_' if prefix else ''}"
    for name in (f"{p}ods_left.png", f"{p}ods_left.jpg"):
        if (folder / name).is_file():
            return folder / name
    return None


# z114 (Christian, 7 Dec 2026, 14:24: "on the normal text, white out values above the skyline"): the skyline of a station
# as the viewer needs it to draw the sky white in the normal (and distance) view of the full 3D model - the shell's sky
# part carries far-field or dome distances and its triangles' normals, which painted the sky in normal-map colors.  Per
# SKYLINE_STEP_DEG of azimuth from north (east positive), the elevation (deg) of the highest land: what is not sky in
# the panorama's center depth (no depth and above the panorama's own skyline - the hills beyond the far field have no
# depth - as write_disc decides it) and not the clean sky's smooth sky.  The highest of each bin, so no land is above
# its bin's value.  Kept in ``<prefix>_station_scape_skyline.json`` and made again when its inputs change.
SKYLINE_STEP_DEG = 1.0                                           # 1.1.4.dev16 (Christian, 13 Dec 2026): every degree, not 0.5
SKYLINE_FILE = "station_scape_skyline.json"


def skyline_table(folder: PathLike, prefix: str, step_deg: float = SKYLINE_STEP_DEG) -> Optional[List[float]]:
    """The station's skyline (deg per ``step_deg`` of azimuth from north), from its cache file when current."""
    import cv2
    d = Path(folder)
    p = f"{prefix + '_' if prefix else ''}"
    dep, eye_f = d / f"{p}ods_centre_depth.npz", _left_eye(d, prefix)
    if eye_f is None or not dep.is_file():
        return None
    sc = d / f"{p}ods_sky_clean.npz"
    line = the_table_line(d, prefix)
    made_from = [f"{f.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}" for f in (dep, eye_f, sc) if f.is_file()] + ([f"line {line['stamp']}"] if line else [])
    cache = d / f"{p}{SKYLINE_FILE}"
    try:
        c = json.loads(cache.read_text(encoding="utf-8"))
        if c.get("made_from") == made_from and float(c.get("step_deg", -1)) == float(step_deg):
            return list(c["skyline_deg"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        az0 = float(json.loads((d / "ods.json").read_text(encoding="utf-8")).get("azimuth_of_column_0_deg") or 0.0)
    except (OSError, ValueError):
        az0 = 0.0
    if line is not None:                                         # 1.2.1: the station's one line, the highest of it in each bin
        top = np.asarray(line["both_eyes_el_deg"], float)
        n = int(round(360.0 / step_deg))
        az = (az0 + (np.arange(len(top)) + 0.5) / len(top) * 360.0) % 360.0
        vals, bins = np.full(n, -90.0), (az / step_deg).astype(np.int64) % n
        np.maximum.at(vals, bins, top)
        unseen = np.unique(bins[np.frombuffer(line["witness"].encode("ascii"), np.uint8) == ord("u")])
        return _keep_table(cache, made_from, step_deg, vals, by="the station's line", unseen_bins=[int(k) for k in unseen])
    with np.load(dep) as z:
        rng = np.asarray(z["range"], np.float32)
    H, W = rng.shape
    rng = ground_joined(np.where(np.isfinite(rng) & (rng > 0), rng, np.inf).astype(np.float32))   # no mesh hanging in the sky
    sky = ~np.isfinite(rng)
    el_rows = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    try:
        from .station_mesh import pano_skyline
        eye = cv2.imread(str(eye_f), cv2.IMREAD_COLOR)
        sk = pano_skyline(eye[..., ::-1]) if eye is not None else None
    except Exception as e:                                       # noqa: BLE001 - the depth's land alone
        log.warning("skyline: no skyline of the panorama (%s)", e)
        sk = None
    if sk is not None:
        sk_d = np.interp((np.arange(W) + 0.5) / W, (np.arange(len(sk)) + 0.5) / len(sk), sk, period=1.0)
        sky &= el_rows[:, None] >= sk_d[None, :]
    if sc.is_file():
        try:
            with np.load(sc, allow_pickle=True) as z:
                al = z["alpha"].astype(np.float32) / 255.0
            sky |= cv2.resize(al, (W, H), interpolation=cv2.INTER_AREA) > 0.5
        except Exception as e:                                   # noqa: BLE001 - the depth's sky alone
            log.warning("skyline: the clean sky's alpha was not read (%s)", e)
    land = ~sky
    has = land.any(axis=0)
    top = np.where(has, el_rows[np.argmax(land, axis=0)] + 0.5 * 180.0 / H, -90.0)
    n = int(round(360.0 / step_deg))
    az = (az0 + (np.arange(W) + 0.5) / W * 360.0) % 360.0
    out = np.full(n, -90.0)
    np.maximum.at(out, (az / step_deg).astype(np.int64) % n, top)
    return _keep_table(cache, made_from, step_deg, out)


def the_table_line(folder: PathLike, prefix: str) -> Optional[Dict[str, Any]]:
    """The skyline the display step wrote (nothing is found here), when it is the one its sky was made with."""
    if not SKY_BY_LINE:
        return None
    from .skyline import read_line
    r = read_line(folder, prefix)
    if r is None:
        return None
    try:
        with np.load(Path(folder) / f"{_pre(prefix)}{SKY_NAME}", allow_pickle=False) as z:
            return r if f"line {r['stamp']}" in json.loads(str(z["record"])).get("made_from", []) else None
    except (OSError, ValueError, KeyError):
        return None


def _keep_table(cache: Path, made_from: List[str], step_deg: float, out: np.ndarray, **more: Any) -> List[float]:
    vals = [round(float(x), 2) for x in out]
    try:
        cache.write_text(json.dumps({"made_from": made_from, "step_deg": step_deg, "azimuth": "deg from north, east positive; "
                                     "bin k covers [k, k+1) x step_deg", "skyline_deg": vals, **more}), encoding="utf-8")
    except OSError:
        pass
    return vals
