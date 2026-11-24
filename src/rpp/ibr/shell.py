"""1.0.7: the full 3D model's shell (the surface beyond the near terrain, to the horizon and the sky) made from the
station's FINISHED panorama - its center depth (``<prefix>_ods_centre_depth.npz``) and its left eye.

Christian, 23-24 Nov 2026: "the shell should hold the whole view so that the viewer does not need to hold another
large res image as the sky sphere.  How can we ensure that the full-3d horizon should be nearly identical to the
ods?" ... "If you need to use a separate horizon then use an 8k center projection" ... "make sure you carefully handle
nearby hills or valleys where the terrain falls above or below the elevation 0 mark.  When carving out the sky do it
from a vantage point above the pivot.  This will help prevent artifacts when the viewer raises above the pivot to peek
over a hill a little and see jagged lines from the carving."

What was wrong with the shell of 0.99.32 - 1.0.6 (:func:`rpp.ibr.station_mesh.horizon_shell`):

* it shared the near terrain's disc texture, where everything above one circle (the highest mesh plus a margin) had
  3 % of the radius - about 1.5 texels a degree - and took a model of the sky: a hill that stood above the circle
  was cut off (Hippo Pools, Marble Mountain, Taylorfjellet), and below the circle the far texels kept the frames' own
  colors with their edges, not the panorama's blend;
* it was ONE sheet: where a ray passes a crest, the quad between the crest's vertex and the next ring's (on the far
  ground or the sky) is a curtain along the line of sight - not seen from the pivot, but a chain of long stretched
  triangles in the sky's color as soon as the eye moves (Olifants, the screenshot of 24 Nov; the drive).

This shell:

* **texture**: its own picture, cut from the panorama's left eye - every degree of azimuth and, between
  ``tex_el_lo`` and ``tex_el_hi`` (the panorama's skyline plus a margin), of elevation at the panorama's own scale;
  the sky above in ``SKY_ROWS`` rows.  A vertex's texture coordinates are its direction from the pivot, so from the
  pivot the shell IS the panorama, whatever its geometry: hills above or below the level, valleys, the sky fill;
* **geometry**: the panorama's center depth on a grid of ``AZ_STEP_DEG`` x ``EL_STEP_DEG``.  A direction without a
  surface takes the depth of the surface above it in its column (it lies behind the crest below), or the dome when
  there is none (the sky - also below the level, where the ground falls away);
* **two layers at a depth step** (a crest, a rock's outline): the quads across the step are left out of the front
  layer.  A back layer takes their place at the FAR depth and runs on behind the near surface (a skirt, as far as an
  eye ``RISE_M`` off the pivot can see past the crest), colored as the far side is just beyond the step.  A crest's
  vertex is moved to the silhouette the depth image has between the two rings.  So an eye above the pivot sees the
  far ground go on behind the crest - no curtain and no sawtooth along it;
* near pieces afloat in the sky of the depth image (not joined to the ground) are left at the far depth.

:func:`write_shell` makes ``<prefix>_station_scape_shell.npz`` / ``.jpg`` / ``.json`` and the color skins
``<prefix>_station_scape_shell_<tag>.jpg`` from the panorama's color products; :func:`rpp.ibr.station_mesh.assemble_scape`
puts the shell into the ``.glb`` as the mesh "horizon" with its own texture.  Nothing is rendered: a few seconds a
station, from files a 1.0.6 run left.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

PathLike = Union[str, Path]
log = logging.getLogger("rpp.ibr")

SHELL_VERSION = 4
SEED_NUDGE_DEG = 0.12           # see build_shell
PART = "station_scape_shell"
AZ_STEP_DEG = 0.5
EL_STEP_DEG = 0.25
SKY_RINGS = 8                   # rings from the fine band's top to the zenith
FROM_M = 17.0                   # the shell starts this far from the mast axis (station_mesh.SHELL_FROM_M)
DOME_M = 3000.0                 # the sky's distance (station_mesh.DOME_M)
STEP_RATIO = 1.5                # a quad whose corners' depths differ by more than this factor ...
STEP_MIN_M = 1.0                # ... and this many meters ...
STEP_NEAR_MAX_M = 300.0         # ... with its near corner within this distance is a depth step (the far field's rim is
#                                 at 300 m: 120 m left a dotted line of curtains along it)
RISE_M = 1.0                    # the eye's distance from the pivot the back layer is made for (the viewer's move limit)
SKIRT_MAX_RINGS = 24            # the back layer behind a near surface: at most this many rings (6 deg)
BAND_MARGIN_DEG = 1.5           # the fine rings end this far above the highest surface of the depth image
TEX_WIDTH = 8192
TEX_MARGIN_DEG = 3.0            # the texture's full-scale rows end this far above the panorama's skyline ...
TEX_MIN_HI_DEG = 12.0           # ... and at least here
TEX_MAX_HI_DEG = 45.0
SKY_ROWS = 256                  # the texture's rows from there to the zenith
TEX_MAX_ROWS = 4096
JPEG_QUALITY = 90
FLOATER_MIN_PX = 64             # a near piece of the depth image not joined to the ground, smaller than this share of ...


def _rowcol(el_deg, az_deg, H: int, W: int, azimuth0_deg: float):
    r = np.clip(np.floor((90.0 - np.asarray(el_deg, float)) / 180.0 * H).astype(np.int64), 0, H - 1)
    c = np.floor(((np.asarray(az_deg, float) - azimuth0_deg) / 360.0 % 1.0) * W).astype(np.int64) % W
    return r, c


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


def build_shell(rng: np.ndarray, azimuth0_deg: float = 0.0, from_m: float = FROM_M, dome_m: float = DOME_M,
                az_step_deg: float = AZ_STEP_DEG, el_step_deg: float = EL_STEP_DEG, rise_m: float = RISE_M,
                refine: bool = True, covered: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """The shell of the center depth image ``rng`` (H x W equirectangular, row 0 the zenith, the left edge of column 0
    at ``azimuth0_deg`` east of north; meters from the pivot, infinity or 0 without a surface).

    Returns {"V" (n, 3) meters about the pivot (x east, y up, z south), "F" (m, 3) far to near, "el" and "az" (n,)
    deg - the direction a vertex is COLORED by (a skirt vertex: that of the far side beyond its step) -, "layer" (n,)
    0 front / 1 back, "record"}."""
    from scipy import ndimage as ndi
    t0 = time.time()
    rng = np.asarray(rng, np.float32)
    rng = np.where(np.isfinite(rng) & (rng > 0), rng, np.inf).astype(np.float32)
    H, W = rng.shape
    n_float = int(np.isfinite(rng).sum())
    rng = ground_joined(rng)
    n_float -= int(np.isfinite(rng).sum())
    row_el = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    fin_rows = np.isfinite(rng).any(axis=1)
    hd_ok = (np.isfinite(rng) & (rng * np.cos(np.radians(row_el))[:, None] >= from_m - 1.0)).any(axis=1)
    if not hd_ok.any():
        raise ValueError("the depth image has no surface beyond the shell's start")
    el_lo = float(np.floor((row_el[np.flatnonzero(hd_ok).max()] - 1.0) / el_step_deg) * el_step_deg)
    el_lo = max(el_lo, -70.0)
    el_top = float(row_el[np.flatnonzero(fin_rows & (row_el > -60.0)).min()])       # the highest surface
    el_hi = float(np.clip(np.ceil((el_top + BAND_MARGIN_DEG) / el_step_deg) * el_step_deg, el_lo + 5.0, 80.0))
    els = np.r_[np.arange(el_lo, el_hi - 1e-9, el_step_deg), el_hi, np.linspace(el_hi, 90.0, SKY_RINGS + 1)[1:]]
    azs = np.arange(0.0, 360.0, az_step_deg)
    nr, na = len(els), len(azs)
    EL = np.repeat(els[:, None], na, axis=1)
    AZ = np.repeat(azs[None, :], nr, axis=0)
    r, c = _rowcol(EL, AZ, H, W, azimuth0_deg)
    T0 = rng[r, c].astype(np.float64)
    # a direction without a surface: the surface above it in its column (it is behind the crest below), else the sky
    T = T0.copy()
    carry = np.full(na, np.inf)
    for i in range(nr - 1, -1, -1):
        fin = np.isfinite(T0[i])
        carry = np.where(fin, T0[i], carry)
        T[i] = carry
    sky = ~np.isfinite(T)
    T = np.minimum(T, dome_m)

    def corners(A):                                              # (4, nr - 1, na): (i, j), (i, j+1), (i+1, j+1), (i+1, j)
        B = np.roll(A, -1, axis=1)
        return np.stack([A[:-1], B[:-1], B[1:], A[1:]])
    idx = np.arange(nr * na).reshape(nr, na)
    QI = corners(idx)

    def steps(T):
        QT = corners(T)
        tmin, tmax = QT.min(axis=0), QT.max(axis=0)
        return QT, tmin, tmax, (tmax > STEP_RATIO * tmin) & (tmax - tmin > STEP_MIN_M) & (tmin < STEP_NEAR_MAX_M)
    QT, tmin, tmax, step = steps(T)
    moved = 0
    if refine and step.any():
        # a crest between two rings of a column: the lower vertex goes up to the last near pixel of the depth image
        near_v = T[:-1] * STEP_RATIO < T[1:]
        near_v &= (T[:-1] < STEP_NEAR_MAX_M) & (T[1:] - T[:-1] > STEP_MIN_M)
        near_v[1:] &= ~(T[:-2] * STEP_RATIO < T[1:-1])           # not a vertex that is itself the far side of a step below
        ii, jj = np.nonzero(near_v)
        if len(ii):
            thr = np.sqrt(T[ii, jj] * T[ii + 1, jj])
            r1, cc = _rowcol(EL[ii, jj], AZ[ii, jj], H, W, azimuth0_deg)
            r0, _ = _rowcol(EL[ii + 1, jj], AZ[ii + 1, jj], H, W, azimuth0_deg)
            span = int(max(1, (r1 - r0).max()))
            best = r1.copy()
            alive = np.ones(len(ii), bool)
            for k in range(1, span + 1):
                rr = r1 - k
                ok = alive & (rr > r0) & (rng[np.clip(rr, 0, H - 1), cc] < thr)
                best = np.where(ok, rr, best)
                alive &= ok
            up_ = best < r1
            EL[ii[up_], jj[up_]] = row_el[best[up_]]
            T[ii[up_], jj[up_]] = rng[best[up_], cc[up_]]
            moved = int(up_.sum())
            QT, tmin, tmax, step = steps(T)
    # the near corners of the step quads: seeds of the back layer, at the far depth of their step
    geo = np.sqrt(tmin * tmax)
    far_c = np.argmax(QT, axis=0)
    far_idx = np.take_along_axis(QI, far_c[None], axis=0)[0]
    seed_tb = np.full(nr * na, np.inf)
    seed_far = np.full(nr * na, -1, np.int64)
    cand_v, cand_t, cand_f = [], [], []
    for k in range(4):
        m = step & (QT[k] < geo)
        cand_v.append(QI[k][m]); cand_t.append(tmax[m]); cand_f.append(far_idx[m])
    cand_v, cand_t, cand_f = np.concatenate(cand_v), np.concatenate(cand_t), np.concatenate(cand_f)
    o = np.argsort(-cand_t, kind="stable")                       # the nearest far side is written last
    seed_tb[cand_v[o]] = cand_t[o]
    seed_far[cand_v[o]] = cand_f[o]
    seed = np.isfinite(seed_tb).reshape(nr, na)
    B = np.zeros((nr, na), bool)
    TB = T.copy()
    col_el, col_az = EL.copy(), AZ.copy()                       # the direction a back vertex is colored by
    if seed.any():
        pad = int(min(na, SKIRT_MAX_RINGS * el_step_deg / az_step_deg + 2))
        sp = np.concatenate([seed[:, -pad:], seed, seed[:, :pad]], axis=1)
        dist, (si, sj) = ndi.distance_transform_edt(~sp, sampling=(1.0, az_step_deg / el_step_deg), return_indices=True)
        dist, si, sj = dist[:, pad:pad + na], si[:, pad:pad + na], (sj[:, pad:pad + na] - pad) % na
        src = si * na + sj
        tb = seed_tb[src]
        k_rings = np.clip(np.degrees(rise_m / np.maximum(T, 0.5)) / el_step_deg + 1.0, 2.0, SKIRT_MAX_RINGS)
        B = (dist <= k_rings) & (T * 1.25 < tb) & np.isfinite(tb)
        B |= seed
        TB = np.where(B, tb, T)
        fsrc = seed_far[src]
        skirt = B & ~seed & (fsrc >= 0)
        col_el[skirt] = EL.ravel()[fsrc[skirt]]
        col_az[skirt] = AZ.ravel()[fsrc[skirt]]
        # 1.0.7: a seed is colored a little to the far side of its own direction (SEED_NUDGE_DEG toward the far corner):
        # at the silhouette itself the picture's pixel is half the near surface, and an eye off the pivot saw it drawn out
        # into a dark line along every step
        sd = seed & (seed_far.reshape(nr, na) >= 0)
        if sd.any():
            fi = seed_far.reshape(nr, na)[sd]
            de = EL.ravel()[fi] - EL[sd]
            da = (AZ.ravel()[fi] - AZ[sd] + 180.0) % 360.0 - 180.0
            f = np.minimum(1.0, SEED_NUDGE_DEG / np.maximum(np.hypot(de, da * np.cos(np.radians(EL[sd]))), 1e-6))
            col_el[sd] = EL[sd] + f * de
            col_az[sd] = AZ[sd] + f * da
    # directions and positions
    def xyz(el, az, t):
        e, a = np.radians(el), np.radians(az)
        return np.stack([np.cos(e) * np.sin(a), np.sin(e), -np.cos(e) * np.cos(a)], axis=-1) * t[..., None]
    Vf = xyz(EL, AZ, T).reshape(-1, 3)
    Vb = xyz(EL, AZ, TB).reshape(-1, 3)
    hd_f = np.hypot(Vf[:, 0], Vf[:, 2])
    hd_b = np.hypot(Vb[:, 0], Vb[:, 2])
    beyond = (sky | (T >= 120.0)).ravel()
    q = QI.reshape(4, -1)
    stepq = step.ravel()
    # front layer: the quads without a step that reach beyond the near terrain
    front = ~stepq & ((hd_f[q] >= from_m).any(axis=0) | beyond[q].any(axis=0))
    if covered is not None:                                      # 1.0.7: and the near quads the terrain part does not cover
        ch, cw = covered.shape                                   # (``covered``: an equirectangular mask, row 0 the zenith,
        cy = np.clip(((90.0 - EL.ravel()) / 180.0 * ch).astype(int), 0, ch - 1)   # column 0 at azimuth0)
        cx = (((AZ.ravel() - azimuth0_deg) % 360.0) / 360.0 * cw).astype(int) % cw
        unc = ~covered[cy, cx]
        front |= ~stepq & unc[q].any(axis=0)
    # back layer: every quad with a back vertex - the step quads (their near corners at the far depth), the skirt behind
    # the near surface, and the quads that join the skirt's last ring to the near surface again (a floor under the
    # skirt: an eye farther off than RISE_M sees a stretched picture there, not a hole)
    Bq = B.ravel()[q]
    tbq = TB.ravel()[q]
    back = Bq.any(axis=0) & (hd_b[q] >= from_m).any(axis=0)
    nv = nr * na
    quads = np.concatenate([q[:, front], q[:, back] + nv], axis=1)
    depth = np.concatenate([T.ravel()[q[:, front]].mean(axis=0), tbq[:, back].mean(axis=0)])
    order = np.argsort(-depth, kind="stable")                    # far to near: the viewer draws the shell in this order
    quads = quads[:, order]
    F = np.concatenate([np.stack([quads[0], quads[1], quads[2]], 1), np.stack([quads[0], quads[2], quads[3]], 1)], axis=1).reshape(-1, 3)
    Vall = np.concatenate([Vf, Vb])
    el_all = np.concatenate([EL.ravel(), col_el.ravel()])
    az_all = np.concatenate([AZ.ravel(), col_az.ravel()])
    layer = np.concatenate([np.zeros(nv, np.uint8), np.ones(nv, np.uint8)])
    # the seam: a triangle that spans azimuth 360 -> 0 takes copies of its low-azimuth vertices, colored at az + 360
    azF = az_all[F]
    wrap = (azF.max(axis=1) - azF.min(axis=1)) > 180.0
    if wrap.any():
        fw = F[wrap]
        low = az_all[fw] < 180.0
        ids, inv = np.unique(fw[low], return_inverse=True)
        new = len(Vall) + np.arange(len(ids))
        fw2 = fw.copy()
        fw2[low] = new[inv]
        F = F.copy()
        F[wrap] = fw2
        Vall = np.concatenate([Vall, Vall[ids]])
        el_all = np.concatenate([el_all, el_all[ids]])
        az_all = np.concatenate([az_all, az_all[ids] + 360.0])
        layer = np.concatenate([layer, layer[ids]])
    used = np.zeros(len(Vall), bool)
    used[F.ravel()] = True
    remap = np.cumsum(used) - 1
    rec = {"version": SHELL_VERSION, "rings": int(nr), "az": int(na), "el_lo_deg": round(el_lo, 2), "el_fine_to_deg": round(el_hi, 2),
           "from_m": float(from_m), "dome_m": float(dome_m), "triangles": int(len(F)),
           "front_quads": int(front.sum()), "back_quads": int(back.sum()), "step_quads": int(stepq.sum()),
           "crest_vertices_moved": moved, "floating_pixels_set_far": n_float, "rise_m": float(rise_m),
           "lowest_el_deg": round(float(el_all[used].min()), 2), "seconds": round(time.time() - t0, 1)}
    return {"V": Vall[used].astype(np.float32), "F": remap[F].astype(np.uint32), "el": el_all[used], "az": az_all[used],
            "layer": layer[used], "record": rec}


# ------------------------------------------------------------------------------------------------- the texture
def texture_map(skyline_max_deg: Optional[float], el_lo_deg: float, pano_w: int, pano_h: int) -> Dict[str, float]:
    """The shell texture's layout: {"width", "rows", "sky_rows", "el_hi", "el_lo", "ppd"} - the rows from the zenith
    down to ``el_hi`` in ``sky_rows``, then ``ppd`` rows a degree down to ``el_lo``."""
    w = int(min(TEX_WIDTH, pano_w))
    el_hi = float(np.clip((TEX_MIN_HI_DEG if skyline_max_deg is None else max(skyline_max_deg + TEX_MARGIN_DEG, TEX_MIN_HI_DEG)),
                          TEX_MIN_HI_DEG, TEX_MAX_HI_DEG))
    el_lo = float(min(el_lo_deg - 0.5, el_hi - 5.0))
    ppd = min(w / 360.0, pano_h / 180.0)
    band = int(np.ceil((el_hi - el_lo) * ppd))
    if SKY_ROWS + band > TEX_MAX_ROWS:
        band = TEX_MAX_ROWS - SKY_ROWS
        ppd = band / (el_hi - el_lo)
    return {"width": w, "rows": int(SKY_ROWS + band), "sky_rows": int(SKY_ROWS), "el_hi": el_hi, "el_lo": el_lo, "ppd": float(band / (el_hi - el_lo))}


def texture_uv(el_deg: np.ndarray, az_deg: np.ndarray, tm: Dict[str, float], azimuth0_deg: float = 0.0) -> np.ndarray:
    """(n, 2) texture coordinates (u right, v down, 0 ... 1) of directions in the layout ``tm``; azimuths may exceed 360."""
    el = np.asarray(el_deg, float)
    row = np.where(el >= tm["el_hi"], tm["sky_rows"] * (90.0 - el) / (90.0 - tm["el_hi"]),
                   tm["sky_rows"] + (tm["el_hi"] - el) * tm["ppd"])
    u = (np.asarray(az_deg, float) - azimuth0_deg) / 360.0     # beyond 0 ... 1 at the seam: the texture repeats in u
    return np.stack([u, np.clip(row / tm["rows"], 0.0, 1.0)], axis=1).astype(np.float32)


def cut_texture(eye: np.ndarray, tm: Dict[str, float]) -> np.ndarray:
    """The shell's texture (rows, width, channels) cut from an equirectangular eye (row 0 the zenith) in the layout
    ``tm`` (area means: the eye may be larger)."""
    import cv2
    H, W = eye.shape[:2]
    r_hi = (90.0 - tm["el_hi"]) / 180.0 * H
    r_lo = (90.0 - tm["el_lo"]) / 180.0 * H
    w, band = int(tm["width"]), int(tm["rows"] - tm["sky_rows"])
    a, b = int(round(r_hi)), int(min(H, round(r_lo)))
    sky = cv2.resize(eye[:max(a, 1)], (w, int(tm["sky_rows"])), interpolation=cv2.INTER_AREA)
    # the band's rows by position (the cut is not at whole rows of the eye): a remap in rows, an area mean in columns
    src = eye if W == w else cv2.resize(eye[max(a - 2, 0):min(b + 2, H)], (w, min(b + 2, H) - max(a - 2, 0)), interpolation=cv2.INTER_AREA)
    off = 0 if W == w else max(a - 2, 0)
    yy = (r_hi + (np.arange(band) + 0.5) * (r_lo - r_hi) / band - 0.5 - off).astype(np.float32)
    mx = np.repeat(np.arange(w, dtype=np.float32)[None], band, axis=0)
    my = np.repeat(yy[:, None], w, axis=1)
    lo = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.concatenate([sky, lo], axis=0)


# ------------------------------------------------------------------------------------------------- the files
def _left_eye(folder: Path, prefix: str) -> Optional[Path]:
    p = f"{prefix + '_' if prefix else ''}"
    for name in (f"{p}ods_left.png", f"{p}ods_left.jpg"):
        if (folder / name).is_file():
            return folder / name
    return None


def _stacked_left(path: Path) -> Optional[np.ndarray]:
    """The left eye (the top half) of a top-down stereo picture ``..._360_3DTD.jpg`` (BGR), or None."""
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None or im.shape[0] < 2:
        return None
    return im[: im.shape[0] // 2]


NEAR_MARGIN_M = 1.0              # the shell's picture is the far side's where the surface is nearer than from_m less this
BEHIND_SIGMAS_DEG = (0.5, 2.0, 8.0)


def near_mask(rng: np.ndarray, shape: Tuple[int, int], from_m: float = FROM_M) -> np.ndarray:
    """Where the center depth ``rng`` has a surface nearer (over the ground) than ``from_m`` less NEAR_MARGIN_M - the
    terrain part's own ground - as a mask of ``shape`` (the eye's), grown by two pixels."""
    import cv2
    H, W = rng.shape
    el = np.radians(90.0 - (np.arange(H) + 0.5) / H * 180.0)
    near = (np.isfinite(rng) & (rng > 0) & (rng * np.cos(el)[:, None] < from_m - NEAR_MARGIN_M)).astype(np.uint8)
    if (H, W) != tuple(shape):
        near = cv2.resize(near, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.dilate(near, np.ones((5, 5), np.uint8)) > 0


def behind_the_near(eye: np.ndarray, near: np.ndarray) -> np.ndarray:
    """1.0.7 (Christian, 24 Nov 2026: "When carving out the sky do it from a vantage point above the pivot ... the viewer
    raises above the pivot to peek over a hill a little and sees jagged lines from the carving"): the eye picture for
    the shell, with the near terrain's pixels (``near``) painted with what is around them of the far side - the mean of
    the far pixels within BEHIND_SIGMAS_DEG, the nearest scale that has any; then the far pixel above in the column.
    From the pivot those pixels of the shell are behind the terrain part and never seen; from above it, the picture of a
    ridge used to stay on the far shell behind the ridge itself - its rim as dark steps and dashes in the sky.  A copy;
    rows without near pixels are not touched."""
    import cv2
    H, W = eye.shape[:2]
    rows = np.flatnonzero(near.any(axis=1))
    if not len(rows):
        return eye
    r0, r1 = max(0, int(rows.min()) - 8), min(H, int(rows.max()) + 9)
    top = max(0, r0 - int(3 * BEHIND_SIGMAS_DEG[-1] * W / 360.0))          # the far side above, for the widest mean
    E = eye[top:r1].astype(np.float32)
    N = near[top:r1]
    far = (~N).astype(np.float32)
    fill = np.zeros_like(E)
    done = ~N
    for sg_deg in BEHIND_SIGMAS_DEG:
        sg = sg_deg * W / 360.0
        scale = max(1, int(sg // 4))                                       # the wide means on a smaller picture
        if scale > 1:
            small = lambda a: cv2.resize(a, (max(8, W // scale), max(8, a.shape[0] // scale)), interpolation=cv2.INTER_AREA)   # noqa: E731
            big = lambda a: cv2.resize(a, (W, E.shape[0]), interpolation=cv2.INTER_LINEAR)                                     # noqa: E731
        else:
            small = big = lambda a: a                                      # noqa: E731
        pad = int(3 * sg / scale) + 1
        wrap = lambda a: np.concatenate([a[:, -pad:], a, a[:, :pad]], axis=1)                                                   # noqa: E731
        blur = lambda a: cv2.GaussianBlur(wrap(small(a)), (0, 0), sg / scale)[:, pad:-pad]                                      # noqa: E731
        den = big(blur(far))
        num = big(blur(E * far[..., None]))
        ok = ~done & (den > 0.05)
        fill[ok] = num[ok] / den[ok][:, None]
        done |= ok
    out = eye.copy()
    blk = out[top:r1]
    m = N & done
    blk[m] = np.clip(np.rint(fill[m]), 0, 255).astype(eye.dtype)
    left = N & ~done                                                       # no far side within reach: the column's, from above
    if left.any():
        for r in range(1, blk.shape[0]):
            c = left[r]
            if c.any():
                blk[r, c] = blk[r - 1, c]
    return out


def shell_current(folder: PathLike, prefix: str) -> bool:
    """True when ``folder`` holds a shell of this version made from the depth file and the eye that are there now."""
    d = Path(folder)
    p = f"{prefix + '_' if prefix else ''}"
    try:
        rec = json.loads((d / f"{p}{PART}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    dep, eye = d / f"{p}ods_centre_depth.npz", _left_eye(d, prefix)
    if rec.get("version") != SHELL_VERSION or eye is None or not dep.is_file():
        return False
    stamp = [f"{f.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}" for f in (dep, eye)]
    return rec.get("made_from") == stamp and (d / f"{p}{PART}.npz").is_file() and (d / f"{p}{PART}.jpg").is_file()


def write_shell(folder: PathLike, prefix: str, azimuth0_deg: Optional[float] = None, force: bool = False) -> Optional[Dict[str, Any]]:
    """``<prefix>_station_scape_shell.npz`` (V, F, uv, layer) / ``.jpg`` / ``.json`` in the terrain-only ``folder`` from
    its panorama's center depth and left eye, and the skins ``..._shell_<tag>.jpg`` from the color products that are
    there.  None when the folder lacks the depth or the eye."""
    import cv2
    d = Path(folder)
    p = f"{prefix + '_' if prefix else ''}"
    dep, eye_f = d / f"{p}ods_centre_depth.npz", _left_eye(d, prefix)
    if eye_f is None or not dep.is_file():
        log.warning("shell: %s has no %s or left eye - no shell", d, dep.name)
        return None
    if not force and shell_current(d, prefix):
        return json.loads((d / f"{p}{PART}.json").read_text(encoding="utf-8"))
    if azimuth0_deg is None:
        try:
            azimuth0_deg = float(json.loads((d / "ods.json").read_text(encoding="utf-8")).get("azimuth_of_column_0_deg") or 0.0)
        except (OSError, ValueError):
            azimuth0_deg = 0.0
    with np.load(dep) as z:
        rng = z["range"]
    from .sky import clean_range                                 # 1.0.7: without the mesh that hangs in the sky
    rng, clean = clean_range(d, prefix, rng)
    covered, off = None, {}
    try:                                                         # 1.0.7: what stands in front of the terrain part is not terrain
        from .sky import off_terrain, terrain_depth
        tf = d / f"{p}station_scape_terrain.npz"
        if tf.is_file():
            with np.load(tf) as zt:
                td = terrain_depth(zt["V"], zt["F"], rng.shape, azimuth0_deg)
            if td is not None:
                rng, _, off = off_terrain(rng, td)
                covered = np.isfinite(td)
                del td
    except Exception as e:                                       # noqa: BLE001 - the depth as it is
        log.warning("shell: the depth was not compared with the terrain part (%s: %s)", type(e).__name__, e)
    sh = build_shell(rng, azimuth0_deg, covered=covered)
    sh["record"]["off_terrain"] = off or None
    sh["record"]["sky_side"] = {k: clean.get(k) for k in ("painted_deg2", "hanging_deg2", "floating_deg2")} if clean else None
    rng_clean = rng
    del rng
    eye = cv2.imread(str(eye_f), cv2.IMREAD_COLOR)
    if eye is None:
        raise RuntimeError(f"shell: {eye_f.name} could not be read")
    sk_max = None
    try:
        from .station_mesh import pano_skyline
        sk = pano_skyline(eye[..., ::-1])
        if sk is not None:
            sk_max = float(np.max(sk))
    except Exception as e:                                       # noqa: BLE001 - the texture's default band
        log.warning("shell: no skyline of the panorama (%s) - the texture's band to %.0f deg", e, TEX_MIN_HI_DEG)
    tm = texture_map(sk_max, sh["record"]["lowest_el_deg"], eye.shape[1], eye.shape[0])
    uv = texture_uv(sh["el"], sh["az"], tm, azimuth0_deg)
    near = near_mask(rng_clean, eye.shape[:2], float(sh["record"]["from_m"]))
    if covered is not None:                                      # only where the terrain part is in front
        near &= cv2.resize(covered.astype(np.uint8), (eye.shape[1], eye.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    del rng_clean
    tex = cut_texture(behind_the_near(eye, near), tm)
    del eye
    stem = f"{p}{PART}"
    cv2.imwrite(str(d / (stem + ".jpg")), tex, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    skins: Dict[str, str] = {}
    try:
        from .color_products import SKIN_TAGS
    except Exception:                                            # noqa: BLE001
        SKIN_TAGS = {}
    for tag, key in SKIN_TAGS.items():
        f = d / f"{p}{tag}_360_3DTD.jpg"
        if not f.is_file():
            continue
        left = _stacked_left(f)
        if left is None:
            continue
        cv2.imwrite(str(d / f"{stem}_{tag}.jpg"), cut_texture(left, tm), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        skins[key] = f"{stem}_{tag}.jpg"
        del left
    np.savez_compressed(d / (stem + ".npz"), V=sh["V"], F=sh["F"], uv=uv, layer=sh["layer"])
    rec = dict(sh["record"], kind="shell", files=[stem + ".npz", stem + ".jpg"], texture=tm, texture_px=[int(tex.shape[1]), int(tex.shape[0])],
               panorama_skyline_max_deg=None if sk_max is None else round(sk_max, 2), skins=skins, azimuth0_deg=float(azimuth0_deg),
               made_from=[f"{f.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}" for f in (dep, eye_f)],
               colored_by="the panorama's left eye, by direction from the pivot")
    (d / (stem + ".json")).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log.info("shell: %s - %d triangles (%d back-layer quads at %d step quads), texture %d x %d, %d skins (%.1f s)", stem, rec["triangles"],
             rec["back_quads"], rec["step_quads"], tex.shape[1], tex.shape[0], len(skins), rec["seconds"])
    return rec


def skin_files(folder: PathLike) -> Dict[str, Path]:
    """{view key: file} of the shell's color skins in ``folder`` (:func:`write_shell`)."""
    d = Path(folder)
    out: Dict[str, Path] = {}
    for f in sorted(d.glob(f"*{PART}.json")):
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for key, name in (rec.get("skins") or {}).items():
            if (d / name).is_file():
                out[key] = d / name
    return out


def terrain_faces(d: Path, stem: str, V: np.ndarray, F: np.ndarray) -> Tuple[np.ndarray, int]:
    """1.0.7: the terrain part's triangles without the skins that hang in the sky (:func:`rpp.ibr.sky.drop_faces` - the
    surface the panorama's center sees in the pixels painted with the background); (F, the number left out).
    ``stem``: the files' prefix with its underscore."""
    dropped = 0
    try:
        from .sky import clean_masks, drop_faces
        m = clean_masks(d, stem[:-1] if stem.endswith("_") else stem)
        if m is not None and (m["painted"].any() or m["hanging"].any() or m["floating"].any()):
            with np.load(d / f"{stem}ods_centre_depth.npz") as zd:
                rng = zd["range"]
            try:
                az0 = float(json.loads((d / "ods.json").read_text(encoding="utf-8")).get("azimuth_of_column_0_deg") or 0.0)
            except (OSError, ValueError):
                az0 = 0.0
            keep = drop_faces(V, F, rng, m["painted"] | m["hanging"] | m["floating"], az0)
            dropped = int((~keep).sum())
            F = F[keep]
    except Exception as e:                                       # noqa: BLE001 - the terrain as it was made
        log.warning("shell: the terrain's sky side was not cleaned (%s: %s)", type(e).__name__, e)
    return F, dropped


def assemble_scape(folder: PathLike, rover_folder: Optional[PathLike] = None, out: Optional[PathLike] = None) -> Optional[Dict[str, Any]]:
    """``<prefix>_station_scape.glb`` in ``folder`` with this module's shell: the meshes "terrain" (the near terrain
    and its texture, as :mod:`rpp.ibr.station_mesh` made them), "horizon" (the shell, with its OWN texture) and "rover".
    Without a shell of this module in the folder: :func:`rpp.ibr.station_mesh.assemble_scape` (the shell on the
    terrain's texture).  (Here and not in ``station_mesh``: that module's text is the stamp of the model's parts - a
    change to it makes every station's terrain texture again.)"""
    from . import station_mesh as SM
    d = Path(folder)
    tp = SM._part_files(d, "scape")
    if tp is None:
        return None
    stem = tp[0].name[:-len(SM.PART["scape"] + ".npz")]
    sp = (d / f"{stem}{PART}.npz", d / f"{stem}{PART}.jpg", d / f"{stem}{PART}.json")
    if not all(f.is_file() for f in sp):
        return SM.assemble_scape(folder, rover_folder, out)
    rp = SM._part_files(Path(rover_folder) if rover_folder else d / "with_rover", "rover")
    recs: Dict[str, Any] = {}
    with np.load(tp[0]) as z:
        tV, tF, tuv = z["V"], z["F"], z["uv"]
    tF, dropped = terrain_faces(d, stem, tV, tF)
    parts = [("terrain", tV, tF, tuv, tp[1].read_bytes())]
    with np.load(sp[0]) as zs:
        parts.append(("horizon", zs["V"], zs["F"], zs["uv"], sp[1].read_bytes()))
    for key, f in (("terrain", tp[2]), ("shell", sp[2])):
        try:
            recs[key] = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            recs[key] = {}
    if rp is not None:
        with np.load(rp[0]) as z:
            parts.append(("rover", z["V"], z["F"], z["uv"], SM.glb_texture(rp[1], "rover")))
        try:
            recs["rover"] = json.loads(rp[2].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            recs["rover"] = {}
    glb = Path(out) if out else d / (stem + SM.SCAPE_SUFFIX)
    t = recs["terrain"]
    extras = {"station_scape": {"frame": "meters about the pivot: x east, y up, z south", "parts": [p[0] for p in parts],
                                "shell": {"version": recs["shell"].get("version"), "texture": "its own: the panorama's left eye"},
                                "fade_m": t.get("fade_m") or list(SM.FADE_M), "dome_m": recs["shell"].get("dome_m", DOME_M),
                                "view_radius_m": (recs.get("rover") or {}).get("view_radius_m", SM.VIEW_RADIUS_M)}}
    glb.write_bytes(SM.glb_bytes(parts, extras))
    rec = {"file": glb.name, "bytes": glb.stat().st_size, "parts": recs, "triangles": int(sum(len(p[2]) for p in parts)),
           "fade_m": extras["station_scape"]["fade_m"], "dome_m": extras["station_scape"]["dome_m"]}
    rec["terrain_triangles_in_the_sky_left_out"] = dropped
    glb.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log.info("shell: %s - %s, %d triangles, %.1f MB", glb.name, " + ".join(p[0] for p in parts), rec["triangles"], rec["bytes"] / 1e6)
    return rec
