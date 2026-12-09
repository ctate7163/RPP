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
from typing import Any, List, Dict, Optional, Tuple, Union

import numpy as np

PathLike = Union[str, Path]
log = logging.getLogger("rpp.ibr")

SHELL_VERSION = 10              # 5 (1.0.9): the shell on the terrain's disc (ON_DISC); 6: at the far field's distances; 7: the back layer colored by the far side on the disc; 8 (1.1.0): from 35 m, within its share of the model's triangles; 9 (1.1.0, 2 Dec): the land read from the left eye where it shows each point (EYE_PARALLAX); 10 (z112, 7 Dec 2026): the circle's angle slope-limited and the knee table kept in the npz, for the holes' fill - the z110 remake skipped the panorama step (its key had not changed), so the shell of before was kept; the version makes every station's next finish build it again
SEED_NUDGE_DEG = 0.12           # see build_shell
PART = "station_scape_shell"
AZ_STEP_DEG = 0.5
EL_STEP_DEG = 0.25
SKY_RINGS = 8                   # rings from the fine band's top to the zenith
FROM_M = 35.0                   # the shell starts this far from the mast axis (station_mesh.SHELL_FROM_M; 17 m until 1.1.0)
DOME_M = 3000.0                 # the sky's distance (station_mesh.DOME_M)
STEP_RATIO = 1.5                # a quad whose corners' depths differ by more than this factor ...
STEP_MIN_M = 1.0                # ... and this many meters ...
STEP_NEAR_MAX_M = 300.0         # ... with its near corner within this distance is a depth step (the far field's rim is
#                                 at 300 m: 120 m left a dotted line of curtains along it)
FLOOR_FAR_COLOR = True          # 1.0.9: see build_shell
BACK_FLOORS = True              # False (1.0.9): the back layer's quads that join its far side to the near surface are left out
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
ON_DISC = True                  # 1.0.9: the shell's texture is the terrain's disc, resampled (see disc_texture)
DISC_MARGIN_DEG = 0.5           # the disc's skyline circle this far above the panorama's land, at each azimuth ...
DISC_MAXF_DEG = 2.0             # ... over this much azimuth either side ...
DISC_SMOOTH_DEG = 0.6           # ... smoothed by this (a Gaussian)
DISC_KNEE_MAX_DEG = 75.0        # ... and at most this high
DISC_KNEE_SAMPLES = 1440        # the table of the circle's angle over azimuth
# z110 (Christian, 7 Dec 2026: Bell Island's "vertical wrinkles" - a spike and streaks running up the sky, a folded band
# at the crest): the circle's angle jumped up to 18 deg in one degree of azimuth at the hills (12 -> 30 -> 75 deg), and a
# shell triangle (2 deg wide when the triangle share forces the coarse step) spans the jump: its texture coordinates,
# interpolated straight across it, run through the land's texels, so land colors stand in the sky in narrow vertical
# strips.  The table may now change by at most this many degrees per degree of azimuth (raised, never lowered, so no land
# loses its place below the circle); across a 2 deg triangle that is at most 2 deg.
DISC_KNEE_MAX_SLOPE = 1.0
DISC_FLOOR_DEG = 12.0           # ... and at least this high everywhere (6 % fewer texels a degree outward at a station whose
#                                 old circle was at 5.75 deg): pale distant hills pass for sky in the panorama's skyline
#                                 (Enchanted Lake, az 315: a butte to 9.6 deg read as sky), and above the circle a hill
#                                 would have 1.5 texels a degree outward
DISC_FEATHER_DEG = 0.5          # the old disc's picture gives way to the panorama's over this below its old circle
DISC_SKY_FROM_DEG = -30.0       # the panorama's sky in its sky texels from this elevation up
DISC_SUFFIX = "station_scape_disc"
FAR_AS_PANORAMA = True          # 1.0.9: no surface - the panorama's far field distance (far_field.npz), not the 3 km dome
DISC_ROWS = 512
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
                refine: bool = True, covered: Optional[np.ndarray] = None, fine_to_deg: Optional[float] = None,
                far_m=None) -> Dict[str, Any]:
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
    if fine_to_deg is not None:                                  # 1.0.9: the fine rings to the disc's circle - a coarse sky
        el_hi = float(np.clip(max(el_hi, np.ceil(fine_to_deg / el_step_deg) * el_step_deg), el_lo + 5.0, 80.0))   # ring
        #                                                          across it maps its texels wrongly (Sol2022: a hill cut)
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
    if far_m is not None and sky.any():                          # 1.0.9 (Christian, 28 Nov: the tall hills of Hippo Pools and
        fr_ = np.asarray(far_m(EL[sky], AZ[sky]), float)          # Enchanted Lake "vertically exaggerated in the 3d", normal in
        T[sky] = np.where(np.isfinite(fr_) & (fr_ > from_m), fr_, np.inf)   # the ods): what the panorama put at 100 - 300 m
    T = np.minimum(T, dome_m)                                    # stood at 3 km - in a headset ten times as far, so as big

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
        if FLOOR_FAR_COLOR:                                      # 1.0.9: the floor under the skirt (its back vertices
            skirt |= (dist <= k_rings + 1.5) & ~seed & (fsrc >= 0) & np.isfinite(tb)   # at the near surface) is colored by
            #                                                      the far side too: seen from the side it reads as the
            #                                                      far ground drawn out, not as the near rock's streak
        if FLOOR_FAR_COLOR:                                      # ... but not a slit's sky beside a near face (white drips
            fs_ = np.where(fsrc >= 0, fsrc, 0)                    # down rock faces seen from the side): the far side's
            skirt &= (EL.ravel()[fs_] > EL + 0.5 * el_step_deg) | (T.ravel()[fs_] < STEP_NEAR_MAX_M)   # sky only over a crest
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
            # (tried 29 Nov: the seed wholly the far side's, SEED_FAR_COLOR - white drips down rock faces; z110: gone)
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
    mixed_out = 0
    if not BACK_FLOORS:                                          # 1.0.9: no back quad joins the far side to the near surface
        tq_min, tq_max = tbq.min(axis=0), tbq.max(axis=0)
        mixed = back & (tq_max > STEP_RATIO * tq_min) & (tq_max - tq_min > STEP_MIN_M)
        mixed_out = int(mixed.sum())
        back &= ~mixed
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
           "crest_vertices_moved": moved, "floating_pixels_set_far": n_float, "rise_m": float(rise_m), "back_floors_dropped": mixed_out,
           "lowest_el_deg": round(float(el_all[used].min()), 2), "seconds": round(time.time() - t0, 1)}
    return {"V": Vall[used].astype(np.float32), "F": remap[F].astype(np.uint32), "el": el_all[used], "az": az_all[used],
            "layer": layer[used], "record": rec}


# 1.1.0: the azimuth steps (each divides 360) the shell may take to stay within its share of the model's triangles
AZ_STEPS_DEG = (0.5, 0.6, 0.75, 0.8, 0.9, 1.0, 1.2, 1.25, 1.5, 2.0)


def build_shell_within(rng: np.ndarray, azimuth0_deg: float = 0.0, max_triangles: Optional[int] = None, **kw) -> Dict[str, Any]:
    """:func:`build_shell` within ``max_triangles`` (default :data:`rpp.ibr.station_mesh.SHELL_TRIANGLES`, the
    shell's share of the full 3D model's MODEL_TRIANGLES): at :data:`AZ_STEP_DEG`, else at the finest step of
    :data:`AZ_STEPS_DEG` whose shell fits (the count goes nearly as 1 / step).  The record says which ("az_step_deg",
    "max_triangles")."""
    from . import station_mesh as SM
    cap = int(SM.SHELL_TRIANGLES if max_triangles is None else max_triangles)
    step = float(kw.pop("az_step_deg", AZ_STEP_DEG))
    sh = build_shell(rng, azimuth0_deg, az_step_deg=step, **kw)
    tried = [step]
    while cap > 0 and len(sh["F"]) > cap:
        want = step * len(sh["F"]) / cap
        nxt = [a for a in AZ_STEPS_DEG if a > step + 1e-9 and a >= want - 1e-9] or [a for a in AZ_STEPS_DEG if a > step + 1e-9]
        if not nxt:
            log.warning("shell: %d triangles at %.2f deg, over its share of %d - the coarsest step", len(sh["F"]), step, cap)
            break
        step = min(nxt)
        sh = build_shell(rng, azimuth0_deg, az_step_deg=step, **kw)
        tried.append(step)
    sh["record"].update(az_step_deg=step, max_triangles=cap, az_steps_tried=tried)
    if len(tried) > 1:
        log.info("shell: %d triangles at an azimuth step of %.2f deg (its share %d; %s tried)", len(sh["F"]), step, cap,
                 ", ".join(f"{a:g}" for a in tried))
    return sh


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


# ------------------------------------------------------------------------------------------------- the disc (1.0.9)
# Christian, 27 Nov 2026: "Shouldn't the full 3d out perform the ods in resolution almost everywhere?" - the study of
# that day (scripts/dev/horizon_texture): the shell's own strip, 8192 px around at every station, is the 16k panorama of
# a Mastcam-Z station at half its resolution and resamples the 8k one a second time; the terrain's disc has 40 texels
# a degree outward and 63 around the horizon.  On the disc the far land of a Mastcam-Z station had 47 % more fine
# detail (79 % of the panorama's), the Navcam's 29 % more (the panorama's own), and the step at the terrain's edge
# (18 - 20 m) went.  But the disc's skyline circle came from the MESH's skyline: above it the disc has 1.5 texels a
# degree outward, and in 32 of 47 stations land of the panorama stands more than 1 deg above it.  So the disc is
# resampled here - no new model, no frames: its circle follows the panorama's land at each azimuth (the texels a
# degree outward fall only where the land is high); below the old circle the texels are the old disc's (the frames'),
# above it, and in every sky texel, the finished panorama's in their direction.  The terrain's texture coordinates
# move with the picture (the same warp), the shell's are its directions on the new disc.

def _old_knee(rec: Dict[str, Any], size: int) -> Tuple[float, float, float]:
    """(rpx, the old circle's angle from straight down, its share of rpx) of a full 3D terrain texture's record."""
    from .station_mesh import GUTTER_PX
    rpx = size / 2.0 - GUTTER_PX - 2
    return rpx, float(np.radians(90.0 + float(rec["skyline_deg"]))), float(rec.get("horizon_frac") or 0.97)


def _knee_at(table: np.ndarray, ph: np.ndarray) -> np.ndarray:
    """The circle's angle (rad) at azimuths ``ph`` (rad, east of north) from its table over [0, 2 pi)."""
    k = len(table)
    x = (np.asarray(ph, float) % (2 * np.pi)) / (2 * np.pi) * k
    i0 = np.floor(x).astype(np.int64) % k
    f = x - np.floor(x)
    return table[i0] * (1.0 - f) + table[(i0 + 1) % k] * f


def theta_of_rho(rho, ph, rpx: float, table: np.ndarray, fr: float) -> np.ndarray:
    tk = _knee_at(table, ph)
    x = np.asarray(rho, float) / rpx
    return np.where(x <= fr, x / fr * tk, tk + (np.clip(x, fr, 1.0) - fr) / (1.0 - fr) * (np.pi - tk))


def rho_of_theta(th, ph, rpx: float, table: np.ndarray, fr: float) -> np.ndarray:
    tk = _knee_at(table, ph)
    th = np.asarray(th, float)
    return rpx * np.where(th <= tk, th / tk * fr, fr + (th - tk) / (np.pi - tk) * (1.0 - fr))


def land_top(rng: np.ndarray) -> np.ndarray:
    """Per column of the depth image, the elevation (deg) of its highest land (finite, joined to the ground); -90 none."""
    H, W = rng.shape
    land = np.isfinite(ground_joined(rng)) & (rng > 0)
    has = land.any(axis=0)
    top_row = np.where(has, land.argmax(axis=0), H)
    return np.where(has, 90.0 - (top_row + 0.5) / H * 180.0, -90.0)


def knee_table(rng: np.ndarray, tk_old: float, azimuth0_deg: float = 0.0, skyline: Optional[np.ndarray] = None,
               n: int = DISC_KNEE_SAMPLES) -> np.ndarray:
    """The new circle's angle from straight down (rad) at ``n`` azimuths: the highest land - of the depth image
    (finite, joined to the ground) or of the panorama's ``skyline`` (deg per column, :func:`rpp.ibr.station_mesh.
    pano_skyline`: the hills beyond the far field's 300 m have no depth) - plus ``DISC_MARGIN_DEG``, the maximum over
    ``DISC_MAXF_DEG`` either side, smoothed, never below the old circle ``tk_old`` nor above ``DISC_KNEE_MAX_DEG``."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    el = np.full(n, -90.0)
    for top_el in (land_top(rng), skyline):
        if top_el is None:
            continue
        W = len(top_el)
        az = (azimuth0_deg + (np.arange(W) + 0.5) / W * 360.0) % 360.0
        b = (az / 360.0 * n).astype(np.int64) % n
        np.maximum.at(el, b, np.asarray(top_el, float))
    step = 360.0 / n
    el = maximum_filter1d(el, size=2 * int(round(DISC_MAXF_DEG / step)) + 1, mode="wrap")
    el = gaussian_filter1d(el + DISC_MARGIN_DEG, DISC_SMOOTH_DEG / step, mode="wrap")
    el = np.clip(el, DISC_FLOOR_DEG, DISC_KNEE_MAX_DEG)
    if DISC_KNEE_MAX_SLOPE:                                    # z110: no steeper than this in azimuth
        el = slope_limited(el, DISC_KNEE_MAX_SLOPE * step)
    th = np.radians(90.0 + np.clip(el, DISC_FLOOR_DEG, DISC_KNEE_MAX_DEG))
    return np.maximum(th, tk_old)


def slope_limited(x: np.ndarray, max_step: float) -> np.ndarray:
    """z110: the smallest circular sequence >= ``x`` whose neighbours differ by at most ``max_step`` (the upper envelope
    of cones of that slope on every sample): two sweeps each way, twice around for the wrap."""
    y = np.asarray(x, float).copy()
    n = len(y)
    for _ in range(2):
        for i in range(1, 2 * n):
            j, k = i % n, (i - 1) % n
            if y[k] - max_step > y[j]:
                y[j] = y[k] - max_step
        for i in range(2 * n - 2, -1, -1):
            j, k = i % n, (i + 1) % n
            if y[k] - max_step > y[j]:
                y[j] = y[k] - max_step
    return y


def warp_uv(uv: np.ndarray, size: int, rpx: float, tk_old: float, fr: float, table: np.ndarray) -> np.ndarray:
    """Texture coordinates on the old disc moved to the new one (same direction); those outside the disc (the cells)
    as they are."""
    from .station_mesh import GUTTER_PX
    c = size / 2.0
    dx, dy = uv[:, 0] * size - c, c - uv[:, 1] * size
    rho = np.hypot(dx, dy)
    ph = np.arctan2(dx, dy)
    x = rho / rpx
    th = np.where(x <= fr, x / fr * tk_old, tk_old + (np.clip(x, fr, 1.0) - fr) / (1.0 - fr) * (np.pi - tk_old))
    r2 = rho_of_theta(th, ph, rpx, table, fr)
    inside = rho <= rpx + GUTTER_PX
    s = np.where(inside & (rho > 1e-9), r2 / np.maximum(rho, 1e-9), 1.0)
    out = np.stack([(c + dx * s) / size, (c - dy * s) / size], axis=1)
    return np.where(inside[:, None], out, uv).astype(np.float32)


def disc_uv(V: np.ndarray, size: int, rpx: float, fr: float, table: np.ndarray, C=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Texture coordinates on the new disc of points in the model's frame (x east, y up, z south; ``C`` the center)."""
    v = np.asarray(V, float) - np.asarray(C, float)
    v /= np.maximum(np.linalg.norm(v, axis=1), 1e-12)[:, None]
    th = np.arccos(np.clip(-v[:, 1], -1.0, 1.0))
    ph = np.arctan2(v[:, 0], -v[:, 2])
    r = rho_of_theta(th, ph, rpx, table, fr)
    c = size / 2.0
    return np.stack([(c + r * np.sin(ph)) / size, (c - r * np.cos(ph)) / size], axis=1).astype(np.float32)


def _remap_wide(src: np.ndarray, mx: np.ndarray, my: np.ndarray, border, interp=None) -> np.ndarray:
    import cv2
    return cv2.remap(src, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR if interp is None else interp, borderMode=border)


def pano_gain(old: np.ndarray, pano: np.ndarray, rpx: float, tk_old: float, fr: float, azimuth0_deg: float = 0.0,
              far: Optional[np.ndarray] = None, n: int = 400000) -> np.ndarray:
    """Per channel, what the panorama's colors are multiplied by to match the old disc's on the land both hold (from
    20 to 3 deg below the level; not the far texels): the left eye carries the display step's gain, the terrain's
    texture may not (Enchanted Lake: the disc 4.8 % brighter) - without it the shell would step at the old circle."""
    rng = np.random.default_rng(0)
    th = np.radians(rng.uniform(70.0, 87.0, n))
    ph = rng.uniform(0.0, 2 * np.pi, n)
    S = old.shape[0]
    r = np.minimum(th, tk_old) / tk_old * fr * rpx
    x = np.clip((S / 2.0 + r * np.sin(ph)).astype(np.int64), 0, S - 1)
    y = np.clip((S / 2.0 - r * np.cos(ph)).astype(np.int64), 0, S - 1)
    el = np.degrees(th) - 90.0
    az = (np.degrees(ph) - azimuth0_deg) % 360.0
    H, W = pano.shape[:2]
    a = old[y, x].astype(np.float64)
    b = pano[np.clip(((90.0 - el) / 180.0 * H).astype(np.int64), 0, H - 1), (az / 360.0 * W).astype(np.int64) % W].astype(np.float64)
    ok = (a.min(axis=1) > 8) & (b.min(axis=1) > 8) & (a.max(axis=1) < 250) & (b.max(axis=1) < 250)
    if far is not None:
        hf, wf = far.shape
        ok &= ~far[np.clip(((90.0 - el) / 180.0 * hf).astype(np.int64), 0, hf - 1), (az / 360.0 * wf).astype(np.int64) % wf]
    if ok.sum() < 1000:
        return np.ones(3)
    g = np.median(a[ok], axis=0) / np.maximum(np.median(b[ok], axis=0), 1e-6)
    return np.clip(g, 0.8, 1.25)


def eye_azimuth_shift_deg(range_m: np.ndarray, eye_offset_m: float) -> np.ndarray:
    """1.1.0: how far (deg, + clockwise from above) an ODS eye's pixel lies from a point's direction seen from the pivot.
    The eye's rays start ``eye_offset_m`` to the side of the pivot (- left, + right: :func:`rpp.ibr.ods.ods_rays`, the
    separation times cos(elevation)) and look along the column's azimuth; the point at ``range_m`` from the pivot is in
    the eye's column azimuth + asin(-offset / range) - elevation drops out, as the horizontal range and the offset
    both scale with cos(elevation).  0 where the range is not finite or not positive (the sky)."""
    r = np.asarray(range_m, np.float64)
    ok = np.isfinite(r) & (r > abs(eye_offset_m))
    return np.where(ok, np.degrees(np.arcsin(np.clip(-float(eye_offset_m) / np.where(ok, r, 1.0), -1.0, 1.0))), 0.0)


# 1.1.0 (Christian, 2 Dec 2026, the frames against the model through their cameras): above the old circle the disc took
# the LEFT EYE's color of each direction from the pivot, but the left eye looks from 3.2 cm to the side of the pivot
# (half the ODS separation): every land texel came from a point 3.2 cm / range off - in the renders the land beyond
# about 5 m stood shifted (Van Zyl: 7 px at 5-10 m, 3.8 px at 10-20 m, 1.2 px at 36-60 m on a 2560-px Navcam frame,
# 3.2-3.6 cm times the range in every frame, both eyes alike).  The eye is now read where it shows the point: its
# column moved by eye_azimuth_shift_deg at the panorama's center range.
EYE_PARALLAX = True


def disc_texture(old: np.ndarray, pano: np.ndarray, sky: np.ndarray, rpx: float, tk_old: float, fr: float, table: np.ndarray,
                 azimuth0_deg: float = 0.0, far: Optional[np.ndarray] = None, gain=None, rng: Optional[np.ndarray] = None,
                 eye_offset_m: float = 0.0) -> np.ndarray:
    """The new disc (same size as ``old``, BGR uint8): in the disc, below the old circle the old texel of the same
    direction, above it the panorama's (``pano``, an equirectangular eye, row 0 the zenith), mixed over
    ``DISC_FEATHER_DEG``; the panorama's sky wherever ``sky`` (a float mask, any size, the panorama's frame) says sky
    above ``DISC_SKY_FROM_DEG``.  ``far`` (a mask like ``sky``: no depth - the sky and the land beyond the far field's
    300 m) is the panorama's too: the old disc's far texels took the sky's model near its circle and are pale at the
    horizon (Enchanted Lake, az 90).  Outside the disc (the cells, the border) the old texels.  ``rng`` (the panorama's
    center range, any size, its frame) and ``eye_offset_m`` (- ipd / 2 for the left eye): the eye is read where it
    shows the point of each direction (:func:`eye_azimuth_shift_deg`, :data:`EYE_PARALLAX`)."""
    import cv2
    from .station_mesh import GUTTER_PX
    S = old.shape[0]
    c = S / 2.0
    out = old.copy()
    H, W = pano.shape[:2]
    hs, ws = sky.shape[:2]
    xs = np.arange(S, dtype=np.float64) + 0.5 - c
    fe = np.radians(DISC_FEATHER_DEG)
    for r0 in range(0, S, DISC_ROWS):
        r1 = min(S, r0 + DISC_ROWS)
        dy = c - (np.arange(r0, r1, dtype=np.float64) + 0.5)
        DX, DY = np.meshgrid(xs, dy)
        rho = np.hypot(DX, DY)
        inside = rho <= rpx + GUTTER_PX
        if not inside.any():
            continue
        ph = np.arctan2(DX, DY)
        th = theta_of_rho(rho, ph, rpx, table, fr)
        # the old texel of the direction
        x = np.minimum(th, tk_old) / tk_old * fr * rpx            # (where w is 1: unused)
        s = np.where(rho > 1e-9, x / np.maximum(rho, 1e-9), 1.0)
        a = _remap_wide(old, c + DX * s - 0.5, c - DY * s - 0.5, cv2.BORDER_REPLICATE, cv2.INTER_CUBIC).astype(np.float32)
        # the panorama's
        az = (np.degrees(ph) - azimuth0_deg) % 360.0
        el = np.degrees(th) - 90.0
        az_eye = az
        if EYE_PARALLAX and rng is not None and eye_offset_m:
            hr, wr = rng.shape[:2]
            rx = np.clip((az / 360.0 * wr).astype(np.int64), 0, wr - 1)
            ry = np.clip(((90.0 - el) / 180.0 * hr).astype(np.int64), 0, hr - 1)
            az_eye = (az + eye_azimuth_shift_deg(rng[ry, rx], eye_offset_m)) % 360.0
        b = _remap_wide(pano, az_eye / 360.0 * W - 0.5, (90.0 - el) / 180.0 * H - 0.5, cv2.BORDER_WRAP, cv2.INTER_CUBIC).astype(np.float32)
        if gain is not None:
            b *= np.asarray(gain, np.float32)
        w = np.clip((th - (tk_old - fe)) / fe, 0.0, 1.0)         # above the old circle: the panorama
        sx, sy = az / 360.0 * ws - 0.5, (90.0 - el) / 180.0 * hs - 0.5
        sk = _remap_wide(sky.astype(np.float32), sx, sy, cv2.BORDER_WRAP)
        w = np.maximum(w, np.where(el >= DISC_SKY_FROM_DEG, np.clip(sk, 0.0, 1.0), 0.0))
        if far is not None:                                      # the far texels: the panorama's (the old disc's took the
            fa = _remap_wide(far.astype(np.float32), sx, sy, cv2.BORDER_WRAP)   # sky's model near its circle, and the
            w = np.maximum(w, np.where(el >= DISC_SKY_FROM_DEG, np.clip(fa, 0.0, 1.0), 0.0))   # frames' far land is pale)
        m = (a * (1.0 - w[..., None]) + b * w[..., None])
        blk = out[r0:r1]
        blk[inside] = np.clip(m[inside] + 0.5, 0, 255).astype(np.uint8)
    return out


def far_field_m(d: Path):
    """``far_m(el, az)`` of the station's ``far_field.npz`` (the panorama's distance where the mesh ends: 100 m, 300 m or
    infinity per direction, smoothed; rows from el_top down to el_bottom, held beyond; columns from azimuth 0 east of
    north, wrapped - as :meth:`rpp.ibr.raycast.Scene.far_inverse_radius` reads it); None without one."""
    f = Path(d) / "far_field.npz"
    if not f.is_file():
        return None
    with np.load(f) as z:
        inv = z["inverse_radius_per_m"].astype(np.float64)
        top, bot = float(z["el_top_deg"]), float(z["el_bottom_deg"])
    h, w = inv.shape

    def far_m(el, az):
        el, az = np.asarray(el, float), np.asarray(az, float)
        x = (az % 360.0) / 360.0 * w - 0.5
        y = np.clip((top - el) / max(top - bot, 1e-9) * h - 0.5, 0.0, h - 1.0)
        x0 = np.floor(x).astype(np.int64)
        y0 = np.minimum(np.floor(y).astype(np.int64), max(h - 2, 0))
        fx, fy = x - x0, y - y0
        y1 = np.minimum(y0 + 1, h - 1)
        v = (inv[y0, x0 % w] * (1 - fx) + inv[y0, (x0 + 1) % w] * fx) * (1 - fy) + (inv[y1, x0 % w] * (1 - fx) + inv[y1, (x0 + 1) % w] * fx) * fy
        return np.where(v > 1e-9, 1.0 / np.maximum(v, 1e-12), np.inf)
    return far_m


def _terrain_texture_files(d: Path, p: str) -> Optional[Tuple[Path, Path, Path]]:
    f = (d / f"{p}station_scape_terrain.npz", d / f"{p}station_scape_terrain.jpg", d / f"{p}station_scape_terrain.json")
    return f if all(x.is_file() for x in f) else None


def disc_plan(d: Path, p: str, rng: np.ndarray, eye: np.ndarray, azimuth0_deg: float) -> Optional[Dict[str, Any]]:
    """The new disc's circle before the shell is built (its fine rings go up to it): {"table", "skyline", "S", "rpx",
    "tk_old", "fr", "trec"}; None when the folder has no full 3D terrain texture of this kind."""
    import cv2
    tf = _terrain_texture_files(d, p)
    if tf is None:
        return None
    trec = json.loads(tf[2].read_text(encoding="utf-8"))
    if not trec.get("full") or trec.get("skyline_deg") is None or float(trec.get("center_above_pivot_m") or 0.0) != 0.0:
        return None
    S = int(trec.get("texture_px") or 0)
    if S <= 0:
        im = cv2.imread(str(tf[1]), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        S = int(im.shape[0]) * 8 if im is not None else 0
    if S <= 0:
        return None
    rpx, tk_old, fr = _old_knee(trec, S)
    sk = None
    try:
        from .station_mesh import pano_skyline
        sk = pano_skyline(eye[..., ::-1])
    except Exception as e:                                       # noqa: BLE001 - the depth's land alone
        log.warning("shell: no skyline of the panorama (%s) - the disc's circle from the depth alone", e)
    return {"table": knee_table(rng, tk_old, azimuth0_deg, sk), "skyline": sk, "S": S, "rpx": rpx, "tk_old": tk_old, "fr": fr, "trec": trec}


def write_disc(d: Path, p: str, sh: Dict[str, Any], rng: np.ndarray, eye: np.ndarray, azimuth0_deg: float,
               plan: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """The new disc and its skins beside the terrain's (``<p>station_scape_disc.jpg``, ``..._disc_<tag>.jpg``) and
    {"uv" (the shell's), "terrain_uv", "record"}; None when the folder has no full 3D terrain texture of this kind."""
    import cv2
    plan = plan or disc_plan(d, p, rng, eye, azimuth0_deg)
    tf = _terrain_texture_files(d, p)
    if plan is None or tf is None:
        return None
    t0 = time.time()
    old = cv2.imread(str(tf[1]), cv2.IMREAD_COLOR)
    if old is None or old.shape[0] != old.shape[1] or old.shape[0] != plan["S"]:
        return None
    S = old.shape[0]
    rpx, tk_old, fr = plan["rpx"], plan["tk_old"], plan["fr"]
    with np.load(tf[0]) as z:
        tV, tuv = z["V"].astype(np.float64), z["uv"].astype(np.float64)
    # the record's circle against the terrain's own coordinates (its disc vertices)
    v = tV / np.maximum(np.linalg.norm(tV, axis=1), 1e-12)[:, None]
    th_v = np.arccos(np.clip(-v[:, 1], -1, 1))
    ph_v = np.arctan2(v[:, 0], -v[:, 2])
    r_v = np.where(th_v <= tk_old, th_v / tk_old * fr, fr + (th_v - tk_old) / (np.pi - tk_old) * (1 - fr)) * rpx
    c = S / 2.0
    e = np.hypot(c + r_v * np.sin(ph_v) - tuv[:, 0] * S, c - r_v * np.cos(ph_v) - tuv[:, 1] * S)
    on = np.hypot(tuv[:, 0] * S - c, tuv[:, 1] * S - c) < rpx * fr * 0.99
    fit_px = float(np.median(e[on])) if on.any() else float("nan")
    if not fit_px < 1.0:
        log.warning("shell: %s - the terrain's disc does not follow its record (median %.2f px off) - the shell keeps its own picture", d.name, fit_px)
        return None
    sk, table = plan["skyline"], plan["table"]
    # the sky: no depth and above the panorama's skyline (the hills beyond the far field have no depth either; below
    # the skyline they keep the disc's texels)
    sky = ~(np.isfinite(rng) & (rng > 0))
    far = sky.copy()
    if sk is not None:
        Hd, Wd = sky.shape
        sk_d = np.interp((np.arange(Wd) + 0.5) / Wd, (np.arange(len(sk)) + 0.5) / len(sk), sk, period=1.0)
        el_rows = 90.0 - (np.arange(Hd) + 0.5) / Hd * 180.0
        sky &= el_rows[:, None] >= sk_d[None, :]
    sky = sky.astype(np.float32)
    sc = d / f"{p}ods_sky_clean.npz"                             # where the panorama shows its smooth sky (the display
    if sc.is_file():                                             # step), the shell shows it too, as the panorama does -
        try:                                                     # also where that sky took land the frames hold (Sol1154:
            with np.load(sc, allow_pickle=True) as z:            # a mountain to the south-east; the sky model's fault, kept
                al = z["alpha"].astype(np.float32) / 255.0       # out of the model too rather than half drawn)
            sky = np.maximum(cv2.resize(sky, (al.shape[1], al.shape[0]), interpolation=cv2.INTER_AREA), al)
        except Exception as e:                                   # noqa: BLE001 - the depth's sky alone
            log.warning("shell: %s - the clean sky's alpha was not read (%s)", d.name, e)
    stem = f"{p}{DISC_SUFFIX}"
    try:                                                         # the left eye looks from half the separation to the left
        eye_off = -0.5 * float(json.loads((d / "ods.json").read_text(encoding="utf-8")).get("ipd_m") or 0.0)
    except (OSError, ValueError):
        eye_off = 0.0
    gains = {"standard": pano_gain(old, eye, rpx, tk_old, fr, azimuth0_deg, far)}
    tex = disc_texture(old, eye, sky, rpx, tk_old, fr, table, azimuth0_deg, far, gains["standard"], rng, eye_off)
    del old
    cv2.imwrite(str(d / (stem + ".jpg")), tex, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    del tex
    skins: Dict[str, str] = {}
    try:
        from .color_products import SKIN_TAGS
    except Exception:                                            # noqa: BLE001
        SKIN_TAGS = {}
    for tag, key in SKIN_TAGS.items():
        fo, fp = d / f"{p}station_scape_terrain_{tag}.jpg", d / f"{p}{tag}_360_3DTD.jpg"
        if not (fo.is_file() and fp.is_file()):
            continue
        o, left = cv2.imread(str(fo), cv2.IMREAD_COLOR), _stacked_left(fp)
        if o is None or left is None or o.shape != (S, S, 3):
            continue
        gains[tag] = pano_gain(o, left, rpx, tk_old, fr, azimuth0_deg, far)
        cv2.imwrite(str(d / f"{stem}_{tag}.jpg"), disc_texture(o, left, sky, rpx, tk_old, fr, table, azimuth0_deg, far, gains[tag], rng, eye_off),
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        skins[key] = f"{stem}_{tag}.jpg"
        del o, left
    kd = np.degrees(table) - 90.0
    out_ppd = fr * rpx / np.degrees(table)
    rec = {"file": stem + ".jpg", "texture_px": int(S), "old_skyline_deg": round(float(np.degrees(tk_old)) - 90.0, 2),
           "skyline_deg": {"min": round(float(kd.min()), 2), "median": round(float(np.median(kd)), 2), "max": round(float(kd.max()), 2)},
           "raised_share": round(float(np.mean(table > tk_old + 1e-6)), 3),
           "texels_per_deg": {"min": round(float(out_ppd.min()), 1), "median": round(float(np.median(out_ppd)), 1),
                              "old": round(float(fr * rpx / np.degrees(tk_old)), 1)},
           "texels_per_deg_around_horizon": round(float(2 * np.pi * np.median(rho_of_theta(np.full(360, np.pi / 2), np.radians(np.arange(360)), rpx, table, fr)) / 360.0), 1),
           "terrain_fit_px": round(fit_px, 3), "skins": skins, "panorama_gain_bgr": {k: [round(float(x), 4) for x in g] for k, g in gains.items()}, "knee_table_deg": [round(float(x), 3) for x in kd[::4]],
           "colored_by": "below the old circle the terrain's disc (the frames); above it and in the sky the panorama",
           "eye_parallax_m": (eye_off if EYE_PARALLAX else 0.0),
           "seconds": round(time.time() - t0, 1)}
    # 1.0.9 (29 Nov): the shell's vertices take the picture of the direction they are COLORED by (sh["el"], sh["az"]) -
    # a back-layer vertex the far side's beyond its step - not of the direction they stand in: a back vertex stands
    # behind the near rock, and its own direction's texel is the rock (seen from the side: a second, stretched rock)
    return {"uv": disc_uv(_dirs(sh["el"], sh["az"]), S, rpx, fr, table), "terrain_uv": warp_uv(tuv, S, rpx, tk_old, fr, table), "record": rec,
            "knee_table": np.asarray(table, np.float64), "disc_params": np.array([S, rpx, fr], np.float64)}


def _dirs(el_deg: np.ndarray, az_deg: np.ndarray) -> np.ndarray:
    """Unit directions (x east, y up, z south) of elevations and azimuths in degrees."""
    e, a = np.radians(np.asarray(el_deg, float)), np.radians(np.asarray(az_deg, float))
    return np.stack([np.cos(e) * np.sin(a), np.sin(e), -np.cos(e) * np.cos(a)], axis=-1)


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
    on_disc = rec.get("texture_kind") == "disc"
    if on_disc != bool(ON_DISC and _terrain_texture_files(d, p)):
        return False
    pic = d / (f"{p}{DISC_SUFFIX}.jpg" if on_disc else f"{p}{PART}.jpg")
    return rec.get("made_from") == _made_from(d, p, dep, eye, on_disc) and (d / f"{p}{PART}.npz").is_file() and pic.is_file()


def _made_from(d: Path, p: str, dep: Path, eye: Path, on_disc: bool) -> list:
    fs = [dep, eye] + (list(_terrain_texture_files(d, p) or ())[:2] if on_disc else [])
    return [f"{f.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}" for f in fs]


def shell_from_m(d: Path, p: str) -> float:
    """1.1.0 (Christian, 1 Dec 2026: the fast pass over the hosted stations, whose terrain parts are not made again): the
    shell starts as far inside the station's OWN terrain part as FROM_M is inside station_mesh.RADIUS_M - 15 m at a
    terrain of 20 m (1.0.8 - 1.0.9 parts; 17 m then), 35 m at one of 40 m (1.1.0) - the terrain and the shell always overlap."""
    try:
        from . import station_mesh as SM
        r = float(json.loads((d / f"{p}station_scape_terrain.json").read_text(encoding="utf-8")).get("radius_m"))
        if r > 0:
            return max(5.0, r - (SM.RADIUS_M - FROM_M))
    except (OSError, ValueError, TypeError, ImportError):
        pass
    return FROM_M


SHELL_MIN_TRIANGLES = 80_000     # (= station_mesh.SHELL_MIN_TRIANGLES) 1.1.0: the shell's share is never less (a terrain part over its own share: the model goes over)


def shell_share(d: Path, p: str) -> Optional[int]:
    """1.1.0: the shell's share of the model's MODEL_TRIANGLES (700,000 for the land and the sky together) - what the
    station's OWN terrain part leaves (an older terrain part of the fast pass may hold more or fewer than 550,000),
    at least SHELL_MIN_TRIANGLES; None (the default share) without the terrain part."""
    try:
        from . import station_mesh as SM
        with np.load(d / f"{p}station_scape_terrain.npz") as z:
            n = int(len(z["F"]))
        return max(SHELL_MIN_TRIANGLES, int(SM.MODEL_TRIANGLES) - n)
    except (OSError, KeyError, ValueError, ImportError):
        return None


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
    eye = cv2.imread(str(eye_f), cv2.IMREAD_COLOR)
    if eye is None:
        raise RuntimeError(f"shell: {eye_f.name} could not be read")
    plan = None
    if ON_DISC:                                                  # 1.0.9: the disc's circle first - the fine rings go to it
        try:
            plan = disc_plan(d, p, rng, eye, float(azimuth0_deg))
        except Exception as e:                                   # noqa: BLE001 - the shell's own picture, as in 1.0.8
            log.warning("shell: %s - no plan for the terrain's disc (%s: %s) - its own picture", d.name, type(e).__name__, e)
    fine_to = None if plan is None else float(np.degrees(plan["table"].max())) - 90.0 + 0.25
    sh = build_shell_within(rng, azimuth0_deg, covered=covered, fine_to_deg=fine_to, far_m=far_field_m(d) if FAR_AS_PANORAMA else None,
                            from_m=shell_from_m(d, p), max_triangles=shell_share(d, p))
    sh["record"]["off_terrain"] = off or None
    sh["record"]["sky_side"] = {k: clean.get(k) for k in ("painted_deg2", "hanging_deg2", "floating_deg2")} if clean else None
    rng_clean = rng
    del rng
    stem = f"{p}{PART}"
    disc = None
    if plan is not None:                                         # 1.0.9: on the terrain's disc
        try:
            disc = write_disc(d, p, sh, rng_clean, eye, float(azimuth0_deg), plan)
        except Exception as e:                                   # noqa: BLE001 - the shell's own picture, as in 1.0.8
            log.warning("shell: %s - not on the terrain's disc (%s: %s) - its own picture", d.name, type(e).__name__, e)
            disc = None
    if disc is not None:
        del eye, rng_clean
        np.savez_compressed(d / (stem + ".npz"), V=sh["V"], F=sh["F"], uv=disc["uv"], layer=sh["layer"], terrain_uv=disc["terrain_uv"],
                            knee_table=disc["knee_table"], disc_params=disc["disc_params"])   # z110: for the holes' texture
        dr = disc["record"]
        rec = dict(sh["record"], kind="shell", texture_kind="disc", files=[stem + ".npz", dr["file"]], texture=dr,
                   texture_px=[dr["texture_px"], dr["texture_px"]], skins=dr["skins"], azimuth0_deg=float(azimuth0_deg),
                   made_from=_made_from(d, p, dep, eye_f, True),
                   colored_by="the terrain's disc, resampled: " + dr["colored_by"])
        try:
            from .color_products import SKIN_TAGS as _tags
        except Exception:                                        # noqa: BLE001
            _tags = {}
        for f in (d / (stem + ".jpg"), *[d / f"{stem}_{t}.jpg" for t in _tags]):
            try:                                                 # the 1.0.7 - 1.0.8 strip and its skins: not used now
                f.unlink()
            except OSError:
                pass
        (d / (stem + ".json")).write_text(json.dumps(rec, indent=1), encoding="utf-8")
        log.info("shell: %s - %d triangles (%d back-layer quads at %d step quads), on the terrain's disc: skyline circle %.1f to "
                 "%.1f deg (was %.1f), %.1f texels a degree outward (median; was %.1f), %d skins (%.1f s)", stem, rec["triangles"],
                 rec["back_quads"], rec["step_quads"], dr["skyline_deg"]["min"], dr["skyline_deg"]["max"], dr["old_skyline_deg"],
                 dr["texels_per_deg"]["median"], dr["texels_per_deg"]["old"], len(dr["skins"]), dr["seconds"])
        return rec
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
               made_from=_made_from(d, p, dep, eye_f, False), texture_kind="strip",
               colored_by="the panorama's left eye, by direction from the pivot")
    (d / (stem + ".json")).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log.info("shell: %s - %d triangles (%d back-layer quads at %d step quads), texture %d x %d, %d skins (%.1f s)", stem, rec["triangles"],
             rec["back_quads"], rec["step_quads"], tex.shape[1], tex.shape[0], len(skins), rec["seconds"])
    return rec


# z114 (Christian, 7 Dec 2026, 14:24: "on the normal text, white out values above the skyline"): the skyline of a station
# as the viewer needs it to draw the sky white in the normal (and distance) view of the full 3D model - the shell's sky
# part carries far-field or dome distances and its triangles' normals, which painted the sky in normal-map colors.  Per
# SKYLINE_STEP_DEG of azimuth from north (east positive), the elevation (deg) of the highest land: what is not sky in
# the panorama's center depth (no depth and above the panorama's own skyline - the hills beyond the far field have no
# depth - as write_disc decides it) and not the clean sky's smooth sky.  The highest of each bin, so no land is above
# its bin's value.  Kept in ``<prefix>_station_scape_skyline.json`` and made again when its inputs change.
SKYLINE_STEP_DEG = 0.5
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
    made_from = [f"{f.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}" for f in (dep, eye_f, sc) if f.is_file()]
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
    vals = [round(float(x), 2) for x in out]
    try:
        cache.write_text(json.dumps({"made_from": made_from, "step_deg": step_deg, "azimuth": "deg from north, east positive; "
                                     "bin k covers [k, k+1) x step_deg", "skyline_deg": vals}), encoding="utf-8")
    except OSError:
        pass
    return vals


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


# z110 (Christian, 7 Dec 2026: "black surfaces" - black jagged patches on and beside rocks in Full 3D at Van Zyl and Chal
# Rocks): open holes in the near terrain sheet (the cuts of the carving, the view patches and the wall guard leave
# boundary loops that are not sewn shut: Chal Rocks 81 loops inside the rim, up to 0.9 m across within 10 m of the mast).
# Through a hole the viewer shows its black background - there is nothing below the one sheet, and the shell begins at
# 35 m.  Each hole is closed here, where the viewer's file is put together: a fan from the hole's centroid over its
# rim, the new triangles textured from the disc in their own direction (the picture the pivot saw there).
CLOSE_HOLES = True
HOLE_MAX_RIM_M = 12.0           # a loop longer than this is not a hole (the outer rim, a large opening) and stays
HOLE_RIM_KEEP_M = 1.0           # nor one that reaches within this of the terrain's outer radius
HOLE_WELD_M = 1e-4              # vertices this close count as one when the rims are found
HOLE_MAX_SPAN_M = 1.5           # a rim that is not one simple loop (several loops touching at a corner, a T-junction's slit)
#                                 is closed too when it is this compact: Chal Rocks' largest visible hole is such a rim


def close_holes(V: np.ndarray, F: np.ndarray, uv: np.ndarray, uv_of, max_rim_m: float = HOLE_MAX_RIM_M,
                rim_keep_m: float = HOLE_RIM_KEEP_M, weld_m: float = HOLE_WELD_M) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """z110: the terrain sheet's holes closed.  The rims are the edges of one triangle only, found with the vertices
    welded (a cell's triangle has its own copies of its corners); each rim that is one simple loop, no longer than
    ``max_rim_m`` and not near the outer radius (or not simple but within ``HOLE_MAX_SPAN_M``), gets a fan of triangles
    from its centroid, on new vertices whose
    texture coordinates are ``uv_of`` (positions -> uv on the disc).  -> (V, F, uv, record)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    V = np.asarray(V)
    F = np.asarray(F, np.int64)
    q = np.round(np.asarray(V, float) / weld_m).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    Fw = inv[F]
    Vw = np.asarray(V, float)[first]
    E = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]])
    Es = np.sort(E, axis=1)
    key = Es[:, 0] * (len(Vw) + 1) + Es[:, 1]
    u, cnt = np.unique(key, return_counts=True)
    one = np.isin(key, u[cnt == 1])
    B = E[one]                                                   # directed as in their triangle
    rec: Dict[str, Any] = {"rim_edges": int(len(B)), "loops": 0, "closed": 0, "triangles_added": 0, "m2": 0.0,
                           "left_open": {"long": 0, "not_simple": 0, "at_the_rim": 0}}
    if not len(B):
        return V, F, uv, rec
    n = len(Vw)
    g = coo_matrix((np.ones(len(B)), (B[:, 0], B[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    comp = lab[B[:, 0]]
    outer = float(np.hypot(Vw[:, 0], Vw[:, 2]).max())
    newV, newUV, newF = [], [], []
    base = len(V)
    for ci in np.unique(comp):
        e = B[comp == ci]
        rec["loops"] += 1
        vv, deg = np.unique(e.ravel(), return_counts=True)
        P = Vw[vv]
        if np.hypot(P[:, 0], P[:, 2]).max() > outer - rim_keep_m:
            rec["left_open"]["at_the_rim"] += 1
            continue
        if np.any(deg != 2) and float(np.linalg.norm(P.max(axis=0) - P.min(axis=0))) > HOLE_MAX_SPAN_M:
            rec["left_open"]["not_simple"] += 1
            continue
        rec["not_simple_closed"] = rec.get("not_simple_closed", 0) + int(np.any(deg != 2))
        length = float(np.linalg.norm(Vw[e[:, 0]] - Vw[e[:, 1]], axis=1).sum())
        span = float(np.linalg.norm(P.max(axis=0) - P.min(axis=0)))
        if length > max_rim_m and span > HOLE_MAX_SPAN_M:        # a jagged slit (Van Zyl at 1.6 m: 15 m of rim, 0.7 m
            #                                                      across) is a hole by its span
            rec["left_open"]["long"] += 1
            continue
        c = Vw[vv].mean(axis=0)
        loc = {int(v): i for i, v in enumerate(vv)}
        k0 = base + sum(len(x) for x in newV)
        pts = np.vstack([Vw[vv], c[None]])
        newV.append(pts)
        newUV.append(np.asarray(uv_of(pts), np.float32))
        ic = k0 + len(vv)
        for a, b in e:                                           # opposite to the rim's own direction: the same side up
            newF.append((k0 + loc[int(b)], k0 + loc[int(a)], ic))
            rec["m2"] += 0.5 * float(np.linalg.norm(np.cross(Vw[a] - c, Vw[b] - c)))
        rec["closed"] += 1
    if newF:
        V = np.concatenate([V, np.concatenate(newV).astype(V.dtype)])
        uv = np.concatenate([np.asarray(uv), np.concatenate(newUV).astype(np.asarray(uv).dtype)])
        F = np.concatenate([F, np.asarray(newF, F.dtype)])
        rec["triangles_added"] = len(newF)
    rec["m2"] = round(rec["m2"], 3)
    return V, F, uv, rec


# 1.0.9 (Christian, 30 Nov 2026: "by default, render the full-3d model without the shell"): the full 3D file holds the
# terrain and the rover; the shell is still made (its files beside the model, for the check and for later) but left out.
# 1.1.0 (Christian, 1 Dec 2026: "show the full full-3d mesh and horizon by default so that you don't need to load an
# extra texture"): the shell is in the model again, on the terrain's disc (one picture, :data:`DISC_SUFFIX`) - the page
# draws no panorama behind it.  The model checks of the seven 1.1.0 stations put the shell 0.47-1.11 levels off the
# panorama (limit 4), no piece wrong
SHELL_IN_MODEL = True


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
    try:
        srec = json.loads(sp[2].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        srec = {}
    on_disc = srec.get("texture_kind") == "disc" and (d / f"{stem}{DISC_SUFFIX}.jpg").is_file()
    if not SHELL_IN_MODEL:                                       # 1.0.9: the terrain with its own texture, no shell
        rp = SM._part_files(Path(rover_folder) if rover_folder else d / "with_rover", "rover")
        with np.load(tp[0]) as z:
            tV, tF, tuv = z["V"], z["F"], z["uv"]
        parts = [("terrain", tV, tF, tuv, tp[1].read_bytes())]
        recs: Dict[str, Any] = {}
        try:
            recs["terrain"] = json.loads(tp[2].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            recs["terrain"] = {}
        if rp is not None:
            with np.load(rp[0]) as z:
                parts.append(("rover", z["V"], z["F"], z["uv"], SM.glb_texture(rp[1], "rover")))
            try:
                recs["rover"] = json.loads(rp[2].read_text(encoding="utf-8"))
            except (OSError, ValueError):
                recs["rover"] = {}
        t = recs["terrain"]
        extras = {"station_scape": {"frame": "meters about the pivot: x east, y up, z south", "parts": [p[0] for p in parts],
                                    "shell": None, "fade_m": t.get("fade_m") or list(SM.FADE_M),
                                    "view_radius_m": (recs.get("rover") or {}).get("view_radius_m", SM.VIEW_RADIUS_M)}}
        glb = Path(out) if out else d / (stem + SM.SCAPE_SUFFIX)
        glb.write_bytes(SM.glb_bytes(parts, extras))
        from .obj import write_beside as _obj              # 1.1.3: the full 3D model in OBJ form too (not published)
        _obj(glb)
        rec = {"file": glb.name, "bytes": glb.stat().st_size, "parts": recs, "triangles": int(sum(len(p[2]) for p in parts)),
               "shell": None, "texture_kind": "terrain"}
        glb.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        log.info("shell: %s - %s (no shell), %d triangles, %.1f MB", glb.name, " + ".join(p[0] for p in parts), rec["triangles"], rec["bytes"] / 1e6)
        return rec
    if on_disc:                                                  # 1.0.9: the shell on the terrain's disc
        sp = (sp[0], d / f"{stem}{DISC_SUFFIX}.jpg", sp[2])
    if not all(f.is_file() for f in sp):
        return SM.assemble_scape(folder, rover_folder, out)
    rp = SM._part_files(Path(rover_folder) if rover_folder else d / "with_rover", "rover")
    recs: Dict[str, Any] = {}
    with np.load(tp[0]) as z:
        tV, tF, tuv = z["V"], z["F"], z["uv"]
    holes_rec = None
    with np.load(sp[0]) as zs:
        if on_disc and "terrain_uv" in zs.files and len(zs["terrain_uv"]) == len(tV):
            tuv_d = zs["terrain_uv"]
            # z110: the near terrain's holes closed first; the sky side's skins are then left out as before (a hole a
            # dropped skin leaves is the sky's, and the fill over it is dropped with it)
            if CLOSE_HOLES and "knee_table" in zs.files and "disc_params" in zs.files:
                S_, rpx_, fr_ = (float(x) for x in zs["disc_params"])
                table_ = zs["knee_table"]
                try:
                    tV, tF, tuv_d, holes_rec = close_holes(tV, tF, tuv_d, lambda X: disc_uv(X, int(S_), rpx_, fr_, table_))
                except Exception as e:                           # noqa: BLE001 - the terrain as it was made
                    log.warning("shell: the terrain's holes were not closed (%s: %s)", type(e).__name__, e)
            tF, dropped = terrain_faces(d, stem, tV, tF)
            parts = [("terrain", tV, tF, tuv_d, sp[1].read_bytes()), ("horizon", zs["V"], zs["F"], zs["uv"], "terrain")]
        else:
            on_disc = False
            tF, dropped = terrain_faces(d, stem, tV, tF)
            parts = [("terrain", tV, tF, tuv, tp[1].read_bytes()),
                     ("horizon", zs["V"], zs["F"], zs["uv"], (d / f"{stem}{PART}.jpg").read_bytes())]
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
                                "shell": {"version": recs["shell"].get("version"),
                                          "texture": "the terrain's disc (one texture)" if on_disc else "its own: the panorama's left eye"},
                                "fade_m": t.get("fade_m") or list(SM.FADE_M), "dome_m": recs["shell"].get("dome_m", DOME_M),
                                "view_radius_m": (recs.get("rover") or {}).get("view_radius_m", SM.VIEW_RADIUS_M)}}
    glb.write_bytes(SM.glb_bytes(parts, extras))
    from .obj import write_beside as _obj              # 1.1.3: the full 3D model in OBJ form too (not published)
    _obj(glb)
    rec = {"file": glb.name, "bytes": glb.stat().st_size, "parts": recs, "triangles": int(sum(len(p[2]) for p in parts)),
           "fade_m": extras["station_scape"]["fade_m"], "dome_m": extras["station_scape"]["dome_m"]}
    rec["terrain_triangles_in_the_sky_left_out"] = dropped
    rec["terrain_holes"] = holes_rec
    rec["one_texture"] = bool(on_disc)
    # 1.1.0: the land and sky together (the near terrain and the shell) against the model's limit
    rec["land_sky_triangles"] = int(sum(len(q[2]) for q in parts if q[0] in ("terrain", "horizon")))
    rec["model_triangles_limit"] = int(SM.MODEL_TRIANGLES)
    if rec["land_sky_triangles"] > SM.MODEL_TRIANGLES:
        log.warning("shell: %s - the terrain and the shell hold %d triangles, over the model's %d", glb.name,
                    rec["land_sky_triangles"], SM.MODEL_TRIANGLES)
    glb.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log.info("shell: %s - %s, %d triangles, %.1f MB", glb.name, " + ".join(p[0] for p in parts), rec["triangles"], rec["bytes"] / 1e6)
    return rec
