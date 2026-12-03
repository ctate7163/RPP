"""The phase-angle correction measured on OVERLAPS: one ground point, seen in several frames of a station at different
phase angles (3 Dec 2026; Christian: "Experiment with a phase angle correction that is consistent and smooth across
the scene and clearly implemented").

Why overlaps: the brightness of one point in two frames differs by the photometric function only (its albedo, its
incidence - the same Sun - and its roughness cancel), so a model of f(g) is scored by how much it brings those
brightnesses together.  A within-mosaic fit (brightness against phase across a scene) lets albedo patterns leak in.

How (per station):

1. the ground points: the MVS depth maps of the station's frames (``stereo/depth_maps/<frame>.geometric.bin`` of the
   block's dense workspace), back-projected every other pixel and kept where at least two other frames' depth
   agrees within 1 % (what fusion would keep), 0.8-15 m from the mast axis;
2. per frame, the points it sees (its own MVS depth agrees within 1 %), sampled in the frame's linear 8-bit picture
   (``photometry_jpg/<frame>_rad.jpg``, 3 x 3 mean) at the frame's own camera model (the photometric cube's), kept
   where the cube says lit terrain (``shadow_all`` 1, ``surface`` 1) and the pixel is not near 0 or 255; the phase
   angle from the point, the frame's center and the cube's Sun;
3. ln brightness minus its mean over the frames that see the point (the point's albedo out); the camera families'
   gains (front Hazcam against Navcam) fitted alongside as a nuisance; models fitted on half the points (by point)
   and scored on the other half: the rms of what is left, per color.

Models scored: none; ``rpp.phase`` (the sol 1889 curve, strength 0.5 and 1, with an assumed direct share); the smooth
form ``rpp.phase.PHASE_MODEL_SMOOTH`` (A [O(g) - O(30)] + B [cos g - cos 30]); richer variants (a quadratic and a
cubic in cos g) to see what is left on the table.  Writes ``phase_pairs.json``.

Run (Christian's machine, a station of a block with its dense workspace):

    python -m rpp_studies.photometry.phase_pairs --station D:\\rover_blocks_f3\\single_sites\\Sol0477
        --dense D:\\rover_blocks_f3\\mars2020_sol_0460_rockytop_zcam\\colmap\\dense_block_FN --direct 0.34
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

H_HELD = 0.20
REF_DEG = 30.0
RANGE_M = (0.8, 15.0)
DEPTH_REL = 0.01


def read_colmap_array(path) -> np.ndarray:
    """A COLMAP dense map (``width&height&channels&`` then float32, x fastest)."""
    with open(path, "rb") as f:
        hdr, n = b"", 0
        while n < 3:
            c = f.read(1)
            hdr += c
            n += c == b"&"
        w, h, ch = (int(x) for x in hdr.decode().split("&")[:3])
        a = np.fromfile(f, np.float32)
    return a.reshape(h, w) if ch == 1 else a.reshape(ch, h, w)


def _opp(g):
    return 1.0 / (1.0 + np.tan(np.radians(np.clip(g, 0.0, 179.9)) / 2.0) / H_HELD)


def basis(g: np.ndarray, kmax: int = 1, opposition: bool = True) -> np.ndarray:
    cols = []
    if opposition:
        cols.append(_opp(g) - _opp(np.array(REF_DEG)))
    x = np.cos(np.radians(g)) - np.cos(np.radians(REF_DEG))
    for k in range(1, kmax + 1):
        cols.append(x ** k)
    return np.column_stack(cols)


def sample_station(station: Path, dense: Path, seed: int = 0, n_points: int = 400_000) -> Dict[str, np.ndarray]:
    import cv2
    import pycolmap
    from rpp.ibr.frame_views import camera_of, station_frame
    from rpp.ibr.photometry import load_photometry
    rec = pycolmap.Reconstruction(str(dense / "sparse"))
    by = {i.name: i for i in rec.images.values()}
    frames: List[Dict[str, Any]] = []
    for p in sorted(glob.glob(str(station / "photometry" / "*.npz"))):
        n = Path(p).stem
        dm = dense / "stereo" / "depth_maps" / f"{n}.png.geometric.bin"
        jpg = station / "photometry_jpg" / f"{n}_rad.jpg"
        if f"{n}.png" not in by or not dm.is_file() or not jpg.is_file():
            continue
        pm = load_photometry(p)
        meta = pm["meta"]
        im = by[f"{n}.png"]
        cw = im.cam_from_world()
        frames.append({"name": n, "pm": pm, "img": cv2.imread(str(jpg))[..., ::-1].astype(np.float32),
                       "cam": camera_of(meta["camera"]), "R": np.asarray(meta["R_cam_from_block"], float),
                       "C": np.asarray(meta["C_block"], float), "sun": np.asarray(meta["sun_block"], float),
                       "dR": np.asarray(cw.rotation.matrix(), float), "dt": np.asarray(cw.translation, float),
                       "dK": rec.cameras[im.camera_id].params[:4], "D": read_colmap_array(dm),
                       "family": "F" if n[:1] in "FR" else n[:1]})
    if len(frames) < 2:
        raise SystemExit("fewer than two frames with a photometric cube, a rad picture and an MVS depth map")

    def project(f, X):
        Xc = X @ f["dR"].T + f["dt"]
        z = Xc[:, 2]
        fx, fy, cx, cy = f["dK"]
        u = np.floor(Xc[:, 0] / np.maximum(z, 1e-6) * fx + cx).astype(int)
        v = np.floor(Xc[:, 1] / np.maximum(z, 1e-6) * fy + cy).astype(int)
        H, W = f["D"].shape
        ok = (z > 0.2) & (u >= 0) & (v >= 0) & (u < W) & (v < H)
        d = np.zeros(len(X), np.float32)
        d[ok] = f["D"][v[ok], u[ok]]
        return ok & (d > 0) & (np.abs(d - z) < DEPTH_REL * z)

    pts, cons = [], []
    for i, f in enumerate(frames):                              # 1. the ground points
        D = f["D"]
        H, W = D.shape
        yy, xx = np.mgrid[0:H:2, 0:W:2]
        z = D[yy, xx]
        ok = z > 0
        xx, yy, z = xx[ok], yy[ok], z[ok]
        fx, fy, cx, cy = f["dK"]
        Xc = np.stack([(xx + 0.5 - cx) / fx * z, (yy + 0.5 - cy) / fy * z, z], 1)
        X = (Xc - f["dt"]) @ f["dR"]
        cnt = np.zeros(len(X), np.int16)
        for j, g in enumerate(frames):
            if j != i:
                cnt += project(g, X).astype(np.int16)
        pts.append(X[cnt >= 2].astype(np.float32))
    P = np.concatenate(pts)
    fr = station_frame(station)
    piv, up = np.asarray(fr["pivot"], float), np.asarray(fr["up"], float)
    up /= np.linalg.norm(up)
    v = P - piv
    rh = np.linalg.norm(v - (v @ up)[:, None] * up, axis=1)
    P = P[(rh > RANGE_M[0]) & (rh < RANGE_M[1])]
    rng = np.random.default_rng(seed)
    P = P[rng.choice(len(P), min(n_points, len(P)), replace=False)]
    rows = []
    for j, f in enumerate(frames):                              # 2. the samples
        idx = np.flatnonzero(project(f, P))
        Xo = (P[idx] - f["C"]) @ f["R"].T
        uv = np.asarray(f["cam"].img_from_cam(Xo / Xo[:, 2:3]), float)
        Hh, Ww = f["img"].shape[:2]
        ok = np.all(np.isfinite(uv), 1) & (uv[:, 0] >= 2) & (uv[:, 1] >= 2) & (uv[:, 0] < Ww - 2) & (uv[:, 1] < Hh - 2)
        idx, uv = idx[ok], uv[ok]
        ix, iy = uv[:, 0].astype(int), uv[:, 1].astype(int)
        c = np.zeros((len(idx), 3), np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                c += f["img"][iy + dy, ix + dx]
        c /= 9.0
        sh, sf = f["pm"]["shadow_all"][iy, ix], f["pm"]["surface"][iy, ix]
        vd = f["C"] - P[idx]
        vd /= np.linalg.norm(vd, axis=1)[:, None]
        s = f["sun"] / np.linalg.norm(f["sun"])
        g = np.degrees(np.arccos(np.clip(vd @ s, -1, 1)))
        good = (sh == 1) & (sf == 1) & (c.max(1) < 245) & (c.min(1) > 3)
        rows.append(np.column_stack([idx[good], np.full(int(good.sum()), j), c[good], g[good],
                                     np.full(int(good.sum()), 1.0 if f["family"] == "F" else 0.0)]))
    A = np.concatenate(rows)
    return {"A": A, "names": np.array([f["name"] for f in frames])}


def fit(A: np.ndarray, direct: float) -> Dict[str, Any]:
    from rpp.phase import PHASE_MODEL, phase_function
    pid, fj, rgb, g, haz = A[:, 0].astype(int), A[:, 1].astype(int), A[:, 2:5], A[:, 5], A[:, 6]
    u, inv, cnt = np.unique(pid, return_inverse=True, return_counts=True)
    gmin = np.full(len(u), 999.0)
    gmax = np.zeros(len(u))
    np.minimum.at(gmin, inv, g)
    np.maximum.at(gmax, inv, g)
    keep = (cnt[inv] >= 2) & ((gmax - gmin)[inv] >= 3.0)
    pid, fj, rgb, g, haz = pid[keep], fj[keep], rgb[keep], g[keep], haz[keep]
    _, inv = np.unique(pid, return_inverse=True)
    npnt = int(inv.max()) + 1

    def demean(M):
        M = np.asarray(M, float).reshape(len(inv), -1)
        s = np.zeros((npnt, M.shape[1]))
        np.add.at(s, inv, M)
        return M - (s / np.bincount(inv, minlength=npnt)[:, None])[inv]

    Yd = demean(np.log(rgb))
    camd = demean(haz)
    hold = (np.arange(npnt) % 2 == 0)[inv]

    def rms(r):
        return float(np.sqrt(np.mean(r ** 2)))

    def score(Fln):
        out = []
        for c in range(3):
            y = Yd[:, c] - demean(Fln[:, c])[:, 0]
            b = np.linalg.lstsq(camd[~hold], y[~hold], rcond=None)[0]
            out.append(round(rms(y[hold] - camd[hold] @ b), 4))
        return out

    res: Dict[str, Any] = {"samples": int(len(g)), "points": npnt, "phase_deg": [round(float(x), 1) for x in np.percentile(g, [1, 50, 99])],
                           "direct_assumed": direct, "scores_rms_ln_held_out_RGB": {}}
    sc = res["scores_rms_ln_held_out_RGB"]
    sc["none"] = score(np.zeros((len(g), 3)))
    for st in (0.5, 1.0):
        sc[f"rpp.phase curve, strength {st}"] = score(np.column_stack([st * np.log(phase_function(g, PHASE_MODEL["B0"][c], direct))
                                                                        for c in range(3)]))
    fits = {}
    for name, kmax in (("smooth: opposition + cos g", 1), ("opposition + quadratic in cos g", 2), ("opposition + cubic in cos g", 3)):
        X = np.column_stack([demean(basis(g, kmax)), camd])
        coef = [np.linalg.lstsq(X[~hold], Yd[~hold, c], rcond=None)[0] for c in range(3)]
        sc[name] = score(np.column_stack([basis(g, kmax) @ coef[c][:-1] for c in range(3)]))
        fits[name] = coef
        res.setdefault("curves_green", {})[name] = {str(d): round(float(np.exp(basis(np.array([float(d)]), kmax) @ coef[1][:-1])[0]), 3)
                                                     for d in (3, 10, 30, 60, 90, 120, 150, 175)}
    c1 = fits["smooth: opposition + cos g"]
    res["smooth_fit"] = {"A_RGB": [round(float(b[0]), 4) for b in c1], "A0_RGB (A / direct)": [round(float(b[0]) / direct, 3) for b in c1],
                         "B_RGB": [round(float(b[1]), 4) for b in c1], "hazcam_ln_gain_RGB": [round(float(b[2]), 4) for b in c1],
                         "h": H_HELD, "ref_deg": REF_DEG}
    # each frame's mean offset against the other frames on the same points (green), before and after the smooth form
    Fm = demean(basis(g, 1) @ c1[1][:2])[:, 0]
    gain = c1[1][2] * camd[:, 0]
    res["frame_offsets_green_ln"] = {str(j): {"n": int((fj == j).sum()), "phase_median": round(float(np.median(g[fj == j])), 1),
                                              "before": round(float((Yd[fj == j, 1] - gain[fj == j]).mean()), 3),
                                              "after": round(float((Yd[fj == j, 1] - Fm[fj == j] - gain[fj == j]).mean()), 3)}
                                     for j in np.unique(fj)}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--station", required=True, type=Path)
    ap.add_argument("--dense", required=True, type=Path)
    ap.add_argument("--direct", type=float, default=0.34, help="the direct share of sunlight assumed for rpp.phase's curve and A0")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    s = sample_station(a.station, a.dense)
    res = fit(s["A"], a.direct)
    res["frames"] = [str(n) for n in s["names"]]
    out = a.out or a.station
    (Path(out) / "phase_pairs.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("samples", "points", "scores_rms_ln_held_out_RGB", "smooth_fit")}, indent=1))


if __name__ == "__main__":
    main()
