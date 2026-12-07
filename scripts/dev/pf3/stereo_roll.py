"""
z108 (Christian, 7 Dec 2026: "for roll, have we done the distant tie points test to fix rig roll and its trend with 2d
correspondences that are far enough to have minimal parallax?  If this works for ncam, we should do it for zcam too and
possibly the hazcams"; 09:42: "Roll from stereo correspondences test").

The rig's rotation from the 2-D correspondences of simultaneous left/right frames alone.  Each correspondence's two rays
and the baseline lie in one plane (the epipolar constraint), whatever the point's range, so no 3-D point and no
far-point selection is needed: the angle of the right ray out of the plane spanned by the baseline and the turned left
ray is the residual.  A rotation about the baseline (the rig's pitch, ~x) moves every ray out of its plane alike; one
about the optical axis (roll, z) moves them in proportion to their column; one about y (yaw) only to second order (it
needs far points), so yaw is reported but is weak.

Per simultaneous pair of a finished block: the law cameras at (T, sol) turn the block's 2-D observations (full px) into
rays, the law rig at (sol, T) gives R and the baseline direction, and a small rotation d (mdeg, right-camera axes) on top
of the law's rotation is fitted (Gauss-Newton, Huber).  d is what the law misses at that pair; with the law's own
rotation added back it is the rig's rotation itself.  Trends of d against sol and temperature are compared with the
law's and the deck's.

Usage: python scripts/dev/pf3/stereo_roll.py --root D:\\rover_blocks_f3 [--instrument N] [--model cahv_ba] [--out DIR]
"""
from __future__ import annotations

import argparse
import glob
import json
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
MDEG = np.radians(1e-3)


def read_images_bin(path: Path) -> Dict[str, Dict[str, Any]]:
    """COLMAP images.bin (legacy layout) -> {stem: {"camera_id", "xy" (n, 2), "pid" (n,)}} (observations with 3-D ids)."""
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(4 + 7 * 8)
            cam = struct.unpack("<I", f.read(4))[0]
            name = bytearray()
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name += c
            m = struct.unpack("<Q", f.read(8))[0]
            a = np.frombuffer(f.read(24 * m), dtype=np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")]))
            k = a["id"] >= 0
            st = name.decode()
            st = st[:-4] if st.lower().endswith((".png", ".jpg", ".img")) else st
            out[st] = {"camera_id": cam, "xy": np.c_[a["x"][k], a["y"][k]], "pid": a["id"][k]}
    return out


def read_camera_widths(path: Path) -> Dict[int, Tuple[int, int]]:
    """COLMAP cameras.bin -> {camera_id: (width, height)}."""
    NP = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12, 11: 15}
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, model = struct.unpack("<Ii", f.read(8))
            w, h = struct.unpack("<QQ", f.read(16))
            f.read(8 * NP.get(model, 0))
            out[cid] = (int(w), int(h))
    return out


def _rot(w):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(w, float)).as_matrix()


def unproject(cam_model: str, params, uv: np.ndarray) -> np.ndarray:
    """Full-resolution px -> unit rays in the camera frame (law camera)."""
    import pycolmap
    c = pycolmap.Camera(model=cam_model, width=5120, height=3840, params=list(params))
    xy = np.asarray(c.cam_from_img(np.asarray(uv, float)), float).reshape(-1, 2)
    r = np.c_[xy, np.ones(len(xy))]
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def epipolar_residual(rL, rR, R, tdir) -> np.ndarray:
    """Angle (rad) of each right ray out of the plane of the baseline and the turned left ray."""
    a = rL @ R.T                                           # left rays in the right camera
    nrm = np.cross(np.broadcast_to(tdir, a.shape), a)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return np.arcsin(np.clip((rR * nrm).sum(1), -1, 1))


def fit_pair(rL, rR, R0, tdir, huber_urad=300.0, iters=6) -> Dict[str, Any]:
    """Small rotation d (mdeg, right-camera axes) with R = exp(d) R0 that puts the rays on their epipolar planes."""
    d = np.zeros(3)
    h = huber_urad * 1e-6
    for _ in range(iters):
        R = _rot(d * MDEG) @ R0
        e = epipolar_residual(rL, rR, R, tdir)
        J = np.zeros((len(e), 3))
        for k in range(3):
            dk = d.copy(); dk[k] += 1.0
            J[:, k] = epipolar_residual(rL, rR, _rot(dk * MDEG) @ R0, tdir) - e
        a = np.abs(e)
        w = np.where(a <= h, 1.0, h / np.maximum(a, 1e-12))
        N = (J * w[:, None]).T @ J
        try:
            step = np.linalg.solve(N, -(J * w[:, None]).T @ e)
        except np.linalg.LinAlgError:
            return {"ok": False}
        d = d + step
        if np.abs(step).max() < 1e-3:
            break
    R = _rot(d * MDEG) @ R0
    e = epipolar_residual(rL, rR, R, tdir)
    a = np.abs(e)
    w = np.where(a <= h, 1.0, h / np.maximum(a, 1e-12))
    s2 = float((w * e ** 2).sum() / max(w.sum() - 3, 1))
    try:
        sd = np.sqrt(np.diag(np.linalg.inv(N)) * s2)
    except np.linalg.LinAlgError:
        sd = np.full(3, np.nan)
    return {"ok": True, "d_mdeg": d, "sd_mdeg": sd, "rms_urad": float(np.sqrt(np.median(e ** 2)) * 1e6 * 1.4826 ** 0),
            "n": int(len(e)), "inlier": float((a <= 3 * h).mean())}


def block_pairs(folder: Path, model: str, instrument: str = "N", min_corr: int = 30, log=print) -> List[Dict[str, Any]]:
    from rpp.calib.constrain import camera_at, rig_at
    from rpp.calib.models import load_camera, load_rig
    proj = json.loads((folder / "colmap" / "project.json").read_text(encoding="utf-8"))
    info = {i["stem"]: i for i in proj["images"]}
    sp = folder / "colmap" / "sparse" / model
    ims = read_images_bin(sp / "images.bin")
    wh = read_camera_widths(sp / "cameras.bin")
    cams = {e: load_camera(instrument, e) for e in ("L", "R")}
    rig = load_rig(instrument)
    by: Dict[str, Dict[str, str]] = {}
    for st, i in info.items():
        if st in ims and st[:1] == instrument[:1] and st[1:2] in ("L", "R"):    # the camera group carries T bins
            by.setdefault(i["sclk_key"], {})[st[1]] = st
    rows = []
    for key, d in sorted(by.items()):
        if "L" not in d or "R" not in d:
            continue
        a, b = ims[d["L"]], ims[d["R"]]
        common, ia, ib = np.intersect1d(a["pid"], b["pid"], return_indices=True)
        if len(common) < min_corr:
            continue
        iL, iR = info[d["L"]], info[d["R"]]
        TL, TR = iL.get("camera_temperature_degC"), iR.get("camera_temperature_degC")
        if TL is None or TR is None:
            continue
        sol = iL["sol"]
        sL = 5120.0 / wh[a["camera_id"]][0]
        sR = 5120.0 / wh[b["camera_id"]][0]
        mL, pL, _ = camera_at(cams["L"], TL, sol)
        mR, pR, _ = camera_at(cams["R"], TR, sol)
        rL = unproject(mL, pL, a["xy"][ia] * sL)
        rR = unproject(mR, pR, b["xy"][ib] * sR)
        if rig is not None:
            R0, t0, _ = rig_at(rig, sol, 0.5 * (TL + TR))
            src = "law"
        else:                                                 # Hazcams: no rig file; the labels' CAHV pair (priors)
            RL, RR = np.asarray(iL["prior_R_w2c"], float), np.asarray(iR["prior_R_w2c"], float)
            CL, CR = np.asarray(iL["prior_C_label"] if iL.get("prior_C_label") else iL["prior_C"], float), \
                np.asarray(iR["prior_C_label"] if iR.get("prior_C_label") else iR["prior_C"], float)
            R0, t0, src = RR @ RL.T, RR @ (CL - CR), "label"
        if t0 is None:                                        # the law keeps no translation: the labels' baseline
            RL, RR = np.asarray(iL["prior_R_w2c"], float), np.asarray(iR["prior_R_w2c"], float)
            CL, CR = np.asarray(iL["prior_C"], float), np.asarray(iR["prior_C"], float)
            t0 = RR @ (CL - CR)
        tdir = np.asarray(t0, float) / np.linalg.norm(t0)
        f = fit_pair(rL, rR, np.asarray(R0, float), tdir)
        if not f["ok"]:
            continue
        rows.append({"block": folder.name, "pair": key, "station": iL.get("station"), "sol": sol, "T": 0.5 * (TL + TR),
                     "lmst": iL.get("lmst"), "n": f["n"], "inlier": f["inlier"], "rms_urad": f["rms_urad"],
                     "pitch_mdeg": f["d_mdeg"][0], "yaw_mdeg": f["d_mdeg"][1], "roll_mdeg": f["d_mdeg"][2],
                     "pitch_sd": f["sd_mdeg"][0], "yaw_sd": f["sd_mdeg"][1], "roll_sd": f["sd_mdeg"][2],
                     "width_L": wh[a["camera_id"]][0], "rig_source": src,
                     "col_sd_px": float(np.std(a["xy"][ia][:, 0] * sL)), "row_mean_px": float(np.mean(a["xy"][ia][:, 1] * sL))})
    log(f"  {folder.name}: {len(rows)} {instrument} pairs")
    return rows


def trends(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per angle: robust mean, scatter, and the slope against sol (per 1000 sol) and temperature, both together."""
    out = {}
    if len(rows) < 10:
        return out
    sol = np.array([r["sol"] for r in rows], float)
    T = np.array([r["T"] for r in rows], float)
    blk = np.array([r["block"] for r in rows])
    for a in ("pitch", "yaw", "roll"):
        y = np.array([r[f"{a}_mdeg"] for r in rows], float)
        med = np.median(y); mad = 1.4826 * np.median(np.abs(y - med))
        k = np.abs(y - med) < 4 * mad
        A = np.c_[np.ones(k.sum()), (sol[k] - 1000) / 1000.0, T[k] + 25.0]
        c, *_ = np.linalg.lstsq(A, y[k], rcond=None)
        r = y[k] - A @ c
        # uncertainty: bootstrap by block (pairs of one block share a station and a sol)
        rng = np.random.default_rng(0)
        ub = np.unique(blk[k]); bs = []
        for _ in range(500):
            pick = rng.choice(ub, len(ub))
            ii = np.concatenate([np.flatnonzero(blk[k] == u) for u in pick])
            if len(ii) > 5:
                cb, *_ = np.linalg.lstsq(A[ii], y[k][ii], rcond=None)
                bs.append(cb)
        se = np.std(np.array(bs), 0) if bs else np.full(3, np.nan)
        out[a] = {"n": int(k.sum()), "median_mdeg": float(med), "scatter_mdeg": float(mad),
                  "at_sol1000_T-25_mdeg": float(c[0]), "per_1000_sol": float(c[1]), "per_degC": float(c[2]),
                  "se": se.tolist(), "resid_sd_mdeg": float(np.std(r))}
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--instrument", default="N")
    ap.add_argument("--model", default="cahv_ba")
    ap.add_argument("--blocks", nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    out = a.out or a.root / "camera_analysis" / "pf3" / "tests" / f"stereo_roll_{a.instrument}"
    out.mkdir(parents=True, exist_ok=True)
    folders = [Path(f) for f in sorted(glob.glob(str(a.root / "mars2020_sol_*")))
               if (Path(f) / "colmap" / "sparse" / a.model / "images.bin").is_file()
               and (not a.blocks or Path(f).name in a.blocks)]
    rows: List[Dict[str, Any]] = []
    for f in folders:
        try:
            rows += block_pairs(f, a.model, a.instrument)
        except Exception as e:                                # noqa: BLE001
            print(f"  {f.name}: skipped ({type(e).__name__}: {e})")
    import csv
    if rows:
        with open(out / "stereo_roll_pairs.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    res = {"instrument": a.instrument, "model": a.model, "blocks": len({r["block"] for r in rows}), "pairs": len(rows),
           "trends": trends(rows)}
    (out / "stereo_roll.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
