"""z99 (6 Dec 2026; Christian, 13:47: "run some tests to disentangle rsm pointing error from the camera model accuracy
if predicting where a fiducial or a vf is in a [Navcam] image.  If the rsm pointing error is large then the fiducials
should adjust the point[ing] for both the label and this model['s] options"; 14:07: "Systematic errors in fiducial
measurements have a cause somewhere in the calibration trace.  Please find it and study how to fix it"; 14:25: "Build a
test and put in the rpv run after the pda test").

The first look (T6, 157 pairs) found the label pose rotated from the deck by a constant -82 / +99 / -26 mdeg (pitch,
yaw, roll in camera axes), the same in both eyes, flat in temperature.  This test tells where in the chain it sits.

Per Navcam image of pf3 test 6 (deck_pairs.csv / deck_detections.csv), with its PDS label (RSM resolver azimuth and
elevation, the label CAHVOR(E)):

  w_label  the image's pose resected on the deck targets minus its label pose: a rotation, camera axes (mdeg)
  w_model  the same minus the RPP model's pose (the deck_joint mast chain at the label's resolver angles and the
           frame's temperature: zcam_mast_head.chain_pose)

Each is fitted with nested models of where the error enters the chain R = Q_eye Ry(el)^T Rz(az)^T W
(chain_pose's form), linearized, every term in camera axes:

  none         nothing (the raw scatter)
  eye          a constant per eye in camera axes (each camera's mounting / its CAHVOR pointing)
  head         one constant in the head frame for both eyes (the camera bar on the head)
  head+eye     both
  joints       head+eye and zero offsets of the elevation joint (about the head's y) and the azimuth joint (about the
               mast's z): RSM zero errors
  frame        head+eye and a constant rotation in ROVER_NAV_FRAME (the deck survey's frame, or the mast's tilt W)
  all          head+eye, joints, frame (x, y; its z is the azimuth zero)
  all+droop    all, and an elevation term proportional to cos(el) (mast or head sag) and a temperature slope per eye

Each model is judged by cross-validation over sols (each sol's images predicted from a fit to the others) - the
rotation left (mdeg) and, the test's real measure, the targets' pixel residual through the label camera with the
label pose corrected by the model (full-resolution px; every passing detection of test 6).  The resection's own
residual (resect_rms) is the floor no pointing model can go below.

Writes (out, default <pf3>/tests/T6/pointing_split): pointing_split.json, pointing_split.md, pointing_per_image.csv,
pointing_corrections.json (the winning model's terms for the label and for the RPP model - proposals only; promotion is
Christian's), pointing_vs_az_el.png, pointing_px_by_model.png.

    python scripts/dev/pf3/pointing_split.py D:\\rover_blocks_f3\\camera_analysis\\pf3 [--root D:\\rover_blocks_f3]
        [--chain <eod_report.json | deck_joint_mast_model*.json>] [--out DIR]
        [--after-task deck_promptda_large_2 --special D:\\rover_blocks_f3\\single_sites\\special_tasks.json
         --status D:\\rover_blocks\\_transfer\\deck_promptda_status.txt --max-wait-h 8]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MDEG = np.radians(1e-3)
MODELS = ["none", "eye", "head", "head+eye", "joints", "frame", "all", "all+droop"]


# ------------------------------------------------------------------------------------------------ rotations
def rv_to_R(w: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(w, float)).as_matrix()


def R_to_rv(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(np.asarray(R, float)).as_rotvec()


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# ------------------------------------------------------------------------------------------------ the design
def axes_in_camera(chain: Dict[str, Any], eye: str, az: float, el: float, R_cam_rnav: np.ndarray) -> Dict[str, np.ndarray]:
    """The chain's axes in this image's camera axes (columns): the head frame (3), the elevation axis (head y), the
    azimuth axis (mast z) and ROVER_NAV_FRAME (3).  Linearized chain_pose: a small rotation d about axis a of a frame
    reached by R_cam_frame shows in camera axes as R_cam_frame @ a d."""
    p = chain["params"]
    Q = rv_to_R(p[f"Q_{eye}_rotvec_rad"])                    # cam <- head
    head = Q
    el_axis = Q @ np.array([0.0, 1.0, 0.0])                  # Ry about the head's y
    az_axis = Q @ Ry(el).T @ np.array([0.0, 0.0, 1.0])       # Rz about the mast's z
    return {"head": head, "el": el_axis, "az": az_axis, "rnav": np.asarray(R_cam_rnav, float)}


def design(rows: List[Dict[str, Any]], model: str) -> Tuple[np.ndarray, List[str]]:
    """(3 n, k) design of ``model`` for ``rows`` (each with "eye", "ax", "el", "T") and the parameter names."""
    names: List[str] = []
    blocks = []
    n = len(rows)
    E = lambda: np.zeros((3 * n, 3))                         # noqa: E731
    if model == "none":
        return np.zeros((3 * n, 0)), names
    if model in ("eye", "head+eye", "joints", "frame", "all", "all+droop"):
        for eye in ("L", "R"):
            B = E()
            for i, r in enumerate(rows):
                if r["eye"] == eye:
                    B[3 * i:3 * i + 3] = np.eye(3)
            blocks.append(B)
            names += [f"eye_{eye}_{c}" for c in ("x", "y", "z")]
    if model in ("head", "head+eye", "joints", "frame", "all", "all+droop"):
        B = E()
        for i, r in enumerate(rows):
            B[3 * i:3 * i + 3] = r["ax"]["head"]
        blocks.append(B)
        names += ["head_x", "head_y", "head_z"]
    if model in ("joints", "all", "all+droop"):
        B = np.zeros((3 * n, 2))
        for i, r in enumerate(rows):
            B[3 * i:3 * i + 3, 0] = r["ax"]["el"]
            B[3 * i:3 * i + 3, 1] = r["ax"]["az"]
        blocks.append(B)
        names += ["el_zero", "az_zero"]
    if model in ("frame", "all", "all+droop"):
        cols = 3 if model == "frame" else 2                  # with the azimuth zero, the frame's z is the same term
        B = np.zeros((3 * n, cols))
        for i, r in enumerate(rows):
            B[3 * i:3 * i + 3] = r["ax"]["rnav"][:, :cols]
        blocks.append(B)
        names += ["rnav_x", "rnav_y", "rnav_z"][:cols]
    if model == "all+droop":
        B = np.zeros((3 * n, 3))
        for i, r in enumerate(rows):
            B[3 * i:3 * i + 3, 0] = r["ax"]["el"] * np.cos(r["el"])
            if r["T"] is not None and np.isfinite(r["T"]):
                B[3 * i:3 * i + 3, 1 if r["eye"] == "L" else 2] = r["ax"]["el"] * (r["T"] + 20.0)
        blocks.append(B)
        names += ["el_cos_el", "el_per_C_L", "el_per_C_R"]
    # the head and the eyes overlap (head = mean of the eyes): head+eye keeps the head, the eyes' difference
    D = np.hstack(blocks)
    return D, names


def fit(rows, y, model, huber_mdeg=60.0):
    """Robust (Huber, IRLS) least squares of the stacked rotations ``y`` (3 n, mdeg) -> (params, names, residual)."""
    D, names = design(rows, model)
    if D.shape[1] == 0:
        return np.zeros(0), names, y.copy()
    w = np.ones(len(y))
    p = np.zeros(D.shape[1])
    for _ in range(20):
        sw = np.sqrt(w)
        p, *_ = np.linalg.lstsq(D * sw[:, None], y * sw, rcond=None)   # min-norm: the head/eye overlap stays harmless
        r = y - D @ p
        w = np.where(np.abs(r) <= huber_mdeg, 1.0, huber_mdeg / np.maximum(np.abs(r), 1e-9))
    return p, names, y - D @ p


def cross_validate(rows, y, model, groups):
    """Each group's residual from a fit to the others (3 n, mdeg)."""
    out = np.full(len(y), np.nan)
    D_all, _ = design(rows, model)
    for g in np.unique(groups):
        te = np.repeat(groups == g, 3)
        tr_rows = [r for r, k in zip(rows, groups) if k != g]
        if len(tr_rows) < 10:
            continue
        p, _, _ = fit(tr_rows, y[~te], model)
        out[te] = y[te] - (D_all[te] @ p if len(p) else 0.0)
    return out


def robust_sd(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


# ------------------------------------------------------------------------------------------------ pixels
def label_projector(cm: Dict[str, Any], scale: float):
    """f(X (n, 3) RNAV, w (3,) mdeg camera axes) -> full-resolution px through the label CAHVOR(E), its pose turned by
    w (R_new = exp(w) R0).  R_new (X - C) = R0 [R0^T exp(w) R0] (X - C): the points are turned instead."""
    from rpp.cmod import CameraModel
    from rpp_studies.calibration.fiducials import label_pose, native_to_full
    m = CameraModel.from_label(cm, width=cm.get("width"), height=cm.get("height"))
    R0, t0 = label_pose(cm)
    C = -R0.T @ t0

    def f(X, w, shift_mm=None):
        R = rv_to_R(np.asarray(w, float) * MDEG) @ R0
        Cn = C if shift_mm is None else C + R0.T @ (np.asarray(shift_mm, float) * 1e-3)
        Xp = C + ((np.asarray(X, float) - Cn) @ R.T) @ R0         # the new camera's view, through the label model at (C, R0)
        return np.asarray([native_to_full(uv, scale) for uv in m.project(Xp)], float)
    return f


def model_projector(chain, eye, az, el, T, sol, cmods):
    """The RPP model's prediction: the promoted Navcam law at (T, sol) with the deck_joint chain's pose at the label's
    resolver angles, its pose turned by w (mdeg, camera axes)."""
    from rpp.calib.constrain import camera_at
    from rpp.calib.models import load_camera
    from rpp_studies.calibration.fiducials import Projector
    from rpp_studies.calibration.zcam_mast_head import chain_pose
    name, par, _ = camera_at(load_camera("N", eye, cmods), T, sol)
    proj = Projector(name, par)
    R, C = chain_pose(chain, eye, az, el, T)

    def f(X, w, shift_mm=None):
        Rn = rv_to_R(np.asarray(w, float) * MDEG) @ R
        Cn = C if shift_mm is None else C + R.T @ (np.asarray(shift_mm, float) * 1e-3)
        return np.asarray(proj((np.asarray(X, float) - Cn) @ Rn.T), float)
    return f, R


def fit_rotation(f, X, obs) -> Tuple[np.ndarray, float, float]:
    """The rotation (mdeg, camera axes) that best fits ``obs`` through ``f``: (w, rms before, rms after) in px."""
    from scipy.optimize import least_squares
    r0 = (f(X, np.zeros(3)) - obs).ravel()
    sol = least_squares(lambda w: (f(X, w) - obs).ravel(), np.zeros(3), x_scale=50.0, loss="soft_l1", f_scale=2.0)
    r1 = (f(X, sol.x) - obs).ravel()
    rms = lambda r: float(np.sqrt(np.nanmean(r.reshape(-1, 2) ** 2) * 2))     # noqa: E731
    return sol.x, rms(r0), rms(r1)


def fit_pose(f, X, obs) -> Tuple[np.ndarray, float]:
    """z100: rotation (mdeg) and camera shift (mm), camera axes, through the same camera: (q (6,), rms px).  On the
    deck (1-2 m) a camera-position error of a few mm is not taken up by a rotation; this leaves the intrinsics."""
    from scipy.optimize import least_squares
    if len(X) < 4:
        return np.full(6, np.nan), float("nan")
    sol = least_squares(lambda q: (f(X, q[:3], q[3:]) - obs).ravel(), np.zeros(6), x_scale=[50, 50, 50, 1, 1, 1],
                        loss="soft_l1", f_scale=2.0)
    r = f(X, sol.x[:3], sol.x[3:]) - obs
    return sol.x, float(np.sqrt(np.nanmean((r ** 2).sum(1))))


def px_rms(f, X, obs, w) -> float:
    r = f(X, w) - obs
    return float(np.sqrt(np.nanmean((r ** 2).sum(1))))


# ------------------------------------------------------------------------------------------------ inputs
def find_chain(pf3: Path, chain: Optional[str]) -> Tuple[Dict[str, Any], str]:
    from rpp_studies.calibration.fiducials import chain_from_eod_report
    import re
    joints = sorted((f for f in glob.glob(str(pf3 / "D*" / "eod_report.json")) if re.fullmatch(r"D\d+", Path(f).parent.name)),
                    key=lambda f: int(Path(f).parent.name[1:]))        # the loop's last deck joint (D6), not its variants
    cands = [chain] if chain else (joints[-1:]
                                   or [str(Path(__file__).resolve().parents[3] / "src" / "rpp_studies" / "calibration" / "data"
                                            / "deck_joint_mast_model_DJ32_20261107.json")])
    f = Path(cands[0])
    d = json.loads(f.read_text(encoding="utf-8"))
    return (chain_from_eod_report(d) if "mast" in d and "params" not in d else d), str(f)


def load_scan(root: Path) -> Dict[str, Dict[str, Any]]:
    f = root / "camera_analysis" / "deck_pds_scan.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    out = {}
    for v in d.values():
        fr = v.get("frame") if isinstance(v, dict) else None
        if fr and fr.get("stem"):
            out[fr["stem"].upper()] = fr
    return out


def vec(s) -> Optional[np.ndarray]:
    try:
        v = np.asarray(json.loads(s), float)
        return v if v.shape == (3,) and np.all(np.isfinite(v)) else None
    except (TypeError, ValueError):
        return None


def wait_for(after_task: str, special: Path, status: Path, max_wait_h: float, log=print) -> str:
    """Wait until ``after_task`` (special_tasks.json) was started and the status file has an "exit" line after it."""
    t_end = time.time() + max_wait_h * 3600
    while time.time() < t_end:
        try:
            when = (json.loads(special.read_text(encoding="utf-8")).get(after_task) or {}).get("when")
        except (OSError, ValueError):
            when = None
        if when:
            t0 = dt.datetime.strptime(when, "%Y-%m-%d %H:%M:%S")
            try:
                for line in status.read_text(encoding="utf-8", errors="replace").splitlines():
                    if " exit " not in line:
                        continue
                    try:
                        ts = dt.datetime.strptime(" ".join(line.split()[1:3])[:19], "%m/%d/%Y %H:%M:%S")
                    except ValueError:
                        continue
                    if ts >= t0 - dt.timedelta(minutes=1):
                        return f"{after_task} finished: {line.strip()[:160]}"
            except OSError:
                pass
        time.sleep(300)
    return f"waited {max_wait_h} h for {after_task}; running anyway"


# ------------------------------------------------------------------------------------------------ the test
def run(pf3: Path, root: Path, chain_arg: Optional[str], out: Path, cmods: Optional[str] = None, log=print,
        t6: Optional[Path] = None) -> Dict[str, Any]:
    from rpp_studies.calibration.fiducials import RIGID, label_pose, survey_nav_m
    from rpp_studies.calibration.rover_frame.labels import read_state
    t6 = Path(t6) if t6 else pf3 / "tests" / "T6"          # z116: --t6 reads another test 6 folder (T6_lsq)
    out.mkdir(parents=True, exist_ok=True)
    pairs = list(csv.DictReader(open(t6 / "deck_pairs.csv", encoding="utf-8")))
    dets = list(csv.DictReader(open(t6 / "deck_detections.csv", encoding="utf-8")))
    scan = load_scan(root)
    chain, chain_file = find_chain(pf3, chain_arg)
    log(f"pointing split: {len(pairs)} pairs, {len(dets)} detections, {len(scan)} scanned frames; chain {chain_file}")
    cache_f = out / "label_states.json"
    cache = json.loads(cache_f.read_text(encoding="utf-8")) if cache_f.is_file() else {}
    rfl = root / "camera_analysis" / "rover_frame_labels.json"   # the rover-frame study's label states (RSM angles)
    if rfl.is_file():
        try:
            for k, v in json.loads(rfl.read_text(encoding="utf-8")).items():
                if isinstance(v, dict) and v.get("rsm") and k.upper() not in cache:
                    cache[k.upper()] = {"rsm": v["rsm"]}
        except ValueError:
            pass
    P = survey_nav_m(list(RIGID))
    by_img: Dict[str, List[Dict[str, Any]]] = {}
    for d in dets:
        if d["target"] in P:
            by_img.setdefault(d["image"].upper(), []).append(d)
    resect = {}
    for p in pairs:
        for eye in ("L", "R"):
            resect[(p.get(f"stem_{eye}") or "").upper()] = float(p.get(f"resect_rms_{eye}") or "nan")
    rows: List[Dict[str, Any]] = []
    skipped: Dict[str, int] = {}
    model_err = None

    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1
    for stem, ds in sorted(by_img.items()):
        fr = scan.get(stem)
        if fr is None:
            skip("not in the label scan")
            continue
        if len(ds) < 3:
            skip("fewer than 3 rigid targets")
            continue
        if stem not in cache:
            try:
                cache[stem] = {"rsm": read_state(fr["path"]).get("rsm")}
            except Exception as e:                           # noqa: BLE001
                cache[stem] = {"error": f"{type(e).__name__}: {e}"}
        rsm = (cache[stem] or {}).get("rsm") or {}
        az, el = rsm.get("az_resolver"), rsm.get("el_resolver")
        if az is None or el is None:
            skip("no RSM angles in the label")
            continue
        eye = fr["eye"]
        T = float(fr["T"]) if fr.get("T") is not None else float("nan")
        X = np.array([P[d["target"]] for d in ds])
        obs = np.array([[float(d["x_full"]), float(d["y_full"])] for d in ds])
        fl = label_projector(fr["cm"], fr["scale"])
        wl, l0, l1 = fit_rotation(fl, X, obs)
        ql, l6 = fit_pose(fl, X, obs)
        R0, _ = label_pose(fr["cm"])
        row = {"stem": stem, "eye": eye, "sol": int(fr["sol"]), "T": T, "az": float(az), "el": float(el), "n": len(ds),
               "w_label": wl, "px_label_raw": l0, "px_label_rot": l1, "px_label_six": l6, "shift_label_mm": ql[3:], "resect_rms": resect.get(stem, float("nan")),
               "X": X, "obs": obs, "f_label": fl, "ax": axes_in_camera(chain, eye, az, el, R0)}
        try:
            fm, _ = model_projector(chain, eye, az, el, T if np.isfinite(T) else None, fr["sol"], cmods)
            wm, m0, m1 = fit_rotation(fm, X, obs)
            qm, m6 = fit_pose(fm, X, obs)
            row.update(w_model=wm, px_model_raw=m0, px_model_rot=m1, px_model_six=m6, shift_model_mm=qm[3:], f_model=fm)
        except Exception as e:                               # noqa: BLE001 - the label half stands alone
            model_err = f"{type(e).__name__}: {e}"
        rows.append(row)
    cache_f.write_text(json.dumps(cache), encoding="utf-8")
    log(f"pointing split: {len(rows)} images used; skipped {skipped}" + (f"; model option failed: {model_err}" if model_err else ""))
    if len(rows) < 30:
        raise RuntimeError(f"only {len(rows)} images with 3+ targets, a scanned label and RSM angles")
    groups = np.array([r["sol"] for r in rows])
    med = lambda k: float(np.nanmedian([r.get(k, np.nan) for r in rows]))      # noqa: E731
    res: Dict[str, Any] = {"chain": chain_file, "images": len(rows), "sols": int(len(np.unique(groups))), "skipped": skipped,
                           "model_option_error": model_err,
                           "az_deg_range": [float(np.degrees(min(r["az"] for r in rows))), float(np.degrees(max(r["az"] for r in rows)))],
                           "el_deg_range": [float(np.degrees(min(r["el"] for r in rows))), float(np.degrees(max(r["el"] for r in rows)))],
                           "px_median": {"label_as_is": med("px_label_raw"), "label_rotation_fitted": med("px_label_rot"),
                                         "label_pose_fitted": med("px_label_six"),
                                         "model_as_is": med("px_model_raw"), "model_rotation_fitted": med("px_model_rot"),
                                         "model_pose_fitted": med("px_model_six"),
                                         "resection_floor": med("resect_rms")},
                           "options": {}}
    for opt in ("label", "model"):                              # z100: the camera-position part (mm, camera axes)
        sh = np.array([r[f"shift_{opt}_mm"] for r in rows if f"shift_{opt}_mm" in r and np.all(np.isfinite(r[f"shift_{opt}_mm"]))])
        if len(sh):
            res[f"{opt}_camera_shift_mm"] = {"median": np.median(sh, 0).round(2).tolist(),
                                             "robust_sd": (1.4826 * np.median(np.abs(sh - np.median(sh, 0)), 0)).round(2).tolist(), "n": len(sh)}
    for opt in ("label", "model"):                              # z100: the fitted rotation against temperature, per eye
        for eye in ("L", "R"):
            u = [r for r in rows if r["eye"] == eye and f"w_{opt}" in r and np.isfinite(r["T"])]
            if len(u) < 20:
                continue
            Tt = np.array([r["T"] for r in u]); W = np.array([r[f"w_{opt}"] for r in u]); A = np.c_[np.ones(len(Tt)), Tt]
            sl = []
            for k in range(3):
                y = W[:, k]; keep = np.abs(y - np.median(y)) < 4 * max(robust_sd(y), 1.0)
                c, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None); rr = y[keep] - A[keep] @ c
                sl.append([round(float(c[1]), 3), round(float(np.sqrt(np.linalg.inv(A[keep].T @ A[keep])[1, 1] * rr.var())), 3)])
            res.setdefault("rotation_per_C", {})[f"{opt}_N{eye}"] = {"x": sl[0], "y": sl[1], "z": sl[2], "T_range": [float(Tt.min()), float(Tt.max())]}
    px_by: Dict[str, Dict[str, List[float]]] = {}
    for opt in ("label", "model"):
        use = [r for r in rows if f"w_{opt}" in r]
        if len(use) < 30:
            continue
        y = np.concatenate([r[f"w_{opt}"] for r in use])
        g = np.array([r["sol"] for r in use])
        o: Dict[str, Any] = {"images": len(use), "mean_mdeg": np.mean(y.reshape(-1, 3), 0).round(1).tolist(),
                             "median_mdeg": np.median(y.reshape(-1, 3), 0).round(1).tolist(), "models": {}}
        px_by[opt] = {}
        for mname in MODELS:
            pr, names, r_in = fit(use, y, mname)
            r_cv = cross_validate(use, y, mname, g)
            pred = y - r_cv                                  # each image's rotation as the model predicts it (cv)
            pxs = [px_rms(r[f"f_{opt}"], r["X"], r["obs"], pred[3 * i:3 * i + 3]) for i, r in enumerate(use)
                   if np.all(np.isfinite(pred[3 * i:3 * i + 3]))]
            px_by[opt][mname] = pxs
            o["models"][mname] = {"params": dict(zip(names, np.round(pr, 2).tolist())),
                                  "rot_robust_sd_mdeg_in": robust_sd(r_in), "rot_robust_sd_mdeg_cv": robust_sd(r_cv),
                                  "rot_rms_mdeg_cv": float(np.sqrt(np.nanmean(r_cv ** 2))),
                                  "px_median_cv": float(np.median(pxs)) if pxs else None}
        res["options"][opt] = o
    rec_rows = []
    for r in rows:
        rec = {k: r[k] for k in ("stem", "eye", "sol", "T", "n", "px_label_raw", "px_label_rot", "px_label_six", "resect_rms")}
        rec.update(az_deg=float(np.degrees(r["az"])), el_deg=float(np.degrees(r["el"])))
        for opt in ("label", "model"):
            if f"w_{opt}" in r:
                rec.update({f"w_{opt}_{c}": float(v) for c, v in zip("xyz", r[f"w_{opt}"])})
                rec[f"px_{opt}_raw"], rec[f"px_{opt}_rot"] = r[f"px_{opt}_raw"], r[f"px_{opt}_rot"]
                rec[f"px_{opt}_six"] = r.get(f"px_{opt}_six")
                rec.update({f"shift_{opt}_{c}_mm": float(v) for c, v in zip("xyz", r.get(f"shift_{opt}_mm", [np.nan] * 3))})
        rec_rows.append(rec)
    lab = res["options"]["label"]["models"]
    best = min(MODELS[1:], key=lambda m: lab[m]["px_median_cv"] if lab[m]["px_median_cv"] is not None else 1e9)
    res["verdict"] = {"best_cv": best, "reading": _reading(res, best)}
    corr = {"note": "proposals from pointing_split.py; nothing reads this file - promotion is Christian's",
            "model": best, "label": lab[best]["params"], "chain": chain_file,
            "rpp_model": (res["options"].get("model") or {}).get("models", {}).get(best, {}).get("params")}
    (out / "pointing_corrections.json").write_text(json.dumps(corr, indent=1), encoding="utf-8")
    with open(out / "pointing_per_image.csv", "w", newline="", encoding="utf-8") as fh:
        keys = sorted({k for r in rec_rows for k in r}, key=lambda k: (k not in ("stem", "eye", "sol"), k))
        wtr = csv.DictWriter(fh, fieldnames=keys)
        wtr.writeheader()
        wtr.writerows(rec_rows)
    (out / "pointing_split.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    _report(res, out)
    try:
        _figures(rows, px_by, res, out)
    except Exception as e:                                   # noqa: BLE001
        log(f"figures failed: {type(e).__name__}: {e}")
    return res


def _reading(res, best) -> str:
    px = res["px_median"]
    lab = res["options"]["label"]["models"]
    s = [f"Targets through the label camera: {px['label_as_is']:.2f} px as labelled; {px['label_rotation_fitted']:.2f} px with each "
         f"image's own rotation fitted (pointing removed, the label's intrinsics kept); floor {px['resection_floor']:.2f} px "
         "(law camera, each image's own resection)."]
    pt = np.sqrt(max(px["label_as_is"] ** 2 - px["label_rotation_fitted"] ** 2, 0.0))
    cm = np.sqrt(max(px["label_rotation_fitted"] ** 2 - px["resection_floor"] ** 2, 0.0))
    s.append(f"In quadrature: rotation {pt:.2f} px; after the rotation {px['label_rotation_fitted']:.2f} px, of which the camera "
             f"position takes it to {px['label_pose_fitted']:.2f} px (label intrinsics) against the floor {px['resection_floor']:.2f} px.")
    s.append(f"A constant rotation per camera (cross-validated over sols) takes the label to {lab['eye']['px_median_cv']:.2f} px; "
             f"the best model ({best}) to {lab[best]['px_median_cv']:.2f} px.")
    gains = {m: lab["head+eye"]["px_median_cv"] - lab[m]["px_median_cv"] for m in ("joints", "frame", "all", "all+droop")}
    k = max(gains, key=gains.get)
    if gains[k] > 0.1 * lab["head+eye"]["px_median_cv"]:
        s.append(f"Pointing-dependent terms ({k}) take a further {gains[k]:.2f} px: the error changes with where the mast points - "
                 + {"joints": "RSM zero offsets", "frame": "a rotation of the deck survey's frame or the mast tilt",
                    "all": "joint zeros and a frame rotation", "all+droop": "sag with elevation or temperature"}[k] + ".")
    else:
        s.append("No pointing-dependent term (joint zeros, a frame rotation, droop) gains 10 % on the constant: the systematic "
                 "is fixed in the camera head.")
    if res["options"].get("model"):
        pm = res["px_median"]
        s.append(f"RPP model: {pm['model_as_is']:.2f} px as is, {pm['model_rotation_fitted']:.2f} px with each image's rotation fitted, "
                 f"{pm['model_pose_fitted']:.2f} px with its pose fitted (our intrinsics).")
    return " ".join(s)


def _report(res, out: Path) -> None:
    L = ["# Pointing split (pf3 test 6 deck images): label vs RPP model", "",
         f"{res['images']} images, {res['sols']} sols; RSM azimuth {res['az_deg_range'][0]:.0f} to {res['az_deg_range'][1]:.0f} deg, "
         f"elevation {res['el_deg_range'][0]:.0f} to {res['el_deg_range'][1]:.0f} deg; chain `{res['chain']}`.", "",
         f"**Reading.** {res['verdict']['reading']}", "",
         "Median target residual (full-res px): " + ", ".join(f"{k} {v:.2f}" for k, v in res["px_median"].items() if v == v), "",
         "| model | label: rotation left (robust sd, mdeg, cv) | label: px (median, cv) | RPP model: rotation left | RPP model: px |",
         "|---|---|---|---|---|"]
    mo = (res["options"].get("model") or {}).get("models", {})
    for m in MODELS:
        a = res["options"]["label"]["models"][m]
        b = mo.get(m) or {}
        f2 = lambda v: "" if v is None else f"{v:.2f}"                     # noqa: E731
        L.append(f"| {m} | {a['rot_robust_sd_mdeg_cv']:.1f} | {f2(a['px_median_cv'])} | {f2(b.get('rot_robust_sd_mdeg_cv'))} | {f2(b.get('px_median_cv'))} |")
    L += ["", "Mean / median fitted rotation, mdeg (camera x, y, z): label " + str(res["options"]["label"]["mean_mdeg"]) + " / "
          + str(res["options"]["label"]["median_mdeg"])]
    if res["options"].get("model"):
        L.append("RPP model " + str(res["options"]["model"]["mean_mdeg"]) + " / " + str(res["options"]["model"]["median_mdeg"]))
    for opt in ("label", "model"):
        if res.get(f"{opt}_camera_shift_mm"):
            L.append(f"{opt} camera shift from the 6-parameter fit (mm, camera x, y, z): median {res[f'{opt}_camera_shift_mm']['median']}, robust sd {res[f'{opt}_camera_shift_mm']['robust_sd']}")
    if res.get("rotation_per_C"):
        L.append("Fitted rotation per degC ([slope, se] mdeg/C): " + json.dumps(res["rotation_per_C"]))
    L += ["", "Skipped: " + json.dumps(res["skipped"]), "", "Parameters of each model: pointing_split.json; the best model's: pointing_corrections.json."]
    (out / "pointing_split.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def _figures(rows, px_by, res, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    az = np.degrees([r["az"] for r in rows])
    el = np.degrees([r["el"] for r in rows])
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.5), sharey=True, constrained_layout=True)
    for j, (nm, x) in enumerate((("RSM azimuth (deg)", az), ("RSM elevation (deg)", el))):
        for k, comp in enumerate(("x (pitch)", "y (yaw)", "z (roll)")):
            for eye, col in (("L", "#1f77b4"), ("R", "#d62728")):
                m = np.array([r["eye"] == eye for r in rows])
                ax[j, k].scatter(x[m], [r["w_label"][k] for r, mm in zip(rows, m) if mm], s=6, c=col, alpha=0.6, label=f"N{eye}")
            ax[j, k].axhline(0, c="0.5", lw=0.8)
            ax[j, k].set_xlabel(nm)
            if j == 0:
                ax[j, k].set_title(f"label pointing correction, camera {comp}")
    for j in range(2):
        ax[j, 0].set_ylabel("fitted rotation (mdeg)")
    ax[0, 0].legend(frameon=False)
    lo, hi = np.nanpercentile([r["w_label"] for r in rows], [1, 99])
    ax[0, 0].set_ylim(lo - 20, hi + 20)
    fig.savefig(out / "pointing_vs_az_el.png", dpi=150)
    plt.close(fig)
    opts = [o for o in ("label", "model") if o in px_by]
    fig, axs = plt.subplots(1, len(opts), figsize=(7 * len(opts), 3.8), constrained_layout=True, squeeze=False)
    for a, o in zip(axs[0], opts):
        ms = [m for m in MODELS if px_by[o].get(m)]
        a.boxplot([px_by[o][m] for m in ms], showfliers=False)
        a.set_xticks(range(1, len(ms) + 1), ms, rotation=30)
        a.axhline(res["px_median"]["resection_floor"], ls="--", c="0.4", label="resection floor (median)")
        a.axhline(res["px_median"][f"{o}_rotation_fitted"], ls=":", c="0.2", label="rotation fitted per image (median)")
        a.set_ylabel("target residual (full-res px)")
        a.set_title(f"{o}: pose corrected by each model (cross-validated over sols)")
        a.legend(frameon=False, fontsize=8)
    fig.savefig(out / "pointing_px_by_model.png", dpi=150)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pf3", help="the pf3 folder (D:\\rover_blocks_f3\\camera_analysis\\pf3)")
    ap.add_argument("--root", default=None, help="the root with camera_analysis/deck_pds_scan.json (default: pf3's grandparent)")
    ap.add_argument("--chain", default=None, help="eod_report.json or a deck_joint_mast_model json (default: newest pf3/D*/eod_report.json)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cmods", default=None, help="the Navcam law folder for the RPP model option (default: the promoted cameras)")
    ap.add_argument("--after-task", default=None)
    ap.add_argument("--special", default=r"D:\rover_blocks_f3\single_sites\special_tasks.json")
    ap.add_argument("--status", default=r"D:\rover_blocks\_transfer\deck_promptda_status.txt")
    ap.add_argument("--max-wait-h", type=float, default=8.0)
    ap.add_argument("--t6", default=None, help="the test 6 folder with deck_pairs.csv and deck_detections.csv (default pf3/tests/T6)")
    a = ap.parse_args(argv)
    pf3 = Path(a.pf3)
    root = Path(a.root) if a.root else pf3.parents[1]
    out = Path(a.out) if a.out else pf3 / "tests" / "T6" / "pointing_split"
    if a.after_task:
        print(wait_for(a.after_task, Path(a.special), Path(a.status), a.max_wait_h), flush=True)
    res = run(pf3, root, a.chain, out, cmods=a.cmods, t6=Path(a.t6) if a.t6 else None)
    print(res["verdict"]["reading"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
