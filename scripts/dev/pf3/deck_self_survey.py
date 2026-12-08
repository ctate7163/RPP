"""
1.1.3 (Christian, 8 Dec 2026, 12:50: "use the sub-pixel fitting on the fiducial analysis. Double the location
uncertainty of AFT1 in the solutions. ... Use the vfs and other fiducials to judge how far off AFT1 and the other
markers could be").

The self-survey of the deck targets: how far each surveyed target is from where the images put it.

Data: pf3 test 6's Navcam deck detections (``--t6``; T6_lsq has the least-squares sub-pixel centers), every image with
at least ``--min-targets`` of the seven rigid targets (the six surveyed ones and TDF4).  Each image has its own free
pose (three angles, three camera-position terms) through the RPP Navcam law at its temperature and sol, so nothing of
the mast chain, the RSM angles or the stereo rig enters; the label model's pose only gives the start.  The target
positions are parameters, with the survey as a prior (``--sigma-mm``, 1 sigma per RNAV axis; ``--sigma-scale``
AFT1=2).  TDF4 has no survey and no prior.

Solutions:

  prior      every surveyed target at its prior: the adjusted positions and their shift from the survey
  free <T>   target T without its prior, the others the datum: where the images alone put T.  Its shift from the
             survey, with its sd, is how far off T's survey value could be
  shape      every target free but for a weak prior, then a 7-parameter similarity to the survey (independent
             monocular poses do not measure scale): what is left is the survey's shape error

Each solution: Gauss-Newton with the image poses eliminated (their 6 x 6 blocks), Huber weights on the detections,
formal sd scaled by the variance factor, and a delete-group jackknife over groups of sols on the linearized system.
Per target it also reports the detections' residuals after the fit, per eye: a target that is not a point on a
rigid surface (its apparent center moving with the viewing direction) shows as a large rms after its own position
is free, and as a different mean in NL and NR.  The same numbers are the filter for the vicarious fiducials.

What it cannot see: an error of the Navcam law that depends on the place in the frame.  The targets sit in the lower
half of the frame (17 % of detections in the top half), so such an error moves a target's solution and no jackknife
shows it.

Reads only.  Usage:
    python scripts/dev/pf3/deck_self_survey.py --pf3 D:\\rover_blocks_f3\\camera_analysis\\pf3 --root D:\\rover_blocks_f3
           --t6 D:\\rover_blocks_f3\\camera_analysis\\pf3\\tests\\T6_lsq --out <folder>
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))

SIGMA_MM = (0.15, 0.15, 0.30)          # the survey, 1 sigma per RNAV axis (Christian, 1 Dec 2026)
SIGMA_SCALE = {"AFT1": 10.0}           # AFT1: 1.5 / 1.5 / 3.0 mm (Christian, 8 Dec 2026: "AFT1 should get a sigma of 1.5 mm";
#                                        pf3 ran it at x2, which left it 3.2 of its sigmas off)
OBS_SIGMA_PX = 0.4                     # a detection, full-resolution px (the sub-pixel floor, 0.39 px)
HUBER_PX = 1.5                         # a detection further than this from the fit is down-weighted
WEAK_PRIOR_MM = 20.0                   # the shape solution's prior, and a vicarious fiducial's about its start
VF_SIGMA_PX = 1.0                      # a vicarious fiducial's patch match (mostly half-resolution frames), full px
# a vicarious fiducial is kept when the views agree on one point (the filter of 8 Dec: "filter the unreliable ones
# with complex 3d surfaces that change shape on viewing angle")
VF_MIN_OBS, VF_MIN_SOLS = 6, 3
VF_MAX_MEDIAN_PX = 1.5                 # the median distance of its detections from the fitted point
VF_MAX_EYE_PX, VF_EYE_Z = 0.5, 2.5     # the NL - NR difference of its mean residual: this size and this many se,
VF_EYE_HARD_PX = 1.0                   # ... or this size whatever its se
VF_MAX_SD_MM = 1.0                     # its position's sd (the larger of formal and jackknife), any axis: with 10 to 40
#                                        patch matches the axis along the view is known to 0.5-1 mm at best (a surveyed
#                                        target left free: 0.5-0.9 mm in z)
AFT1_TRIAL_SCALES = (2.0, 4.0)         # the prior solution again with AFT1's sigma at these factors (x2: pf3's)
STEP_ANGLE_MDEG, STEP_MM = 0.5, 0.01   # finite-difference steps: pose angles, camera shift and target coordinates
JK_GROUPS = 10


def _pointing_split():
    spec = importlib.util.spec_from_file_location("pointing_split", HERE.parent / "pointing_split.py")
    ps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ps)
    return ps


class Image:
    """One deck image: its projector f(X m, w mdeg, shift mm) -> px, its targets' indices and detections, its pose."""

    def __init__(self, stem: str, eye: str, sol: int, T: float, f: Callable, idx: Sequence[int], obs: np.ndarray,
                 sigma_px: Optional[Sequence[float]] = None):
        self.stem, self.eye, self.sol, self.T, self.f = stem, eye, int(sol), float(T), f
        self.idx = np.asarray(idx, int)
        self.obs = np.asarray(obs, float)
        self.sigma_px = np.full(len(self.idx), OBS_SIGMA_PX) if sigma_px is None else np.asarray(sigma_px, float)
        self.q = np.zeros(6)
        self.q0 = np.zeros(6)          # the start pose of every solution (start_poses)

    def residual(self, X_mm: np.ndarray, q: Optional[np.ndarray] = None) -> np.ndarray:
        q = self.q if q is None else q
        return self.f(X_mm[self.idx] * 1e-3, q[:3], q[3:]) - self.obs

    def linearize(self, X_mm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(r (2n,), Jq (2n, 6), JX (2n, 3) - d(residual of each target)/d(its own position, mm))."""
        r0 = self.residual(X_mm)
        n = len(self.idx)
        Jq = np.zeros((2 * n, 6))
        for k in range(6):
            h = STEP_ANGLE_MDEG if k < 3 else STEP_MM
            q = self.q.copy()
            q[k] += h
            Jq[:, k] = ((self.residual(X_mm, q) - r0) / h).ravel()
        JX = np.zeros((2 * n, 3))
        for k in range(3):
            Xp = X_mm.copy()
            Xp[:, k] += STEP_MM
            JX[:, k] = ((self.residual(Xp) - r0) / STEP_MM).ravel()
        return r0.ravel(), Jq, JX


def law_projector(cm: Dict[str, Any], eye: str, T: float, sol: int, cmods: Optional[str]):
    """f(X (n, 3) RNAV m, w (3,) mdeg, shift (3,) mm) -> full-resolution px: the RPP Navcam law at (T, sol), from the
    label model's pose turned by w and moved by shift (camera axes).  The label pose is only the start: every image's
    pose is solved, so neither the mast chain nor the RSM angles enter."""
    from rpp.calib.constrain import camera_at
    from rpp.calib.models import load_camera
    from rpp_studies.calibration.fiducials import Projector, label_pose
    ps = _pointing_split()
    name, par, _ = camera_at(load_camera("N", eye, cmods), T, sol)
    proj = Projector(name, par)
    R0, t0 = label_pose(cm)
    C0 = -R0.T @ t0

    def f(X, w, shift_mm=None):
        Rn = ps.rv_to_R(np.asarray(w, float) * ps.MDEG) @ R0
        Cn = C0 if shift_mm is None else C0 + R0.T @ (np.asarray(shift_mm, float) * 1e-3)
        return np.asarray(proj((np.asarray(X, float) - Cn) @ Rn.T), float)
    return f


def load_vf(path: Path, classes: Sequence[str] = ("rigid",)) -> Dict[str, Dict[str, Any]]:
    """The vicarious fiducials of a ``vf_points_*.json`` that carry their Navcam observations (``navcam_obs``: stem and
    full-resolution px), of the given classes: {name: {"rnav_mm", "obs": {STEM: (u, v)}, "class", "part"}}."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for n, v in (d.get("points") or {}).items():
        if v.get("class") in classes and v.get("navcam_obs"):
            out[n] = {"rnav_mm": [float(x) for x in v["rnav_mm"]], "class": v.get("class"), "part": v.get("part"),
                      "obs": {str(o["stem"]).upper(): (float(o["uv"][0]), float(o["uv"][1])) for o in v["navcam_obs"]}}
    return out


def load_images(root: Path, t6: Path, cmods: Optional[str], names: Sequence[str], min_targets: int,
                log=print, vf: Optional[Dict[str, Dict[str, Any]]] = None) -> Tuple[List[Image], Dict[str, int]]:
    """The deck images with at least ``min_targets`` of ``names`` detected, each with the RPP law's projector.
    ``vf``: the vicarious fiducials' observations too (their names in ``names``); an image then needs ``min_targets``
    points of any kind, since its pose can rest on vicarious fiducials that other images place."""
    ps = _pointing_split()
    dets = list(csv.DictReader(open(Path(t6) / "deck_detections.csv", encoding="utf-8")))
    scan = ps.load_scan(Path(root))
    col = {n: i for i, n in enumerate(names)}
    by: Dict[str, List[Tuple[int, float, float, float]]] = {}
    for d in dets:
        if d["target"] in col:
            by.setdefault(d["image"].upper(), []).append((col[d["target"]], float(d["x_full"]), float(d["y_full"]), OBS_SIGMA_PX))
    for n, v in (vf or {}).items():
        if n in col:
            for stem, (u, w) in v["obs"].items():
                by.setdefault(stem, []).append((col[n], u, w, VF_SIGMA_PX))
    images, skipped = [], {}
    for stem, ds in sorted(by.items()):
        fr = scan.get(stem)
        why = "not in the label scan" if fr is None else f"fewer than {min_targets} points" if len(ds) < min_targets else None
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        f = law_projector(fr["cm"], fr["eye"], float(fr["T"]), int(fr["sol"]), cmods)
        images.append(Image(stem, fr["eye"], int(fr["sol"]), float(fr["T"]), f, [d[0] for d in ds],
                            np.array([[d[1], d[2]] for d in ds]), [d[3] for d in ds]))
    log(f"deck self-survey: {len(images)} images with >= {min_targets} points; skipped {skipped}")
    return images, skipped


def start_poses(images: Sequence[Image], X_mm: np.ndarray) -> None:
    """Each image's pose from the label's (3-6 px off) to its own robust fit on the start positions."""
    from scipy.optimize import least_squares
    for im in images:
        s_ = least_squares(lambda q, im=im: im.residual(X_mm, q).ravel(), np.zeros(6), x_scale=[50, 50, 50, 1, 1, 1],
                           loss="soft_l1", f_scale=2.0)
        im.q0 = s_.x.copy()


def _weights(r: np.ndarray, sigma_px: np.ndarray, huber_px: float) -> np.ndarray:
    """Per residual component: 1 / sigma^2 of its detection, times the Huber weight of the detection's distance from
    the fit in units of its sigma (``huber_px`` is for a detection of OBS_SIGMA_PX)."""
    d = np.sqrt((r.reshape(-1, 2) ** 2).sum(1))
    k = huber_px * np.asarray(sigma_px, float) / OBS_SIGMA_PX
    w = np.where(d <= k, 1.0, k / np.maximum(d, 1e-12))
    return np.repeat(w / np.asarray(sigma_px, float) ** 2, 2)


def solve(images: Sequence[Image], X0_mm: np.ndarray, prior_mm: np.ndarray, prior_sigma_mm: np.ndarray,
          iterations: int = 25, huber_px: float = HUBER_PX, tol_mm: float = 1e-5, log=None) -> Dict[str, Any]:
    """The adjustment.  ``prior_sigma_mm`` (n_targets, 3): inf = no prior on that coordinate.  The image poses are
    solved with the targets and left in ``Image.q``.  Returns the positions (mm), the reduced normal matrix and each
    image's part of it and of the right-hand side at the solution (for the jackknife), and the residuals."""
    X = np.array(X0_mm, float)
    nt = len(X)
    Pw = np.where(np.isfinite(prior_sigma_mm), 1.0 / np.maximum(prior_sigma_mm, 1e-12) ** 2, 0.0).ravel()
    for it in range(iterations):
        S = np.diag(Pw).copy()
        rhs = -Pw * (X - prior_mm).ravel()
        parts = []
        for im in images:
            r, Jq, JX = im.linearize(X)
            w = _weights(r, im.sigma_px, huber_px)
            n = len(im.idx)
            JXf = np.zeros((2 * n, 3 * nt))
            for a, t in enumerate(im.idx):
                JXf[2 * a:2 * a + 2, 3 * t:3 * t + 3] = JX[2 * a:2 * a + 2]
            A = Jq.T @ (w[:, None] * Jq) + 1e-9 * np.eye(6)
            B = Jq.T @ (w[:, None] * JXf)
            C = JXf.T @ (w[:, None] * JXf)
            gq, gX = Jq.T @ (w * r), JXf.T @ (w * r)
            Ai = np.linalg.inv(A)
            Si, bi = C - B.T @ Ai @ B, -(gX - B.T @ Ai @ gq)
            S += Si
            rhs += bi
            parts.append((Si, bi, Ai, B, gq))
        dX = np.linalg.solve(S, rhs)
        for im, (_, _, Ai, B, gq) in zip(images, parts):
            im.q = im.q - Ai @ (gq + B @ dX)
        X = X + dX.reshape(nt, 3)
        step = float(np.abs(dX).max())
        if log:
            log(f"  iteration {it + 1}: largest target step {step:.5f} mm")
        if step < tol_mm:
            break
    # the residuals and the linearization at the solution (one more pass: the parts above are one step behind)
    S = np.diag(Pw).copy()
    rhs = -Pw * (X - prior_mm).ravel()
    parts, res = [], []
    ssr = dof = 0.0
    for im in images:
        r, Jq, JX = im.linearize(X)
        w = _weights(r, im.sigma_px, huber_px)
        n = len(im.idx)
        JXf = np.zeros((2 * n, 3 * nt))
        for a, t in enumerate(im.idx):
            JXf[2 * a:2 * a + 2, 3 * t:3 * t + 3] = JX[2 * a:2 * a + 2]
        A = Jq.T @ (w[:, None] * Jq) + 1e-9 * np.eye(6)
        B = Jq.T @ (w[:, None] * JXf)
        Ai = np.linalg.inv(A)
        Si = JXf.T @ (w[:, None] * JXf) - B.T @ Ai @ B
        bi = -(JXf.T @ (w * r) - B.T @ Ai @ (Jq.T @ (w * r)))
        S += Si
        rhs += bi
        parts.append((Si, bi))
        res.append(r.reshape(-1, 2))
        ssr += float((w * r ** 2).sum())
        dof += 2 * n - 6
    pr = (X - prior_mm).ravel()
    ssr += float((Pw * pr ** 2).sum())
    n_free = int((Pw == 0).sum())
    dof = dof + int((Pw > 0).sum()) - 3 * nt
    s0 = float(np.sqrt(ssr / dof)) if dof > 0 else float("nan")
    cov = np.linalg.pinv(S) * s0 ** 2
    return {"X_mm": X, "S": S, "rhs": rhs, "parts": parts, "residuals": res, "variance_factor": s0, "dof": int(dof),
            "sd_mm": np.sqrt(np.clip(np.diag(cov), 0, None)).reshape(nt, 3), "cov_mm2": cov, "free_coordinates": n_free}


def jackknife(images: Sequence[Image], sol_: Dict[str, Any], prior_weight: np.ndarray, groups: int = JK_GROUPS) -> np.ndarray:
    """Delete-group jackknife sd (n_targets, 3) of the positions over ``groups`` groups of sols, on the linearized
    system at the solution: the positions without group g are X + solve(S - S_g, rhs - rhs_g)."""
    nt = len(sol_["X_mm"])
    g_of = np.array([zlib.crc32(str(im.sol).encode()) % groups for im in images])
    est = []
    for g in range(groups):
        S, rhs = sol_["S"].copy(), sol_["rhs"].copy()
        for (Si, bi), gi in zip(sol_["parts"], g_of):
            if gi == g:
                S -= Si
                rhs -= bi
        est.append(np.linalg.lstsq(S, rhs, rcond=None)[0])
    est = np.array(est)
    k = len(est)
    return np.sqrt((k - 1) / k * ((est - est.mean(0)) ** 2).sum(0)).reshape(nt, 3)


def target_residuals(images: Sequence[Image], res: Sequence[np.ndarray], names: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Per target the detections' residuals after the fit (px): n, rms, and per eye the mean (x, y) and its se."""
    acc: Dict[str, Dict[str, List[np.ndarray]]] = {n: {"L": [], "R": []} for n in names}
    sols: Dict[str, set] = {n: set() for n in names}
    for im, r in zip(images, res):
        for a, t in enumerate(im.idx):
            acc[names[t]]["L" if str(im.eye).upper().endswith("L") else "R"].append(r[a])
            sols[names[t]].add(im.sol)
    out = {}
    for n, eyes in acc.items():
        allr = np.array(eyes["L"] + eyes["R"]).reshape(-1, 2)
        row: Dict[str, Any] = {"n": int(len(allr)), "sols": len(sols[n]),
                               "rms_px": float(np.sqrt((allr ** 2).sum(1).mean())) if len(allr) else None,
                               "median_px": float(np.median(np.sqrt((allr ** 2).sum(1)))) if len(allr) else None}
        for e, rs in eyes.items():
            a = np.array(rs).reshape(-1, 2)
            row[f"n_{e}"] = int(len(a))
            row[f"mean_{e}_px"] = a.mean(0).tolist() if len(a) else None
            row[f"se_{e}_px"] = (a.std(0, ddof=1) / np.sqrt(len(a))).tolist() if len(a) > 1 else None
        if row.get("mean_L_px") and row.get("mean_R_px"):
            row["eye_difference_px"] = (np.array(row["mean_L_px"]) - np.array(row["mean_R_px"])).tolist()
        out[n] = row
    return out


def similarity_fit(A_mm: np.ndarray, B_mm: np.ndarray) -> Tuple[np.ndarray, float]:
    """B onto A by a 7-parameter similarity: (the residuals A - (s R B + t) (n, 3) mm, the scale s - 1 in ppm)."""
    ca, cb = A_mm.mean(0), B_mm.mean(0)
    a, b = A_mm - ca, B_mm - cb
    U, sv, Vt = np.linalg.svd(a.T @ b)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float((sv * np.diag(D)).sum() / (b ** 2).sum())
    return a - s * (b @ R.T), 1e6 * (s - 1.0)


def one_solution(images: Sequence[Image], names: Sequence[str], ref_mm: np.ndarray, sigmas: np.ndarray, start_mm: np.ndarray,
                 tag: str, log=print) -> Dict[str, Any]:
    """One adjustment from the images' start poses: per point the position, its shift from ``ref_mm`` (the survey; a
    vicarious fiducial's start), the formal and jackknife sd and the detections' residuals.  ``_X``: the positions."""
    for im in images:
        im.q = im.q0.copy()
    s = solve(images, start_mm, ref_mm, sigmas)
    jk = jackknife(images, s, sigmas)
    tr = target_residuals(images, s["residuals"], names)
    per_image = np.array([np.sqrt((r ** 2).sum(1).mean()) for r in s["residuals"]])
    row: Dict[str, Any] = {"variance_factor": s["variance_factor"], "dof": s["dof"], "images": len(images),
                           "median_image_rms_px": float(np.median(per_image)), "targets": {}}
    for i, n in enumerate(names):
        sd = np.fmax(s["sd_mm"][i], jk[i])
        row["targets"][n] = {"position_mm": s["X_mm"][i].tolist(), "shift_mm": (s["X_mm"][i] - ref_mm[i]).tolist(),
                             "formal_sd_mm": s["sd_mm"][i].tolist(), "jackknife_sd_mm": jk[i].tolist(), "sd_mm": sd.tolist(),
                             "prior_sigma_mm": [None if not np.isfinite(v) else float(v) for v in sigmas[i]],
                             "residuals": tr[n]}
    log(f"deck self-survey [{tag}]: {len(images)} images, variance factor {s['variance_factor']:.2f}, "
        f"median image rms {row['median_image_rms_px']:.3f} px")
    row["_X"] = s["X_mm"]
    return row


def vf_verdict(t: Dict[str, Any]) -> List[str]:
    """Why a vicarious fiducial is not kept ([] = kept): too few detections or sols, its detections far from the fitted
    point, its mean residual different in the two eyes (the apparent place moves with the viewing direction: not one
    point on a rigid surface), or a position the images do not pin."""
    r, why = t["residuals"], []
    if r["n"] < VF_MIN_OBS or r.get("sols", 0) < VF_MIN_SOLS:
        why.append(f"{r['n']} detections on {r.get('sols', 0)} sols")
    if r.get("median_px") is not None and r["median_px"] > VF_MAX_MEDIAN_PX:
        why.append(f"median residual {r['median_px']:.2f} px")
    if r.get("eye_difference_px") and r.get("se_L_px") and r.get("se_R_px"):
        d = np.array(r["eye_difference_px"])
        se = np.sqrt(np.array(r["se_L_px"]) ** 2 + np.array(r["se_R_px"]) ** 2)
        k = int(np.argmax(np.abs(d)))
        if (abs(d[k]) > VF_MAX_EYE_PX and abs(d[k]) > VF_EYE_Z * se[k]) or abs(d[k]) > VF_EYE_HARD_PX:
            why.append(f"NL - NR {d[k]:+.2f} px ({abs(d[k]) / se[k]:.1f} se)")
    if max(t["sd_mm"]) > VF_MAX_SD_MM:
        why.append(f"sd {max(t['sd_mm']):.2f} mm")
    return why


def run(root: Path, t6: Path, out: Path, cmods: Optional[str] = None, min_targets: int = 4,
        sigma_mm: Sequence[float] = SIGMA_MM, sigma_scale: Optional[Dict[str, float]] = None, log=print,
        vf_file: Optional[Path] = None, vf_classes: Sequence[str] = ("rigid",)) -> Dict[str, Any]:
    from rpp_studies.calibration.fiducials import RIGID, UNSURVEYED_NAV_MM, survey_nav_m
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sigma_scale = dict(SIGMA_SCALE if sigma_scale is None else sigma_scale)
    names = list(RIGID) + ["TDF4"]
    sv = survey_nav_m(list(RIGID))
    survey = np.array([np.asarray(sv[n], float) * 1e3 for n in RIGID] + [np.asarray(UNSURVEYED_NAV_MM["TDF4"], float)])
    sig = np.array([np.asarray(sigma_mm, float) * float(sigma_scale.get(n, 1.0)) for n in RIGID] + [[np.inf] * 3])
    images, skipped = load_images(Path(root), Path(t6), cmods, names, min_targets, log)
    start_poses(images, survey)
    res: Dict[str, Any] = {"images": len(images), "skipped": skipped, "min_targets": min_targets, "t6": str(t6),
                           "sigma_mm": list(map(float, sigma_mm)), "sigma_scale": sigma_scale, "targets": names,
                           "survey_mm": {n: survey[i].tolist() for i, n in enumerate(names)}, "solutions": {}}

    def family(imgs, nm, ref, sg, shape: bool, tag: str) -> Dict[str, Any]:
        fam: Dict[str, Any] = {}
        prior = one_solution(imgs, nm, ref, sg, ref, f"{tag}prior", log)
        X_prior = prior.pop("_X")
        fam["prior"] = prior
        for i, n in enumerate(RIGID):
            s2 = sg.copy()
            s2[i] = np.inf
            row = one_solution(imgs, nm, ref, s2, X_prior, f"{tag}free {n}", log)
            row.pop("_X")
            row["targets"] = {n: row["targets"][n]}              # the freed target's row is the result
            fam[f"free_{n}"] = row
        if shape:
            weak = sg.copy()
            weak[:len(RIGID)] = WEAK_PRIOR_MM
            sh = one_solution(imgs, nm, ref, weak, X_prior, f"{tag}shape", log)
            Xs = sh.pop("_X")
            k = len(RIGID)
            d, ppm = similarity_fit(ref[:k], Xs[:k])
            sh["similarity"] = {"scale_ppm": ppm, "residual_mm": {n: (-d[i]).tolist() for i, n in enumerate(RIGID)},
                                "rms_mm": float(np.sqrt((d ** 2).sum(1).mean()))}
            sh["targets"] = {n: sh["targets"][n] for n in names}
            fam["shape"] = sh
        return fam

    res["solutions"] = family(images, names, survey, sig, True, "")
    res["aft1_trials"] = {}
    for k_ in AFT1_TRIAL_SCALES:                         # what a tighter AFT1 sigma does
        s4 = sig.copy()
        s4[names.index("AFT1")] = np.asarray(sigma_mm, float) * k_
        r4 = one_solution(images, names, survey, s4, survey, f"prior, AFT1 x{k_:g}", log)
        r4.pop("_X")
        res["aft1_trials"][f"{k_:g}"] = {"variance_factor": r4["variance_factor"], "AFT1": r4["targets"]["AFT1"]}
    if vf_file:
        vf = load_vf(Path(vf_file), vf_classes)
        vnames = sorted(vf)
        names2 = names + vnames
        ref2 = np.vstack([survey] + [np.array([vf[n]["rnav_mm"] for n in vnames])]) if vnames else survey
        sig2 = np.vstack([sig, np.full((len(vnames), 3), WEAK_PRIOR_MM)])
        im2, sk2 = load_images(Path(root), Path(t6), cmods, names2, min_targets, log, vf=vf)
        start_poses(im2, ref2)
        allv = one_solution(im2, names2, ref2, sig2, ref2, "all vicarious fiducials", log)
        allv.pop("_X")
        table = {}
        for n in vnames:
            t = allv["targets"][n]
            why = vf_verdict(t)
            table[n] = {"part": vf[n].get("part"), "start_mm": vf[n]["rnav_mm"], "position_mm": t["position_mm"],
                        "shift_mm": t["shift_mm"], "sd_mm": t["sd_mm"], "residuals": t["residuals"], "kept": not why, "why_not": why}
        kept = [n for n in vnames if table[n]["kept"]]
        res["vf"] = {"file": str(vf_file), "classes": list(vf_classes), "candidates": len(vnames), "kept": kept,
                     "images": len(im2), "skipped": sk2, "table": table,
                     "limits": {"min_obs": VF_MIN_OBS, "min_sols": VF_MIN_SOLS, "max_median_px": VF_MAX_MEDIAN_PX,
                                "max_eye_px": VF_MAX_EYE_PX, "eye_z": VF_EYE_Z, "max_sd_mm": VF_MAX_SD_MM}}
        log(f"deck self-survey: {len(kept)} of {len(vnames)} vicarious fiducials kept")
        if kept:
            names3 = names + kept
            ref3 = np.vstack([survey, np.array([table[n]["position_mm"] for n in kept])])
            sig3 = np.vstack([sig, np.full((len(kept), 3), WEAK_PRIOR_MM)])
            im3, _ = load_images(Path(root), Path(t6), cmods, names3, min_targets, log, vf={n: vf[n] for n in kept})
            start_poses(im3, ref3)
            fam = family(im3, names3, ref3, sig3, False, "with VFs, ")
            fam["prior"]["targets"] = {n: fam["prior"]["targets"][n] for n in names}
            res["solutions_with_vf"] = fam
    (out / "deck_self_survey.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    _report(res, out)
    return res


def _fmt(v: Sequence[float], digits: int = 2) -> str:
    return ", ".join(f"{float(x):+.{digits}f}" for x in v)


def _report(res: Dict[str, Any], out: Path) -> None:
    names, sol_ = res["targets"], res["solutions"]
    rigid = [n for n in names if n != "TDF4"]
    L = ["# Deck targets: the self-survey", "",
         f"{res['images']} Navcam deck images with at least {res['min_targets']} of the seven rigid targets ({Path(res['t6']).name} "
         f"detections), each with its own free pose through the RPP Navcam law. Survey prior per RNAV axis (x, y, z): "
         f"{_fmt(res['sigma_mm'])} mm; " + ", ".join(f"{k} x{v:g}" for k, v in res["sigma_scale"].items()) + ". TDF4 has no prior.",
         "", "Shifts are adjusted minus survey, RNAV x (forward), y (starboard), z (down), in mm. sd: the larger of the "
         "formal sd (scaled by the variance factor) and the jackknife over 10 groups of sols.", "",
         "## Each target free against the others", "",
         "The target has no prior; the other five are the datum at their priors. The shift is where the images put it.", "",
         "| Target | Shift x, y, z (mm) | sd x, y, z (mm) | Length (mm) | Largest \\|shift\\| / sd | Detections | Residual median / rms (px) | NL − NR mean (px) |",
         "|---|---|---|---|---|---|---|---|"]
    for n in rigid:
        t = sol_[f"free_{n}"]["targets"][n]
        sh, sd = np.array(t["shift_mm"]), np.array(t["sd_mm"])
        r = t["residuals"]
        ed = "-" if r.get("eye_difference_px") is None else _fmt(r["eye_difference_px"])
        L.append(f"| {n} | {_fmt(sh)} | {_fmt(sd).replace('+', '')} | {np.linalg.norm(sh):.2f} | {np.abs(sh / sd).max():.1f} | "
                 f"{r['n']} | {r['median_px']:.2f} / {r['rms_px']:.2f} | {ed} |")
    p = sol_["prior"]
    L += ["", "## All six at their priors", "",
          f"Variance factor {p['variance_factor']:.2f} (1 = the detections scatter as {OBS_SIGMA_PX} px and the survey as its sigmas); "
          f"median image rms {p['median_image_rms_px']:.3f} px.", "",
          "| Target | Prior sigma (mm) | Shift x, y, z (mm) | sd (mm) | Shift / prior sigma | Residual median / rms (px) |", "|---|---|---|---|---|---|"]
    for n in names:
        t = p["targets"][n]
        ps_ = t["prior_sigma_mm"]
        pri = "none" if ps_[0] is None else _fmt(ps_).replace("+", "")
        rat = "-" if ps_[0] is None else _fmt(np.array(t["shift_mm"]) / np.array(ps_, float), 1)
        L.append(f"| {n} | {pri} | {_fmt(t['shift_mm'])} | {_fmt(t['sd_mm']).replace('+', '')} | {rat} | {t['residuals']['median_px']:.2f} / {t['residuals']['rms_px']:.2f} |")
    L += ["", f"TDF4 adjusted: ({', '.join(f'{v:.2f}' for v in p['targets']['TDF4']['position_mm'])}) mm RNAV."]
    for k_, r4 in (res.get("aft1_trials") or {}).items():
        t = r4["AFT1"]
        L += ["", f"With AFT1's sigma at x{k_} ({_fmt(t['prior_sigma_mm']).replace('+', '')} mm): shift {_fmt(t['shift_mm'])} mm, "
                  f"{_fmt(np.array(t['shift_mm']) / np.array(t['prior_sigma_mm'], float), 1)} of its sigmas."]
    L += ["",
          "## The survey's shape", "",
          "Every target free (a 20 mm prior), then a 7-parameter similarity onto the survey. Scale is not measured by "
          "independent monocular poses, so it is left out. What remains is the disagreement in shape.", "",
          "| Target | Adjusted minus survey after the similarity, x, y, z (mm) | Length (mm) |", "|---|---|---|"]
    sm = sol_["shape"]["similarity"]
    for n in rigid:
        v = np.array(sm["residual_mm"][n])
        L.append(f"| {n} | {_fmt(v)} | {np.linalg.norm(v):.2f} |")
    L += ["", f"Shape rms {sm['rms_mm']:.2f} mm over the six."]
    if res.get("vf"):
        v, fam = res["vf"], res.get("solutions_with_vf") or {}
        lim = v["limits"]
        L += ["", "## Vicarious fiducials", "",
              f"{v['candidates']} candidates ({', '.join(v['classes'])}) from `{Path(v['file']).name}`, each a free point "
              f"(a {WEAK_PRIOR_MM:g} mm prior about its start), their Navcam patch matches at {VF_SIGMA_PX:g} px; {v['images']} images. "
              f"**{len(v['kept'])} kept.** Kept: at least {lim['min_obs']} detections on {lim['min_sols']} sols; median residual "
              f"at most {lim['max_median_px']:g} px; NL - NR mean residual at most {lim['max_eye_px']:g} px or under {lim['eye_z']:g} se, "
              f"and never above {VF_EYE_HARD_PX:g} px "
              f"(a point whose apparent place moves with the viewing direction fails here); sd at most {lim['max_sd_mm']:g} mm.", "",
              "| VF | Part | Detections (sols) | Shift from start x, y, z (mm) | sd (mm) | Median residual (px) | NL - NR (px) | Verdict |",
              "|---|---|---|---|---|---|---|---|"]
        for n, t in sorted(v["table"].items(), key=lambda kv: (kv[1]["kept"], kv[0])):
            r = t["residuals"]
            ed = "-" if r.get("eye_difference_px") is None else _fmt(r["eye_difference_px"])
            med = "-" if r.get("median_px") is None else f"{r['median_px']:.2f}"
            L.append(f"| {n} | {t.get('part') or '-'} | {r['n']} ({r.get('sols', 0)}) | {_fmt(t['shift_mm'])} | "
                     f"{_fmt(t['sd_mm']).replace('+', '')} | {med} | {ed} | {'kept' if t['kept'] else 'out: ' + '; '.join(t['why_not'])} |")
        if fam:
            L += ["", "### Each target free against the others, the kept vicarious fiducials in the adjustment", "",
                  "The vicarious fiducials have no survey, so they add no datum. They tie the images' poses, which matters "
                  "most where an image sees few surveyed targets.", "",
                  "| Target | Shift x, y, z (mm) | sd x, y, z (mm) | Length (mm) | Without them: shift (mm) | Without them: sd (mm) |",
                  "|---|---|---|---|---|---|"]
            for n in rigid:
                t = fam[f"free_{n}"]["targets"][n]
                t0 = sol_[f"free_{n}"]["targets"][n]
                L.append(f"| {n} | {_fmt(t['shift_mm'])} | {_fmt(t['sd_mm']).replace('+', '')} | {np.linalg.norm(t['shift_mm']):.2f} | "
                         f"{_fmt(t0['shift_mm'])} | {_fmt(t0['sd_mm']).replace('+', '')} |")
    L += ["",
          "## Limits", "",
          "- An error of the Navcam law that depends on the place in the frame moves these solutions, and the jackknife does "
          "not show it. The targets sit in the lower half of the frame.",
          "- With five datum targets a free target's shift also carries the datum targets' own survey errors.",
          "- The camera's viewpoint moves little between deck images (the head turns about the mast; the two eyes are 42 cm "
          "apart), so the NL - NR test sees only a small change of viewing direction. A point whose patch match moves with "
          "the sun's direction is not tested here.",
          "- A residual rms far above its median means a few gross detections; the solution down-weights them (Huber).", ""]
    (out / "deck_self_survey.md").write_text("\n".join(L), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--pf3", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--t6", default=None, help="the test 6 folder with deck_detections.csv (default <pf3>/tests/T6_lsq)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cmods", default=None, help="the Navcam law's folder (default <pf3>/final)")
    ap.add_argument("--min-targets", type=int, default=4)
    ap.add_argument("--vf", default=None, help="a vf_points_*.json whose points carry navcam_obs: fitted, filtered and used")
    ap.add_argument("--vf-classes", nargs="+", default=["rigid"], help="the vicarious fiducials' classes taken (default rigid)")
    ap.add_argument("--sigma-mm", type=float, nargs=3, default=list(SIGMA_MM))
    ap.add_argument("--sigma-scale", nargs="*", default=[f"{k}={v:g}" for k, v in SIGMA_SCALE.items()], metavar="TARGET=FACTOR")
    a = ap.parse_args(argv)
    pf3 = Path(a.pf3)
    t6 = Path(a.t6) if a.t6 else pf3 / "tests" / "T6_lsq"
    out = Path(a.out) if a.out else t6 / "deck_self_survey"
    scale = {s.split("=")[0]: float(s.split("=")[1]) for s in a.sigma_scale}
    run(Path(a.root), t6, out, a.cmods or str(pf3 / "final"), a.min_targets, a.sigma_mm, scale,
        vf_file=Path(a.vf) if a.vf else None, vf_classes=a.vf_classes)
    print(out / "deck_self_survey.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
