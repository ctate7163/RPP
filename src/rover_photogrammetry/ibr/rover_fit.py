"""
rover_photogrammetry.ibr.rover_fit - the rover model placed on the station's own frames, traceable to the deck survey (1.0.9).

Christian, 28 Nov 2026: "Perform a study like the deck joint only you tweak the rover surfaces until multiple images
hit the rover at the same points.  This should be traceable to the fiducial surveyed locations and to the VF
locations.  Determine if it's the camera rig mast models or the NASA 3d model that is the issue" - then "Implement 1
through 4" of the study's proposals (claude/rover-model-study-2026-11-28-...):

1. **Placement.**  ``rpp mesh --rover`` places the model by one rigid fit of the frames' label CAHVOR poses to their
   aligned poses (:func:`rover_photogrammetry.ibr.rover_deck.rover_pose`).  The label poses carry the label mast kinematics' pointing
   errors (60-190 mdeg, varying with azimuth and elevation), so the fit lands 0.3-6 mm off at the deck (Sol0474:
   5.8 mm, 0.12 deg), and a few frames with odd label poses pull its mean rotation (Sol0052: six frames 0.47 deg and
   118 mm off).  Here the station's own Navcam frames are matched to each other on the rover (tangent-plane patches,
   phase correlation and NCC) and triangulated with their aligned poses; the model is then moved, rigidly, onto
   those points (robust point-to-plane fit on the body: the deck, placed on the model by the seven surveyed fiducial
   discs, 2.2 mm rms).  The vicarious fiducials and the surveyed targets (RNAV, from the deck-joint chain, tied to
   the survey: ``rover_photogrammetry/data/rover/rover_vf_points.json``) are triangulated the same way and checked against the
   placement before and after (point-to-plane along their own surfaces): that is the traceability.
2. **The model's refinements** (pieces moved, surfaces raised where the hardware stands proud of NASA's) are in
   :mod:`rover_photogrammetry.ibr.rover_model` (``perseverance_rmech_refined.npz``), made by
   ``scripts/dev/rover_model_study/build_refined.py`` from five stations.
3. **The stowed arm** (two rigid groups fitted to the 63 stowed-arm VFs) is part of the same file.
4. **The wheels.**  The model's suspension is in its level-ground pose; each wheel is moved (a translation, within
   ``WHEEL_PRIOR_M``) onto the triangulated points of that wheel.  The moves go into ``rover_deck.json`` ("moves")
   and :func:`rover_photogrammetry.ibr.rover_model.model_in_block` applies them.

The fit writes ``rover_deck.json`` (the label fit kept as ``rover_deck_label.json``, always the starting point, so
a fit made again does not drift) and ``rover_fit.json`` (the record).  The rover part of the full 3D model is made
again from it by the finishing pass when :func:`model_stamp` changes (:mod:`rover_photogrammetry.ibr.single_sites`).

    python -m rover_photogrammetry.ibr.rover_fit <block> --out <station>/with_rover
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

PathLike = Union[str, Path]
log = logging.getLogger("rover_photogrammetry.ibr")

ROVER_FIT_VERSION = 3            # 2 (1.1.0): the stowed arm moved onto its own points (fit_arm); 3 (1.1.3): its joints on the masks
ROVER_TEXTURE = 2               # in the stamp: 2 - one frame per place on the rover (rover_photogrammetry.ibr.ods.ROVER_ONE_FRAME_POWER)
LABEL_DECK_JSON = "rover_deck_label.json"
FIT_JSON = "rover_fit.json"
VF_FILE = Path(__file__).resolve().parents[1] / "data" / "rover" / "rover_vf_points.json"

SAMPLES = 60000                 # points drawn on the model (by area); about 1 in 20 is seen by >= 2 frames and matched
STEP_M, HALF = 0.0008, 20       # the patch: 40 x 40 samples, 0.8 mm apart (32 mm) on the surface's tangent plane
NCC_MIN = 0.7                   # a frame's patch must match the reference frame's this well
MAX_SLIDE_M = 0.03              # ... within this distance of the model point
FACING_MIN = 0.4                # |cos| of the view angle to the surface (grazing views out)
VISIBLE_TOL_M = 0.003           # the model point is the first hit of the ray
RESID_MAX_PX = 1.5              # a triangulated point: every observation within this (native px)
# z90 (Christian, 5 Dec 2026, 20:45: "Hazcams are important and should not be dropped"): a Hazcam observation is
# held to a limit of its own (the Hazcams' fisheye models and body-fixed poses are looser than the Navcams' at the
# rover's own range), and the observation dropped first is the worst against ITS camera's limit - before, the
# Hazcam was almost always the worst in pixels and went first, so its points never formed
RESID_MAX_HAZCAM_PX = 3.0
# z97: the remakes of 5-6 Dec counted where the Hazcam observations go (lost_at): of ~667 sample points a Hazcam sees,
# 92 % were seen by that one frame only - the other Hazcam eye, 25 cm away, never "saw" the same wheel face.  The
# visibility ray starts at the camera center, which on the Hazcams likely lies inside the CAD model's camera housing, so the
# ray would hit the housing at once (to be confirmed by sees_by_frame).  It now starts VIS_START_M out along the ray.
VIS_START_M = 0.10
# 3 Dec 2026 (Christian: "Use the front hazcam images to place and texture the arm and wheels surfaces viewed from their
# perspective"): the station's front Hazcam pair joins the fit's frames.  Its points (the turret, the stowed arm's
# underside, the front wheels and their suspension) count for the arm's and the wheels' moves; the body's placement,
# the fiducials and the surveyed targets stay on the Navcams (a point any Hazcam frame observed is left out of it)
FIT_HAZCAM = "F"
PLACE_PARTS = ("body",)         # the placement fit: the body (deck, sides); not the arm, the antenna (pointed every
#                                 sol), the suspension or the wheels (articulated)
PLACE_MIN_POINTS = 150
PRIOR_DEG, PRIOR_M = 0.3, 0.010           # the placement correction's priors (1 sigma)
HUBER_M = 0.003
ACCEPT_MAX_DEG, ACCEPT_MAX_M = 1.0, 0.03  # a larger correction is not taken (recorded, label placement kept)
WHEEL_PRIOR_M = 0.03
# 1.1.0 (Christian, 1 Dec 2026: "The rover arm also look a little out of place. could it move forward a little? study a
# better placement for the rover robotic arm and how to tweak and improve it for each station. The cross hash pattern
# on the drill head also looks miss aligned"): the stowed arm is one rigid group fitted to the VFs of many stations; at
# each station it is moved (a translation and a small turn about its own centroid) onto that station's triangulated
# points of the arm - the stow repeats to a few millimeters and a fraction of a degree, the turret less well
ARM_PRIOR_M, ARM_PRIOR_DEG = 0.02, 1.0
ARM_MAX_M, ARM_MAX_DEG = 0.04, 3.0
ARM_MIN_POINTS = 30
WHEEL_MIN_POINTS = 12
WHEEL_MAX_M = 0.06
VF_SHARE = 2.0                  # the fiducials' total weight against the body points
VF_MIN = 8                      # fiducials found: the check applies
VF_WORSE_MM = 0.2               # a fit that leaves the fiducials worse than this is not taken
FRAME_FLAG_PX = 3.0             # a frame whose median residual on the rover is above this is named in the record


# --------------------------------------------------------------------------------------------- the stamp
def model_stamp() -> str:
    """What the rover part of the full 3D model is made from beside :func:`rover_photogrammetry.ibr.station_mesh.model_code`: this
    module, the rover model's module and its data files.  A rover part made under another stamp is made again."""
    here = Path(__file__).resolve().parent
    h = hashlib.sha1()
    for f in [here / "rover_fit.py", here / "rover_model.py", here / "rover_deck.py"] + sorted((here.parent / "data" / "rover").glob("*")):
        if f.is_file():
            h.update(f.name.encode() + f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------------------------- frames
class Frame:
    """A frame: its pose (cam_from_world R, t; center C), its camera (pycolmap), its gray picture."""

    def __init__(self, name: str, R: np.ndarray, t: np.ndarray, camera, image: np.ndarray):
        self.name, self.R, self.t = name, np.asarray(R, float), np.asarray(t, float)
        self.C = -self.R.T @ self.t
        self.camera, self.image = camera, np.asarray(image, np.float32)
        self.scale = self.image.shape[1] / float(camera.width)

    def project(self, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Pc = np.asarray(P, float) @ self.R.T + self.t
        ok = Pc[:, 2] > 0.05
        uv = np.full((len(Pc), 2), np.nan)
        if ok.any():
            uv[ok] = np.asarray(self.camera.img_from_cam(Pc[ok] / Pc[ok, 2:3]))
        return uv * self.scale - 0.5, ok                      # pixel centers at integers (cv2)

    def ray(self, uv: np.ndarray) -> np.ndarray:
        xy = np.asarray(self.camera.cam_from_img((np.atleast_2d(uv) + 0.5) / self.scale))
        d = np.hstack([xy, np.ones((len(xy), 1))]) @ self.R
        return d / np.linalg.norm(d, axis=1)[:, None]


def frames_from_block(block: PathLike, names: Sequence[str]) -> List[Frame]:
    """The named frames of a block: poses and cameras of its native-pixel model (as ``rpp ods`` takes them), the
    pictures from its images folder."""
    import cv2
    import pycolmap
    from ..sfm.project import SfmProject
    from ..sfm.dense import native_model_dir
    d = Path(block)
    project = SfmProject.load(d / "colmap" if (d / "colmap").is_dir() else d)
    rec = pycolmap.Reconstruction()
    rec.read(str(native_model_dir(project)))
    by = {im.name: im for im in rec.images.values()}
    out = []
    for n in names:
        im = by.get(n)
        f = project.images_dir / n
        if im is None or not im.has_pose or not f.is_file():
            continue
        g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        cw = im.cam_from_world()
        out.append(Frame(n, np.asarray(cw.rotation.matrix(), float), np.asarray(cw.translation, float), rec.cameras[im.camera_id], g))
    return out


# --------------------------------------------------------------------------------------------- geometry
def _scene(V: np.ndarray, F: np.ndarray):
    import open3d as o3d
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(np.asarray(V, np.float32), np.asarray(F, np.uint32))
    return s


def _normals(V: np.ndarray, F: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(b - a, c - a)
    ar = 0.5 * np.linalg.norm(cr, axis=1)
    return cr / np.maximum(2 * ar, 1e-15)[:, None], ar


def pose_matrix(pose: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    return np.asarray(pose["R_block_from_rnav"], float), np.asarray(pose["t_block_from_rnav"], float)


def model_block(pose: Dict[str, Any], parts: Sequence[str], moves: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(V in the block, F, the part index of every face) of the model at ``pose`` (with its wheel moves unless
    ``moves`` is off)."""
    from . import rover_model
    from .rover_deck import MECH_IN_RNAV_M
    V0, F0, P0, meta = rover_model.load_with_parts(parts)
    if moves and pose.get("moves"):
        V0 = rover_model.apply_moves(V0, F0, P0, meta, pose["moves"])
    R, t = pose_matrix(pose)
    return (V0 + MECH_IN_RNAV_M) @ R.T + t, F0, P0


# --------------------------------------------------------------------------------------------- matching
def triangulate(frames: Sequence[Frame], X: np.ndarray, n: np.ndarray, scene, seed_slide_m: float = MAX_SLIDE_M,
                visible_tol_m: float = VISIBLE_TOL_M, stats: Optional[Dict[str, int]] = None) -> List[Dict[str, Any]]:
    """The surface points at ``X`` (block, with normals ``n``) as the frames see them: for each point, the frame
    that sees it most face-on and nearest is the reference; every other frame that sees it is matched to it on the
    tangent plane (phase correlation, then NCC >= NCC_MIN), and the rays are intersected (least squares).  An
    observation more than RESID_MAX_PX off is dropped (the worst first).  [{"i", "Y", "frames", "res_px"}]."""
    import cv2
    N = len(X)
    see = {}
    why: Dict[str, Dict[str, np.ndarray]] = {}
    for f in frames:
        uv, ok = f.project(X)
        H, W = f.image.shape
        ins = ok & (uv[:, 0] > 30) & (uv[:, 0] < W - 30) & (uv[:, 1] > 30) & (uv[:, 1] < H - 30)
        dd = X - f.C
        L = np.linalg.norm(dd, axis=1)
        dd = dd / L[:, None]
        vis = np.zeros(N, bool)
        if ins.any():
            import open3d as o3d
            s0 = np.minimum(VIS_START_M, 0.5 * L[ins])                   # z97: out of the camera's own housing
            org = f.C[None] + dd[ins] * s0[:, None]
            r = scene.cast_rays(o3d.core.Tensor(np.hstack([org, dd[ins]]).astype(np.float32)))
            th = r["t_hit"].numpy() + s0
            vis[ins] = (th > L[ins] - visible_tol_m) & (th < L[ins] + visible_tol_m)
        facing = np.abs((-dd * n).sum(1)) > FACING_MIN
        see[f.name] = vis & facing
        if stats is not None:                                            # z97: who sees how much, per frame
            stats.setdefault("sees_by_frame", {})[f.name] = int(see[f.name].sum())
            if _is_hazcam(f.name):                                       # 1.1.3: why a Hazcam eye does not see a point
                gap = np.full(N, np.nan)                                 # the hit against the point's range (m; < 0: nearer)
                if ins.any():
                    gap[ins] = th - L[ins]
                why.setdefault(f.name, {"inside": ins, "facing": facing, "gap": gap})
    if stats is not None and len(why) >= 2:
        # 1.1.3 (Christian, 10 Dec 2026: "why are the front hazcams not included?"; Sol1454: each eye sees ~360 sample
        # points, 18 in common): for every pair of Hazcam frames, what the second does with the points the first sees
        pairs = {}
        for a_ in why:
            for b_ in why:
                if a_ == b_:
                    continue
                m, w_ = see[a_], why[b_]
                occl = m & w_["inside"] & (w_["gap"] < -visible_tol_m)
                pairs[f"{a_[:3]}->{b_[:3]}"] = {
                    "sees": int(m.sum()), "both": int((m & see[b_]).sum()), "outside_image": int((m & ~w_["inside"]).sum()),
                    "hit_nearer": int(occl.sum()), "hit_nearer_median_m": round(float(np.nanmedian(-w_["gap"][occl])), 3) if occl.any() else None,
                    "hit_farther": int((m & w_["inside"] & (w_["gap"] > visible_tol_m)).sum()),
                    "not_facing": int((m & w_["inside"] & (np.abs(w_["gap"]) <= visible_tol_m) & ~w_["facing"]).sum())}
        stats["hazcam_pairs"] = pairs
    up = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(n, up)
    bad = np.linalg.norm(e1, axis=1) < 0.2
    e1[bad] = np.cross(n[bad], [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(n, e1)
    g = (np.arange(2 * HALF) - HALF + 0.5) * STEP_M
    GX, GY = np.meshgrid(g, g)
    win = cv2.createHanningWindow((2 * HALF, 2 * HALF), cv2.CV_32F)
    byname = {f.name: f for f in frames}

    def patch(f, center, i):
        P = center + GX[..., None] * e1[i] + GY[..., None] * e2[i]
        uv, ok = f.project(P.reshape(-1, 3))
        if not ok.all():
            return None
        p = cv2.remap(f.image, uv[:, 0].reshape(GX.shape).astype(np.float32), uv[:, 1].reshape(GX.shape).astype(np.float32),
                      cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        return p if np.isfinite(p).all() and p.std() >= 4 else None

    def ncc(p, q):
        c = HALF // 2
        p, q = p[c:-c, c:-c].ravel(), q[c:-c, c:-c].ravel()
        return float(np.corrcoef(p, q)[0, 1])

    out = []
    # 1.1.2 z89 (Christian, 5 Dec 2026: "Tell me about the hazcam 0 points issue"): where the Hazcam observations
    # are lost - ``stats`` counts, for the sample points a Hazcam frame sees, each step they fail at (records only)
    st = stats if stats is not None else {}
    for k in ("hazcam_sees", "hazcam_only_view", "hazcam_ref_flat", "hazcam_is_ref", "hazcam_match_tried",
              "hazcam_match_failed", "hazcam_dropped_residual", "hazcam_kept"):
        st.setdefault(k, 0)
    for i in range(N):
        who = [f for f in frames if see[f.name][i]]
        hz = any(_is_hazcam(f.name) for f in who)
        st["hazcam_sees"] += int(hz)
        if len(who) < 2:
            st["hazcam_only_view"] += int(hz)
            continue
        score = [abs(np.dot(n[i], (f.C - X[i]) / np.linalg.norm(f.C - X[i]))) / np.linalg.norm(f.C - X[i]) * f.image.shape[1] for f in who]
        ref = who[int(np.argmax(score))]
        pr = patch(ref, X[i], i)
        if pr is None:
            st["hazcam_ref_flat"] += int(hz)
            continue
        st["hazcam_is_ref"] += int(_is_hazcam(ref.name))
        prn = ((pr - pr.mean()) / pr.std()).astype(np.float32)
        obs = {ref.name: ref.project(X[i][None])[0][0]}
        for f in who:
            if f is ref:
                continue
            center, good = X[i].copy(), False
            for _ in range(3):
                pb = patch(f, center, i)
                if pb is None:
                    break
                pbn = ((pb - pb.mean()) / pb.std()).astype(np.float32)
                (dx, dy), _resp = cv2.phaseCorrelate(prn, pbn, win)
                best = None
                for cc in (center + (dx * e1[i] + dy * e2[i]) * STEP_M, center - (dx * e1[i] + dy * e2[i]) * STEP_M):
                    q = patch(f, cc, i)
                    if q is not None:
                        s = ncc(prn, q)
                        if best is None or s > best[0]:
                            best = (s, cc)
                if best is None:
                    break
                center, good = best[1], best[0] > NCC_MIN
                if np.hypot(dx, dy) < 0.15:
                    break
            if _is_hazcam(f.name):
                st["hazcam_match_tried"] += 1
            if good and np.linalg.norm(center - X[i]) < seed_slide_m:
                obs[f.name] = f.project(center[None])[0][0]
            elif _is_hazcam(f.name):
                st["hazcam_match_failed"] += 1
        while len(obs) >= 2:
            A, bb = np.zeros((3, 3)), np.zeros(3)
            for nm, uvw in obs.items():
                d = byname[nm].ray(uvw)[0]
                Pm = np.eye(3) - np.outer(d, d)
                A += Pm
                bb += Pm @ byname[nm].C
            try:
                Y = np.linalg.solve(A, bb)
            except np.linalg.LinAlgError:
                break
            res = {nm: float(np.linalg.norm(byname[nm].project(Y[None])[0][0] - uvw)) for nm, uvw in obs.items()}
            rel = {nm: r_ / (RESID_MAX_HAZCAM_PX if _is_hazcam(nm) else RESID_MAX_PX) for nm, r_ in res.items()}
            worst = max(rel, key=rel.get)
            if rel[worst] <= 1.0:
                out.append({"i": i, "Y": Y, "frames": list(obs), "res_px": res})
                st["hazcam_kept"] += int(any(_is_hazcam(k) for k in obs))
                break
            if len(obs) <= 2:
                st["hazcam_dropped_residual"] += int(any(_is_hazcam(k) for k in obs))
                break
            st["hazcam_dropped_residual"] += int(_is_hazcam(worst))
            obs.pop(worst)
    return out


# --------------------------------------------------------------------------------------------- fits
def _rotvec_matrix(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K


def fit_rigid(Y: np.ndarray, V: np.ndarray, F: np.ndarray, prior_deg: float = PRIOR_DEG, prior_m: float = PRIOR_M,
              iterations: int = 15, planes: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
              plane_weight: float = 4.0) -> Dict[str, Any]:
    """The small rigid motion (R, t about the points' centroid; X' = R (X - c) + c + t) that brings the surface
    (V, F) onto the points ``Y``: robust (Huber at HUBER_M) point-to-plane, with priors on the motion.  Points more
    than 6 HUBER_M off after the fit count as outliers.  ``planes`` (Y, Q, N): more points Y that must lie on the
    planes through Q (normals N) that move with the model - the vicarious fiducials and surveyed targets, weighted
    ``plane_weight``.  {"R", "t", "c", "n", "inliers", "before_mm", "after_mm"}."""
    c = Y.mean(0)
    Rt, tt = np.eye(3), np.zeros(3)
    nrm, _ = _normals(V, F)

    def resid(Rm, tm):
        Vm = (V - c) @ Rm.T + c + tm
        s = _scene(Vm, F)
        import open3d as o3d
        r = s.compute_closest_points(o3d.core.Tensor(Y.astype(np.float32)))
        q, tid = r["points"].numpy(), r["primitive_ids"].numpy().astype(np.int64)
        nn = nrm[tid] @ Rm.T
        return q, nn, ((Y - q) * nn).sum(1)

    q, nn, r0 = resid(Rt, tt)
    before = np.abs(r0)
    for _ in range(iterations):
        q, nn, r = resid(Rt, tt)
        w = np.where(np.abs(r) < HUBER_M, 1.0, HUBER_M / np.maximum(np.abs(r), 1e-12))
        w[np.abs(r) > 6 * HUBER_M] = 0.0
        sw = np.sqrt(w) / 0.002
        A = np.c_[np.cross(q - c - tt, nn), nn]
        bvec = r * sw
        A = A * sw[:, None]
        if planes is not None and len(planes[0]):
            Yv, Qv, Nv = planes
            Qm = (Qv - c) @ Rt.T + c + tt
            Nm = Nv @ Rt.T
            rv_ = ((Yv - Qm) * Nm).sum(1)
            wv = np.where(np.abs(rv_) < HUBER_M, 1.0, HUBER_M / np.maximum(np.abs(rv_), 1e-12)) * plane_weight
            wv[np.abs(rv_) > 6 * HUBER_M] = 0.0
            sv = np.sqrt(wv) / 0.002
            A = np.vstack([A, np.c_[np.cross(Qm - c - tt, Nm), Nm] * sv[:, None]])
            bvec = np.r_[bvec, rv_ * sv]
        rv = np.array([Rt[2, 1] - Rt[1, 2], Rt[0, 2] - Rt[2, 0], Rt[1, 0] - Rt[0, 1]]) / 2
        Ap = np.diag(np.r_[np.full(3, 1 / np.radians(prior_deg)), np.full(3, 1 / prior_m)])
        x, *_ = np.linalg.lstsq(np.vstack([A, Ap]), np.r_[bvec, -Ap @ np.r_[rv, tt]], rcond=None)
        dR = _rotvec_matrix(x[:3])
        Rt, tt = dR @ Rt, dR @ tt + x[3:]
        if np.linalg.norm(x[3:]) < 1e-6 and np.linalg.norm(x[:3]) < 1e-7:
            break
    _, _, r1 = resid(Rt, tt)
    inl = np.abs(r1) < 6 * HUBER_M
    return {"R": Rt, "t": tt, "c": c, "n": int(len(Y)), "inliers": int(inl.sum()),
            "before_mm": float(1000 * np.median(before[inl])) if inl.any() else None,
            "after_mm": float(1000 * np.median(np.abs(r1[inl]))) if inl.any() else None,
            "rot_deg": float(np.degrees(np.arccos(np.clip((np.trace(Rt) - 1) / 2, -1, 1)))),
            "shift_mm": float(1000 * np.linalg.norm(tt))}


def compose(pose: Dict[str, Any], fit: Dict[str, Any]) -> Dict[str, Any]:
    """The pose with the fit's motion applied to the model: X' = R (X - c) + c + t after X = R_p x + t_p."""
    Rp, tp = pose_matrix(pose)
    R, t, c = fit["R"], fit["t"], fit["c"]
    out = dict(pose)
    out["R_block_from_rnav"] = (R @ Rp).tolist()
    out["t_block_from_rnav"] = (R @ (tp - c) + c + t).tolist()
    return out


def fit_wheels(points: List[Dict[str, Any]], pose: Dict[str, Any], prior_m: float = WHEEL_PRIOR_M) -> Dict[str, Any]:
    """Each wheel's translation (RMECH, m) onto its triangulated points (point-to-plane, prior ``prior_m``).
    {wheel: {"move_m", "n", "before_mm", "after_mm"}} - a wheel with too few points is left where it is."""
    from . import rover_model
    from .rover_deck import MECH_IN_RNAV_M
    import open3d as o3d
    V0, F0, P0, meta = rover_model.load_with_parts(None)
    groups = rover_model.wheel_groups(V0, F0, P0, meta)
    R, t = pose_matrix(pose)
    out = {}
    if not points:
        return out
    Ym = (np.array([p["Y"] for p in points]) - t) @ R - MECH_IN_RNAV_M          # RMECH
    for name, faces in groups.items():
        Fw = F0[faces]
        s = _scene(V0, Fw)
        r = s.compute_closest_points(o3d.core.Tensor(Ym.astype(np.float32)))
        q, tid = r["points"].numpy(), r["primitive_ids"].numpy().astype(np.int64)
        d = np.linalg.norm(Ym - q, axis=1)
        sel = d < 0.04
        # the point is this wheel's only if no other part of the model is nearer
        if sel.sum() < WHEEL_MIN_POINTS:
            continue
        nn, _ = _normals(V0, Fw)
        nn = nn[tid[sel]]
        res = ((Ym[sel] - q[sel]) * nn).sum(1)
        w = np.where(np.abs(res) < HUBER_M, 1.0, HUBER_M / np.maximum(np.abs(res), 1e-12))
        w[np.abs(res) > 0.025] = 0.0
        if (w > 0).sum() < WHEEL_MIN_POINTS:
            continue
        sw = np.sqrt(w) / 0.002
        A = np.vstack([nn * sw[:, None], np.eye(3) / prior_m])
        mv, *_ = np.linalg.lstsq(A, np.r_[res * sw, np.zeros(3)], rcond=None)
        if np.linalg.norm(mv) > WHEEL_MAX_M:
            continue
        after = res - nn @ mv
        k = w > 0
        if np.median(np.abs(after[k])) > np.median(np.abs(res[k])) - 0.0005:
            continue                                             # a move that does not help is not made
        out[name] = {"move_m": [round(float(x), 4) for x in mv], "n": int(k.sum()),
                     "before_mm": round(float(1000 * np.median(np.abs(res[k]))), 2), "after_mm": round(float(1000 * np.median(np.abs(after[k]))), 2)}
    return out


def fit_arm(points: List[Dict[str, Any]], pose: Dict[str, Any]) -> Dict[str, Any]:
    """1.1.0: the stowed arm's rigid move (RMECH: a translation, m, and a rotation vector, rad, about the arm's vertex
    centroid) onto its triangulated points - point-to-plane, Huber, priors ARM_PRIOR_M / ARM_PRIOR_DEG, at most
    ARM_MAX_M / ARM_MAX_DEG, and only when it cuts the median residual.  {} when not made; else {"move": [6 numbers],
    "n", "before_mm", "after_mm", "move_mm", "turn_deg"}."""
    from . import rover_model
    from .rover_deck import MECH_IN_RNAV_M
    import open3d as o3d
    V0, F0, P0, meta = rover_model.load_with_parts(None)
    ag = rover_model.arm_group(F0, P0, meta)
    if not points or not len(ag):
        return {}
    R, t = pose_matrix(pose)
    Ym = (np.array([p["Y"] for p in points]) - t) @ R - MECH_IN_RNAV_M          # RMECH
    Fa = F0[ag]
    c = V0[np.unique(Fa)].mean(axis=0)
    r = _scene(V0, Fa).compute_closest_points(o3d.core.Tensor(Ym.astype(np.float32)))
    q, tid = r["points"].numpy().astype(float), r["primitive_ids"].numpy().astype(np.int64)
    sel = np.linalg.norm(Ym - q, axis=1) < 0.04
    if sel.sum() < ARM_MIN_POINTS:
        return {}
    nn = _normals(V0, Fa)[0][tid[sel]]
    Y, q = Ym[sel], q[sel]
    res = ((Y - q) * nn).sum(1)
    J = np.c_[nn, np.cross(q - c, nn)]                    # d res / d (t, w): n . t + ((q - c) x n) . w
    pri = np.r_[np.full(3, 1.0 / ARM_PRIOR_M), np.full(3, 1.0 / np.radians(ARM_PRIOR_DEG))]
    x = np.zeros(6)
    w = np.ones(len(res))
    for _ in range(4):                                    # Huber, again on the residuals of the move
        e = res - J @ x
        w = np.where(np.abs(e) < HUBER_M, 1.0, HUBER_M / np.maximum(np.abs(e), 1e-12))
        w[np.abs(e) > 0.025] = 0.0
        sw = np.sqrt(w) / 0.002
        x = np.linalg.lstsq(np.vstack([J * sw[:, None], np.diag(pri)]), np.r_[res * sw, np.zeros(6)], rcond=None)[0]
    k = w > 0
    if k.sum() < ARM_MIN_POINTS:
        return {}
    move_m, turn_deg = float(np.linalg.norm(x[:3])), float(np.degrees(np.linalg.norm(x[3:])))
    after = res - J @ x
    if move_m > ARM_MAX_M or turn_deg > ARM_MAX_DEG or np.median(np.abs(after[k])) > np.median(np.abs(res[k])) - 0.0005:
        return {}
    return {"move": [round(float(v), 5) for v in x], "n": int(k.sum()),
            "before_mm": round(float(1000 * np.median(np.abs(res[k]))), 2), "after_mm": round(float(1000 * np.median(np.abs(after[k]))), 2),
            "move_mm": round(1000 * move_m, 1), "turn_deg": round(turn_deg, 2),
            "forward_mm": round(1000 * float(x[0]), 1)}


# 1.1.3 (Christian, 9 Dec 2026: "build the arm fix"): the stowed arm's joint angles fitted to the frames' rover masks.
# On Van Zyl's NCAM00303 the posed model's arm stood a median 4.6 px (p90 14 px) past the mask on terrain - the
# forearm plate's top edge most - and those texels took the terrain's colors.  The fit turns the five joints (about the
# stow pose, NASA's chain: kinematics, no free moves) so that the arm's surface points fall inside the masks' hardware:
# the cost of a point is its distance (px) from the hardware in each frame that has it in view, Huber beyond
# ARM_JOINT_HUBER_PX, with a prior of ARM_JOINT_PRIOR_DEG per joint and at most ARM_JOINT_MAX_DEG.  Taken when the share
# of points outside the hardware by more than 2 px falls by ARM_JOINT_MIN_GAIN or more.  A point behind the body or on
# the arm's own far side falls on hardware and costs nothing: the cost only sees the arm standing out against terrain.
ARM_JOINT_SAMPLES = 6000
ARM_JOINT_PRIOR_DEG = 1.0
ARM_JOINT_MAX_DEG = 3.0
ARM_JOINT_HUBER_PX = 3.0
ARM_JOINT_CAP_PX = 40.0
ARM_JOINT_MIN_GAIN = 0.2
ARM_JOINT_PRIOR_PX2 = 0.5       # the prior's weight: a joint 1 sigma off costs as much as this mean squared px
ARM_JOINT_PRIOR_PX2_FILL = 0.02  # 1.1.4.dev19: the prior with ARM_FILL - the data term is a mean over every arm point, most
#                                  of them on the hardware, so 0.5 held a 1.5 deg joint error in place (rendered test masks)
# 1.1.4.dev19 (Christian, 14 Dec 2026, NLF_0502's rover mask: "two parts on the drill need to come out a little to match
# the images ... an offset that is probably in the arm placement"): the cost above only sees the arm standing OUT
# against terrain, so nothing pulled the model out where the frame shows arm hardware the model does not cover - a
# fit could even shrink the arm's outline into the hardware.  The fit now also costs the other side: the mask's
# hardware within ARM_FILL_BAND_PX of the arm's outline at the stow pose, not covered by the rest of the rover model,
# takes its distance (px) to the posed arm's outline (the arm's triangles drawn), Huber as above, ARM_FILL_WEIGHT of
# the first term.  Taken when the two shares together (outside by more than 2 px; uncovered by more than 2 px) fall by
# ARM_JOINT_MIN_GAIN.  The frames are worked at ARM_FILL_WORK_PX on their long side (distances in full-size px).
# OFF until Christian has looked at the before / after overlays (arm_fit_test_v1, 14 Dec 2026): dev20 goes to the RPV
# runners without it, so their stations' 3D products are unchanged.
ARM_FILL = False
ARM_FILL_BAND_PX = 24.0
ARM_FILL_WEIGHT = 1.0
ARM_FILL_WORK_PX = 640


def frame_masks(block: PathLike, frames: Sequence[Frame]) -> Dict[str, np.ndarray]:
    """{frame name: (H, W) bool, True = rover hardware} from the block's masks (``masks/<name>.png``, > 0 terrain), at the
    frame picture's size.  Frames without a mask are left out."""
    import cv2
    from ..sfm.project import SfmProject
    d = Path(block)
    project = SfmProject.load(d / "colmap" if (d / "colmap").is_dir() else d)
    out = {}
    for f in frames:
        mf = Path(project.masks_dir) / (f.name + ".png")
        if not mf.is_file():
            continue
        m = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        H, W = f.image.shape[:2]
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        out[f.name] = m == 0
    return out


def _arm_samples(n: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """(points on the stowed arm, RMECH (n, 3); their link 0-4) by area."""
    from . import rover_model
    V0, F0, P0, meta = rover_model.load_with_parts(None)
    Fa = F0[rover_model.arm_group(F0, P0, meta)]
    if not len(Fa):
        return np.zeros((0, 3)), np.zeros(0, int)
    _, area = _normals(V0, Fa)
    rng = np.random.default_rng(seed)
    ti = rng.choice(len(Fa), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    m = u + v > 1
    u[m], v[m] = 1 - u[m], 1 - v[m]
    a, b, c = V0[Fa[:, 0]], V0[Fa[:, 1]], V0[Fa[:, 2]]
    X = a[ti] + u[:, None] * (b - a)[ti] + v[:, None] * (c - a)[ti]
    return X, rover_model.arm_vertex_links(X)


ARM_FILL_MAX_FRAMES = 8         # the frames with the most arm hardware near the arm's outline


def _B(pose: Dict[str, Any]) -> np.ndarray:
    """4 x 4: RMECH to the block (rover_deck.mech_to_block)."""
    from .rover_deck import MECH_IN_RNAV_M
    R, t = pose_matrix(pose)
    B = np.eye(4)
    B[:3, :3] = R
    B[:3, 3] = R @ np.asarray(MECH_IN_RNAV_M, float) + t
    return B


def cast_silhouette(f: "Frame", scenes, k: float, shape, box=None, motions=None) -> np.ndarray:
    """1.1.4.dev19: a bool picture (at ``k`` of the frame's size, in ``box`` (y0, y1, x0, x1) if given) of where the
    triangles of ``scenes`` (Open3D raycasting scenes) are hit by the frame's rays - a solid silhouette (filling the
    triangles in one OpenCV call cancels where they overlap).  ``motions``: one 4 x 4 block motion per scene, applied to
    its triangles (the rays are moved by its inverse)."""
    import open3d as o3d
    h, w = shape
    y0, y1, x0, x1 = box if box is not None else (0, h, 0, w)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    uv = np.stack([(xx.ravel() + 0.5) / k - 0.5, (yy.ravel() + 0.5) / k - 0.5], axis=1)
    d = f.ray(uv)
    hit = np.zeros(len(d), bool)
    for i, sc in enumerate(scenes):
        o, dd = np.broadcast_to(f.C, d.shape), d
        if motions is not None:
            Gi = np.linalg.inv(motions[i])
            o = o @ Gi[:3, :3].T + Gi[:3, 3]
            dd = d @ Gi[:3, :3].T
        r = sc.cast_rays(o3d.core.Tensor(np.hstack([o, dd]).astype(np.float32)))
        hit |= np.isfinite(r["t_hit"].numpy())
    return hit.reshape(y1 - y0, x1 - x0)


def pose_silhouette(f: "Frame", pose: Dict[str, Any], k: float = 1.0, shape=None) -> np.ndarray:
    """1.1.4.dev19: the whole rover model at ``pose`` (its moves - wheels, arm joints - included) through frame ``f``: a
    solid bool silhouette at ``k`` of the frame's size (for the fit's checks and the before / after overlays)."""
    from . import rover_model
    _, _, _, meta = rover_model.load_with_parts(None)
    V, F, _ = model_block(pose, list(meta["parts"]))
    if shape is None:
        H, W = f.image.shape[:2]
        shape = (max(1, int(round(H * k))), max(1, int(round(W * k))))
    return cast_silhouette(f, [_scene(V, F)], k, shape)


class _ArmFill:
    """1.1.4.dev19: the second side of the arm's joint fit - the mask's arm hardware the posed arm does not cover (see
    ARM_FILL).  Per frame (at ARM_FILL_WORK_PX): the hardware pixels within ARM_FILL_BAND_PX of the stow-pose arm's
    outline that the rest of the rover model does not cover; :meth:`dists` gives their distances (full-size px) to the
    arm's outline at joint corrections ``d``.  The arm is ray cast link by link (each link rigid: the rays are moved,
    not the triangles)."""

    def __init__(self, frames: Sequence["Frame"], masks: Dict[str, np.ndarray], pose: Dict[str, Any], stow: np.ndarray):
        import cv2
        from . import rover_model
        from .rover_deck import mech_to_block
        self.ok = False
        self.pose, self.stow = pose, stow
        V0, F0, P0, meta = rover_model.load_with_parts(None)
        Fa = F0[rover_model.arm_group(F0, P0, meta)]
        if not len(Fa):
            return
        Vb = mech_to_block(V0, pose)
        flink = rover_model.arm_vertex_links(V0[Fa[:, 0]])
        self.scenes = [_scene(Vb, Fa[flink == i]) for i in range(5) if (flink == i).any()]
        self.links = [i for i in range(5) if (flink == i).any()]
        self.B = _B(pose)
        others = [p for p in meta["parts"] if p != "arm"]
        Vo, Fo, _ = model_block(pose, others)
        other_scene = [_scene(Vo, Fo)]
        cand = []
        for f in frames:
            m = masks.get(f.name)
            if m is None:
                continue
            H, W = m.shape
            kk = min(1.0, ARM_FILL_WORK_PX / float(max(H, W)))
            h, w = max(1, int(round(H * kk))), max(1, int(round(W * kk)))
            sil0 = cast_silhouette(f, self.scenes, kk, (h, w))
            if not sil0.any():
                continue
            r = max(1, int(round(ARM_FILL_BAND_PX * kk)))
            band = cv2.dilate(sil0.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
            ys, xs = np.nonzero(band)
            y0, y1 = max(0, ys.min() - r), min(h, ys.max() + r + 1)
            x0, x1 = max(0, xs.min() - r), min(w, xs.max() + r + 1)
            box = (y0, y1, x0, x1)
            hw = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)[y0:y1, x0:x1] > 0
            other = cast_silhouette(f, other_scene, kk, (h, w), box)
            roi = band[y0:y1, x0:x1] & hw & (~other | sil0[y0:y1, x0:x1])
            if roi.sum() < 50:
                continue
            cand.append({"f": f, "k": kk, "shape": (h, w), "box": box, "roi": roi})
        cand.sort(key=lambda v: -int(v["roi"].sum()))
        self.views = cand[:ARM_FILL_MAX_FRAMES]
        self.ok = bool(self.views)

    def motions(self, d) -> List[np.ndarray]:
        from . import rover_model
        T = rover_model.arm_link_transforms(rover_model.arm_model_angles_deg(self.stow + np.asarray(d, float)))
        Bi = np.linalg.inv(self.B)
        return [self.B @ T[i] @ Bi for i in self.links]

    def dists(self, d) -> np.ndarray:
        import cv2
        G = self.motions(d)
        out = []
        for v in self.views:
            sil = cast_silhouette(v["f"], self.scenes, v["k"], v["shape"], v["box"], G)
            dt = cv2.distanceTransform((~sil).astype(np.uint8), cv2.DIST_L2, 3)
            out.append(np.minimum(dt[v["roi"]] / v["k"], ARM_JOINT_CAP_PX))
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


def fit_arm_joints(frames: Sequence[Frame], masks: Dict[str, np.ndarray], pose: Dict[str, Any],
                   label_deg: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """The stowed arm's joint corrections (deg, about the stow pose) that put its surface inside the frames' rover
    masks.  {} when not made (no arm chain, an arm not stowed, too few points in view); else {"deg": [5], "taken",
    "outside_share_before", "outside_share_after", "median_px_before", "median_px_after", "points", "frames"}."""
    import cv2
    from scipy.optimize import minimize
    from . import rover_model
    from .rover_deck import mech_to_block
    if not rover_model.arm_chain_available() or not masks:
        return {}
    if label_deg is not None and not rover_model.arm_is_stowed(label_deg):
        return {"taken": False, "why": "the arm is not stowed"}
    X0, links = _arm_samples(ARM_JOINT_SAMPLES)
    if not len(X0):
        return {}
    stow = np.asarray(rover_model.ARM_LABEL_STOW_DEG, float)
    use = []
    for f in frames:
        m = masks.get(f.name)
        if m is None:
            continue
        dt = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
        use.append((f, np.minimum(dt, ARM_JOINT_CAP_PX), m.shape))

    def posed(d):
        T = rover_model.arm_link_transforms(rover_model.arm_model_angles_deg(stow + d))
        X = np.array(X0, copy=True)
        for k, Tk in enumerate(T):
            s_ = links == k
            X[s_] = X0[s_] @ Tk[:3, :3].T + Tk[:3, 3]
        return mech_to_block(X, pose)

    def dists(d):
        Xb = posed(d)
        out = []
        for f, dt, (H, W) in use:
            uv, ok = f.project(Xb)
            ok &= np.isfinite(uv).all(1)
            ok[ok] &= (uv[ok, 0] >= 0) & (uv[ok, 0] < W - 1) & (uv[ok, 1] >= 0) & (uv[ok, 1] < H - 1)
            if ok.any():
                out.append(dt[np.rint(uv[ok, 1]).astype(int), np.rint(uv[ok, 0]).astype(int)])
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    fill = _ArmFill(frames, masks, pose, stow) if ARM_FILL else None
    if fill is not None and not fill.ok:
        fill = None

    def huber(e):
        return np.where(e <= ARM_JOINT_HUBER_PX, 0.5 * e * e, ARM_JOINT_HUBER_PX * (e - 0.5 * ARM_JOINT_HUBER_PX))

    def cost(d):
        e = dists(d)
        if not len(e):
            return 1e9
        c = float(huber(e).mean())
        if fill is not None:
            g = fill.dists(d)
            if len(g):
                c += ARM_FILL_WEIGHT * float(huber(g).mean())
        w = ARM_JOINT_PRIOR_PX2_FILL if fill is not None else ARM_JOINT_PRIOR_PX2
        return c + w * float(np.sum((np.asarray(d) / ARM_JOINT_PRIOR_DEG) ** 2))

    e0 = dists(np.zeros(5))
    if len(e0) < 200:
        return {"taken": False, "why": f"{len(e0)} arm points in view"}
    best = minimize(cost, np.zeros(5), method="Nelder-Mead",
                    options={"initial_simplex": np.vstack([np.zeros(5), 0.7 * np.eye(5)]), "xatol": 0.02, "fatol": 1e-6,
                             "maxiter": 600})
    d = np.clip(best.x, -ARM_JOINT_MAX_DEG, ARM_JOINT_MAX_DEG)
    e1 = dists(d)
    out0, out1 = float(np.mean(e0 > 2.0)), float(np.mean(e1 > 2.0))
    rec = {"deg": [round(float(x), 3) for x in d], "points": int(len(e0)), "frames": len(use),
           "outside_share_before": round(out0, 4), "outside_share_after": round(out1, 4),
           "outside_median_px_before": round(float(np.median(e0[e0 > 0])) if (e0 > 0).any() else 0.0, 2),
           "outside_median_px_after": round(float(np.median(e1[e1 > 0])) if (e1 > 0).any() else 0.0, 2)}
    bad0, bad1 = out0, out1
    if fill is not None:
        g0, g1 = fill.dists(np.zeros(5)), fill.dists(d)
        un0 = float(np.mean(g0 > 2.0)) if len(g0) else 0.0
        un1 = float(np.mean(g1 > 2.0)) if len(g1) else 0.0
        rec.update({"uncovered_share_before": round(un0, 4), "uncovered_share_after": round(un1, 4),
                    "uncovered_pixels": int(len(g0)), "two_sided": True})
        bad0, bad1 = out0 + un0, out1 + un1
    rec["taken"] = bool(bad0 > 0 and bad1 <= (1.0 - ARM_JOINT_MIN_GAIN) * bad0 and np.all(np.abs(best.x) <= ARM_JOINT_MAX_DEG + 1e-9))
    if not rec["taken"]:
        rec["why"] = "not enough better" if np.all(np.abs(best.x) <= ARM_JOINT_MAX_DEG + 1e-9) else "beyond the limit"
    return rec


def vf_find(frames: Sequence[Frame], pose: Dict[str, Any], scene) -> Dict[str, Any]:
    """The vicarious fiducials and surveyed targets (RNAV, ``VF_FILE``) where ``pose`` puts them, triangulated from
    the frames.  {"names", "Y" (block, the points found), "Q" (block, the fiducials at ``pose``), "N" (block, the
    model's normal there)} - Y on the plane (Q, N) when the pose is right."""
    import open3d as o3d
    if not VF_FILE.is_file():
        return {"names": [], "Y": np.zeros((0, 3)), "Q": np.zeros((0, 3)), "N": np.zeros((0, 3))}
    pts = json.loads(VF_FILE.read_text(encoding="utf-8"))["points"]
    names = list(pts)
    Xn = np.array([pts[k]["rnav_m"] for k in names], float)
    R, t = pose_matrix(pose)
    X = Xn @ R.T + t
    V, F, _ = model_block(pose, ("body", "arm_base"))
    nrm, _ = _normals(V, F)
    sc = _scene(V, F)
    r = sc.compute_closest_points(o3d.core.Tensor(X.astype(np.float32)))
    n = nrm[r["primitive_ids"].numpy().astype(np.int64)]
    found = [p for p in triangulate(frames, X, n, scene, seed_slide_m=0.012, visible_tol_m=0.02) if max(p["res_px"].values()) <= 2.5]
    idx = [p["i"] for p in found]
    return {"names": [names[i] for i in idx], "Y": np.array([p["Y"] for p in found]).reshape(-1, 3),
            "Q": X[idx].reshape(-1, 3), "N": n[idx].reshape(-1, 3), "Xn": Xn[idx].reshape(-1, 3), "Nn": (n[idx] @ R).reshape(-1, 3)}


def vf_residual_mm(vf: Dict[str, Any], pose: Dict[str, Any]) -> Optional[float]:
    """The found fiducials against their own positions at ``pose``, along their surfaces' normals (median, mm)."""
    if not len(vf["Y"]):
        return None
    R, t = pose_matrix(pose)
    d = np.abs((((vf["Y"] - t) @ R) - vf["Xn"]) * vf["Nn"]).sum(1)
    return round(1000 * float(np.median(d)), 2)


# --------------------------------------------------------------------------------------------- the surveyed targets
# Christian, 29 Nov 2026: "Use the fiducials and vf to accurately align the rover in the primary images."  The body
# fit above is point-to-plane, and the deck is mostly one plane: it holds the rover's tilt and height and little of
# where it sits along the deck.  Against the surveyed deck targets found in the frames, the label placement stood
# 4.6-8.9 full-resolution px off (2-4 mm at the targets) at four stations and the body fit 2.9-8.9 px.  The targets
# are found here by the point symmetry of their quadrant pattern (the detector of the deck studies,
# rpp_studies.calibration.fiducials.detect_target) and the pose is solved with them: their reprojection in every
# primary frame that shows one (the frames' aligned poses held), together with the body's planes and the VF planes.
TARGET_FULL_WIDTH_PX = 5120.0   # the Navcam's full-resolution width: the detector's sizes are in those pixels
TARGET_SYM_RADIUS_PX, TARGET_MIN_RADIUS = 14.0, 5
TARGET_SEARCH_PX, TARGET_REFINE_PX = 14.0, 5.0
TARGET_MAX_COST, TARGET_MIN_SD, TARGET_MAX_CORNER_PX = 0.30, 8.0, 0.75
TARGET_MIN_OBS, TARGET_MIN_NAMES = 6, 3
TARGET_SIGMA_PX, BODY_SIGMA_M = 1.0, 0.002
TARGET_REJECT_PX = 6.0


def _sym_cost(g: np.ndarray, cx: int, cy: int, R: int) -> Tuple[float, float]:
    p = g[cy - R:cy + R + 1, cx - R:cx + R + 1]
    if p.shape != (2 * R + 1, 2 * R + 1):
        return 9.0, 0.0
    sd = float(p.std())
    if sd < TARGET_MIN_SD:
        return 9.0, sd
    q = p[::-1, ::-1]
    pz, qz = p - p.mean(), q - q.mean()
    return 1.0 - float((pz * qz).sum() / np.sqrt((pz * pz).sum() * (qz * qz).sum() + 1e-9)), sd


def detect_target(gray: np.ndarray, x: float, y: float, scale: float, search_full_px: float) -> Optional[Tuple[float, float]]:
    """The center of a quadrant target near pixel (x, y): the window that best matches its own half turn, to
    sub-pixel by the phase correlation of the window with its half turn, then ``cv2.cornerSubPix`` where that stays
    at the symmetry center.  None: no symmetric, contrasted window, or the best one on the search border."""
    import cv2
    g = gray if gray.dtype == np.float32 else gray.astype(np.float32)
    R = max(TARGET_MIN_RADIUS, int(round(TARGET_SYM_RADIUS_PX * scale)))
    S = int(round(search_full_px * scale)) + 2
    x0, y0 = int(round(x)), int(round(y))
    C = np.full((2 * S + 1, 2 * S + 1), 9.0)
    for j, dy in enumerate(range(-S, S + 1)):
        for i, dx in enumerate(range(-S, S + 1)):
            C[j, i] = _sym_cost(g, x0 + dx, y0 + dy, R)[0]
    j, i = np.unravel_index(int(np.argmin(C)), C.shape)
    if C[j, i] > TARGET_MAX_COST or not (0 < i < 2 * S and 0 < j < 2 * S):
        return None
    xi, yi = x0 + i - S, y0 + j - S
    p = g[yi - R:yi + R + 1, xi - R:xi + R + 1].astype(np.float64)
    win = cv2.createHanningWindow((p.shape[1], p.shape[0]), cv2.CV_64F)
    (sx, sy), _ = cv2.phaseCorrelate(np.ascontiguousarray(p[::-1, ::-1]), p, win)
    if abs(sx) > 2.0 or abs(sy) > 2.0:
        sx = sy = 0.0
    xs, ys = xi + 0.5 * sx, yi + 0.5 * sy
    w = max(3, R // 2)
    cs = cv2.cornerSubPix(g, np.array([[[xs, ys]]], np.float32), (w, w), (-1, -1),
                          (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001))[0, 0]
    if float(np.hypot(cs[0] - xs, cs[1] - ys)) <= TARGET_MAX_CORNER_PX:
        xs, ys = float(cs[0]), float(cs[1])
    return float(xs), float(ys)


def surveyed_targets() -> Tuple[List[str], np.ndarray]:
    """(names, RNAV m) of the surveyed deck targets of ``VF_FILE``."""
    if not VF_FILE.is_file():
        return [], np.zeros((0, 3))
    pts = json.loads(VF_FILE.read_text(encoding="utf-8"))["points"]
    names = [k for k, v in pts.items() if v.get("kind") == "surveyed target"]
    return names, np.array([pts[k]["rnav_m"] for k in names], float).reshape(-1, 3)


def find_targets(frames: Sequence[Frame], pose: Dict[str, Any], search_full_px: float) -> List[Tuple[int, int, float, float, float]]:
    """The surveyed targets in the frames, sought where ``pose`` puts them: [(frame, target, x, y, scale)], the
    pixel in the frame's own picture and its scale against the full resolution."""
    names, Xn = surveyed_targets()
    if not names:
        return []
    R, t = pose_matrix(pose)
    out = []
    for fi, f in enumerate(frames):
        uv, ok = f.project(Xn @ R.T + t)
        h, w = f.image.shape
        s = w / TARGET_FULL_WIDTH_PX
        for j in range(len(names)):
            if ok[j] and 25 < uv[j, 0] < w - 25 and 25 < uv[j, 1] < h - 25:
                d = detect_target(f.image, uv[j, 0], uv[j, 1], s, search_full_px)
                if d is not None:
                    out.append((fi, j, d[0], d[1], s))
    return out


def target_residuals(frames: Sequence[Frame], obs, pose: Dict[str, Any]) -> np.ndarray:
    """(n, 2) full-resolution px: where ``pose`` puts each found target less where it was found."""
    _, Xn = surveyed_targets()
    R, t = pose_matrix(pose)
    out = np.zeros((len(obs), 2))
    for k, (fi, j, x, y, s) in enumerate(obs):
        uv, _ = frames[fi].project((R @ Xn[j] + t)[None])
        out[k] = (uv[0, 0] - x) / s, (uv[0, 1] - y) / s
    return out


def _rms(a: np.ndarray) -> Optional[float]:
    return round(float(np.sqrt((np.asarray(a) ** 2).sum(axis=1).mean())), 2) if len(a) else None


def solve_with_targets(frames: Sequence[Frame], obs, pose: Dict[str, Any], body_Y: np.ndarray, V: np.ndarray, F: np.ndarray,
                       base: Dict[str, Any], planes=None) -> Dict[str, Any]:
    """The pose (a small motion of ``pose``) that puts the surveyed targets where the frames show them
    (TARGET_SIGMA_PX) and keeps the body's triangulated points on the model's surfaces (BODY_SIGMA_M; the model
    (V, F) is at ``base``) and the fiducial planes; robust (soft L1).  The pose."""
    import open3d as o3d
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as Rot
    _, Xn = surveyed_targets()
    R0, t0 = pose_matrix(pose)
    Rb, tb = pose_matrix(base)
    M = R0 @ Rb.T                                               # the model at ``base`` -> at ``pose``
    c = (Xn[[o_[1] for o_ in obs]] @ R0.T + t0).mean(axis=0)
    q = nn = None
    if len(body_Y):
        Vp = (V - tb) @ M.T + t0
        r = _scene(Vp, F).compute_closest_points(o3d.core.Tensor(body_Y.astype(np.float32)))
        q, tid = r["points"].numpy().astype(float), r["primitive_ids"].numpy().astype(np.int64)
        nn = _normals(Vp, F)[0][tid]
        keep = np.abs(((body_Y - q) * nn).sum(1)) < 6 * HUBER_M
        q, nn, Yb = q[keep], nn[keep], body_Y[keep]
    Pt = Xn[[o_[1] for o_ in obs]] @ R0.T + t0
    xy = np.array([[o_[2], o_[3]] for o_ in obs])
    sc = np.array([o_[4] for o_ in obs])

    def fun(x):
        dR = Rot.from_rotvec(x[:3]).as_matrix()
        out = []
        for k, (fi, *_r) in enumerate(obs):
            uv, _ = frames[fi].project((dR @ (Pt[k] - c) + c + x[3:])[None])
            out += [(uv[0, 0] - xy[k, 0]) / sc[k] / TARGET_SIGMA_PX, (uv[0, 1] - xy[k, 1]) / sc[k] / TARGET_SIGMA_PX]
        res = [np.array(out)]
        if q is not None and len(q):
            qm = (q - c) @ dR.T + c + x[3:]
            res.append(((Yb - qm) * (nn @ dR.T)).sum(1) / BODY_SIGMA_M)
        if planes is not None and len(planes[0]):
            Yv, Qv, Nv = planes                                 # the fiducial planes at ``base``
            Qm = ((Qv - tb) @ M.T + t0 - c) @ dR.T + c + x[3:]
            res.append(((Yv - Qm) * ((Nv @ M.T) @ dR.T)).sum(1) / (BODY_SIGMA_M / 2))
        return np.concatenate(res)
    sol = least_squares(fun, np.zeros(6), loss="soft_l1", f_scale=1.5, x_scale=[1e-3] * 3 + [1e-3] * 3)
    dR = Rot.from_rotvec(sol.x[:3]).as_matrix()
    out = dict(pose)
    out["R_block_from_rnav"] = (dR @ R0).tolist()
    out["t_block_from_rnav"] = (dR @ (t0 - c) + c + sol.x[3:]).tolist()
    return out


# --------------------------------------------------------------------------------------------- the station
def primary_frames(st: Dict[str, Any]) -> List[str]:
    """The station's primary Navcam frames - those of its own sol (the sol in its name, else its first sol) - and
    (3 Dec 2026, FIT_HAZCAM) its front Hazcam frames of that sol.
    Christian, 28 Nov 2026: "The rover model relative to the terrain should be set from the attitudes and positions
    of primary images.  The site frame positions are not accurate enough": the placement takes the aligned poses of
    these frames only (at Sol0052 the frames of sols 54-64 at the same drive carry label poses 0.2-0.5 deg off)."""
    import re
    m = re.match(r"Sol(\d+)", str(st.get("station", "")))
    sol = int(m.group(1)) if m else (int(st["sols"][0]) if st.get("sols") else None)
    names = [n for n in st.get("images", []) if n[:1].upper() in "N" + FIT_HAZCAM]
    if sol is None:
        return names
    own = [n for n in names if n[4:8].isdigit() and int(n[4:8]) == sol]
    return own or names


def _is_hazcam(name: str) -> bool:
    return bool(FIT_HAZCAM) and str(name)[:1].upper() in FIT_HAZCAM


def _hazcam_point(p: Dict[str, Any]) -> bool:
    """A triangulated point that a Hazcam frame observed."""
    return any(_is_hazcam(k) for k in p.get("frames", p.get("res_px", {})))


def _station_frames(out: Path, block: Optional[PathLike] = None) -> List[str]:
    for f in (out / "station.json", out.parent / "station.json"):
        if f.is_file():
            st = json.loads(f.read_text(encoding="utf-8"))
            names = primary_frames(st)
            if block is not None and FIT_HAZCAM and not any(_is_hazcam(n) for n in names):
                names += station_hazcam_frames(block, st)
            return names
    return []


def station_hazcam_frames(block: PathLike, st: Dict[str, Any]) -> List[str]:
    """1.1.1 (4 Dec 2026: the remakes' rover fits had ``hazcam_points.frames`` empty - station.json lists the station's
    Navcam frames only): the block's front Hazcam frames (FIT_HAZCAM) of the station's own sol, site and drive, by
    name (``<eye>_<sol 4>_..._N<site 3><drive 4>FHAZ...``), from the block's images folder."""
    import re
    m = re.match(r"Sol(\d+)", str(st.get("station", "")))
    sol = int(m.group(1)) if m else (int(st["sols"][0]) if st.get("sols") else None)
    site, drive = st.get("site"), st.get("drive")
    km = re.search(r"S(\d+)D(\d+)", str(st.get("station", "")))
    if (site is None or drive is None) and km:
        site, drive = int(km.group(1)), int(km.group(2))
    d = Path(block)
    d = d / "colmap" if (d / "colmap").is_dir() else d
    out = []
    for f in sorted(d.glob("images*/*")) if not (d / "images").is_dir() else sorted((d / "images").iterdir()):
        n = f.name
        if not _is_hazcam(n) or "HAZ" not in n.upper():
            continue
        if sol is not None and not (n[4:8].isdigit() and int(n[4:8]) == sol):
            continue
        ms = re.search(r"_N(\d{3})(\d{4})[A-Z]HAZ", n)
        if site is not None and drive is not None and ms and (int(ms.group(1)), int(ms.group(2))) != (int(site), int(drive)):
            continue
        out.append(n)
    return out


def fit_station(block: PathLike, out_dir: PathLike, frames: Optional[Sequence[Frame]] = None,
                samples: int = SAMPLES, seed: int = 0) -> Dict[str, Any]:
    """Place the rover model on the station's frames (see the module), and write ``rover_deck.json`` and
    ``rover_fit.json`` in ``out_dir`` (the rover-shown run's folder).  Returns the record."""
    from .rover_deck import DECK_JSON
    t0 = time.time()
    out = Path(out_dir)
    deck_f, label_f = out / DECK_JSON, out / LABEL_DECK_JSON
    if not deck_f.is_file():
        raise FileNotFoundError(f"{deck_f}: no rover pose (rpp mesh --rover)")
    if "fit" not in json.loads(deck_f.read_text(encoding="utf-8")) or not label_f.is_file():
        # the mesh step's label fit (new, or made again since the last fit): the starting point from now on
        label_f.write_text(deck_f.read_text(encoding="utf-8"), encoding="utf-8")
    base = json.loads(label_f.read_text(encoding="utf-8"))
    base.pop("moves", None)
    if frames is None:
        frames = frames_from_block(block, _station_frames(out, block))
    rec: Dict[str, Any] = {"version": ROVER_FIT_VERSION, "stamp": model_stamp(), "frames": [f.name for f in frames],
                           "label_pose": {k: base[k] for k in ("R_block_from_rnav", "t_block_from_rnav")}}
    if len(frames) < 2:
        rec["result"] = "too few frames - the label placement kept"
        return _write(out, base, rec, t0)
    parts_all = ("body", "arm", "arm_base", "suspension", "wheels", "antenna")
    V, F, P = model_block(base, parts_all, moves=False)
    scene = _scene(V, F)
    nrm, area = _normals(V, F)
    from . import rover_model
    pidx = rover_model.part_index()
    rng = np.random.default_rng(seed)
    ti = rng.choice(len(F), samples, p=area / area.sum())
    u, v = rng.random(samples), rng.random(samples)
    m = u + v > 1
    u[m], v[m] = 1 - u[m], 1 - v[m]
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    X = a[ti] + u[:, None] * (b - a)[ti] + v[:, None] * (c - a)[ti]
    hz_stats: Dict[str, int] = {}
    pts = triangulate(frames, X, nrm[ti], scene, stats=hz_stats)
    for p in pts:
        p["part"] = P[ti[p["i"]]]
    rec["points"] = len(pts)
    # the frames' residuals on the rover: a frame whose aligned pose disagrees with the others shows here
    per: Dict[str, List[float]] = {}
    for p in pts:
        for k, r in p["res_px"].items():
            per.setdefault(k, []).append(r)
    rec["frame_residual_px"] = {k: round(float(np.median(v_)), 2) for k, v_ in per.items()}
    rec["frames_flagged"] = [k for k, v_ in rec["frame_residual_px"].items() if v_ > FRAME_FLAG_PX]
    # 1. the placement on the body (the Navcams' points only - FIT_HAZCAM)
    body = [p for p in pts if p["part"] in [pidx[x] for x in PLACE_PARTS] and not _hazcam_point(p)]
    rec["hazcam_points"] = {"frames": [f.name for f in frames if _is_hazcam(f.name)],
                            "points": int(sum(_hazcam_point(p) for p in pts)),
                            "arm": int(sum(_hazcam_point(p) and p["part"] == pidx["arm"] for p in pts)),
                            "wheels": int(sum(_hazcam_point(p) and p["part"] in (pidx["wheels"], pidx["suspension"]) for p in pts)),
                            "lost_at": hz_stats}                # z89: where the Hazcam observations were lost
    nav = [f for f in frames if not _is_hazcam(f.name)]
    pose = dict(base)
    try:
        vf = vf_find(nav, base, scene)
    except Exception as e:                                        # noqa: BLE001 - the fit without the fiducials
        log.warning("rover fit: the fiducials not found (%s: %s)", type(e).__name__, e)
        vf = {"names": [], "Y": np.zeros((0, 3)), "Q": np.zeros((0, 3)), "N": np.zeros((0, 3))}
    if len(body) >= PLACE_MIN_POINTS:
        fb = np.isin(P, [pidx[x] for x in PLACE_PARTS])
        # the fiducials (tied to the survey) weigh as much as twice all the body points together: the body's own
        # shape errors (NASA's model) must not turn the placement away from them
        wvf = max(4.0, VF_SHARE * len(body) / max(len(vf["names"]), 1))
        fit = fit_rigid(np.array([p["Y"] for p in body]), V, F[fb], planes=(vf["Y"], vf["Q"], vf["N"]), plane_weight=wvf)
        rec["placement"] = {k: (round(v_, 3) if isinstance(v_, float) else v_) for k, v_ in fit.items() if k not in ("R", "t", "c")}
        rec["placement"]["shift_at_points_mm"] = round(float(1000 * np.linalg.norm(fit["t"])), 2)
        new = compose(base, fit)
        v0, v1 = vf_residual_mm(vf, base), vf_residual_mm(vf, new)
        rec["vf_check"] = {"n": len(vf["names"]), "median_mm_label": v0, "median_mm_fit": v1, "names": vf["names"]}
        if fit["rot_deg"] > ACCEPT_MAX_DEG or np.linalg.norm(fit["t"]) > ACCEPT_MAX_M:
            rec["placement"]["taken"] = False
            log.warning("rover fit: the placement correction (%.2f deg, %.1f mm) is too large - the label placement kept",
                        fit["rot_deg"], 1000 * np.linalg.norm(fit["t"]))
        elif v0 is not None and len(vf["names"]) >= VF_MIN and v1 > v0 + VF_WORSE_MM:
            rec["placement"]["taken"] = False                     # traceability: the fiducials must not get worse
            log.warning("rover fit: the fiducials agree less with the fit (%.2f -> %.2f mm) - the label placement kept", v0, v1)
        else:
            pose = new
            rec["placement"]["taken"] = True
    else:
        rec["placement"] = {"taken": False, "n": len(body), "why": f"fewer than {PLACE_MIN_POINTS} body points"}
    # the surveyed targets in the frames: the pose solved with them (and the body's and the fiducials' planes)
    try:
        rec["targets"] = _with_targets(nav, base, pose, body, V, F[np.isin(P, [pidx[x] for x in PLACE_PARTS])], vf)
        if rec["targets"].get("taken"):
            pose = rec["targets"].pop("pose")
            rec["vf_check"] = dict(rec.get("vf_check") or {}, median_mm_targets=vf_residual_mm(vf, pose))
        rec["targets"].pop("pose", None)
    except Exception as e:                                        # noqa: BLE001 - the placement of before stands
        rec["targets"] = {"taken": False, "error": f"{type(e).__name__}: {e}"}
    # 4. the wheels at the new placement
    wh = [p for p in pts if p["part"] in (pidx["wheels"], pidx["suspension"])]
    moves = fit_wheels(wh, pose)
    rec["wheels"] = moves
    if moves:
        pose["moves"] = {k: v_["move_m"] for k, v_ in moves.items()}
    # 5. (1.1.0) the stowed arm at the new placement
    try:
        arm = fit_arm([p for p in pts if p["part"] == pidx["arm"]], pose)
    except Exception as e:                                        # noqa: BLE001 - the arm where the model has it
        arm = {"error": f"{type(e).__name__}: {e}"}
    rec["arm"] = arm
    # 6. (1.1.3) the arm's joints on the masks - in place of the rigid move (kinematics only, Christian 7 Dec)
    try:
        label_arm = label_hga = None
        for fs_ in (out / "frame_states.json", out.parent / "frame_states.json"):
            if fs_.is_file() and frames:                          # the label's arm angles (rover_photogrammetry.ibr.frame_state)
                try:
                    sts = json.loads(fs_.read_text(encoding="utf-8"))
                    sts = sts.get("frames", sts) if isinstance(sts, dict) else {}
                    label_arm = next((sts[Path(f.name).stem].get("arm_deg") for f in frames
                                      if isinstance(sts.get(Path(f.name).stem), dict) and sts[Path(f.name).stem].get("arm_deg")), None)
                    label_hga = next((sts[Path(f.name).stem].get("hga_deg") for f in frames
                                      if isinstance(sts.get(Path(f.name).stem), dict) and sts[Path(f.name).stem].get("hga_deg")), None)
                except Exception:                                 # noqa: BLE001 - no label state: taken as stowed
                    label_arm = None
                break
        aj = fit_arm_joints(frames, frame_masks(block, frames), pose, label_arm)
    except Exception as e:                                        # noqa: BLE001 - the arm as the model has it
        aj = {"taken": False, "error": f"{type(e).__name__}: {e}"}
    rec["arm_joints"] = aj
    # 7. (1.1.4) the high-gain antenna at its label's pose, when that is not the pose the model is built in
    try:
        from .rover_model import HGA_GROUP, HGA_PARKED_LABEL_DEG, hga_label_differs
        rec["hga"] = {"label_deg": None if label_hga is None else [round(float(x), 2) for x in label_hga],
                      "parked_deg": list(HGA_PARKED_LABEL_DEG), "posed": bool(hga_label_differs(label_hga))}
        if rec["hga"]["posed"]:
            pose["moves"] = dict(pose.get("moves") or {}, **{HGA_GROUP: [float(label_hga[0]), float(label_hga[1])]})
            log.warning("rover fit: the high-gain antenna's label reads %s deg, not the parked %s - the antenna is turned to it "
                        "(the sense of the angles away from the parked pose is not checked on images)", rec["hga"]["label_deg"],
                        list(HGA_PARKED_LABEL_DEG))
    except Exception as e:                                        # noqa: BLE001 - the antenna as the model has it
        rec["hga"] = {"error": f"{type(e).__name__}: {e}"}
    if aj.get("taken"):
        from .rover_model import ARM_JOINTS_GROUP
        pose["moves"] = dict(pose.get("moves") or {}, **{ARM_JOINTS_GROUP: aj["deg"]})
    elif arm.get("move"):
        from .rover_model import ARM_GROUP
        pose["moves"] = dict(pose.get("moves") or {}, **{ARM_GROUP: arm["move"]})
    pose["fit"] = {"by": "rover_photogrammetry.ibr.rover_fit", "version": ROVER_FIT_VERSION, "stamp": rec["stamp"],
                   "placement_taken": bool(rec["placement"].get("taken")), "targets_taken": bool((rec.get("targets") or {}).get("taken"))}
    rec["result"] = ("placed on the surveyed targets" if (rec.get("targets") or {}).get("taken")
                     else "placed on the frames" if rec["placement"].get("taken") else "label placement kept")
    return _write(out, pose, rec, t0)


def _with_targets(frames, base, pose, body, V, Fbody, vf) -> Dict[str, Any]:
    names, _ = surveyed_targets()
    obs = find_targets(frames, pose, TARGET_SEARCH_PX)
    out: Dict[str, Any] = {"taken": False, "observations": len(obs), "targets": sorted({names[o_[1]] for o_ in obs})}
    if len(obs) < TARGET_MIN_OBS or len(out["targets"]) < TARGET_MIN_NAMES:
        out["why"] = f"fewer than {TARGET_MIN_OBS} sightings of {TARGET_MIN_NAMES} targets"
        return out
    Yb = np.array([p["Y"] for p in body]).reshape(-1, 3)
    planes = (vf["Y"], vf["Q"], vf["N"]) if len(vf.get("Y", [])) else None
    new = solve_with_targets(frames, obs, pose, Yb, V, Fbody, base, planes)
    obs2 = find_targets(frames, new, TARGET_REFINE_PX)            # found again close to where the solution puts them
    res = target_residuals(frames, obs2, new)
    obs2 = [o_ for o_, r in zip(obs2, res) if np.hypot(*r) <= TARGET_REJECT_PX]
    if len(obs2) < TARGET_MIN_OBS or len({o_[1] for o_ in obs2}) < TARGET_MIN_NAMES:
        out["why"] = "too few targets hold after the first solution"
        return out
    new = solve_with_targets(frames, obs2, new, Yb, V, Fbody, base, planes)
    out.update(observations=len(obs2), targets=sorted({names[o_[1]] for o_ in obs2}),
               seen={names[j]: int(sum(1 for o_ in obs2 if o_[1] == j)) for j in sorted({o_[1] for o_ in obs2})},
               rms_px_label=_rms(target_residuals(frames, obs2, base)), rms_px_before=_rms(target_residuals(frames, obs2, pose)),
               rms_px=_rms(target_residuals(frames, obs2, new)))
    Rn, tn = pose_matrix(new)
    Rb, tb = pose_matrix(base)
    ang = float(np.degrees(np.arccos(np.clip((np.trace(Rb.T @ Rn) - 1) / 2, -1, 1))))
    X = np.array([0.09, 0.0, -1.13])                              # the deck's middle (RNAV)
    out["rot_deg_from_label"], out["deck_mm_from_label"] = round(ang, 3), round(float(1000 * np.linalg.norm(Rn @ X + tn - Rb @ X - tb)), 1)
    if ang > ACCEPT_MAX_DEG or out["deck_mm_from_label"] > 1000 * ACCEPT_MAX_M or not (out["rms_px"] < out["rms_px_before"]):
        out["why"] = "the solution is too far from the label placement, or the targets fit no better"
        return out
    out["taken"], out["pose"] = True, new
    return out


def _write(out: Path, pose: Dict[str, Any], rec: Dict[str, Any], t0: float) -> Dict[str, Any]:
    from .rover_deck import DECK_JSON
    rec["seconds"] = round(time.time() - t0, 1)
    rec["pose"] = {k: pose[k] for k in ("R_block_from_rnav", "t_block_from_rnav") if k in pose}
    if pose.get("moves"):
        rec["pose"]["moves"] = pose["moves"]
    (out / DECK_JSON).write_text(json.dumps(pose, indent=1, default=_np), encoding="utf-8")
    (out / FIT_JSON).write_text(json.dumps(rec, indent=1, default=_np), encoding="utf-8")
    pl = rec.get("placement") or {}
    log.info("rover fit: %s - %d points; placement %s (%.3f deg, %.1f mm, |d| %s -> %s mm); %d wheels moved; VFs %s mm (%.0f s)",
             rec.get("result"), int(rec.get("points") or 0), "taken" if pl.get("taken") else "not taken",
             float(pl.get("rot_deg") or 0), float(pl.get("shift_mm") or 0), pl.get("before_mm"), pl.get("after_mm"),
             len(rec.get("wheels") or {}), [(rec.get("vf_check") or {}).get(k) for k in ("median_mm_label", "median_mm_fit")], rec["seconds"])
    return rec


def _np(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o).__name__)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rover_photogrammetry.ibr.rover_fit", description=__doc__.split("\n\n")[0])
    ap.add_argument("block", help="the block folder (with colmap/)")
    ap.add_argument("--out", required=True, help="the station's rover-shown folder (rover_deck.json)")
    ap.add_argument("--samples", type=int, default=SAMPLES)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        fit_station(a.block, a.out, samples=a.samples)
    except Exception as e:                                        # noqa: BLE001 - the label placement stands
        log.error("rover fit failed: %s: %s", type(e).__name__, e)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
