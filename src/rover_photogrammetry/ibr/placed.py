"""
rover_photogrammetry.ibr.placed - Mastcam-Z frames the block's alignment dropped, placed at their station for its panorama.

Christian, 25 Dec 2026 (Sol1155_Z48, a pale square on the ground at az 32 to 41: "There should be an image there. Was it
not aligned?" ... "Use A"): the block's outlier test drops a frame whose solved position is more than 0.25 m from its
station's (:mod:`rover_photogrammetry.sfm.reconstruction`, ``min_shift_m``) or that has too few tie points.  A Mastcam-Z frame of far
ground holds its pointing well and its position badly, so whole views of a 360 were lost that way and the Navcam
filled them, softer and in another brightness.  The rover does not move at a station, so the position is known: here
the camera is held at the station's position and only the pointing is found, against the finished model.  The block, its
cameras and every other frame stay as they are, and nothing is written into the block but the frames' 16-bit images.

How a pair is placed:

1. *Position*: its position prior plus the median offset (model minus prior) of the station's own frames of that eye.
2. *Matches*: SIFT against the station's own frames that can overlap it, the rover masked in both.  A match
   gets its distance from that frame's own tie points around it (:func:`_inverse_depth`), else from the station's mesh.
   Where neither has one the match counts as far away.  The surest kind that passes every check decides
   (:data:`TIERS`).  A placed frame helps to place the next one beside it.
3. *Pointing*: one rotation for the pair.  The other eye follows by the station's own right-from-left rotation (the
   median over its registered pairs).  An eye that is registered already gives the pointing by itself.
4. *Checks* (:data:`LIMITS`): matches, their residual, the share of the frame's width they span, and how far the
   pointing went from its prior.  A frame that fails one is left out, and the record says why.

The run is ``rpp ods-placed``: ``rpp ods`` with these frames beside the station's own.  It is a command of its own
because the panorama step is keyed on the code it ran (:mod:`rover_photogrammetry.code_trace`): a line changed in ``rpp ods`` would make
the panorama of every station again, 50 minutes each and more.  ``rover_photogrammetry.ibr.single_sites`` takes it for the stations that
name ``place_frames``.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger("rover_photogrammetry.ibr")

VERSION = 1
MATCH_WITHIN_DEG = 0.7       # a match farther than this from where the prior puts it is not one
RATIO = 0.8                  # SIFT: the best match against the second best
DEPTH_PX = 60.0              # a match takes the depth of the tie points this close to it in the registered frame
RANSAC_PX = 4.0
TIERS = ("tie points", "mesh", "far, same eye", "far")       # where a match's distance is from, the surest first
LIMITS = {"min_matches": 40, "max_median_px": 1.5, "min_span": 0.2, "max_from_prior_deg": 0.4, "min_kept_share": 0.5, "max_rig_scatter_deg": 0.05}
RECORD = "placed_frames.json"

# The views that freeze 3's blocks dropped and that left a patch of Navcam on the ground of a published station (all 25
# Mastcam-Z stations searched, 25 Dec 2026), by exposure: either eye.  A station's "place_frames" replaces its list
# ([]: none; "auto": every view of its own sequences that its block lost, for a block aligned again).  A block that keeps the frames makes an entry harmless: a registered frame is not placed.
PLACE: Dict[str, List[str]] = {
    "Sol0425_Z34": ["Z0_0425_0704660123", "Z0_0425_0704660325"],              # the right eyes alone
    "Sol0454_Z34": ["Z0_0454_0707242694"],
    "Sol1155_Z48": ["Z0_1155_0769468005", "Z0_1155_0769468137", "Z0_1155_0769468167", "Z0_1155_0769468296", "Z0_1155_0769468462"],
    "Sol1412_Z34": ["Z0_1412_0792297275", "Z0_1412_0792297334", "Z0_1412_0792297347"],
    "Sol1889_Z34": ["Z0_1889_0834645973"],
    "Sol1968_Z34": ["Z0_1968_0841651724", "Z0_1968_0841651769"],
}


def ods_argv(argv: Sequence[str], label: str, station: Dict[str, Any]) -> List[str]:
    """The command of a station's panorama step: ``rpp ods`` as it is, or ``rpp ods-placed`` with the frames to place.
    The version is in the command and so in the step's key: this module is left out of the key of the code."""
    names = station.get("place_frames", PLACE.get(label))
    if not names:
        return list(argv)
    return ["ods-placed", *argv[1:], "--place-version", str(VERSION)] + ([] if names == "auto" else ["--place", *names])


class PlacedImage:
    """A placed frame, with the part of a ``pycolmap.Image`` the panorama reads."""
    has_pose = True

    def __init__(self, name: str, camera_id: int, R: np.ndarray, C: np.ndarray):
        self.name, self.camera_id = name, int(camera_id)
        self.R, self.C = np.asarray(R, float), np.asarray(C, float)

    def cam_from_world(self):
        import pycolmap
        return pycolmap.Rigid3d(pycolmap.Rotation3d(self.R), -self.R @ self.C)

    def projection_center(self) -> np.ndarray:
        return self.C


class WithPlaced:
    """The block's model with the placed frames beside its images (``images``, ``cameras``); the rest is the model's."""

    def __init__(self, rec, placed: Sequence[PlacedImage]):
        self._rec = rec
        self.cameras = rec.cameras
        self.images = {**{k: v for k, v in rec.images.items()}, **{-1 - i: p for i, p in enumerate(placed)}}

    def __getattr__(self, key):
        return getattr(self._rec, key)


def _so3(w: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(w, float)).as_matrix()


def _angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))))


def mean_rotation(Rs: Sequence[np.ndarray]) -> Tuple[np.ndarray, float]:
    """(the median rotation, the median angle to it in degrees)."""
    from scipy.spatial.transform import Rotation
    Rs = np.asarray(Rs, float)
    M = Rotation.from_matrix(Rs).mean().as_matrix()
    for _ in range(5):
        w = Rotation.from_matrix(Rs @ M.T).as_rotvec()
        M = _so3(np.median(w, axis=0)) @ M
    return M, float(np.median([_angle_deg(R @ M.T) for R in Rs]))


def _pose(im) -> Tuple[np.ndarray, np.ndarray]:
    return np.array(im.cam_from_world().rotation.matrix(), float), np.array(im.projection_center(), float)


def _pair_key(name: str) -> str:
    return re.sub(r"^Z[LR]", "Z", str(name))[:18]                # Z0_1155_0769468462: the same exposure, either eye


def _gray(root: Path, name: str) -> np.ndarray:
    import cv2
    f = Path(root) / "images" / name
    g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) if f.is_file() else None
    if g is None:                                                # the 16-bit frame, 64 counts an 8-bit one
        a = cv2.imread(str(Path(root) / "images16" / name), cv2.IMREAD_UNCHANGED)
        if a is None:
            raise FileNotFoundError(f)
        g = np.clip(cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2GRAY) / 64.0, 0, 255).astype(np.uint8)
    return cv2.createCLAHE(3.0, (8, 8)).apply(g)


def _keep(root: Path, name: str, shape) -> Optional[np.ndarray]:
    """The mask's terrain (255), a little inside its edge; None without a mask."""
    import cv2
    from .rover_masks import mask_file
    f = mask_file(root, name)
    m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) if f.is_file() else None
    if m is None:
        return None
    if m.shape != tuple(shape):
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.erode((m > 0).astype(np.uint8) * 255, np.ones((9, 9), np.uint8))


class _Features:
    def __init__(self, root: Path):
        self.root, self.have = Path(root), {}

    def __call__(self, name: str):
        if name not in self.have:
            import cv2
            g = _gray(self.root, name)
            k, d = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.01).detectAndCompute(g, _keep(self.root, name, g.shape))
            xy = np.array([p.pt for p in k], float).reshape(-1, 2) + 0.5      # COLMAP: the first pixel's center at 0.5
            if d is not None:                                                   # RootSIFT
                d = np.sqrt(d / np.maximum(d.sum(axis=1, keepdims=True), 1e-9)).astype(np.float32)
            self.have[name] = (xy, d)
        return self.have[name]


def _rays(camera, uv: np.ndarray) -> np.ndarray:
    x = np.asarray(camera.cam_from_img(np.asarray(uv, float)), float).reshape(-1, np.asarray(camera.cam_from_img(np.asarray(uv[:1], float))).shape[-1])
    v = np.column_stack([x[:, 0], x[:, 1], np.ones(len(x))]) if x.shape[1] == 2 else x
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _inverse_depth(rec, im, uv: np.ndarray) -> np.ndarray:
    """1 / distance (m) at the pixels ``uv`` of a registered frame: the median of its three nearest tie points within
    DEPTH_PX; nan without one."""
    from scipy.spatial import cKDTree
    pts = [(p.xy, p.point3D_id) for p in getattr(im, "points2D", ()) if p.has_point3D()]        # a placed frame has none
    if not pts:
        return np.full(len(uv), np.nan)
    C = np.asarray(im.projection_center(), float)
    X = np.array([rec.points3D[i].xyz for _, i in pts], float)
    inv = 1.0 / np.maximum(np.linalg.norm(X - C, axis=1), 0.3)
    d, j = cKDTree(np.array([p for p, _ in pts], float)).query(uv, k=min(3, len(pts)), distance_upper_bound=DEPTH_PX)
    d, j = d.reshape(len(uv), -1), j.reshape(len(uv), -1)
    v = np.where(np.isfinite(d), np.append(inv, np.nan)[np.minimum(j, len(inv))], np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(v, axis=1)


def _matches(rec, feats: _Features, name: str, camera, R0: np.ndarray, C: np.ndarray,
             neighbors: Sequence[Any], scene=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(pixels in ``name`` (n, 2), unit directions from ``C`` in the block (n, 3), the tier of its distance
    (:data:`TIERS`), the registered frame of each).  The distance: the tie points near the match, else the station's mesh
    (``scene``), else far away - surer between frames of the same eye, a few centimeters apart, than across 0.24 m."""
    import cv2
    xy, de = feats(name)
    none = np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0, int), np.zeros(0, object)
    UV, D, tier, src = [], [], [], []
    if de is None or not len(xy):
        return none
    mine = _rays(camera, xy) @ R0                                # where the prior puts each keypoint
    for im in neighbors:
        xn, dn = feats(im.name)
        if dn is None or len(xn) < 2:
            continue
        m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(de, dn, k=2)
        q = np.array([(a.queryIdx, a.trainIdx) for a, b in (p for p in m if len(p) == 2) if a.distance < RATIO * b.distance], int).reshape(-1, 2)
        if not len(q):
            continue
        Rn, Cn = _pose(im)
        inv = _inverse_depth(rec, im, xn[q[:, 1]])
        ray = _rays(rec.cameras[im.camera_id], xn[q[:, 1]]) @ Rn
        t = np.where(np.isfinite(inv), 0, 2 if im.name[1] == name[1] else 3)
        if scene is not None and not np.isfinite(inv).all():
            from .raycast import LABEL_MESH
            k = np.nonzero(~np.isfinite(inv))[0]
            hit = scene.cast(np.asarray(Cn, np.float32), ray[k].astype(np.float32))
            m = (np.asarray(hit["label"]) == LABEL_MESH) & np.isfinite(hit["t"]) & (np.asarray(hit["t"]) > 0.3)
            inv[k[m]], t[k[m]] = 1.0 / np.asarray(hit["t"], float)[m], 1
        d = ray + np.where(np.isfinite(inv), inv, 0.0)[:, None] * (Cn - C)                                 # the point from C, times inv
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        near = (d * mine[q[:, 0]]).sum(axis=1) > np.cos(np.radians(MATCH_WITHIN_DEG))
        UV.append(xy[q[near, 0]])
        D.append(d[near])
        tier.append(t[near])
        src += [im.name] * int(near.sum())
    return (np.vstack(UV), np.vstack(D), np.concatenate(tier), np.array(src, object)) if UV else none


def _residual(camera, uv: np.ndarray, D: np.ndarray, R: np.ndarray) -> np.ndarray:
    v = D @ R.T
    out = np.full((len(v), 2), 1e3)
    f = v[:, 2] > 1e-3
    if f.any():
        out[f] = np.asarray(camera.img_from_cam(v[f]), float) - uv[f]
    return np.where(np.isfinite(out), out, 1e3)


def solve_pointing(eyes: Sequence[Dict[str, Any]], R0: np.ndarray, seed: int = 0) -> Tuple[np.ndarray, List[np.ndarray]]:
    """(the head's rotation, the kept matches of each eye) from the matches of one or two eyes: ``eyes`` have
    ``camera``, ``uv``, ``D`` and ``Q`` (the eye's rotation from the head's).  RANSAC on two matches, then a robust
    least-squares fit of the three angles."""
    from scipy.optimize import least_squares
    rng = np.random.default_rng(seed)
    a = np.vstack([_rays(e["camera"], e["uv"]) @ e["Q"] for e in eyes if len(e["uv"])])       # directions in the head's frame
    b = np.vstack([e["D"] for e in eyes if len(e["uv"])])
    f = float(np.median([e["camera"].mean_focal_length() for e in eyes]))
    best, R = -1, np.asarray(R0, float)
    lim = np.cos(2.0 * RANSAC_PX / f)
    for _ in range(600):
        i, j = rng.integers(0, len(a), 2)
        if i == j or a[i] @ a[j] > np.cos(np.radians(1.0)):
            continue
        U, _, Vt = np.linalg.svd(np.vstack([a[[i, j]], np.cross(a[i], a[j])]).T @ np.vstack([b[[i, j]], np.cross(b[i], b[j])]))
        M = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        n = int(((b @ M.T) * a).sum(axis=1).__gt__(lim).sum())
        if n > best:
            best, R = n, M
    keep = [np.linalg.norm(_residual(e["camera"], e["uv"], e["D"], e["Q"] @ R), axis=1) < 3 * RANSAC_PX if len(e["uv"]) else np.zeros(0, bool) for e in eyes]
    for _ in range(3):
        def fun(w, R=R, keep=keep):
            return np.concatenate([_residual(e["camera"], e["uv"][k], e["D"][k], e["Q"] @ _so3(w) @ R).ravel() for e, k in zip(eyes, keep) if k.any()])
        if sum(int(k.sum()) for k in keep) < 6:
            break
        R = _so3(least_squares(fun, np.zeros(3), loss="cauchy", f_scale=0.7).x) @ R
        keep = [np.linalg.norm(_residual(e["camera"], e["uv"], e["D"], e["Q"] @ R), axis=1) < RANSAC_PX if len(e["uv"]) else np.zeros(0, bool) for e in eyes]
    return R, keep


def _camera_of(row: Dict[str, Any], rows: Dict[str, Dict[str, Any]], by: Dict[str, Any], own: Sequence[str]) -> Optional[int]:
    """The id of the frame's camera in the model.  The panorama's model (``gui_native``) numbers its cameras itself, so
    the id comes from a registered frame that shares the frame's camera in the block's project; when the whole group
    left the model, from the station's frame of the same eye and zoom with the nearest focus."""
    for n, im in by.items():
        if n in rows and rows[n].get("camera_id") == row.get("camera_id"):
            return int(im.camera_id)
    same = [n for n in own if rows[n].get("camera_group") == row.get("camera_group")]
    focus = lambda r: float(r.get("focus_count") or 0)                                        # noqa: E731
    return int(by[min(same, key=lambda n: abs(focus(rows[n]) - focus(row)))].camera_id) if same else None


def place(project, rec, own: Sequence[str], want: Sequence[str], scene=None) -> Tuple[List[PlacedImage], Dict[str, Any]]:
    """The frames ``want`` (names) placed at the station of its registered frames ``own``: (the placed ones, the record
    with every number and the reason of each frame left out).  ``scene``: the station's surface, for the distances the
    tie points do not give.  See the module's text."""
    rows = {r["name"]: r for r in project.images}
    by = {im.name: im for im in rec.images.values() if im.has_pose}
    own = [n for n in own if n in by and n in rows and n[:1] == "Z"]
    rec_: Dict[str, Any] = {"version": VERSION, "limits": LIMITS, "own_frames": len(own), "frames": {}, "placed": []}
    want = [n for n in dict.fromkeys(want)]
    for n in want:
        if n not in rows:
            rec_["frames"][n] = {"left_out": "not in the block"}
        elif n in by:
            rec_["frames"][n] = {"left_out": "registered in the block already"}
    want = [n for n in want if n not in rec_["frames"]]
    if not want or not own:
        for n in want:
            rec_["frames"][n] = {"left_out": "no registered frame of the station"}
        return [], rec_
    P = {n: _pose(by[n]) for n in own}
    off, turn = {}, {}
    for eye in "LR":
        e = [n for n in own if n[1] == eye]
        if e:
            d = np.array([P[n][1] - np.asarray(rows[n]["prior_C"], float) for n in e])
            off[eye] = np.median(d, axis=0)
            rec_[f"position_scatter_{eye}_m"] = round(float(np.median(np.linalg.norm(d - off[eye], axis=1))), 4)
            turn[eye] = mean_rotation([np.asarray(rows[n]["prior_R_w2c"], float).T @ P[n][0] for n in e])[0]    # in the block's axes
    left = {_pair_key(n): n for n in own if n[1] == "L"}
    pairs = [(left[_pair_key(n)], n) for n in own if n[1] == "R" and _pair_key(n) in left]
    rig, scatter = (None, None)
    if pairs:
        rig, scatter = mean_rotation([P[r][0] @ P[l][0].T for l, r in pairs])
        rec_["rig"] = {"pairs": len(pairs), "scatter_deg": round(scatter, 4)}
        if scatter > LIMITS["max_rig_scatter_deg"]:
            rig = None
    feats, out = _Features(project.root), []
    groups: Dict[str, List[str]] = {}
    for n in want:
        groups.setdefault(_pair_key(n), []).append(n)
    todo = [g for names in groups.values() for g in ([names] if rig is not None else [[n] for n in names])]
    got: Dict[str, Any] = {}
    while todo:                                                  # again while a pass placed one: it helps its neighbors
        before, rest = len(out), []
        for g in todo:
            partner = next((n for n in own if _pair_key(n) == _pair_key(g[0])), None) if rig is not None else None
            new = _place_group(g, rows, rec, by, own, P, off, turn, rig, partner, feats, got, scene, rec_["frames"])
            if not new:
                rest.append(g)
            for p in new:
                out.append(p)
                got[p.name] = p
                P[p.name] = (p.R, p.C)
                rec_["placed"].append(p.name)
        todo = rest if len(out) > before else []
    return out, rec_


def _place_group(g, rows, rec, by, own, P, off, turn, rig, partner, feats, got, scene, frames) -> List[PlacedImage]:
    """One pair (or one frame, without the station's right-from-left rotation): the placed images, and in ``frames``
    the numbers of each frame or the reason it is left out."""
    eyes: List[Dict[str, Any]] = []
    head = "L" if len(g) == 2 else g[0][1]
    for n in g:
        r, eye = rows[n], n[1]
        cam_id = _camera_of(r, rows, by, own)
        if cam_id is None or eye not in off:
            frames[n] = {"left_out": "no camera of its eye and zoom at the station"}
            continue
        C = np.asarray(r["prior_C"], float) + off[eye]
        R0 = np.asarray(r["prior_R_w2c"], float) @ turn[eye]
        cam = rec.cameras[cam_id]                                # two frames overlap when their boresights are closer than
        reach = 2 * np.degrees(np.arctan(0.5 * np.hypot(cam.width, cam.height) / cam.mean_focal_length()))     # a diagonal
        near = [o for o in list(own) + list(got) if np.degrees(np.arccos(np.clip(R0[2] @ P[o][0][2], -1, 1))) < reach]
        try:
            uv, D, tier, src = _matches(rec, feats, n, rec.cameras[cam_id], R0, C, [by[o] if o in by else got[o] for o in near], scene)
        except FileNotFoundError as e:
            frames[n] = {"left_out": f"no image ({e})"}
            continue
        eyes.append(dict(name=n, camera=rec.cameras[cam_id], camera_id=cam_id, uv=uv, D=D, tier=tier, src=src,
                         Q=np.eye(3) if eye == head else rig, C=C, R0=R0))
    if not eyes:
        return []
    if partner is not None:                                      # the other eye is registered: the rig says it all
        R = (rig if head == "R" else rig.T) @ P[partner][0]
        got_ = _judge(eyes, R, [_near(e, R) for e in eyes], "its other eye", None)
    else:                                                        # the surest distances that pass every check
        got_, tried = None, -1
        for t in range(len(TIERS)):
            part = [dict(e, **{k: e[k][e["tier"] <= t] for k in ("uv", "D", "src")}) for e in eyes]
            total = sum(len(e["uv"]) for e in part)
            if total < LIMITS["min_matches"] or total == tried:
                continue
            tried = total
            R, keep = solve_pointing(part, eyes[0]["Q"].T @ eyes[0]["R0"])
            new = _judge(part, R, keep, "both eyes" if len(eyes) == 2 else "its own matches", TIERS[t])
            got_ = got_ or new                                   # when none passes: the surest one's reasons
            if not any(f.get("left_out") for _, f, _ in new):
                got_ = new
                break
        if got_ is None:
            total = sum(len(e["uv"]) for e in eyes)
            for e in eyes:
                frames[e["name"]] = {"left_out": f"{total} matches < {LIMITS['min_matches']}", "matches": total}
            return []
    out = []
    bad = next((f["left_out"] for _, f, _ in got_ if f.get("left_out")), None)
    for e, f, Re in got_:
        if bad:                                                  # a pair is placed whole or not at all
            f["left_out"] = f.get("left_out") or f"its other eye: {bad}"
        else:
            f.update(R_w2c=Re.tolist(), C=e["C"].tolist(), camera_id=e["camera_id"])
            out.append(PlacedImage(e["name"], e["camera_id"], Re, e["C"]))
        frames[e["name"]] = f
    return out


def _near(e: Dict[str, Any], R: np.ndarray) -> np.ndarray:
    """The matches of the eye ``e`` that agree with the head's rotation ``R``."""
    return np.linalg.norm(_residual(e["camera"], e["uv"], e["D"], e["Q"] @ R), axis=1) < RANSAC_PX if len(e["uv"]) else np.zeros(0, bool)


def _judge(eyes: Sequence[Dict[str, Any]], R: np.ndarray, keep: Sequence[np.ndarray], by: str,
           distances: Optional[str]) -> List[Tuple[Dict[str, Any], Dict[str, Any], np.ndarray]]:
    """(eye, its numbers with ``left_out`` when it fails :data:`LIMITS`, its rotation) for each eye."""
    total, kept, res, span = sum(len(e["uv"]) for e in eyes), sum(int(k.sum()) for k in keep), [], 0.0
    for e, k in zip(eyes, keep):
        if k.any():
            res += list(np.linalg.norm(_residual(e["camera"], e["uv"][k], e["D"][k], e["Q"] @ R), axis=1))
            p = np.percentile(e["uv"][k], [5, 95], axis=0)
            span = max(span, float((p[1, 0] - p[0, 0]) / e["camera"].width))
    med = float(np.median(res)) if res else float("inf")
    out = []
    for e, k in zip(eyes, keep):
        Re = e["Q"] @ R
        f = {"matches": int(len(e["uv"])), "kept": int(k.sum()), "pair_kept": kept, "median_px": round(med, 3) if np.isfinite(med) else None,
             "span": round(span, 2), "distances": distances, "from_prior_deg": round(_angle_deg(Re @ e["R0"].T), 3),
             "neighbors": sorted({str(s)[:18] for s in e["src"][k]}), "by": by}
        why = None
        if distances is None:                                    # by the registered other eye: its own matches may object
            if total >= LIMITS["min_matches"] and kept < LIMITS["min_kept_share"] * total:
                why = f"only {kept} of {total} matches agree with its other eye"
        else:
            if kept < LIMITS["min_matches"]:
                why = f"{kept} matches < {LIMITS['min_matches']}"
            elif kept < LIMITS["min_kept_share"] * total:
                why = f"only {kept} of {total} matches agree"
            elif med > LIMITS["max_median_px"]:
                why = f"median residual {med:.2f} px > {LIMITS['max_median_px']}"
            elif span < LIMITS["min_span"]:
                why = f"matches over {span:.2f} of the width < {LIMITS['min_span']}"
        if why is None and f["from_prior_deg"] > LIMITS["max_from_prior_deg"]:
            why = f"{f['from_prior_deg']:.2f} deg from its prior > {LIMITS['max_from_prior_deg']}"
        if why:
            f["left_out"] = why
        out.append((e, f, Re))
    return out


def dropped(project, rec, own: Sequence[str], min_elevation_deg: float = -45.0) -> List[str]:
    """The station's frames the alignment lost: the Mastcam-Z frames of the block with the station, the sol and the
    sequence of its own frames ``own`` that are not registered, looking no lower than ``min_elevation_deg`` (below, the
    rover's own deck)."""
    rows = {r["name"]: r for r in project.images}
    by = {im.name for im in rec.images.values() if im.has_pose}
    of = {(rows[n]["station"], rows[n]["sol"], rows[n].get("sequence"), rows[n].get("camera_group", "")[2:]) for n in own if n in rows and n[:1] == "Z"}
    s = np.sin(np.radians(min_elevation_deg))
    return [n for n, r in rows.items() if n[:1] == "Z" and n not in by
            and (r["station"], r["sol"], r.get("sequence"), r.get("camera_group", "")[2:]) in of
            and np.asarray(r["prior_R_w2c"], float)[2, 2] > s]


def cmd_ods_placed(a) -> int:
    """``rpp ods-placed``: ``rpp ods`` with the station's dropped Mastcam-Z frames placed beside its own (all of them, or
    those of ``--place``).  ``<out>/placed_frames.json`` keeps the record."""
    import argparse
    from . import cli
    ap = argparse.ArgumentParser(prog="rpp ods-placed", description=cmd_ods_placed.__doc__)
    ap.add_argument("--place", nargs="*", default=None, help="only these exposures (a frame's name, either eye, or Z0_1155_0769468462)")
    ap.add_argument("--place-only", action="store_true", help="only find the pointings and write placed_frames.json")
    ap.add_argument("--place-version", default=None, help="(for the step's key)")
    own_args, rest = ap.parse_known_args(a.args)
    whole = argparse.ArgumentParser(prog="rpp ods-placed")
    cli.add_parsers(whole.add_subparsers(dest="cmd", required=True))
    a = whole.parse_args(["ods", *rest])                         # the arguments of rpp ods, read by its own parser
    project = cli._project(a.work)
    rec = cli._model(project)
    st, out = cli._station(project, rec, a)
    own = cli._own_frames(project, st, a) or [n for n in st.images if n[:1] == "Z"]
    lost = dropped(project, rec, own)
    if own_args.place is not None:
        keys = {_pair_key(n) for n in own_args.place}
        lost = [n for n in lost if _pair_key(n) in keys]
    scene = None
    if lost:
        try:                                                     # only for distances the tie points do not give
            scene = cli._scene(Path(out))
        except FileNotFoundError as e:
            log.info("placed: no mesh at the station yet (%s) - distances from the tie points alone", e)
    placed, record = place(project, rec, own, lost, scene=scene)
    (Path(out) / RECORD).write_text(json.dumps(record, indent=1, default=float), encoding="utf-8")
    for n, f in record["frames"].items():
        log.info("placed: %s  %s", n, f"left out: {f['left_out']}" if f.get("left_out") else
                 f"{f['by']}, {f['pair_kept']} matches, median {f['median_px']} px, {f['from_prior_deg']} deg from its prior")
    print(f"ods-placed: {len(placed)} of {len(lost)} dropped frame(s) placed at {st.label}")
    if own_args.place_only:
        return 0 if placed or not lost else 1
    if not placed:                                               # the panorama as rpp ods makes it
        return cli.cmd_ods(a)
    names, both = own + [p.name for p in placed], WithPlaced(rec, placed)
    was = {k: getattr(cli, k) for k in ("_model", "_station", "_own_frames")}
    try:                                                         # rpp ods itself, on this model and these frames
        cli._model, cli._station, cli._own_frames = (lambda p: both), (lambda p, r, a_: (st, out)), (lambda p, s, a_: names)
        return cli.cmd_ods(a)
    finally:
        for k, v in was.items():
            setattr(cli, k, v)


def add_parser(sub) -> None:
    """``rpp ods-placed``, in both command tables."""
    import argparse
    from .. import cli as whole
    from . import cli
    p = sub.add_parser("ods-placed", help="rpp ods with the Mastcam-Z frames the block's alignment dropped, placed at the "
                                          "station (rover_photogrammetry.ibr.placed); the arguments of rpp ods, and --place, --place-only")
    p.add_argument("args", nargs=argparse.REMAINDER, metavar="...")
    whole.COMMANDS["ods-placed"] = cli.COMMANDS["ods-placed"] = cmd_ods_placed
