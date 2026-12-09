"""Measure the rover hardware NASA's model lacks (cables, connectors) from the Navcam deck pairs of many stations, and
write it as closed meshes for rpp.ibr.rover_model (data/rover/perseverance_added_hardware.npz, PART_ADD kind "mesh").

3 Dec 2026.  Christian circled the deck's cables, connectors and open frames on Sol1965's NRF_0841394485; 15:02:
"you could align many sations rover deck images together because the deck does not move. that would improve the
stereo reconstruction quality".  Steps:

1. every station with with_rover/rover_deck.json: its Navcam pairs (photometry/N?F_*.npz with photometry_jpg/*_rad.jpg)
   in which the posed rover model fills at least --min-share of the picture;
2. each pair rectified by rays from the station's own cameras in RMECH (the photometry meta's camera and pose, the
   station's rover pose), SGBM with a left-right check, the points in RMECH with their distance along the left ray
   to the posed model *without* the measured shapes (negative: in front of the model);
3. each station's points put on the model's body by point-to-plane ICP (a few mm; printed);
4. candidates: points 1.2-25 cm in front of the model, and points with no model behind them within 25 cm of it;
   a 6 mm voxel keeps them when two stations agree there (or only one station saw it);
5. per region (REGIONS, Christian's circles; or --all: every cluster of candidates away from
   the moving parts, written as a list to review): voxelized, thickened up to 2 cm away from the mast but not past the
   model behind, carved by every station's sight lines to surfaces seen on the model, marching cubes, <= 3000 faces.

--depth promptda (5 Dec 2026; Christian, 18:07: "test Prompt Depth Anything ... Can you use the GPU to estimate a new
version of this added geometry?"): step 2's depth from Prompt Depth Anything (Lin et al., CVPR 2025; github
DepthAnything/PromptDA) on the rectified left picture, prompted with the pair's own SGBM depth where its left-right check
holds and the posed model's depth elsewhere, at the model's low resolution; a pixel is kept where the result agrees with
the SGBM depth (within --pda-agree of range) or where SGBM has nothing but the result lies within 25 cm of the model.
The voting across stations (step 4) then keeps what two stations agree on.  Needs torch with CUDA and
``pip install git+https://github.com/DepthAnything/PromptDA`` (the weights come from Hugging Face on first use).
--save-depth DIR writes, for the first --save-pairs pairs of each station, the rectified picture and the SGBM, prompt and
result depths side by side.

--depth priorda (9 Dec 2026; Christian, 09:53: "add special test for a prior depth everything run with sfm sparse
points to get a better 3d model of the deck wires"): step 2's depth from Prior Depth Anything (Wang et al., "Depth
Anything with Any Prior", ICLR 2026; github SpatialVision/Prior-Depth-Anything, Apache-2.0) on the rectified left
picture, its prior the SPARSE metric points only - not a dense prompt (the PromptDA lesson of 6 Dec: a prompt it must
trust everywhere is no better than that prompt):
  --pda-prior sfm   the block's COLMAP points this frame observes (on the rover: within 3 cm of the posed model), with
                    the pair's own sparse SIFT stereo matches when the block has too few on the rover (the block's
                    features are usually masked off the rover);
  --pda-prior sift  the SIFT matches of the rectified pair only (rows within 1 px, ratio test, left-right unique);
  --pda-prior deck  (Christian, 12:12: "Use the rover deck alignments for the Prior Depth Anything test") the points of
                    the rover-deck block (--deck-block, sites.json rover_deck: its world is the rover navigation frame,
                    no rover mask, Navcam and Mastcam-Z frames of 17 sols), put on the model's body by one ICP (refused
                    beyond 3 cm or 1 deg), seen from the pair's left eye with the posed model as the occluder (a point
                    more than 2 cm behind the model's surface there is hidden), the nearest per pixel; the pair's SIFT
                    points added where fewer than --pda-min-points of them are in view;
  --pda-prior deckjoint  (Christian, 12:15: "Use the deck joint sfm points instead") the deck joint's deck feature
                    points (--deck-joint, jr_*.json "deckfeat": 18,251 points of 193 stations' end-of-drive Navcam pairs,
                    RNAV mm in the survey's datum; pf3's D6 by default), those of rms <= 1 px seen from 2 or more
                    stations, seen from the pair's left eye with the posed model as the occluder, the nearest per pixel;
                    no ICP (they are in the survey's datum already, as rover_deck.json is);
both with the surveyed targets and VFs in view.  The result is kept where it agrees with the pair's SGBM depth (as
PromptDA's) and, where SGBM has nothing (the thin cables SGBM's block loses), within 25 cm of the model; the voting
across stations (step 4) still keeps only what two stations agree on.  Each pair's picture (--save-depth) shows the
rectified picture, SGBM, the sparse prior's points, the result and the model.

--hold-out STATION builds without that station and reports how much of its candidates the shapes explain and how
much of what it sees on the model they hide (the check in rover_model.py's comment).

    python added_hardware.py D:\\rover_blocks_f3\\single_sites --out added.npz [--stations Sol0052 Sol0477 ...]
                             [--hold-out Sol0477] [--all] [--work D:\\rover_blocks_f3\\rover_hardware]
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

VOX = 0.006
GRID_LO, GRID_SIZE = np.array([-1.8, -1.5, -1.2]), np.array([3.4, 3.0, 2.2])
FRONT_M = (0.012, 0.25)
MISS_NEAR_M = 0.25
MOVING = ("arm", "wheels", "suspension", "mast", "head", "antenna")
# The regions of Christian's circles in RMECH (min, max corners; the first build's shapes + 3 cm), fixed so that a
# rebuild from more stations measures the same places.  Circle numbers as in the keys (c07: the right rocker's cables,
# left out while the rocker's turn per station is not modeled; c03: behind the model's bracket; c08, c10: the open
# frames, on the model within 1 cm).
REGIONS = {
    "c00": ((-1.195, -0.598, -0.444), (-1.061, -0.468, -0.324)),
    "c01": ((-0.538, -0.715, -0.319), (-0.403, -0.606, -0.213)),
    "c02": ((-0.538, -0.046, -0.244), (-0.334, 0.093, -0.039)),
    "c04": ((-0.766, -0.059, -0.176), (-0.257, 0.311, 0.028)),
    "c05": ((-0.038, -1.045, 0.096), (0.057, -0.941, 0.191)),
    "c06": ((0.153, -0.426, -0.204), (0.259, -0.311, -0.095)),
    "c09": ((0.372, -0.733, -0.176), (0.597, -0.450, 0.049)),
    "c11": ((0.004, 0.292, -0.200), (0.238, 0.453, 0.031)),
    "c12": ((-0.032, 0.456, -0.103), (0.138, 0.621, 0.043)),
    "c13": ((-0.068, 0.897, 0.095), (0.068, 1.037, 0.215)),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------- the model
def base_model(pose, without_measured=True):
    """(V RMECH, F, P, meta) of the rover at the station (wheel moves), the camera head left out; the measured shapes
    left out when asked (they are what is being measured)."""
    from rpp.ibr import rover_model as RM
    if without_measured:
        keep = [s for s in RM.PART_ADD if s.get("kind") != "mesh"]
        if len(keep) != len(RM.PART_ADD):
            RM.PART_ADD[:] = keep
            RM._cache.clear()
    V, F, P, meta = RM.load_with_parts()
    V = np.asarray(V, float)
    if pose.get("moves"):
        V = RM.apply_moves(V, F, P, meta, pose["moves"])
    keep = P != meta["parts"].index("head")
    return V, F[keep], P[keep], meta


def scene(V, F):
    import open3d as o3d
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    return sc


def cast(sc, C, X):
    """Distance along the ray from C to each point X minus the model's first hit (inf where none)."""
    import open3d as o3d
    rng = np.linalg.norm(X - C, axis=1)
    d = (X - C) / rng[:, None]
    r = sc.cast_rays(o3d.core.Tensor(np.concatenate([C[None] + 0.12 * d, d], 1).astype(np.float32)))
    return rng - (r["t_hit"].numpy() + 0.12)


# ------------------------------------------------------------------------------------------------- stereo
class Source:
    """One station's frames: camera, pose and picture of each.  1.1.1 (4 Dec 2026: the first run over every station
    stopped at Sol0461 - only photometry files made at 1.1.0 or later carry the frame's pose, and most stations have
    older ones or none): a frame without it takes its camera and pose from the block's model, as the photometry step
    does, and its picture from the station's ``_image.jpg`` or the block's images folder."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self._model = None
        self.from_block = 0

    def names(self):
        out = {Path(f).stem for f in glob.glob(str(self.folder / "photometry" / "N[LR]F_*.npz"))}
        f = self.folder / "station.json"
        if f.is_file():
            out |= {Path(n).stem for n in json.loads(f.read_text(encoding="utf-8")).get("images", [])
                    if n[:3].upper() in ("NLF", "NRF")}
        return sorted(out)

    def block(self):
        f = self.folder / "dense_workspace.json"
        if not f.is_file():
            return None
        pts = Path(json.loads(f.read_text(encoding="utf-8")).get("points") or "")
        for q in pts.parents:
            if q.name.lower() == "colmap":
                return q.parent
        return None

    def model(self):
        if self._model is None:
            from rpp.ibr.cli import _project, _model
            b = self.block()
            if b is None:
                raise FileNotFoundError(f"{self.folder.name}: no block (dense_workspace.json)")
            project = _project(str(b))
            rec = _model(project)
            self._model = (project, rec, {Path(im.name).stem: im for im in rec.images.values()})
        return self._model

    def camera(self, name):
        """(pycolmap camera, R cam<-block, C block)."""
        from rpp.ibr.frame_views import camera_of
        f = self.folder / "photometry" / (name + ".npz")
        if f.is_file():
            from rpp.ibr.photometry import load_photometry
            m = load_photometry(f)["meta"]
            if m.get("camera") and m.get("R_cam_from_block") is not None and m.get("C_block") is not None:
                return camera_of(m["camera"]), np.array(m["R_cam_from_block"], float), np.array(m["C_block"], float)
        project, rec, by = self.model()
        im = by.get(name)
        if im is None or not im.has_pose:
            return None
        self.from_block += 1
        return (rec.cameras[im.camera_id], np.asarray(im.cam_from_world().rotation.matrix(), float),
                np.asarray(im.projection_center(), float))

    def picture(self, name):
        for f in (self.folder / "photometry_jpg" / (name + "_rad.jpg"), self.folder / "photometry_jpg" / (name + "_image.jpg")):
            if f.is_file():
                return f
        try:
            project = self.model()[0]
            for f in Path(project.root).glob(f"images*/{name}.*"):
                return f
        except Exception:                                # noqa: BLE001 - no picture: the pair is left out
            pass
        return None


_SOURCES = {}


def source(folder):
    if str(folder) not in _SOURCES:
        _SOURCES[str(folder)] = Source(folder)
    return _SOURCES[str(folder)]


def cam_mech(folder, name, pose):
    from rpp.ibr.rover_deck import block_to_mech
    c = source(folder).camera(name)
    if c is None:
        return None
    cam, Rb, Cb = c
    return cam, Rb @ np.array(pose["R_block_from_rnav"]), block_to_mech(Cb[None], pose)[0]


def model_share(cam, R, C, sc, scale=0.125):
    import open3d as o3d
    W, H = int(cam.width * scale), int(cam.height * scale)
    u, v = np.meshgrid((np.arange(W) + 0.5) / scale, (np.arange(H) + 0.5) / scale)
    xy = np.asarray(cam.cam_from_img(np.stack([u.ravel(), v.ravel()], 1)))
    d = np.hstack([xy, np.ones((len(xy), 1))]) @ R
    ok = np.isfinite(d).all(1)
    d[~ok] = [0, 0, 1]
    d /= np.linalg.norm(d, axis=1)[:, None]
    r = sc.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(C, d.shape) + 0.12 * d, d], 1).astype(np.float32)))
    return float((np.isfinite(r["t_hit"].numpy()) & ok).mean())


def rect_maps(cam, R, Rr, f, W, H):
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d = np.stack([(u - W / 2) / f, (v - H / 2) / f, np.ones_like(u)], -1).reshape(-1, 3) @ Rr    # rect -> RMECH
    dc = d @ R.T                                                                                  # -> camera
    ok = dc[:, 2] > 0.05
    uv = np.full((len(dc), 2), -1e4, np.float32)
    uv[ok] = np.asarray(cam.img_from_cam(np.ascontiguousarray(dc[ok] / dc[ok, 2:3]))) - 0.5
    return uv[:, 0].reshape(H, W).astype(np.float32), uv[:, 1].reshape(H, W).astype(np.float32)


PRIORDA = {"prior": "sfm", "min_points": 40, "rover_tol_m": 0.03, "scale": 1.0, "frozen": "vitb", "conditioned": "vitb",
           "deck_block": r"D:\rover_blocks_f3\mars2020_sol_0009_rover_deck_zcam", "deck_min_track": 3, "deck_max_err_px": 1.5,
           "deck_icp_max_m": 0.03, "deck_icp_max_deg": 1.0, "deck_hidden_m": 0.02, "deck_X": None,
           "deck_joint": r"D:\rover_blocks_f3\camera_analysis\pf3\D6\jr_PF3.json", "joint_max_rms_px": 1.0, "joint_min_stations": 2}
DEPTH = {"fiducials": True, "method": "sgbm", "model": "depth-anything/prompt-depth-anything-vitl", "agree": 0.01, "save": None,
         "save_pairs": 3, "saved": {}, "net": None, "prompt_hw": (192, 256)}


def _promptda():
    """The Prompt Depth Anything network, loaded once: (predict(img, prompt) -> depth tensor, device), or None when it
    cannot be had (DEPTH["failed"] says why; the pairs then keep SGBM - z88, Christian 19:29: "a fail prove run").
    The PromptDA package first; else the transformers port of the same weights ("<name>-hf"); CUDA, else the CPU."""
    if DEPTH["net"] is None and not DEPTH.get("failed"):
        try:
            import torch
        except Exception as e:                                      # noqa: BLE001
            DEPTH["failed"] = f"no torch ({type(e).__name__}: {e})"
            log(f"Prompt Depth Anything could not be loaded - every pair keeps SGBM: {DEPTH['failed']}")
            return None
        want = DEPTH.get("device") or "auto"
        devs = (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]) if want == "auto" else [want] + (["cpu"] if want != "cpu" else [])
        why = []
        for dev in devs:
            try:
                from promptda.promptda import PromptDA
                # z94: PromptDA builds a Large (ViT-L) network unless told otherwise, so the Small weights would not load
                # ("Missing key(s) in state_dict: pretrained.blocks.12..." on 5 Dec): the encoder from the weights' name
                enc = next((e for e in ("vits", "vitb", "vitl", "vitg") if e in DEPTH["model"]), "vitl")
                net = PromptDA.from_pretrained(DEPTH["model"], model_kwargs={"encoder": enc}).to(dev).eval()
                DEPTH["net"] = (net.predict, dev)
                log(f"Prompt Depth Anything {DEPTH['model']} (PromptDA package) on {dev}")
                break
            except Exception as e:                                  # noqa: BLE001
                why.append(f"PromptDA on {dev}: {type(e).__name__}: {str(e)[:160]}")
            try:
                DEPTH["net"] = (_hf_predict(DEPTH["model"] + ("" if DEPTH["model"].endswith("-hf") else "-hf"), dev), dev)
                log(f"Prompt Depth Anything {DEPTH['model']}-hf (transformers) on {dev}")
                break
            except Exception as e:                                  # noqa: BLE001
                why.append(f"transformers on {dev}: {type(e).__name__}: {str(e)[:160]}")
        if DEPTH["net"] is None:
            DEPTH["failed"] = " | ".join(why)
            log(f"Prompt Depth Anything could not be loaded - every pair keeps SGBM: {DEPTH['failed']}")
    return DEPTH["net"]


def _hf_predict(name, dev):
    """The transformers port (PromptDepthAnythingForDepthEstimation): predict(img (1,3,H,W) 0-1, prompt (1,1,h,w) m)."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained(name)
    net = AutoModelForDepthEstimation.from_pretrained(name).to(dev).eval()

    def predict(img, pr):
        rgb = (img[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        mm = (pr[0, 0].cpu().numpy() * 1000.0).astype(np.float32)            # the processor's prompt is in mm
        x = proc(images=rgb, prompt_depth=mm, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = net(**x)
        H, W = rgb.shape[:2]
        return proc.post_process_depth_estimation(o, target_sizes=[(H, W)])[0]["predicted_depth"]
    return predict


def _priorda():
    """The Prior Depth Anything network, loaded once: (net, device) or None (DEPTH["failed"] says why)."""
    if DEPTH["net"] is None and not DEPTH.get("failed"):
        why = []
        try:
            import torch
            from prior_depth_anything import PriorDepthAnything
        except Exception as e:                                      # noqa: BLE001
            DEPTH["failed"] = f"no Prior Depth Anything ({type(e).__name__}: {str(e)[:200]})"
            log(f"Prior Depth Anything could not be loaded - every pair keeps SGBM: {DEPTH['failed']}")
            return None
        want = DEPTH.get("device") or "auto"
        devs = (["cuda:0", "cpu"] if torch.cuda.is_available() else ["cpu"]) if want == "auto" else \
            [("cuda:0" if want == "cuda" else want)] + (["cpu"] if want != "cpu" else [])
        for dev in devs:
            try:
                net = PriorDepthAnything(device=dev, frozen_model_size=PRIORDA["frozen"],
                                         conditioned_model_size=PRIORDA["conditioned"])
                DEPTH["net"] = (net, dev)
                log(f"Prior Depth Anything (coarse {PRIORDA['frozen']}, fine {PRIORDA['conditioned']}) on {dev}")
                break
            except Exception as e:                                  # noqa: BLE001
                why.append(f"{dev}: {type(e).__name__}: {str(e)[:200]}")
        if DEPTH["net"] is None:
            DEPTH["failed"] = " | ".join(why)
            log(f"Prior Depth Anything could not be loaded - every pair keeps SGBM: {DEPTH['failed']}")
    return DEPTH["net"]


def _project_rect(X, CL, Rr, f, W, H):
    """(u, v, depth, inside) of RMECH points in the rectified left camera."""
    q = (np.asarray(X, float) - CL) @ Rr.T
    z = q[:, 2]
    ok = z > 0.1
    zz = np.where(ok, z, 1.0)
    u = q[:, 0] / zz * f + W / 2
    v = q[:, 1] / zz * f + H / 2
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u, v, z, ok


def sfm_prior_points(folder, nL, pose, CL, Rr, f, W, H, sc):
    """The block's COLMAP points the left frame observes, in the rectified left camera: (u, v, z) arrays, and how many
    of them lie on the posed rover model (within PRIORDA["rover_tol_m"] along the ray)."""
    from rpp.ibr.rover_deck import block_to_mech
    try:
        project, rec, by = source(folder).model()
    except Exception:                                            # noqa: BLE001 - no block: no SfM points
        return np.zeros((0, 3)), 0
    im = by.get(nL)
    if im is None:
        return np.zeros((0, 3)), 0
    ids = [p.point3D_id for p in im.points2D if p.has_point3D()]
    if not ids:
        return np.zeros((0, 3)), 0
    Xb = np.array([rec.points3D[i].xyz for i in ids], float)
    X = block_to_mech(Xb, pose)
    u, v, z, ok = _project_rect(X, CL, Rr, f, W, H)
    out = np.stack([u, v, z], 1)[ok]
    s = cast(sc, CL, X[ok])                                      # signed distance along the ray to the model
    on = np.isfinite(s) & (np.abs(s) < PRIORDA["rover_tol_m"])
    return out, int(on.sum())


def joint_points():
    """The deck joint's deck feature points in RMECH (n, 3), loaded once (PRIORDA["deck_X"])."""
    import open3d as o3d
    from rpp.ibr.rover_deck import MECH_IN_RNAV_M
    f = json.loads(Path(PRIORDA["deck_joint"]).read_text(encoding="utf-8"))["deckfeat"]
    v = list(f.values())
    X = np.array([q["X_mm"] for q in v], float) / 1000.0
    r = np.array([q["rms_px"] for q in v], float)
    n = np.array([q["stations"] if not isinstance(q["stations"], list) else len(q["stations"]) for q in v], float)
    keep = (r <= PRIORDA["joint_max_rms_px"]) & (n >= PRIORDA["joint_min_stations"])
    X = X[keep] - MECH_IN_RNAV_M
    V, F, _P, _m = base_model({})
    d = scene(V, F).compute_distance(o3d.core.Tensor(X.astype(np.float32))).numpy()
    log(f"deck joint prior: {len(v)} points in {Path(PRIORDA['deck_joint']).name}, {keep.sum()} with rms <= "
        f"{PRIORDA['joint_max_rms_px']} px from >= {PRIORDA['joint_min_stations']} stations; distance to the model "
        f"median {1000 * np.median(d):.1f} mm, {np.mean(d < 0.01):.2f} within 1 cm")
    PRIORDA["deck_X"] = X
    return X


def deck_points():
    """The rover-deck block's points in RMECH (n, 3), loaded once: tracks of >= deck_min_track frames and a mean
    reprojection error <= deck_max_err_px, within 0.6 m of the rover model, put on the body by one ICP.  With
    --pda-prior deckjoint: the deck joint's points (:func:`joint_points`)."""
    if PRIORDA["deck_X"] is not None:
        return PRIORDA["deck_X"]
    if PRIORDA["prior"] == "deckjoint":
        return joint_points()
    import open3d as o3d
    from rpp.ibr.cli import _project, _model
    from rpp.ibr.rover_deck import MECH_IN_RNAV_M
    project = _project(str(PRIORDA["deck_block"]))
    rec = _model(project)
    P = [(p.xyz, p.track.length(), p.error) for p in rec.points3D.values()]
    X = np.array([q[0] for q in P], float).reshape(-1, 3)
    n = np.array([q[1] for q in P]) if P else np.zeros(0)
    e = np.array([q[2] for q in P]) if P else np.zeros(0)
    keep = (n >= PRIORDA["deck_min_track"]) & (e <= PRIORDA["deck_max_err_px"])
    X = X[keep] - MECH_IN_RNAV_M                                  # the block's world is RNAV
    V, F, _P, _m = base_model({})
    sc = scene(V, F)
    d = sc.compute_distance(o3d.core.Tensor(X.astype(np.float32))).numpy()
    X, d = X[d < 0.6], d[d < 0.6]
    log(f"deck prior: {len(P)} points in the rover-deck block, {keep.sum()} with tracks >= {PRIORDA['deck_min_track']} and "
        f"error <= {PRIORDA['deck_max_err_px']} px, {len(X)} within 0.6 m of the model; {np.mean(d < 0.01):.2f} within 1 cm")
    T = icp_to_body([(X, d)])
    ang = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
    shift = float(np.linalg.norm(T[:3, 3]))
    if shift > PRIORDA["deck_icp_max_m"] or ang > PRIORDA["deck_icp_max_deg"]:
        raise ValueError(f"the rover-deck block does not sit on the model ({1000 * shift:.0f} mm, {ang:.2f} deg)")
    X = X @ T[:3, :3].T + T[:3, 3]
    d2 = sc.compute_distance(o3d.core.Tensor(X.astype(np.float32))).numpy()
    log(f"deck prior: on the body by {np.round(T[:3, 3] * 1000, 1)} mm, {ang:.3f} deg; {np.mean(d2 < 0.01):.2f} within 1 cm after")
    PRIORDA["deck_X"] = X
    return X


def deck_prior_points(CL, Rr, f, W, H, Zm, step=8):
    """The rover-deck block's points the rectified left eye sees: (u, v, z), the nearest per pixel; a point more than
    deck_hidden_m behind the posed model's depth there is hidden."""
    X = deck_points()
    u, v, z, ok = _project_rect(X, CL, Rr, f, W, H)
    u, v, z = u[ok], v[ok], z[ok]
    zm = Zm[np.minimum((v // step).astype(int), Zm.shape[0] - 1), np.minimum((u // step).astype(int), Zm.shape[1] - 1)]
    seen = ~np.isfinite(zm) | (z <= zm + PRIORDA["deck_hidden_m"])
    u, v, z = u[seen], v[seen], z[seen]
    key = v.astype(np.int64) * W + u.astype(np.int64)
    o = np.lexsort((z, key))
    first = np.r_[True, key[o][1:] != key[o][:-1]]
    o = o[first]
    return np.stack([u[o], v[o], z[o]], 1)


def sift_prior_points(L, Rg, f, b, max_dy=1.0, ratio=0.75):
    """Sparse stereo points of a rectified pair: SIFT matches on the same row (within max_dy px), Lowe's ratio test,
    unique both ways; (u, v, z) in the left picture."""
    import cv2
    sift = cv2.SIFT_create(nfeatures=40000, contrastThreshold=0.01)
    kl, dl = sift.detectAndCompute(L, None)
    kr, dr = sift.detectAndCompute(Rg, None)
    if dl is None or dr is None or len(kl) < 10 or len(kr) < 10:
        return np.zeros((0, 3))
    bf = cv2.BFMatcher(cv2.NORM_L2)
    m12 = bf.knnMatch(dl, dr, k=2)
    m21 = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(dr, dl, k=1) if m}
    out = []
    for m in m12:
        if len(m) < 2 or m[0].distance > ratio * m[1].distance or m21.get(m[0].trainIdx) != m[0].queryIdx:
            continue
        (ul, vl), (ur, vr) = kl[m[0].queryIdx].pt, kr[m[0].trainIdx].pt
        d = ul - ur
        if abs(vl - vr) <= max_dy and d > 0.5:
            out.append((ul, vl, f * b / d))
    return np.array(out, float).reshape(-1, 3)


def priorda_depth(L, pts, W, H):
    """Prior Depth Anything's metric depth (H, W) for the rectified left picture ``L`` (uint8 gray) with the sparse
    prior ``pts`` (u, v, z); at PRIORDA["scale"] of the picture (half on a GPU out of memory), brought back to (H, W)."""
    import cv2
    import torch
    net, dev = _priorda()
    sc_ = float(PRIORDA["scale"])
    for attempt in range(2):
        w_, h_ = int(round(W * sc_)), int(round(H * sc_))
        img = cv2.cvtColor(cv2.resize(L, (w_, h_), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2RGB)
        prior = np.zeros((h_, w_), np.float32)
        iu = np.clip((pts[:, 0] * sc_).astype(int), 0, w_ - 1)
        iv = np.clip((pts[:, 1] * sc_).astype(int), 0, h_ - 1)
        prior[iv, iu] = pts[:, 2].astype(np.float32)
        try:
            with torch.no_grad():
                out = net.infer_one_sample(image=np.ascontiguousarray(img), prior=prior, visualize=False)
            D = out.squeeze().float().cpu().numpy()
            if D.shape != (h_, w_):
                D = cv2.resize(D, (w_, h_), interpolation=cv2.INTER_LINEAR)
            return cv2.resize(D, (W, H), interpolation=cv2.INTER_LINEAR) if (w_, h_) != (W, H) else D
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and attempt == 0 and sc_ > 0.3:
                torch.cuda.empty_cache()
                sc_ *= 0.5
                PRIORDA["scale"] = sc_
                log(f"    priorda: out of GPU memory - the pairs from here on at {sc_:.2f} of the picture")
                continue
            raise


def _save_prior_depths(name, L, Zs, ok, pts, D, Zm):
    import cv2
    d = Path(DEPTH["save"])
    d.mkdir(parents=True, exist_ok=True)
    lo, hi = np.nanpercentile(D, [2, 98])

    def col(Z, m=None):
        z = np.clip((np.nan_to_num(Z, nan=hi) - lo) / max(hi - lo, 1e-6), 0, 1)
        c = cv2.applyColorMap((255 * (1 - z)).astype(np.uint8), cv2.COLORMAP_TURBO)
        if m is not None:
            c[~m] = 0
        return c
    H, W = L.shape
    P = np.zeros((H, W), np.float32)
    for u_, v_, z_ in pts:
        cv2.circle(P, (int(u_), int(v_)), 4, float(z_), -1)
    tiles = [cv2.cvtColor(L, cv2.COLOR_GRAY2BGR), col(Zs, ok), col(P, P > 0), col(D),
             col(cv2.resize(np.nan_to_num(Zm, nan=0.0), (W, H), interpolation=cv2.INTER_NEAREST),
                 cv2.resize(np.isfinite(Zm).astype(np.uint8), (W, H)) > 0)]
    tiles = [cv2.resize(x, (W // 2, H // 2)) for x in tiles]
    for x, lab in zip(tiles, ("rectified left", "SGBM (left-right checked)", f"sparse prior ({len(pts)} points)",
                              "Prior Depth Anything", "posed model")):
        cv2.putText(x, lab, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.imwrite(str(d / f"{name}_priorda.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:] + [np.zeros_like(tiles[0])])]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def model_depth_rect(sc, CL, Rr, f, W, H, step=8):
    """The posed model's depth along the rectified left camera's axis at every step-th pixel (nan where no hit)."""
    import open3d as o3d
    u, v = np.meshgrid(np.arange(0, W, step) + 0.5, np.arange(0, H, step) + 0.5)
    d = np.stack([(u - W / 2) / f, (v - H / 2) / f, np.ones_like(u)], -1).reshape(-1, 3)
    dw = d @ Rr
    n = np.linalg.norm(dw, axis=1)
    r = sc.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(CL, dw.shape), dw / n[:, None]], 1).astype(np.float32)))
    t_ = r["t_hit"].numpy()
    Z = np.where(np.isfinite(t_), t_ / n, np.nan)          # range along the ray -> depth along the axis
    return Z.reshape(u.shape)


def fiducial_prompts(CL, Rr, f, W, H, Zm, step=8, tol=0.02):
    """Christian, 5 Dec 2026, 18:10: "You can use the fiducials and VFs as the metric prompts".  The surveyed deck
    targets and the vicarious fiducials (rpp/data/rover/rover_vf_points.json, RNAV, about 0.04 mm; the differential
    bar's targets are not in it - they stay a check no step uses) in the rectified left camera: [(u, v, depth)] for
    those in the picture and on the posed model's surface there (within ``tol``; an occluded one is left out)."""
    from rpp.ibr.rover_deck import MECH_IN_RNAV_M
    from rpp.ibr.rover_fit import VF_FILE
    pts = json.loads(Path(VF_FILE).read_text(encoding="utf-8"))["points"]
    X = np.array([v["rnav_m"] for v in pts.values()], float) - MECH_IN_RNAV_M          # RMECH
    q = (X - CL) @ Rr.T
    z = q[:, 2]
    ok = z > 0.1
    u = np.where(ok, q[:, 0] / np.where(ok, z, 1) * f + W / 2, -1)
    v = np.where(ok, q[:, 1] / np.where(ok, z, 1) * f + H / 2, -1)
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    out = []
    for i in np.flatnonzero(ok):
        zm = Zm[min(int(v[i] // step), Zm.shape[0] - 1), min(int(u[i] // step), Zm.shape[1] - 1)]
        if np.isfinite(zm) and abs(zm - z[i]) <= tol + 0.01 * z[i]:
            out.append((float(u[i]), float(v[i]), float(z[i])))
    return out


def promptda_depth(L, Zs, ok, Zm, fid=()):
    """Prompt Depth Anything's depth (H, W) for the rectified left picture ``L`` (uint8 gray), prompted with the SGBM
    depth ``Zs`` where ``ok`` and the model depth ``Zm`` (low resolution) elsewhere, both at DEPTH["prompt_hw"]."""
    import cv2
    import torch
    predict, dev = _promptda()
    H, W = L.shape
    ph, pw = DEPTH["prompt_hw"]
    Zm_full = cv2.resize(np.nan_to_num(Zm, nan=0.0).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    P = np.where(ok, Zs, Zm_full).astype(np.float32)
    have = (P > 0.05) & np.isfinite(P)
    # a median of the valid values per prompt cell (holes from the cells' neighbours)
    cy, cx = H // ph, W // pw
    Pc = np.where(have, P, np.nan)[:ph * cy, :pw * cx].reshape(ph, cy, pw, cx)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        prompt = np.nanmedian(Pc, axis=(1, 3))
    if np.isnan(prompt).any():
        fill = np.nanmedian(prompt) if np.isfinite(prompt).any() else 1.0
        prompt = np.where(np.isfinite(prompt), prompt, fill)
    for (u_, v_, z_) in fid:                                    # the surveyed points outrank stereo and model
        prompt[min(int(v_ // cy), ph - 1), min(int(u_ // cx), pw - 1)] = z_
    H14, W14 = (H // 14) * 14, (W // 14) * 14
    rgb = cv2.cvtColor(cv2.resize(L, (W14, H14), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2RGB)
    img = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255.0).to(dev)
    pr = torch.from_numpy(prompt.astype(np.float32))[None, None].to(dev)
    with torch.no_grad():
        out = predict(img, pr)
    D = out.squeeze().float().cpu().numpy()
    return cv2.resize(D, (W, H), interpolation=cv2.INTER_LINEAR), prompt


def _save_depths(name, L, Zs, ok, prompt, D, Zm):
    import cv2
    d = Path(DEPTH["save"])
    d.mkdir(parents=True, exist_ok=True)
    lo, hi = np.nanpercentile(D, [2, 98])

    def col(Z, m=None):
        z = np.clip((np.nan_to_num(Z, nan=hi) - lo) / max(hi - lo, 1e-6), 0, 1)
        c = cv2.applyColorMap((255 * (1 - z)).astype(np.uint8), cv2.COLORMAP_TURBO)
        if m is not None:
            c[~m] = 0
        return c
    H, W = L.shape
    tiles = [cv2.cvtColor(L, cv2.COLOR_GRAY2BGR), col(Zs, ok), col(cv2.resize(prompt, (W, H), interpolation=cv2.INTER_NEAREST)),
             col(D), col(cv2.resize(np.nan_to_num(Zm, nan=0.0), (W, H), interpolation=cv2.INTER_NEAREST), cv2.resize(np.isfinite(Zm).astype(np.uint8), (W, H)) > 0)]
    tiles = [cv2.resize(x, (W // 2, H // 2)) for x in tiles]
    for x, lab in zip(tiles, ("rectified left", "SGBM (left-right checked)", "prompt", "Prompt Depth Anything", "posed model")):
        cv2.putText(x, lab, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    row1 = np.hstack(tiles[:3])
    row2 = np.hstack(tiles[3:] + [np.zeros_like(tiles[0])])
    cv2.imwrite(str(d / f"{name}_promptda.jpg"), np.vstack([row1, row2]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def pair_points(folder, nL, nR, pose, sc, W=2400, H=1800, f=950.0, ndisp=16 * 44, block=5, max_range=4.0):
    """RMECH points of one Navcam pair, their signed distance to the model, both eyes' centers."""
    import cv2
    cL, RL, CL = cam_mech(folder, nL, pose)
    cR, RR, CR = cam_mech(folder, nR, pose)
    b = CR - CL
    x = b / np.linalg.norm(b)
    z = RL[2] + RR[2]
    z -= x * (z @ x)
    z /= np.linalg.norm(z)
    Rr = np.stack([x, np.cross(z, x), z])
    jl, jr = source(folder).picture(nL), source(folder).picture(nR)
    gl, gr = cv2.imread(str(jl), 0), cv2.imread(str(jr), 0)
    sl, sr = gl.shape[1] / cL.width, gr.shape[1] / cR.width
    mxl, myl = rect_maps(cL, RL, Rr, f, W, H)
    mxr, myr = rect_maps(cR, RR, Rr, f, W, H)
    L = cv2.remap(gl, mxl * sl, myl * sl, cv2.INTER_LINEAR)
    Rg = cv2.remap(gr, mxr * sr, myr * sr, cv2.INTER_LINEAR)
    mk = lambda lo: cv2.StereoSGBM_create(minDisparity=lo, numDisparities=ndisp, blockSize=block, P1=8 * block * block,
                                          P2=32 * block * block, disp12MaxDiff=1, uniquenessRatio=10,
                                          speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    dl = mk(0).compute(L, Rg).astype(np.float32) / 16
    dr = -mk(-ndisp).compute(Rg, L).astype(np.float32) / 16
    xx = np.arange(W)[None].repeat(H, 0)
    xr = np.clip(np.rint(xx - dl).astype(int), 0, W - 1)
    ok = (dl > 0.5) & (np.abs(dl - dr[np.arange(H)[:, None], xr]) <= 1.0) & (L > 3)
    Z = f * np.linalg.norm(b) / np.maximum(dl, 1e-3)
    if DEPTH["method"] == "promptda" and _promptda() is not None:
        try:                                                      # z88: a pair PromptDA fails on keeps SGBM
            step = 8
            Zm = model_depth_rect(sc, CL, Rr, f, W, H, step)
            fid = fiducial_prompts(CL, Rr, f, W, H, Zm, step) if DEPTH["fiducials"] else []
            D, prompt = promptda_depth(L, Z, ok, Zm, fid)
            if fid:                                                 # how well the result holds the surveyed points
                res = [D[min(int(v_), H - 1), min(int(u_), W - 1)] - z_ for u_, v_, z_ in fid]
                log(f"    promptda {nL[:19]}: {len(fid)} fiducials as prompts, result minus survey median {1000 * np.median(res):+.1f} mm")
            Zm_full = cv2.resize(np.nan_to_num(Zm, nan=0.0).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
            agree = ok & (np.abs(D - Z) <= DEPTH["agree"] * Z)
            near_model = ~ok & (Zm_full > 0) & (np.abs(D - Zm_full) <= MISS_NEAR_M) & (L > 3)
            st_ = folder.name
            if DEPTH["save"] and DEPTH["saved"].get(st_, 0) < DEPTH["save_pairs"]:
                _save_depths(f"{st_}_{nL[:19]}", L, Z, ok, prompt, D, Zm)
                DEPTH["saved"][st_] = DEPTH["saved"].get(st_, 0) + 1
            log(f"    promptda {nL[:19]}: SGBM {ok.mean():.2f} of the pixels, agrees on {agree.sum() / max(ok.sum(), 1):.2f} of them; "
                f"{near_model.mean():.2f} more near the model")
            Z = np.where(ok, np.where(agree, D, Z), D)
            ok = (ok | near_model) & (D > 0.05)
            DEPTH["n_pda"] = DEPTH.get("n_pda", 0) + 1
        except Exception as e:                                    # noqa: BLE001
            DEPTH["n_fallback"] = DEPTH.get("n_fallback", 0) + 1
            log(f"    promptda {nL[:19]}: failed ({type(e).__name__}: {str(e)[:160]}) - SGBM kept for this pair")
            if "out of memory" in str(e).lower() and DEPTH["net"] and DEPTH["net"][1] == "cuda":
                DEPTH["net"], DEPTH["device"] = None, "cpu"                       # the next pairs on the CPU
    if DEPTH["method"] == "priorda" and _priorda() is not None:
        try:                                                      # a pair it fails on keeps SGBM
            step = 8
            Zm = model_depth_rect(sc, CL, Rr, f, W, H, step)
            fid = fiducial_prompts(CL, Rr, f, W, H, Zm, step) if DEPTH["fiducials"] else []
            pts, n_on, how = np.zeros((0, 3)), 0, ""
            if PRIORDA["prior"] == "sfm":
                pts, n_on = sfm_prior_points(folder, nL, pose, CL, Rr, f, W, H, sc)
                how = f"{len(pts)} SfM points ({n_on} on the rover)"
            if PRIORDA["prior"] in ("deck", "deckjoint"):
                pts = deck_prior_points(CL, Rr, f, W, H, Zm, step)
                n_on = len(pts)
                how = f"{len(pts)} {'deck joint' if PRIORDA['prior'] == 'deckjoint' else 'rover-deck block'} points"
            if PRIORDA["prior"] == "sift" or n_on < PRIORDA["min_points"]:
                sp = sift_prior_points(L, Rg, f, float(np.linalg.norm(b)))
                pts = np.concatenate([pts, sp]) if len(pts) else sp
                how += (" + " if how else "") + f"{len(sp)} SIFT stereo points"
            if fid:
                pts = np.concatenate([pts, np.array(fid, float)])
                how += f" + {len(fid)} surveyed"
            if len(pts) < PRIORDA["min_points"]:
                raise ValueError(f"too few prior points ({how or 0})")
            D = priorda_depth(L, pts, W, H)
            if fid:
                res = [D[min(int(v_), H - 1), min(int(u_), W - 1)] - z_ for u_, v_, z_ in fid]
                log(f"    priorda {nL[:19]}: result minus survey median {1000 * np.median(res):+.1f} mm ({len(fid)} targets)")
            Zm_full = cv2.resize(np.nan_to_num(Zm, nan=0.0).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
            agree = ok & (np.abs(D - Z) <= DEPTH["agree"] * Z)
            near_model = ~ok & (Zm_full > 0) & (np.abs(D - Zm_full) <= MISS_NEAR_M) & (L > 3)
            st_ = folder.name
            if DEPTH["save"] and DEPTH["saved"].get(st_, 0) < DEPTH["save_pairs"]:
                _save_prior_depths(f"{st_}_{nL[:19]}", L, Z, ok, pts, D, Zm)
                DEPTH["saved"][st_] = DEPTH["saved"].get(st_, 0) + 1
            log(f"    priorda {nL[:19]}: prior {how}; SGBM {ok.mean():.2f} of the pixels, agrees on "
                f"{agree.sum() / max(ok.sum(), 1):.2f} of them; {near_model.mean():.2f} more near the model")
            Z = np.where(ok, np.where(agree, D, Z), D)
            ok = (ok | near_model) & (D > 0.05)
            DEPTH["n_pda"] = DEPTH.get("n_pda", 0) + 1
        except Exception as e:                                    # noqa: BLE001
            DEPTH["n_fallback"] = DEPTH.get("n_fallback", 0) + 1
            log(f"    priorda {nL[:19]}: failed ({type(e).__name__}: {str(e)[:160]}) - SGBM kept for this pair")
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    X = CL + np.stack([(u - W / 2) / f * Z, (v - H / 2) / f * Z, Z], -1)[ok] @ Rr
    near = np.linalg.norm(X - CL, axis=1) < max_range
    X = X[near]
    return X, cast(sc, CL, X), np.stack([CL, CR])


def station_points(folder, min_share, work):
    """All deck pairs of one station: [(X, s, eyes)], cached in work/<station>.npz."""
    cache = work / (folder.name + ".npz")
    n_pda0 = DEPTH.get("n_pda", 0)
    # z96: a Prompt Depth Anything cache written while no model loaded (every pair SGBM) is no Prompt Depth Anything
    # result: such a cache is made again
    if DEPTH["method"] in ("promptda", "priorda") and cache.is_file():
        try:
            z_ = np.load(cache, allow_pickle=False)
            if "n_pda" not in z_.files or int(z_["n_pda"]) == 0:
                cache.unlink()
        except Exception:                                        # noqa: BLE001 - unreadable: made again
            cache.unlink()
    pose = json.loads((folder / "with_rover" / "rover_deck.json").read_text(encoding="utf-8"))
    if cache.is_file():
        z = np.load(cache, allow_pickle=False)
        n = int(z["n"])
        if n:                                            # an empty cache (the stopped run of 4 Dec) is made again
            return [(z[f"X{i}"].astype(float), z[f"s{i}"], z[f"e{i}"]) for i in range(n)], pose
    V, F, P, meta = base_model(pose)
    sc = scene(V, F)
    out = []
    src = source(folder)
    names = src.names()
    for nL in [n for n in names if n[:3].upper() == "NLF"]:
        cand = [n for n in names if n[:3].upper() == "NRF" and n[3:19] == nL[3:19]]
        if not cand:
            continue
        nR = cand[0]
        if src.picture(nL) is None or src.picture(nR) is None:
            continue
        cm = cam_mech(folder, nL, pose)
        if cm is None or cam_mech(folder, nR, pose) is None:
            continue
        cL, RL, CL = cm
        share = model_share(cL, RL, CL, sc)
        if share < min_share:
            continue
        t0 = time.time()
        X, s, eyes = pair_points(folder, nL, nR, pose, sc)
        h = np.isfinite(s)
        log(f"  {folder.name} {nL[:19]}: rover {share:.2f} of the picture, {len(X)} points, "
            f"{(np.abs(s[h]) < 0.01).mean():.2f} within 1 cm of the model ({time.time() - t0:.0f} s)")
        out.append((X, s, eyes))
    n_pda = DEPTH.get("n_pda", 0) - n_pda0 if DEPTH["method"] in ("promptda", "priorda") else 0
    np.savez_compressed(cache, n=len(out), n_pda=n_pda, **{f"X{i}": o[0].astype(np.float32) for i, o in enumerate(out)},
                        **{f"s{i}": o[1].astype(np.float32) for i, o in enumerate(out)},
                        **{f"e{i}": o[2] for i, o in enumerate(out)})
    return out, pose


def icp_to_body(pairs):
    """The rigid correction (4x4) that puts the station's points seen on the model onto its body."""
    import open3d as o3d
    from rpp.ibr import rover_model as RM
    V, F, P, meta = RM.load_with_parts()
    bi = meta["parts"].index("body")
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(V, float)), o3d.utility.Vector3iVector(F[P == bi]))
    m.compute_triangle_normals()
    tgt = m.sample_points_uniformly(400000, use_triangle_normal=True)
    X = np.concatenate([p[0][np.isfinite(p[1]) & (np.abs(p[1]) < 0.03)] for p in pairs])
    X = X[(X[:, 0] > -1.5) & (X[:, 0] < 0.9) & (np.abs(X[:, 1]) < 0.9) & (X[:, 2] > -0.8) & (X[:, 2] < 0.05)]
    if len(X) < 1000:
        return np.eye(4)
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X)).voxel_down_sample(0.004)
    r = o3d.pipelines.registration.registration_icp(src, tgt, 0.015, np.eye(4),
                                                    o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                                                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
    return np.asarray(r.transformation)


# ------------------------------------------------------------------------------------------------- shapes
def blob(M, s, cm, free_groups, min_pts=3, min_vox=20, thick=0.02, max_tris=3000, vox=0.005, as_tubes=False):
    """A closed mesh around the points M (signed distances s to the model), thickened away from cm, carved by the
    sight lines (eyes -> points seen on the model) of free_groups [(points, eyes (n, 2, 3))]."""
    from scipy import ndimage
    from skimage.measure import marching_cubes
    import open3d as o3d
    if len(M) < min_pts * min_vox:
        return None
    lo = M.min(0) - 0.04
    k = np.floor((M - lo) / vox).astype(int)
    shape = k.max(0) + 10
    cnt = np.zeros(shape, np.int32)
    np.add.at(cnt, tuple(k.T), 1)
    ssum = np.zeros(shape)
    np.add.at(ssum, tuple(k.T), np.where(np.isfinite(s), s, -0.05))
    occ = cnt >= min_pts

    def prune(v):
        lab, n = ndimage.label(v, structure=np.ones((3, 3, 3)))
        if n == 0:
            return None
        sizes = ndimage.sum(v, lab, range(1, n + 1))
        v &= np.isin(lab, 1 + np.flatnonzero(sizes >= min_vox))
        return v if v.any() else None
    occ = prune(occ)
    if occ is None:
        return None
    idx = np.argwhere(occ)
    c = lo + (idx + 0.5) * vox
    sm = ssum[occ] / cnt[occ]
    d = c - cm
    d /= np.linalg.norm(d, axis=1)[:, None]
    T = np.clip(np.abs(sm) - 0.003, vox, thick)
    vol = occ.copy()
    for st in np.arange(0.5 * vox, thick + 1e-9, 0.5 * vox):
        sel = st <= T
        kk = np.floor((c[sel] + st * d[sel] - lo) / vox).astype(int)
        ok = (kk >= 0).all(1) & (kk < shape).all(1)
        vol[tuple(kk[ok].T)] = True
    vol = ndimage.binary_closing(vol, structure=np.ones((3, 3, 3)))
    for X, E in free_groups:
        for e in range(E.shape[1]):
            dv = X - E[:, e]
            dv /= np.linalg.norm(dv, axis=1)[:, None]
            for st in np.arange(0.010, 0.6, 0.5 * vox):
                kk = np.floor((X - st * dv - lo) / vox).astype(int)
                ok = (kk >= 0).all(1) & (kk < shape).all(1)
                if ok.any():
                    vol[tuple(kk[ok].T)] = False
    vol = prune(vol)
    if vol is None:
        return None
    if as_tubes:                                # 4 Dec 2026: continuous tubes along the volume's skeleton
        return tubes_of(vol, lo, vox)
    verts, faces, _, _ = marching_cubes(np.pad(vol, 2).astype(np.float32), 0.5)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(lo + (verts - 2) * vox), o3d.utility.Vector3iVector(faces))
    m = m.filter_smooth_taubin(3)
    if len(faces) > max_tris:
        m = m.simplify_quadric_decimation(max_tris)
    m.remove_degenerate_triangles()
    m.remove_unreferenced_vertices()
    V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    a_, b_, c_ = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    if np.einsum("ij,ij->i", a_, np.cross(b_, c_)).sum() < 0:      # wound outward (marching cubes winds them inward)
        F = F[:, ::-1].copy()
    return V, F


TUBE_KEYS = ("c02", "c04", "c09", "c11")         # 4 Dec 2026 (Christian: "the blue marks can be more continuous and tube
#                                                  like"): the cable regions, made as tubes along their skeleton
TUBE_SIDES = 12
TUBE_RADIUS_M = (0.004, 0.022)                   # a tube's radius: the volume's median half-thickness along it, within this
TUBE_SPUR_M = 0.025                              # skeleton branches shorter than this that end freely are spurs (dropped)
TUBE_SMOOTH = 5                                  # a branch's points averaged over this many neighbors (each side)


def _skeleton_paths(sk):
    """The skeleton (bool 3-D) as paths of voxel indices between its ends and junctions (26-connected)."""
    from scipy import ndimage
    pts = {tuple(p) for p in np.argwhere(sk)}
    off = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]
    nb = {p: [q for q in ((p[0] + a, p[1] + b, p[2] + c) for a, b, c in off) if q in pts] for p in pts}
    nodes = {p for p, n in nb.items() if len(n) != 2}
    paths, used = [], set()
    for a in nodes:
        for b in nb[a]:
            e = (a, b)
            if e in used:
                continue
            path, prev, cur = [a], a, b
            while True:
                used.add((prev, cur))
                used.add((cur, prev))
                path.append(cur)
                if cur in nodes:
                    break
                nxt = [q for q in nb[cur] if q != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
            paths.append(path)
    loops = pts - {p for path in paths for p in path}          # closed loops with no junction
    while loops:
        start = next(iter(loops))
        path, prev, cur = [start], None, start
        while True:
            nxt = [q for q in nb[cur] if q != prev and q in loops and q not in path]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            path.append(cur)
        loops -= set(path)
        if len(path) > 2:
            paths.append(path + [path[0]])
    return paths, nodes, nb


def _sweep(P, r, sides=TUBE_SIDES):
    """A closed tube (V, F) of radius r along the polyline P (n, 3), capped at both ends."""
    n = len(P)
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1), 1e-12)[:, None]
    a = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N = [np.cross(T[0], a)]
    N[0] /= np.linalg.norm(N[0])
    for i in range(1, n):                                       # parallel transport: no twist
        v = N[-1] - T[i] * (N[-1] @ T[i])
        N.append(v / max(np.linalg.norm(v), 1e-12))
    N = np.asarray(N)
    B = np.cross(T, N)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = (np.cos(ang)[None, :, None] * N[:, None, :] + np.sin(ang)[None, :, None] * B[:, None, :]) * r
    V = (P[:, None, :] + ring).reshape(-1, 3)
    F = []
    for i in range(n - 1):
        for j in range(sides):
            a0, a1 = i * sides + j, i * sides + (j + 1) % sides
            b0, b1 = a0 + sides, a1 + sides
            F += [(a0, b0, a1), (a1, b0, b1)]
    c0, c1 = len(V), len(V) + 1
    V = np.vstack([V, P[0], P[-1]])
    for j in range(sides):
        F.append((c0, (j + 1) % sides, j))
        F.append((c1, (n - 1) * sides + j, (n - 1) * sides + (j + 1) % sides))
    return V, np.asarray(F, np.int64)


def tubes_of(vol, lo, vox):
    """Tubes along the skeleton of the carved volume: each branch smoothed, its radius the volume's median
    half-thickness along it (the distance transform), the branches joined at their junctions (they overlap there)."""
    from scipy import ndimage
    from skimage.morphology import skeletonize
    sk = skeletonize(vol.astype(np.uint8)) > 0
    if not sk.any():
        return None
    dt = ndimage.distance_transform_edt(vol) * vox
    paths, nodes, nb = _skeleton_paths(sk)
    Vs, Fs, n = [], [], 0
    for path in paths:
        idx = np.asarray(path)
        P = lo + (idx + 0.5) * vox
        L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        free_end = len(nb[path[0]]) == 1 or len(nb[path[-1]]) == 1
        if L < TUBE_SPUR_M and free_end:
            continue
        if len(P) >= 3:
            k = TUBE_SMOOTH
            pad = np.vstack([np.repeat(P[:1], k, 0), P, np.repeat(P[-1:], k, 0)])
            Ps = np.stack([np.convolve(pad[:, d], np.ones(2 * k + 1) / (2 * k + 1), mode="valid") for d in range(3)], 1)
            Ps[0], Ps[-1] = P[0], P[-1]                         # the ends stay at the junctions
            P = Ps
        r = float(np.clip(np.median(dt[tuple(idx.T)]), *TUBE_RADIUS_M))
        V, F = _sweep(P, r)
        Vs.append(V)
        Fs.append(F + n)
        n += len(V)
    if not Vs:
        return None
    return np.concatenate(Vs), np.concatenate(Fs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", type=Path, help="single_sites folder")
    ap.add_argument("--stations", nargs="*", help="default: every station with with_rover/rover_deck.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work", type=Path, help="cache of each station's points (default: <out folder>/stereo)")
    ap.add_argument("--min-share", type=float, default=0.2)
    ap.add_argument("--hold-out", default="")
    ap.add_argument("--min-stations", type=int, default=3, help="fewer stations with deck pairs: nothing is written")
    ap.add_argument("--max-shift-mm", type=float, default=20.0, help="a station moved further onto the body is left out")
    ap.add_argument("--max-turn-deg", type=float, default=1.0)
    ap.add_argument("--min-on-model", type=float, default=0.35, help="share of a station's points within 1 cm of the model")
    ap.add_argument("--all", action="store_true", help="every supported cluster away from the moving parts")
    ap.add_argument("--tubes", nargs="*", default=list(TUBE_KEYS), help="regions made as tubes along their skeleton")
    ap.add_argument("--depth", choices=("sgbm", "promptda", "priorda"), default="sgbm", help="step 2's depth (see the module)")
    ap.add_argument("--pda-prior", choices=("sfm", "sift", "deck", "deckjoint"), default=PRIORDA["prior"], help="priorda: the sparse prior")
    ap.add_argument("--deck-joint", default=PRIORDA["deck_joint"], help="priorda deckjoint: the deck joint's jr_*.json")
    ap.add_argument("--deck-block", default=PRIORDA["deck_block"], help="priorda deck: the rover-deck block folder")
    ap.add_argument("--pda-scale", type=float, default=PRIORDA["scale"], help="priorda: share of the rectified picture")
    ap.add_argument("--pda-size", default="vitb", choices=("vits", "vitb", "vitl"), help="priorda: the coarse model")
    ap.add_argument("--pda-model", default=DEPTH["model"], help="Hugging Face name of the Prompt Depth Anything weights")
    ap.add_argument("--pda-device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--pda-agree", type=float, default=DEPTH["agree"], help="share of range within which it must agree with SGBM")
    ap.add_argument("--save-depth", type=Path, help="pictures of the depths of the first pairs of each station")
    ap.add_argument("--save-pairs", type=int, default=DEPTH["save_pairs"])
    ap.add_argument("--no-fiducial-prompts", action="store_true", help="prompt with stereo and model only")
    a = ap.parse_args()
    DEPTH.update(method=a.depth, model=a.pda_model, agree=a.pda_agree, save=a.save_depth, save_pairs=a.save_pairs, device=a.pda_device,
                 fiducials=not a.no_fiducial_prompts)
    PRIORDA.update(prior=a.pda_prior, scale=a.pda_scale, frozen=a.pda_size, deck_block=a.deck_block, deck_joint=a.deck_joint)
    if a.depth == "priorda" and a.pda_prior in ("deck", "deckjoint"):
        try:
            deck_points()                                 # loaded and checked once, before any station
        except Exception as e:                            # noqa: BLE001
            log(f"the rover-deck block cannot be the prior: {type(e).__name__}: {e}")
            return 2
    if a.depth == "priorda" and a.work is None:           # its own cache
        a.work = a.out.parent / f"stereo_priorda_{a.pda_prior}_{a.pda_size}"
    if a.depth == "promptda" and a.work is None:          # its own cache: never mixed with the SGBM points
        # z96: one cache per weights and device class - the 6 Dec Large run read the 5 Dec Small run's cache, whose
        # pairs had all kept SGBM (no model loaded), so it computed nothing ("0 pairs, SGBM kept on 0")
        tag = next((e for e in ("vits", "vitb", "vitl", "vitg") if e in a.pda_model), "model")
        a.work = a.out.parent / f"stereo_promptda_{tag}"
    from scipy import ndimage
    import open3d as o3d
    from rpp.ibr import rover_model as RM
    work = a.work or a.out.parent / "stereo"
    work.mkdir(parents=True, exist_ok=True)
    names = dict(RM.ADDED_KEYS)
    regions = [(k, names.get(k, k), np.array(lo), np.array(hi)) for k, (lo, hi) in REGIONS.items()]
    stations = a.stations or sorted(p.parent.parent.name for p in a.root.glob("*/with_rover/rover_deck.json"))
    log(f"{len(stations)} stations: {' '.join(stations)}")
    data = {}
    left_out = {}
    for st in stations:
        try:                                             # one station that cannot be read does not stop the others
            pairs, pose = station_points(a.root / st, a.min_share, work)
        except Exception as e:                           # noqa: BLE001
            left_out[st] = f"{type(e).__name__}: {e}"
            log(f"{st}: left out ({left_out[st]})")
            continue
        _SOURCES.pop(str(a.root / st), None)             # the block's model is not kept in memory
        if not pairs:
            left_out[st] = "no Navcam pair with the rover in it"
            continue
        on = np.concatenate([np.abs(p[1][np.isfinite(p[1])]) < 0.01 for p in pairs])
        T = icp_to_body(pairs)
        ang = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
        log(f"{st}: {len(pairs)} pairs; on the body by {np.round(T[:3, 3] * 1000, 1)} mm, {ang:.3f} deg; "
            f"{on.mean():.2f} of the points within 1 cm of the model")
        # the rover placement (rover_deck.json) and the block's model must be of the same alignment: a station whose
        # points do not land on the body is left out, not forced onto it
        if np.linalg.norm(T[:3, 3]) > a.max_shift_mm / 1000 or ang > a.max_turn_deg or on.mean() < a.min_on_model:
            left_out[st] = (f"its points are not on the model ({np.linalg.norm(T[:3, 3]) * 1000:.0f} mm, {ang:.2f} deg, "
                            f"{on.mean():.2f} within 1 cm)")
            log(f"{st}: left out - {left_out[st]}")
            continue
        data[st] = [(X @ T[:3, :3].T + T[:3, 3], s, e @ T[:3, :3].T + T[:3, 3]) for X, s, e in pairs]
    log(f"{len(data)} stations with deck pairs: {' '.join(data)}; {len(left_out)} left out")
    for k_, v_ in left_out.items():
        log(f"  left out {k_}: {v_}")
    if len([s_ for s_ in data if s_ != a.hold_out]) < a.min_stations:
        log(f"too few stations ({len(data)}; --min-stations {a.min_stations}): nothing written")
        return 2
    V0, F0, P0, meta0 = base_model({})
    near = o3d.t.geometry.RaycastingScene()
    near.add_triangles(o3d.core.Tensor(V0.astype(np.float32)), o3d.core.Tensor(F0.astype(np.uint32)))
    shape = np.ceil(GRID_SIZE / VOX).astype(int)

    def keys(X):
        k = np.floor((X - GRID_LO) / VOX).astype(int)
        return k, (k >= 0).all(1) & (k < shape).all(1)
    cand_st, seen_st, cand = {}, {}, []
    for st, pairs in data.items():
        fr, sn = np.zeros(shape, bool), np.zeros(shape, bool)
        for X, s, e in pairs:
            k, ok = keys(X)
            sn[tuple(k[ok].T)] = True
            c = ok & ((np.isfinite(s) & (s < -FRONT_M[0]) & (s > -FRONT_M[1])) | ~np.isfinite(s))
            if (~np.isfinite(s) & c).any():
                m = ~np.isfinite(s) & c
                dist = near.compute_distance(o3d.core.Tensor(X[m].astype(np.float32))).numpy()
                c[np.flatnonzero(m)[dist > MISS_NEAR_M]] = False
            fr[tuple(k[c].T)] = True
            cand.append((st, X[c], s[c]))
        cand_st[st] = ndimage.binary_dilation(fr, iterations=1)
        seen_st[st] = ndimage.binary_dilation(sn, iterations=2)

    def support(X, exclude=""):
        k, ok = keys(X)
        k = np.clip(k, 0, shape - 1)
        nf = sum(v[tuple(k.T)].astype(int) for s_, v in cand_st.items() if s_ != exclude)
        ns = sum(v[tuple(k.T)].astype(int) for s_, v in seen_st.items() if s_ != exclude)
        return ok & ((nf >= 2) | ((ns == 1) & (nf == 1)))
    pts = [(st, X[support(X, a.hold_out)], s[support(X, a.hold_out)]) for st, X, s in cand if st != a.hold_out]
    M = np.concatenate([p[1] for p in pts]) if pts else np.zeros((0, 3))
    S = np.concatenate([p[2] for p in pts]) if pts else np.zeros(0)
    eyes_mid = np.mean([e.mean(0) for st, pairs in data.items() for _, _, e in pairs], axis=0)
    log(f"{len(M)} supported candidate points from {len(data) - bool(a.hold_out)} stations")
    if a.all:                                   # clusters away from the moving parts: a list to review
        mv = np.isin(P0, [meta0["parts"].index(p) for p in MOVING if p in meta0["parts"]])
        ms = o3d.t.geometry.RaycastingScene()
        ms.add_triangles(o3d.core.Tensor(V0.astype(np.float32)), o3d.core.Tensor(F0[mv].astype(np.uint32)))
        far = ms.compute_distance(o3d.core.Tensor(M.astype(np.float32))).numpy() > 0.05
        k, ok = keys(M[far])
        g = np.zeros(shape, bool)
        g[tuple(k[ok].T)] = True
        lab, n = ndimage.label(g, structure=np.ones((3, 3, 3)))
        sizes = ndimage.sum(g, lab, range(1, n + 1))
        regions = []
        for j in np.flatnonzero(sizes >= 40):
            idx = np.argwhere(lab == j + 1)
            regions.append((f"a{j:03d}", f"cluster of {int(sizes[j])} voxels", GRID_LO + idx.min(0) * VOX - 0.01,
                            GRID_LO + (idx.max(0) + 1) * VOX + 0.01))
        log(f"--all: {len(regions)} clusters of >= 40 voxels")
    out, items = {}, []
    for key, name, lo, hi in regions:
        inb = (M > lo).all(1) & (M < hi).all(1)
        free = []
        for st, pairs in data.items():
            if st == a.hold_out:
                continue
            for X, s, e in pairs:
                on = np.isfinite(s) & (np.abs(s) < 0.008) & (X > lo - 0.3).all(1) & (X < hi + 0.3).all(1)
                if on.any():
                    free.append((X[on], np.repeat(e[None], on.sum(), 0)))
        r = blob(M[inb], S[inb], eyes_mid, free, as_tubes=key in a.tubes)
        log(f"{key} {name}: {int(inb.sum())} points -> {'nothing' if r is None else f'{len(r[1])} faces'}")
        if r is None:
            continue
        out["v_" + key], out["f_" + key] = np.round(r[0], 4).astype(np.float32), r[1].astype(np.int32)
        items.append(dict(key=key, name=name, points=int(inb.sum()), faces=int(len(r[1])), tubes=key in a.tubes,
                          min=np.round(r[0].min(0), 3).tolist(), max=np.round(r[0].max(0), 3).tolist()))
    if a.hold_out and a.hold_out in data:        # the held-out station's view of the shapes
        V, F, P, meta = base_model({})
        Vs, Fs, n = [V], [F], len(V)
        for it in items:
            Vs.append(out["v_" + it["key"]].astype(float))
            Fs.append(out["f_" + it["key"]] + n)
            n += len(Vs[-1])
        sc = scene(np.concatenate(Vs), np.concatenate(Fs))
        for it in items:
            lo, hi = np.array(it["min"]) - 0.03, np.array(it["max"]) + 0.03
            tot = np.zeros(4, int)
            for X, s, e in data[a.hold_out]:
                b = (X > lo).all(1) & (X < hi).all(1)
                if not b.any():
                    continue
                s1 = cast(sc, e[0], X[b])
                s0 = s[b]
                c = (np.isfinite(s0) & (s0 < -0.015) & (s0 > -0.25)) | ~np.isfinite(s0)
                on = np.isfinite(s0) & (np.abs(s0) < 0.01)
                tot += [c.sum(), (c & np.isfinite(s1) & (np.abs(s1) < 0.015)).sum(), on.sum(), (on & (s1 > 0.015)).sum()]
            log(f"held-out {a.hold_out} {it['key']}: {tot[1] / max(tot[0], 1):.2f} of {tot[0]} candidates explained; "
                f"{tot[3] / max(tot[2], 1):.3f} of {tot[2]} points seen on the model hidden")
    out["meta"] = np.array(json.dumps(dict(made=time.strftime("%d %b %Y") + ", Navcam stereo of " + ", ".join(
        s for s in data if s != a.hold_out) + " (scripts/dev/rover_model_study/added_hardware.py)",
        frame="RMECH meters (x forward, y right, z down, z 0 at the deck top)", items=items, left_out=left_out)))
    np.savez_compressed(a.out, **out)
    log(f"{a.out}: {len(items)} shapes, {sum(i['faces'] for i in items)} faces")
    if DEPTH["method"] == "priorda":
        log(f"depth: Prior Depth Anything on {DEPTH.get('n_pda', 0)} pairs, SGBM kept on {DEPTH.get('n_fallback', 0)}"
            + (f"; the model was not loaded ({DEPTH['failed']})" if DEPTH.get("failed") else ""))
    if DEPTH["method"] == "promptda":                           # z88: what the depth of the pairs really was
        log(f"depth: Prompt Depth Anything on {DEPTH.get('n_pda', 0)} pairs, SGBM kept on {DEPTH.get('n_fallback', 0)}"
            + (f"; the model was not loaded ({DEPTH['failed']})" if DEPTH.get("failed") else ""))


if __name__ == "__main__":
    sys.exit(main())
