"""
The cameras' poses in the rover navigation frame from RPP's own mast, rig and mount parameters (1.1.3).

``M2020_mast.json`` in the camera-model folder (``rpp cmods``) holds:

* ``chain``: the remote sensing mast's kinematic chain from the deck joint (the Navcams through the mast's azimuth
  and elevation resolver angles and the Navcam temperature):
      R_cam<-RNAV = Rot(qT (T - T0)) . Rot(Q) . Ry(el (1 + k_el))^T . Rz(az (1 + k_az))^T . Rot(W)
      C           = [P_x, P_y, 0] + Rot(G) . Rz(az (1 + k_az)) . (h + Ry(-el (1 + k_el)) . c)
* ``zcam``: each Mastcam-Z zoom's cameras on the mast head (c, Q in the chain's head frame), from the aligned blocks
  (``rpp_studies.calibration.zcam_mast_head``); empty until that study has run with this chain;
* ``hazcam``: the front and rear left Hazcams in the rover frame and each pair's rig.

Angles in radians, lengths in meters.  ``rpp cmod build`` uses it; the studies' chain code
(``rpp_studies.calibration.zcam_mast_head``) is the same chain.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

MAST_FILE = "M2020_mast.json"
PathLike = Union[str, Path]


def Rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def Ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def RV(v) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(v, float)).as_matrix()


def chain_pose(m: Dict[str, Any], eye: str, az: float, el: float, T: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """R (cam <- RNAV) and C (RNAV, m) of Navcam ``eye`` ('L' or 'R') at the resolver angles ``az``, ``el`` (rad) and
    the Navcam temperature ``T`` (degC; None: the chain's reference)."""
    p = m["params"]
    ka, ke = p.get("k_az", 0.0), p.get("k_el", 0.0)
    dT = 0.0 if T is None else (T - p.get("T0_C", -20.0))
    R = (RV(np.asarray(p[f"qT_{eye}_rad_per_C"]) * dT) @ RV(p[f"Q_{eye}_rotvec_rad"]) @ Ry(el * (1 + ke)).T
         @ Rz(az * (1 + ka)).T @ RV(p["W_rotvec_rad"]))
    C = (np.r_[p["P_xy_m"], 0.0] + RV(p["G_rotvec_rad"]) @ Rz(az * (1 + ka))
         @ (np.asarray(p["h_m"]) + Ry(-el * (1 + ke)) @ np.asarray(p[f"c_{eye}_m"])))
    return R, C


def head_pose(m: Dict[str, Any], c, Q_rotvec, az: float, el: float) -> Tuple[np.ndarray, np.ndarray]:
    """R (cam <- RNAV) and C (RNAV, m) of a camera mounted on the mast head at ``c`` (head frame, m) with rotation
    ``Q`` (cam <- head): the chain with that mount in place of a Navcam's."""
    p = m["params"]
    a, e = az * (1 + p.get("k_az", 0.0)), el * (1 + p.get("k_el", 0.0))
    R = RV(Q_rotvec) @ Ry(e).T @ Rz(a).T @ RV(p["W_rotvec_rad"])
    C = np.r_[p["P_xy_m"], 0.0] + RV(p["G_rotvec_rad"]) @ Rz(a) @ (np.asarray(p["h_m"]) + Ry(-e) @ np.asarray(c, float))
    return R, C


def head_mount(m: Dict[str, Any], R: np.ndarray, C: np.ndarray, az: float, el: float) -> Tuple[np.ndarray, np.ndarray]:
    """The inverse of :func:`head_pose`: (c, Q matrix) of a camera pose (R cam <- RNAV, C) at ``az``, ``el``."""
    p = m["params"]
    a, e = az * (1 + p.get("k_az", 0.0)), el * (1 + p.get("k_el", 0.0))
    c = Ry(-e).T @ (Rz(a).T @ RV(p["G_rotvec_rad"]).T @ (np.asarray(C, float) - np.r_[p["P_xy_m"], 0.0]) - np.asarray(p["h_m"]))
    return c, np.asarray(R, float) @ RV(p["W_rotvec_rad"]).T @ Rz(a) @ Ry(e)


def mast_file(folder: Optional[PathLike] = None) -> Path:
    from .calib.models import _folder
    from .paths import package_cmods_dir
    f = _folder(folder) / MAST_FILE
    return f if f.is_file() else package_cmods_dir() / MAST_FILE


def load_mast(folder: Optional[PathLike] = None) -> Optional[Dict[str, Any]]:
    """The mast file of the camera-model folder (the package's when the folder has none); None when there is none."""
    f = mast_file(folder)
    if not f.is_file():
        return None
    d = json.loads(f.read_text(encoding="utf-8"))
    d["file"] = str(f)
    return d


def rsm_angles(label: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    """The mast's azimuth and elevation resolver angles (rad) of a label (``RSM_ARTICULATION_STATE``); None without."""
    from .labels import label_get
    g = label_get(label, "RSM_ARTICULATION_STATE")
    if not g:
        return None
    names = [str(n).upper() for n in (g.get("ARTICULATION_DEVICE_ANGLE_NAME") or [])]
    vals = g.get("ARTICULATION_DEVICE_ANGLE") or []
    out = {}
    for n, v in zip(names, vals):
        try:
            out[n] = float(v[0] if isinstance(v, (list, tuple)) else v)
        except (TypeError, ValueError):
            continue
    az = out.get("AZIMUTH FINAL-RESOLVER", out.get("AZIMUTH-RESOLVER"))
    el = out.get("ELEVATION FINAL-RESOLVER", out.get("ELEVATION-RESOLVER"))
    if az is None or el is None or not (np.isfinite(az) and np.isfinite(el)) or abs(az) > 1e3 or abs(el) > 1e3:
        return None
    return az, el


def camera_pose(mast: Dict[str, Any], family: str, eye: str, label: Dict[str, Any], sol: Optional[float] = None,
                T: Optional[float] = None, zoom: Optional[int] = None, cmods: Optional[PathLike] = None) -> Dict[str, Any]:
    """
    RPP's pose of a camera in the rover navigation frame for a label: {"R" (cam <- RNAV), "C" (m), "source": [lines]},
    or {"why": reason} when the mast file cannot give one (no resolver angles; a zoom without a mount).
    Navcam left: the chain; Navcam right: the left camera and the Navcam rig at ``sol`` and ``T``.  Mastcam-Z left: its
    zoom's mount on the head; right: the left camera and the zoom model's rig.  Hazcams: their mounts on the body.
    """
    from . import calib
    from .calib import models as M
    src = [f"{Path(mast.get('file', MAST_FILE)).name}: {mast.get('source', 'mast chain')}"]
    if family in ("F", "R"):
        h = (mast.get("hazcam") or {}).get(family)
        if not h:
            return {"why": f"the mast file has no {family} Hazcam mount"}
        R, C = RV(h["R_L_rotvec_rad"]), np.asarray(h["C_L_m"], float)
        if eye == "R":
            Rr = RV(h["rig_rotvec_rad"])
            C = C + R.T @ np.asarray(h["C_R_in_L_m"], float)
            R = Rr @ R
            src.append("right camera: the pair's rig of the deck joint")
        src.append("body-fixed mount (no mast angles)")
        return {"R": R, "C": C, "source": src}
    ang = rsm_angles(label)
    if ang is None:
        return {"why": "the label has no mast resolver angles (RSM_ARTICULATION_STATE)"}
    az, el = ang
    src.append(f"mast resolver angles az {np.degrees(az):.4f} deg, el {np.degrees(el):.4f} deg")
    ch = mast["chain"]
    if family == "N":
        R, C = chain_pose(ch, "L", az, el, T)
        if eye == "R":
            rig = M.load_rig("N", cmods)
            if rig is None:
                R, C = chain_pose(ch, "R", az, el, T)
                src.append("right camera: the chain's own right mount (no Navcam rig file)")
            else:
                Rr, t, _ = calib.rig_at(rig, sol, T)
                if t is None:
                    t = np.asarray(rig["t_sensor_from_ref_m"], float)
                C = C - R.T @ Rr.T @ t                       # x_R = Rr x_L + t, so C_R (in L) = -Rr^T t
                R = Rr @ R
                src.append(f"right camera: the left camera and {Path(rig['file']).name if rig.get('file') else 'the Navcam rig'} "
                           f"at sol {sol}, {T} degC (baseline {1e3 * np.linalg.norm(t):.3f} mm)")
        return {"R": R, "C": C, "source": src}
    if family == "Z":
        zc = mast.get("zcam") or {}
        mt = zc.get(f"Z{eye}{int(zoom or 0):03d}")
        if mt:
            R, C = head_pose(ch, mt["c_m"], mt["Q_rotvec_rad"], az, el)
            src.append(f"Mastcam-Z {eye} {zoom} mm mount on the head: {mt.get('source', 'mount')}")
            return {"R": R, "C": C, "source": src}
        mt = zc.get(f"ZL{int(zoom or 0):03d}")
        if not mt:
            return {"why": f"the mast file has no Mastcam-Z mount at {zoom} mm yet"}
        R, C = head_pose(ch, mt["c_m"], mt["Q_rotvec_rad"], az, el)
        zm = M.load_zcam(int(zoom), cmods)
        rig = (zm or {}).get("rig")
        if not rig:
            return {"why": f"the {zoom} mm zoom model has no stereo rig for the right camera"}
        Rr, t = np.asarray(rig["R_sensor_from_ref"], float), np.asarray(rig["t_sensor_from_ref"], float)
        C = C - R.T @ Rr.T @ t
        R = Rr @ R
        src.append(f"Mastcam-Z right {zoom} mm: the left mount and the zoom model's stereo rig (baseline {1e3 * np.linalg.norm(t):.3f} mm)")
        return {"R": R, "C": C, "source": src}
    return {"why": f"no pose model for instrument family {family!r}"}
