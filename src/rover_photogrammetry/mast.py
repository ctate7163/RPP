"""
The cameras' poses in the rover navigation frame from RPP's own mast, rig and mount parameters (1.1.3).

``M2020_mast.json`` in the camera-model folder (``rpp cmods``) holds:

* ``chain``: the remote sensing mast's kinematic chain from the deck joint (the Navcams through the mast's azimuth
  and elevation resolver angles and the Navcam temperature):
      R_cam<-RNAV = Rot(qT (T - T0)) . Rot(Q) . Ry(el (1 + k_el))^T . Rz(az (1 + k_az))^T . Rot(W)
      C           = [P_x, P_y, 0] + Rot(G) . Rz(az (1 + k_az)) . (h + Ry(-el (1 + k_el)) . c)
* ``zcam``: each Mastcam-Z zoom's cameras on the mast head (c, Q in the chain's head frame), from the aligned blocks
  (``rpp_studies.calibration.zcam_mast_head``); empty until that study has run with this chain;
* ``hazcam``: the front and rear left Hazcams in the rover frame and each pair's rig;
* ``cameras`` (1.2.1): {camera file: its sha12} of the cameras that the mounts were fitted with.  A mount belongs to its lens
  model: a principal point that moves turns the camera on its mount.

Angles in radians, lengths in meters.  ``rpp cmod build`` uses it; the studies' chain code
(``rpp_studies.calibration.zcam_mast_head``) is the same chain.  A new term gets its name here (:data:`KNOWN`) with the code that
applies it: a file with one that has no name is refused and not used without it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

MAST_FILE = "M2020_mast.json"
PathLike = Union[str, Path]
KNOWN = {"": ("form", "frame", "units", "source", "made", "note", "cameras", "chain", "zcam", "zcam_note", "hazcam", "check"),
         "chain": ("name", "source_run", "frame", "params", "rms", "navcam_rig"),
         "chain.params": ("W_rotvec_rad", "P_xy_m", "h_m", "c_L_m", "c_R_m", "Q_L_rotvec_rad", "Q_R_rotvec_rad", "G_rotvec_rad", "k_az",
                          "k_el", "T0_C", "qT_L_rad_per_C", "qT_R_rad_per_C"),
         "hazcam": ("C_L_m", "R_L_rotvec_rad", "rig_rotvec_rad", "C_R_in_L_m", "baseline_mm", "stations"),
         "zcam": ("c_m", "Q_rotvec_rad", "source", "note", "stations", "frames", "rms_px", "sd_c_mm", "sd_Q_mdeg")}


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
    bad = unknown_terms(d)
    if bad:
        raise ValueError(f"{f}: this version does not know {', '.join(bad)}, so it would not apply what they say (rover_photogrammetry.mast.KNOWN)")
    d["file"] = str(f)
    return d


def unknown_terms(mast: Dict[str, Any]) -> List[str]:
    """1.2.1: the entries of a mast file that this version has no name for."""
    ch = mast.get("chain") or {}
    parts = [("", mast), ("chain", ch), ("chain.params", ch.get("params") or {})]
    parts += [(f"{k}.{m}", v) for k in ("hazcam", "zcam") for m, v in (mast.get(k) or {}).items()]
    return [f"{p}.{k}".lstrip(".") for p, v in parts for k in v if k not in KNOWN[p if p in KNOWN else p.split(".")[0]]]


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


def pair_temperatures(label: Dict[str, Any], family: str, T: Optional[float] = None) -> Tuple[Optional[float], Optional[float]]:
    """1.2.1: the temperatures of a pair's left and right camera from a label, which has both whichever eye took the image; ``T``
    (the image's own) for one it lacks."""
    from .labels import HAZCAM_KEYS, LEFT_KEY, RIGHT_KEY, instrument_temperatures
    t = instrument_temperatures(label)
    left, right = (LEFT_KEY, RIGHT_KEY) if family == "N" else HAZCAM_KEYS[family]
    return t.get(left, T), t.get(right, T)


def label_sun(label: Dict[str, Any]) -> Tuple[Optional[np.ndarray], str, List[str]]:
    """1.2.1: the Sun of a label for the Sun terms of a rig file: its state (:func:`rover_photogrammetry.calib.constrain.sun_state`), the same in
    words, and what the label lacks for it.  The rover's heading is that of its own attitude."""
    from .calib.constrain import sun_state
    from .image import lmst_hours
    from .labels import label_float, label_get
    head = None
    try:
        w, x, y, z = (float(v[0] if isinstance(v, (list, tuple)) else v)
                      for v in label_get(label, "ROVER_COORDINATE_SYSTEM.ORIGIN_ROTATION_QUATERNION"))
        head = float(np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))
    except (TypeError, ValueError):
        pass
    TL, TR = pair_temperatures(label, "N")
    dT = None if TL is None or TR is None else TR - TL
    el, az = (label_float(label, f"SITE_DERIVED_GEOMETRY_PARMS.SOLAR_{k}") for k in ("ELEVATION", "AZIMUTH"))
    h = lmst_hours(label_get(label, "LOCAL_MEAN_SOLAR_TIME"))
    state = sun_state(el, az, h, head, dT)
    if state is None:
        return None, "", ["solar elevation or local time"]
    side = None if az is None or head is None else (az - head + 180.0) % 360.0 - 180.0
    words = [f"the Sun {el:.0f} deg high at {h:.1f} h"]
    words += [] if side is None else [f"{abs(side):.0f} deg {'right' if side >= 0 else 'left'} of the rover's heading"]
    words += [] if dT is None else [f"the right camera {dT:+.1f} degC against the left"]
    return state, ", ".join(words), [k for k, v in (("solar azimuth or rover attitude", side), ("temperature of both cameras", dT)) if v is None]


def camera_pose(mast: Dict[str, Any], family: str, eye: str, label: Dict[str, Any], sol: Optional[float] = None,
                T: Optional[float] = None, zoom: Optional[int] = None, cmods: Optional[PathLike] = None) -> Dict[str, Any]:
    """
    RPP's pose of a camera in the rover navigation frame for a label: {"R" (cam <- RNAV), "C" (m), "source": [lines], "files":
    [rig files used], "extrapolated": [what the label lacked]}, or {"why": reason} when the mast file cannot give one (no resolver
    angles; a zoom without a mount).
    Navcam left: the chain; Navcam right: the left camera and the Navcam rig at ``sol``, the label's Sun and - 1.2.1, as the joints fit
    it - the mean of the two cameras' temperatures, the left camera at its own.  Mastcam-Z left: its zoom's mount on the head; right:
    the left camera and the zoom model's rig.  Hazcams: their mounts on the body; the right one by the pair's rig file when that has a
    baseline of its own, else by the deck joint's rig (a rotation belongs to the baseline it was fitted with).
    """
    from . import calib
    from .calib import models as M
    src = [f"{Path(mast.get('file', MAST_FILE)).name}: {mast.get('source', 'mast chain')}"]
    res: Dict[str, Any] = {"source": src, "files": [], "extrapolated": []}
    TL, TR = pair_temperatures(label, family, T) if family != "Z" else (T, T)
    Tm = None if TL is None or TR is None else 0.5 * (TL + TR)
    res["extrapolated"] += M.foreign_mounts(cmods, f"M2020_ZCAM{int(zoom or 0):03d}" if family == "Z" else f"M2020_{family}")

    def right(R, C, Rr, t):                                  # x_R = Rr x_L + t, so C_R (in L) = -Rr^T t
        return dict(res, R=Rr @ R, C=C - R.T @ Rr.T @ t)

    def by_rig(rig, t):
        res["files"].append(rig["file"])
        return (f"right camera: the left camera and {Path(rig['file']).name} at sol {sol}" + ("" if Tm is None else f", {Tm:.1f} degC")
                + f" (baseline {1e3 * np.linalg.norm(t):.3f} mm)")
    if family in ("F", "R"):
        h = (mast.get("hazcam") or {}).get(family)
        if not h:
            return {"why": f"the mast file has no {family} Hazcam mount"}
        src.append("body-fixed mount (no mast angles)")
        R, C = RV(h["R_L_rotvec_rad"]), np.asarray(h["C_L_m"], float)
        if eye != "R":
            return dict(res, R=R, C=C)
        rig = M.load_rig(family, cmods)
        Rr, t, _ = calib.rig_at(rig, sol, Tm) if rig else (None, None, None)
        if t is None:                                        # no baseline of its own ("translation": "cahv")
            Rr = RV(h["rig_rotvec_rad"])
            src.append("right camera: the pair's rig of the deck joint")
            return right(R, C, Rr, -Rr @ np.asarray(h["C_R_in_L_m"], float))
        src.append(by_rig(rig, t))
        return right(R, C, Rr, t)
    ang = rsm_angles(label)
    if ang is None:
        return {"why": "the label has no mast resolver angles (RSM_ARTICULATION_STATE)"}
    az, el = ang
    src.append(f"mast resolver angles az {np.degrees(az):.4f} deg, el {np.degrees(el):.4f} deg")
    ch = mast["chain"]
    if family == "N":
        rig = M.load_rig("N", cmods) if eye == "R" else None
        if rig is None:
            if eye == "R":
                src.append("right camera: the chain's own right mount (no Navcam rig file)")
            R, C = chain_pose(ch, eye, az, el, T)
            return dict(res, R=R, C=C)
        sun, words, lacks = label_sun(label) if calib.constrain.rig_sun_terms(rig) else (None, "", [])
        Rr, t, applied = calib.rig_at(rig, sol, Tm, sun)
        t = np.asarray(rig["t_sensor_from_ref_m"], float) if t is None else t
        src.append(by_rig(rig, t))
        if "sun" in applied:
            src[-1] += "; its Sun terms " + ", ".join(f"{a} {v:+.1f}" for a, v in applied["sun"]["offset_mdeg"].items()) + f" mdeg: {words}"
        res["extrapolated"] += [f"the label has no {x}: what the Navcam rig's Sun terms make of it is left out" for x in lacks]
        if sun is not None and sun[0] < -calib.constrain.SUN_HEIGHT0:
            res["extrapolated"].append("the Sun is below the horizon: the Navcam rig's Sun terms were fitted on daylight images")
        return right(*chain_pose(ch, "L", az, el, TL), Rr, t)
    if family == "Z":
        zc = mast.get("zcam") or {}
        own = zc.get(f"Z{eye}{int(zoom or 0):03d}")
        mt = own or zc.get(f"ZL{int(zoom or 0):03d}")
        if not mt:
            return {"why": f"the mast file has no Mastcam-Z mount at {zoom} mm yet"}
        R, C = head_pose(ch, mt["c_m"], mt["Q_rotvec_rad"], az, el)
        if own:
            src.append(f"Mastcam-Z {eye} {zoom} mm mount on the head: {mt.get('source', 'mount')}")
            return dict(res, R=R, C=C)
        rig = (M.load_zcam(int(zoom), cmods) or {}).get("rig")
        if not rig:
            return {"why": f"the {zoom} mm zoom model has no stereo rig for the right camera"}
        Rr, t = np.asarray(rig["R_sensor_from_ref"], float), np.asarray(rig["t_sensor_from_ref"], float)
        src.append(f"Mastcam-Z right {zoom} mm: the left mount and the zoom model's stereo rig (baseline {1e3 * np.linalg.norm(t):.3f} mm)")
        return right(R, C, Rr, t)
    return {"why": f"no pose model for instrument family {family!r}"}
