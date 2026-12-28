"""
The Sun's geometry as an input of the mask model (1.1.0; Christian, 2 Dec 2026: "build Sun geometry as an input so
that it can use that, the phase angle and the location of the rover to better estimate when a shadow is cast from the
rover or from something else").

One vector per frame, from the product's label (no terrain, no block): the camera rides on the rover, so the rover's
own shadow lies about the antisolar point - it can be in a frame only when the frame looks away from the Sun (a small
phase angle at the boresight) and the Sun is low enough behind the camera; a dark patch in a frame that looks across or
toward the Sun is a rock's or a ridge's shadow.  The model takes the vector through a small network that scales and
shifts its decoder features (FiLM; :class:`rover_photogrammetry.mask.model.ConvNeXtSeg`, ``sun_input``).

The vector (:data:`SUN_NAMES`), every entry unchanged by a left-right flip of the image:

    has_geometry        1 when the label gave the geometry, else 0 with the rest 0 (MSL, WATSON, a model run without it)
    sun_down            the Sun's direction along the camera's y (down) axis
    sun_forward         ... along the boresight (z): -1 = the Sun straight behind the camera
    sun_side            |x|: how far to the side
    sin_sun_elevation   the Sun's height above the horizon
    cos_phase           the cosine of the phase angle at the boresight: 1 = looking at the antisolar point
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

SUN_NAMES = ("has_geometry", "sun_down", "sun_forward", "sun_side", "sin_sun_elevation", "cos_phase")
SUN_DIM = len(SUN_NAMES)
NO_SUN: List[float] = [0.0] * SUN_DIM


def sun_vector(sun_cam: Optional[Sequence[float]], sun_elevation_deg: Optional[float],
               phase_deg: Optional[float]) -> List[float]:
    """The model's vector from the Sun's unit direction in the camera frame (x right, y down, z forward), its
    elevation and the boresight phase angle; :data:`NO_SUN` when any is missing or not finite."""
    try:
        x, y, z = (float(v) for v in sun_cam)
        el, g = float(sun_elevation_deg), float(phase_deg)
    except (TypeError, ValueError):
        return list(NO_SUN)
    if not all(math.isfinite(v) for v in (x, y, z, el, g)):
        return list(NO_SUN)
    return [1.0, y, z, abs(x), math.sin(math.radians(el)), math.cos(math.radians(g))]


def sun_vector_from_label(label: Any) -> List[float]:
    """The vector of a PDS product's label (:func:`rover_photogrammetry.labels.read_pds`); :data:`NO_SUN` when the label lacks the solar
    angles, the camera model or the rover frame."""
    try:
        import numpy as np

        from ..camera import P_NED_ENU, quat_wxyz_to_rotation
        from ..labels import label_float, label_get
        az = label_float(label, "SITE_DERIVED_GEOMETRY_PARMS.SOLAR_AZIMUTH")
        el = label_float(label, "SITE_DERIVED_GEOMETRY_PARMS.SOLAR_ELEVATION")
        gcm = label_get(label, "GEOMETRIC_CAMERA_MODEL", "GEOMETRIC_CAMERA_MODEL_PARMS")
        rcs = label_get(label, "ROVER_COORDINATE_SYSTEM", "ROVER_COORD_SYSTEM_PARMS")
        if az is None or el is None or gcm is None or rcs is None:
            return list(NO_SUN)
        A = np.asarray(gcm["MODEL_COMPONENT_2"], float)
        H = np.asarray(gcm["MODEL_COMPONENT_3"], float)
        R = P_NED_ENU @ quat_wxyz_to_rotation(rcs["ORIGIN_ROTATION_QUATERNION"]).as_matrix()     # rover nav -> ENU
        a, e = math.radians(az), math.radians(el)
        s = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
        z = R @ A
        z = z / np.linalg.norm(z)
        hp = H - np.dot(H, A) * A
        x = R @ (hp / np.linalg.norm(hp))
        y = np.cross(z, x)
        phase = math.degrees(math.acos(max(-1.0, min(1.0, float(-np.dot(s, z))))))
        return sun_vector([float(s @ x), float(s @ y), float(s @ z)], el, phase)
    except Exception:                                            # noqa: BLE001 - a label without it: no geometry
        return list(NO_SUN)


def sun_table(geometry_csv) -> Dict[str, List[float]]:
    """{frame stem: vector} from the mask experiment's geometry.csv (name, phase_deg, sun_elevation_deg, sun_cam_x/y/z)."""
    import csv
    from pathlib import Path
    out: Dict[str, List[float]] = {}
    with open(geometry_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            v = sun_vector([r.get("sun_cam_x"), r.get("sun_cam_y"), r.get("sun_cam_z")], r.get("sun_elevation_deg"), r.get("phase_deg"))
            if v[0]:
                out[Path(str(r.get("name"))).stem] = v
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 1.1.3 (Christian, 7 Dec 2026: "let's add camera pointing and sun pointing in rover frame. rover arm and suspension
# joint angles are good ones to add too"): geometry vector version 2 - the version-1 Sun vector above, then
#
#   has_rover            1 when the label gave the rover frame and a camera model in it
#   sun_rx, sun_ry, sun_rz   the Sun's unit direction in the rover nav frame (x forward, y right, z down)
#   cam_rx, cam_ry, cam_rz   the camera's boresight (CAHV A) in the rover nav frame
#   cam_px, cam_py, cam_pz   the camera's center (CAHV C) in the rover nav frame, m / 2 (mast ~ -1, Hazcams ~ -0.4)
#   log_hfov             ln(horizontal field of view, rad): Navcam ~0.5, Mastcam-Z 110 mm ~-2.4
#   has_arm              1 when the label gave the five arm resolver angles
#   arm{1..5}_sin, arm{1..5}_cos   the arm joints (azimuth, shoulder, elbow, wrist, turret)
#   has_chassis          1 when the label gave the bogie and differential angles
#   left_bogie, right_bogie, left_diff, right_diff   rad (about +-0.3)
#
# Version 2 is not unchanged by a left-right flip of the image (the rover is not symmetric); training flips it with
# :func:`flip_vector` (lateral components negated, left and right swapped) so a flipped image gets a consistent vector.
# Curiosity (MSL) labels name the same groups with _PARMS (GEOMETRIC_CAMERA_MODEL_PARMS, ROVER_COORD_SYSTEM_PARMS,
# ARM_ARTICULATION_STATE_PARMS, CHASSIS_ARTICULATION_ST_PARMS); both spellings are read (7 Dec 2026: before, every
# Curiosity frame got the no-geometry vector, the Sun part included).
# Which version a model takes is in its card ("geometry_names"); a card with "sun_input" and no names is version 1.
# ---------------------------------------------------------------------------------------------------------------------
ROVER_NAMES = ("has_rover", "sun_rx", "sun_ry", "sun_rz", "cam_rx", "cam_ry", "cam_rz", "cam_px", "cam_py", "cam_pz",
               "log_hfov")
ARM_NAMES = ("has_arm",) + tuple(f"arm{j}_{f}" for j in range(1, 6) for f in ("sin", "cos"))
CHASSIS_NAMES = ("has_chassis", "left_bogie", "right_bogie", "left_diff", "right_diff")
GEOM_V2_NAMES = SUN_NAMES + ROVER_NAMES + ARM_NAMES + CHASSIS_NAMES
GEOMETRY_VERSIONS = {1: SUN_NAMES, 2: GEOM_V2_NAMES}
# 1.1.3 (Christian, 8 Dec 2026: "masking geometry should include the focus motor count from which I can estimate
# distance"): the Mastcam-Z focus motor count of the label (INSTRUMENT_STATE_PARMS.FOCUS_POSITION_COUNT) / 4000, with
# its flag; with the zoom entry of version 3 it says how far the frame is focused.  A label entry, so it is a column of
# the geometry table (TABLE_NAMES); version 4 of the vector = version 3 + these two, at the end
FOCUS_NAMES = ("has_focus", "focus_count")
FOCUS_COUNT_SCALE = 4000.0
TABLE_NAMES = GEOM_V2_NAMES + FOCUS_NAMES
ARM_LABEL_NAMES = ("JOINT 1 AZIMUTH-RESOLVER", "JOINT 2 ELEVATION-RESOLVER", "JOINT 3 ELBOW-RESOLVER",
                   "JOINT 4 WRIST-RESOLVER", "JOINT 5 TURRET-RESOLVER")
CHASSIS_LABEL_NAMES = {"LEFT BOGIE": "left_bogie", "RIGHT BOGIE": "right_bogie",
                       "LEFT DIFFERENTIAL": "left_diff", "RIGHT DIFFERENTIAL": "right_diff"}
# a left-right image flip: these change sign, these pairs swap
FLIP_NEGATE = ("sun_ry", "cam_ry", "cam_py", "arm1_sin", "arm5_sin")
FLIP_SWAP = (("left_bogie", "right_bogie"), ("left_diff", "right_diff"))


def names_for_card(card: Optional[Dict[str, Any]]) -> tuple:
    """The input names of a model card: its "geometry_names", else version 1 when "sun_input", else none."""
    card = card or {}
    names = card.get("geometry_names")
    if names:
        return tuple(names)
    return SUN_NAMES if card.get("sun_input") else ()


def names_for_version(version: int) -> tuple:
    if int(version) not in GEOMETRY_VERSIONS:
        raise ValueError(f"geometry version must be one of {sorted(GEOMETRY_VERSIONS)}, got {version}")
    return GEOMETRY_VERSIONS[int(version)]


def empty_row() -> Dict[str, float]:
    return {n: 0.0 for n in TABLE_NAMES}


def vector_from_row(row: Optional[Dict[str, Any]], names: Sequence[str]) -> List[float]:
    """The vector of ``names`` from a geometry row (missing or non-finite entries 0; a row without has_geometry: all
    0 for the Sun part, as :data:`NO_SUN`)."""
    out = []
    for n in names:
        try:
            v = float((row or {}).get(n, 0.0) or 0.0)
        except (TypeError, ValueError):
            v = 0.0
        out.append(v if math.isfinite(v) else 0.0)
    return out


def flip_vector(vec: Sequence[float], names: Sequence[str]) -> List[float]:
    """The vector of a left-right flipped image (version 1 is unchanged; see :data:`FLIP_NEGATE`, :data:`FLIP_SWAP`)."""
    v = list(vec)
    idx = {n: i for i, n in enumerate(names)}
    for n in FLIP_NEGATE:
        if n in idx:
            v[idx[n]] = -v[idx[n]]
    for a, b in FLIP_SWAP:
        if a in idx and b in idx:
            v[idx[a]], v[idx[b]] = v[idx[b]], v[idx[a]]
    return v


def _floats(v: Any) -> List[Optional[float]]:
    if v is None:
        return []
    if not isinstance(v, (list, tuple)):
        v = [v]
    out: List[Optional[float]] = []
    for x in v:
        if isinstance(x, dict):
            x = x.get("value")
        try:
            out.append(float(x))
        except (TypeError, ValueError):
            out.append(None)
    return out


def _named(group: Any, names_key: str = "ARTICULATION_DEVICE_ANGLE_NAME",
           values_key: str = "ARTICULATION_DEVICE_ANGLE") -> Dict[str, Optional[float]]:
    if not isinstance(group, dict):
        return {}
    names = group.get(names_key) or []
    if isinstance(names, str):
        names = [names]
    return {str(n).upper().strip(): v for n, v in zip(names, _floats(group.get(values_key)))}


def geometry_row_from_label(label: Any, width: Optional[int] = None) -> Dict[str, float]:
    """Every entry of :data:`GEOM_V2_NAMES` from a PDS label (0 with its has_* flag 0 where the label lacks it).
    ``width``: the image's width in pixels (default: the label's LINE_SAMPLES), for the field of view."""
    import numpy as np

    from ..camera import P_NED_ENU, quat_wxyz_to_rotation
    from ..labels import label_float, label_get
    row = empty_row()
    row.update(dict(zip(SUN_NAMES, sun_vector_from_label(label))))
    try:                                                  # 1.1.3: the Mastcam-Z focus motor count
        fc = label_float(label, "INSTRUMENT_STATE_PARMS.FOCUS_POSITION_COUNT")
        if fc is not None and math.isfinite(fc) and 0 < fc < 20000:
            row.update(has_focus=1.0, focus_count=float(fc) / FOCUS_COUNT_SCALE)
    except Exception:                                     # noqa: BLE001 - a label without it: the flag stays 0
        pass
    # rover frame: the Sun and the camera
    try:
        az = label_float(label, "SITE_DERIVED_GEOMETRY_PARMS.SOLAR_AZIMUTH")
        el = label_float(label, "SITE_DERIVED_GEOMETRY_PARMS.SOLAR_ELEVATION")
        gcm = label_get(label, "GEOMETRIC_CAMERA_MODEL", "GEOMETRIC_CAMERA_MODEL_PARMS")
        rcs = label_get(label, "ROVER_COORDINATE_SYSTEM", "ROVER_COORD_SYSTEM_PARMS")
        ref = str((gcm or {}).get("REFERENCE_COORD_SYSTEM_NAME", "ROVER_NAV_FRAME")).upper()
        if az is not None and el is not None and gcm is not None and rcs is not None and "ROVER" in ref:
            A = np.asarray(gcm["MODEL_COMPONENT_2"], float)
            C = np.asarray(gcm["MODEL_COMPONENT_1"], float)
            H = np.asarray(gcm["MODEL_COMPONENT_3"], float)
            R = P_NED_ENU @ quat_wxyz_to_rotation(rcs["ORIGIN_ROTATION_QUATERNION"]).as_matrix()   # rover nav -> ENU
            a, e = math.radians(az), math.radians(el)
            s_enu = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
            s_r = R.T @ s_enu
            s_r = s_r / np.linalg.norm(s_r)
            A = A / np.linalg.norm(A)
            fx = float(np.linalg.norm(H - np.dot(H, A) * A))
            w = width or label_float(label, "IMAGE.LINE_SAMPLES")
            hfov = 2.0 * math.atan(0.5 * float(w) / fx) if (w and fx > 0) else None
            vals = [1.0, *s_r, *A, *(C / 2.0), math.log(hfov) if hfov else 0.0]
            if all(math.isfinite(float(v)) for v in vals):
                row.update(dict(zip(ROVER_NAMES, (float(v) for v in vals))))
    except Exception:                                            # noqa: BLE001 - no rover part
        pass
    try:
        arm = _named(label_get(label, "ARM_ARTICULATION_STATE", "ARM_ARTICULATION_STATE_PARMS"))
        q = [arm.get(n) for n in ARM_LABEL_NAMES]
        if all(x is not None and math.isfinite(x) for x in q):
            row["has_arm"] = 1.0
            for j, x in enumerate(q, start=1):
                row[f"arm{j}_sin"], row[f"arm{j}_cos"] = math.sin(x), math.cos(x)
    except Exception:                                            # noqa: BLE001
        pass
    try:
        ch = _named(label_get(label, "CHASSIS_ARTICULATION_STATE", "CHASSIS_ARTICULATION_ST_PARMS",
                                       "CHASSIS_ARTICULATION_STATE_PARMS"))
        got = {short: ch.get(long) for long, short in CHASSIS_LABEL_NAMES.items()}
        if all(v is not None and math.isfinite(v) for v in got.values()):
            row["has_chassis"] = 1.0
            row.update({k: float(v) for k, v in got.items()})
    except Exception:                                            # noqa: BLE001
        pass
    return row


def geometry_table(csv_path) -> Dict[str, Dict[str, float]]:
    """{frame stem: row} from a geometry CSV: a version-2 table (columns :data:`GEOM_V2_NAMES`, made by
    :mod:`rpp_studies.mask_training.mask_run`), or the mask experiment's version-1 geometry.csv (sun_cam_x/y/z,
    sun_elevation_deg, phase_deg), whose rows then have the Sun part only."""
    import csv
    from pathlib import Path
    out: Dict[str, Dict[str, float]] = {}
    with open(csv_path, encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        v2 = "has_rover" in (rd.fieldnames or [])
        for r in rd:
            stem = Path(str(r.get("name"))).stem
            if v2:
                row = {n: vector_from_row(r, (n,))[0] for n in TABLE_NAMES}
            else:
                v = sun_vector([r.get("sun_cam_x"), r.get("sun_cam_y"), r.get("sun_cam_z")], r.get("sun_elevation_deg"),
                               r.get("phase_deg"))
                if not v[0]:
                    continue
                row = empty_row()
                row.update(dict(zip(SUN_NAMES, v)))
            out[stem] = row
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 1.1.3 (Christian, 7 Dec 2026, 12:09: "add rover name, camera name with zoom level"): geometry vector version 3 -
# version 2, then what the product's FILE NAME says (so it is there for frames without label geometry: Curiosity,
# WATSON, a label that failed):
#
#   rover_m2020, rover_msl                one-hot (neither: an unknown rover)
#   cam_navcam, cam_front_hazcam, cam_rear_hazcam, cam_mastcam_z, cam_watson   camera class, one-hot
#   has_ifov, log_ifov                    ln(angular pixel size at the camera's native width, mrad): the zoom level
#                                         for Mastcam-Z (34 mm ~ -1.55, 110 mm ~ -2.69), the lens for the others
#
# Classes, not instrument names, so a new rover's mast stereo pair or hazard cameras fall into the same slots.  All of
# it is unchanged by a left-right flip.
# ---------------------------------------------------------------------------------------------------------------------
import re as _re

NAME_NAMES = ("rover_m2020", "rover_msl", "cam_navcam", "cam_front_hazcam", "cam_rear_hazcam", "cam_mastcam_z",
              "cam_watson", "has_ifov", "log_ifov")
GEOM_V3_NAMES = GEOM_V2_NAMES + NAME_NAMES
GEOMETRY_VERSIONS[3] = GEOM_V3_NAMES
GEOM_V4_NAMES = GEOM_V3_NAMES + FOCUS_NAMES
GEOMETRY_VERSIONS[4] = GEOM_V4_NAMES
_M2020_RE = _re.compile(r"^([A-Z])([A-Z0-9])([A-Z0-9])_(\d{4})_(\d{10})_(\d{3})")
_MSL_RE = _re.compile(r"^([NFR])[LR][AB]_\d{9}[A-Z0-9]{3}_")
_ZOOM_RE = _re.compile(r"ZCAM\d{5}_(\d{3})")
# focal length (px) at the native width (rpp_studies.mask_training.augment.NATIVE_FOCAL_PX; WATSON from its ~14 um /
# 1600 px close-up scale is not a fixed angle, so it has no entry)
_NATIVE_FOCAL = {"N": (2956.0, 5120), "F": (2142.0, 5120), "R": (2142.0, 5120),
                 "MSL_N": (1224.0, 1024), "MSL_F": (474.0, 1024), "MSL_R": (474.0, 1024),
                 34: 4720.0, 48: 6700.0, 63: 8615.0, 79: 10763.0, 100: 14758.0, 110: 14758.0}
_ZOOMS = (26, 34, 48, 63, 79, 100, 110)


def name_row(stem: Any) -> Dict[str, float]:
    """The :data:`NAME_NAMES` entries of a product's file name (all 0 for a name of no known rover)."""
    from pathlib import Path
    name = Path(str(stem)).name.upper()
    row = {n: 0.0 for n in NAME_NAMES}
    msl = bool(_MSL_RE.match(name)) and not _M2020_RE.match(name)
    m = _M2020_RE.match(name)
    if msl:
        row["rover_msl"] = 1.0
        fam = name[0]
        row[{"N": "cam_navcam", "F": "cam_front_hazcam", "R": "cam_rear_hazcam"}[fam]] = 1.0
        f, _ = _NATIVE_FOCAL["MSL_" + fam]
    elif m:
        row["rover_m2020"] = 1.0
        fam = m.group(1)
        key = {"N": "cam_navcam", "F": "cam_front_hazcam", "R": "cam_rear_hazcam", "Z": "cam_mastcam_z",
               "S": "cam_watson"}.get(fam)
        if key:
            row[key] = 1.0
        f = None
        if fam in ("N", "F", "R"):
            f = _NATIVE_FOCAL[fam][0]
        elif fam == "Z":
            z = _ZOOM_RE.search(name)
            if z:
                mm = min(_ZOOMS, key=lambda v: abs(v - int(z.group(1))))     # 26 mm: scaled from 34 mm
                f = _NATIVE_FOCAL.get(mm, 4720.0 * mm / 34.0)
    else:
        return row
    if f:
        row["has_ifov"], row["log_ifov"] = 1.0, math.log(1000.0 / float(f))
    return row


def row_for(table: Optional[Dict[str, Dict[str, float]]], stem: Any) -> Dict[str, float]:
    """A frame's geometry row: its table row (or an empty one) with the file-name entries filled in."""
    from pathlib import Path
    s = Path(str(stem)).stem
    row = dict((table or {}).get(s) or empty_row())
    row.update(name_row(s))
    return row


class FrameGeometry(list):
    """1.1.4: a frame's input vector (possibly empty) that also carries its per-pixel geometry (``geo``:
    :func:`rover_photogrammetry.mask.geometry_maps.frame_geometry`) for a model whose card has ``geometry_maps`` or ``camera_groups``.
    :func:`vector_for_card` returns it where it returned the vector, so the pipeline's call (rover_photogrammetry.image, which is in
    the stations' code key and stays as it is) hands both to :func:`rover_photogrammetry.mask.infer.infer_mask`."""
    geo: Optional[Dict[str, Any]] = None


def vector_for_card(card: Optional[Dict[str, Any]], label: Any, width: Optional[int] = None,
                    stem: Any = None) -> Optional[List[float]]:
    """The input vector a model of ``card`` takes for a frame's label (None for a model without a geometry input);
    ``stem``: the product's file name, for the file-name entries of version 3.  For a model with per-pixel geometry
    (1.1.4) a :class:`FrameGeometry`: the vector with the frame's geometry maps."""
    if (card or {}).get("geometry_maps") or (card or {}).get("camera_groups"):
        from ..labels import label_get
        from .geometry_maps import frame_geometry
        first = lambda v: v[0] if isinstance(v, (list, tuple)) and v else v          # noqa: E731
        out = FrameGeometry(_vector_for_card(card, label, width, stem) or [])
        try:                                                   # the mask is inferred on the product's own pixels
            w, h = int(first(label_get(label, "IMAGE.LINE_SAMPLES"))), int(first(label_get(label, "IMAGE.LINES")))
            out.geo = frame_geometry(label, h, w, stem=stem)
        except Exception:                                      # noqa: BLE001 - a label without its size: no geometry
            out.geo = None
        return out
    return _vector_for_card(card, label, width, stem)


def _vector_for_card(card: Optional[Dict[str, Any]], label: Any, width: Optional[int] = None,
                     stem: Any = None) -> Optional[List[float]]:
    names = names_for_card(card)
    if not names:
        return None
    if tuple(names) == SUN_NAMES:
        return sun_vector_from_label(label)
    row = geometry_row_from_label(label, width)
    if stem is not None:
        row.update(name_row(stem))
    return vector_from_row(row, names)

