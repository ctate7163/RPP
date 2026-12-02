"""
The Sun's geometry as an input of the mask model (1.1.0; Christian, 2 Dec 2026: "build Sun geometry as an input so
that it can use that, the phase angle and the location of the rover to better estimate when a shadow is cast from the
rover or from something else").

One vector per frame, from the product's label (no terrain, no block): the camera rides on the rover, so the rover's
own shadow lies about the antisolar point - it can be in a frame only when the frame looks away from the Sun (a small
phase angle at the boresight) and the Sun is low enough behind the camera; a dark patch in a frame that looks across or
toward the Sun is a rock's or a ridge's shadow.  The model takes the vector through a small network that scales and
shifts its decoder features (FiLM; :class:`rpp.mask.model.ConvNeXtSeg`, ``sun_input``).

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
    """The vector of a PDS product's label (:func:`rpp.labels.read_pds`); :data:`NO_SUN` when the label lacks the solar
    angles, the camera model or the rover frame."""
    try:
        import numpy as np

        from ..camera import P_NED_ENU, quat_wxyz_to_rotation
        from ..labels import label_float, label_get
        az = label_float(label, "SITE_DERIVED_GEOMETRY_PARMS.SOLAR_AZIMUTH")
        el = label_float(label, "SITE_DERIVED_GEOMETRY_PARMS.SOLAR_ELEVATION")
        gcm = label_get(label, "GEOMETRIC_CAMERA_MODEL")
        rcs = label_get(label, "ROVER_COORDINATE_SYSTEM")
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
