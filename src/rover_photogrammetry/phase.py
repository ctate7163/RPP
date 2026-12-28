"""The opposition effect: terrain brightness against the phase angle, and its correction (1.1.0, 2 Dec 2026).

Christian, 2 Dec 2026: "estimate the opposition effect well enough to include in standard image processing that feeds
the feature matching and irb and the rest of the pipeline."

Terrain seen with the Sun behind the camera is brighter than the same terrain seen across the Sun: shadows hide behind
the grains and rocks that cast them.  Around the antisolar point this is a bright patch in the image (the opposition
surge), and it moves with the camera, so two views of one rock disagree.  The correction divides each pixel by

    f(g) / f(g_ref),   f(g) = (1 + D B0 / (1 + tan(g / 2) / h)) exp(c1 (g - g_ref) / 100 deg)

* g: the phase angle at the pixel - the angle between the Sun and the camera as seen from the surface, which needs
  only the pixel's ray and the Sun's direction (no terrain): g = acos(-ray . sun).  Held at ``max_deg`` beyond it.
* D: the share of the sunlight that arrives straight from the Sun, exp(-5 tau / (6 mu)) with the opacity and the Sun's
  height the zenith scale already uses (direct exp(-tau / mu) over total exp(-tau / (6 mu))): light from the sky comes
  from all sides and has no opposition effect, so a dusty sky or a low Sun weakens the surge.
* B0 (one per color), h, c1: fitted on the sol 1889 Mastcam-Z 34 mm 360 at Olifants (ZCAM09938, 37 frames, phase
  5-142 deg, Sun 30-35 deg up, tau 0.63, D 0.375) with one free level per 3 deg of view depression.  B0, h and c1
  trade against each other (free, B0 runs to its bound), so h and c1 are held - h 0.1 to 0.2 with c1 -0.15 to +0.15 fit
  equally well, and h 0.2 with no slope is the simplest - and B0 alone is fitted per color.  Stronger in blue than in
  red.  With that sol's D the curve is x 1.27 at 10 deg and x 0.74 at 90 deg of the level at 30 deg (green).  Checked
  on the sol 360 Mastcam-Z 79 mm sequence ZCAM08390 (Sun 18 deg up, D 0.25): the trend with phase, +9 % at 10 deg to
  -14 % at 45 deg, falls to within 2 % with that sol's D, and to within 5 % with the curve unscaled.

Off by default (radiometry.apply_phase_correction): it changes the pixels of every image, so every station would be
made again.  The mask model sees the image before the correction (it was trained on such images).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np

PHASE_MODEL: Dict[str, Any] = {
    "h": 0.20,                                   # the surge's angular width (held in the fit)
    "c1": 0.0,                                   # the slope of ln f per 100 deg of phase (held: not needed)
    "B0": [4.10, 4.76, 5.54],                    # the amplitude for direct sunlight alone: red, green, blue
    "ref_deg": 30.0,                             # the phase angle whose brightness is kept
    "max_deg": 90.0,                             # the curve is held beyond this (the fit's range)
    "source": "sol 1889 ZCAM09938 (Olifants, Mastcam-Z 34 mm 360), 2 Dec 2026",
}
GRID_PX = 4                                      # the phase is computed every this many pixels and interpolated

# 3 Dec 2026 (Christian: "Experiment with a phase angle correction that is consistent and smooth across the scene and
# clearly implemented"): the SMOOTH form, an experiment beside the curve above (which stays the default).
#
#     ln f(g) = A [O(g) - O(g_ref)] + B [cos g - cos g_ref],     O(g) = 1 / (1 + tan(g / 2) / h)
#
# * one term for the opposition surge (Hapke's shadow-hiding shape, width h held at 0.2 as above) and one smooth
#   term for the broad fall with phase - two numbers per color, A (scaled by the direct share D, as above) and B;
# * defined and smooth from 0 to 180 deg (the curve above is held flat beyond 90 deg: a kink there, and nothing for
#   the frames toward the Sun); f(g_ref) = 1;
# * a function of the phase angle alone, which needs only the pixel's ray and the Sun: the same direction gets the
#   same correction in every frame of one time, so the corrected frames of a panorama agree where they overlap and
#   the correction is smooth across the scene (no per-frame steps, no terrain normals and their noise);
# * fitted on OVERLAPS (the same ground point in two frames at two phase angles - its albedo cancels), not on the
#   brightness of one mosaic against phase (where albedo patterns leak in): rpp_studies.phase_pairs.
#
# Sol0477 (Rockytop, 3 Dec): 18 frames (16 Navcam, 2 front Hazcam), 1,047,417 samples of 229,864 ground points seen
# 3-view consistently by the MVS depth (0.8-15 m), phase 4-145 deg; fitted on half the points, scored on the other
# half (the spread of ln brightness of one point across frames, green): none 0.0696, the curve above at strength 0.5
# 0.0667 and 1.0 0.0664, this form 0.0658; a cubic in cos g instead of the linear term 0.0640 but runs to 0.07 at
# 150 deg (unconstrained there).  With D 0.34 assumed for sol 477 (tau 0.5, Sun 22.8 deg up), A / D below.
PHASE_MODEL_SMOOTH: Dict[str, Any] = {
    "form": "smooth",
    "h": 0.20,
    "A0": [1.10, 1.46, 1.91],                    # the opposition term for direct sunlight alone (A = D A0): R, G, B
    "B": [0.174, 0.214, 0.179],                  # the broad term (not scaled by D: the sky light falls with phase too)
    "ref_deg": 30.0,
    "source": "Sol0477 Navcam + Hazcam overlaps (rpp_studies.phase_pairs), 3 Dec 2026; D 0.34 assumed",
}


def _opposition(g_deg: np.ndarray, h: float) -> np.ndarray:
    return 1.0 / (1.0 + np.tan(np.radians(np.clip(g_deg, 0.0, 179.9)) / 2.0) / float(h))


def phase_function_smooth(g_deg, A: float, B: float, h: float = 0.20, ref_deg: float = 30.0) -> np.ndarray:
    """f(g) / f(ref) of the smooth form (see PHASE_MODEL_SMOOTH): exp(A [O(g) - O(ref)] + B [cos g - cos ref])."""
    g = np.asarray(g_deg, np.float64)
    return np.exp(float(A) * (_opposition(g, h) - _opposition(np.array(ref_deg), h))
                  + float(B) * (np.cos(np.radians(g)) - math.cos(math.radians(ref_deg))))


def direct_share(tau: Optional[float], mu: Optional[float]) -> float:
    """The share of the sunlight on level ground that comes straight from the Sun (0-1); 1 without tau or mu."""
    if tau is None or mu is None or not (mu > 0):
        return 1.0
    return float(math.exp(-5.0 * float(tau) / (6.0 * float(mu))))


def phase_function(g_deg, B0: float, direct: float = 1.0, model: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """f(g) / f(ref): the brightness at phase ``g_deg`` over that at the reference phase."""
    m = model or PHASE_MODEL
    g = np.minimum(np.asarray(g_deg, np.float64), float(m["max_deg"]))
    ref, h, c1 = float(m["ref_deg"]), float(m["h"]), float(m["c1"])
    a = float(direct) * float(B0)
    t, t0 = np.tan(np.radians(g) / 2.0), math.tan(math.radians(ref) / 2.0)
    return (1.0 + a / (1.0 + t / h)) / (1.0 + a / (1.0 + t0 / h)) * np.exp(c1 * (g - ref) / 100.0)


def sun_in_camera(label) -> Optional[np.ndarray]:
    """The Sun's direction in the camera frame of the label's model (x right, y down, z forward), or None."""
    from .camera import P_NED_ENU, quat_wxyz_to_rotation
    from .labels import label_float, label_get
    az = label_float(label, "SITE_DERIVED_GEOMETRY_PARMS.SOLAR_AZIMUTH")
    el = label_float(label, "SITE_DERIVED_GEOMETRY_PARMS.SOLAR_ELEVATION")
    gcm = label_get(label, "GEOMETRIC_CAMERA_MODEL")
    rcs = label_get(label, "ROVER_COORDINATE_SYSTEM")
    if az is None or el is None or gcm is None or rcs is None:
        return None
    try:
        A = np.asarray(gcm["MODEL_COMPONENT_2"], float)
        H = np.asarray(gcm["MODEL_COMPONENT_3"], float)
        R = quat_wxyz_to_rotation(rcs["ORIGIN_ROTATION_QUATERNION"]).as_matrix()      # rover nav -> site (NED)
    except (KeyError, TypeError, ValueError):
        return None
    a, e = math.radians(az), math.radians(el)
    s = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])   # ENU
    z = P_NED_ENU @ (R @ A)
    z = z / np.linalg.norm(z)
    hp = H - np.dot(H, A) * A
    x = P_NED_ENU @ (R @ (hp / np.linalg.norm(hp)))
    y = np.cross(z, x)
    v = np.array([float(np.dot(s, x)), float(np.dot(s, y)), float(np.dot(s, z))])
    return v if np.all(np.isfinite(v)) else None


def phase_map(K, dist, width: int, height: int, sun_cam, grid: int = GRID_PX) -> np.ndarray:
    """The phase angle (deg) at every pixel of a ``height`` x ``width`` image: ``K`` (3 x 3, the first pixel's center
    at 0, 0) and ``dist`` (OpenCV k1 k2 p1 p2 k3) give each pixel's ray, ``sun_cam`` the Sun in the same camera frame.
    Computed on a coarse grid and interpolated - the phase changes by a pixel's field of view per pixel."""
    import cv2
    xs = np.unique(np.r_[np.arange(0, width, grid), width - 1]).astype(np.float64)
    ys = np.unique(np.r_[np.arange(0, height, grid), height - 1]).astype(np.float64)
    uu, vv = np.meshgrid(xs, ys)
    pts = np.stack([uu.ravel(), vv.ravel()], 1).reshape(-1, 1, 2)
    n = cv2.undistortPoints(pts, np.asarray(K, np.float64), np.asarray(dist, np.float64)).reshape(-1, 2)
    ray = np.concatenate([n, np.ones((len(n), 1))], 1)
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    s = np.asarray(sun_cam, np.float64)
    s = s / np.linalg.norm(s)
    # the cosine is smooth through the antisolar point (the angle has a cusp there): interpolate it, then the angle
    # (as 1 - cos g = 2 sin^2(g / 2), which keeps its digits near zero in single precision)
    c = (1.0 - ray @ (-s)).reshape(len(ys), len(xs)).astype(np.float32)
    mx = np.interp(np.arange(width), xs, np.arange(len(xs))).astype(np.float32)
    my = np.interp(np.arange(height), ys, np.arange(len(ys))).astype(np.float32)
    c = cv2.remap(c, np.tile(mx, (height, 1)), np.tile(my[:, None], (1, width)), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REPLICATE)
    return np.degrees(2.0 * np.arcsin(np.sqrt(np.clip(c, 0.0, 2.0) / 2.0))).astype(np.float32)


def phase_gain(phase_deg: np.ndarray, direct: float = 1.0, strength: float = 1.0,
               model: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """H x W x 3 (R, G, B): what the radiance is divided by.  ``strength`` scales the correction in ln (0: none)."""
    m = model or PHASE_MODEL
    out = np.empty(phase_deg.shape + (3,), np.float32)
    for c in range(3):
        if m.get("form") == "smooth":                    # 3 Dec 2026: the smooth form (PHASE_MODEL_SMOOTH)
            f = phase_function_smooth(phase_deg, float(direct) * m["A0"][c], m["B"][c], m["h"], m["ref_deg"])
        else:
            f = phase_function(phase_deg, m["B0"][c], direct, m)
        out[..., c] = f if strength == 1.0 else f ** float(strength)
    return out


def gain_from_record(record: Dict[str, Any], K, dist, width: Optional[int] = None, height: Optional[int] = None) -> np.ndarray:
    """The gain map (H, W, 3) an image was divided by, rebuilt from its ``phase_correction`` record (the manifest's;
    since 5 Dec 2026 with "sun_camera") and its camera model - ``K`` and the OpenCV distortion the image was processed
    with.  Stored value x gain = the value before the correction (5 Dec 2026, Christian: the correction must be
    "tracked, tracible through the chain and reversable when needed").  Raises ValueError for a record without the
    Sun's direction (an image corrected before 5 Dec 2026: take it from the product's label, :func:`sun_in_camera`)."""
    if not record or record.get("sun_camera") is None:
        raise ValueError("the phase_correction record has no sun_camera: recompute it from the product's label")
    w = int(width or record.get("width")); h = int(height or record.get("height"))
    g = phase_map(K, dist, w, h, np.asarray(record["sun_camera"], float))
    return phase_gain(g, float(record.get("direct_share", 1.0)), float(record.get("strength", 1.0)), record.get("model"))

