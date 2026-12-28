"""The entrance pupil of a camera: how far ahead of its center a ray starts, by the ray's angle off the axis.

CAHVORE's E terms: the ray at field angle theta crosses the optical axis

    s(theta) = (theta / sin theta - 1) (e0 + e1 theta^2 + e2 theta^4)

ahead of the center (from zeta sin theta - lambda cos theta = (theta - sin theta) E(theta); about e0 theta^2 / 6).  A
central model with the point moved back along the axis by s is the same projection, so the COLMAP cameras keep their
form: the camera-frame point (x, y, z) is projected as (x, y, z - s(theta)), tan theta = hypot(x, y) / (z - s).

A camera file says so in ``entrance_pupil``: ``{"E_m": [e0, e1, e2], ...}``; without it the camera is central.

The Navcams need it, by an e0 of more than 10 mm; the values come with the camera files that have it (none does so far).  At 48 deg off
the axis the ray then starts 1 to 2 mm ahead: about a pixel at 3 m in a full-size image, a few tenths at 10 m.  An adjustment with
central cameras takes it by :func:`central_pixels`: the pixels that a camera with a fixed center would have measured.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

KEY = "entrance_pupil"


def pupil_shift(theta, E: Sequence[float]) -> np.ndarray:
    """s(theta) (the units of E) of the entrance pupil along the optical axis; 0 on the axis."""
    th = np.asarray(theta, float)
    e0, e1, e2 = (list(E) + [0.0, 0.0])[:3]
    t2 = th * th
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(np.abs(th) > 1e-4, th / np.sin(th) - 1.0, t2 / 6.0 + 7.0 * t2 * t2 / 360.0)
    return g * (e0 + t2 * (e1 + t2 * e2))


def apply_pupil(Xc: np.ndarray, E: Optional[Sequence[float]], iterations: int = 6) -> np.ndarray:
    """Camera-frame points as a central camera sees them when the entrance pupil moves by ``E`` (None or zeros: the
    points themselves).  theta is the ray's angle at the moved pupil (a fixed point, a few steps)."""
    if E is None or not np.any(np.asarray(E, float)):
        return Xc
    Xc = np.asarray(Xc, float)
    lam = np.hypot(Xc[:, 0], Xc[:, 1])
    s = np.zeros(len(Xc))
    for _ in range(iterations):
        s = pupil_shift(np.arctan2(lam, Xc[:, 2] - s), E)
    out = Xc.copy()
    out[:, 2] = Xc[:, 2] - s
    return out


def pupil_of(model: Optional[Dict[str, Any]]) -> Optional[Tuple[float, float, float]]:
    """(e0, e1, e2) in meters of a camera file's ``entrance_pupil``; None for a central camera."""
    E = ((model or {}).get(KEY) or {}).get("E_m")
    if E is None:
        return None
    E = (tuple(float(v) for v in E) + (0.0, 0.0))[:3]
    return E if any(E) else None


def central_pixels(img_from_cam: Callable[[np.ndarray], np.ndarray], Xc: np.ndarray, uv: np.ndarray,
                   E: Optional[Sequence[float]]) -> np.ndarray:
    """The pixels ``uv`` measured by a camera whose entrance pupil moves by ``E``, as the same camera with a fixed
    center would have measured them: less the shift that E gives the points ``Xc`` (camera frame, m) in the image.  The
    shift is a pixel or less, so points good to a percent of their range give it to a hundredth of a pixel.  A point
    behind the camera, or one that does not project, keeps its pixel."""
    uv = np.asarray(uv, float)
    if E is None or not np.any(np.asarray(E, float)) or not len(uv):
        return uv
    Xc = np.asarray(Xc, float)
    out = uv.copy()
    ok = Xc[:, 2] > 1e-6
    if ok.any():
        d = np.asarray(img_from_cam(apply_pupil(Xc[ok], E)), float) - np.asarray(img_from_cam(Xc[ok]), float)
        d[~np.all(np.isfinite(d), axis=1)] = 0.0
        out[ok] -= d
    return out
