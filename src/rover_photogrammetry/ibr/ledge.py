"""rover_photogrammetry.ibr.ledge - nothing but sky behind a ledge that is the skyline (1.2.1.dev9).

Christian, 24 Dec 2026, 17:15: "we want to hide the top of unseen ledges by assuming there is just sky behind it."

Behind a near ledge the model goes on over ground that no frame saw.  Its shape is measured or orbital, but its color is what the picture
has in that direction from the mast: the ledge itself.  A step to the side showed the ledge a second time (Sol1883).  Where the ledge is
the skyline - nothing farther was seen over it - that ground now takes the color of the sky just above the line, so there is only sky
behind the ledge.  Two limits:

* where land was seen over a ledge nothing changes: sky behind the ledge would open a strip of sky under that land;
* the ground that stays hidden behind the ledge for an eye up to EYE_UP_M higher keeps its color: from higher up it is a floor, and sky
  under the horizon would be a hole.

Only colors change, on triangles of which no part was seen from the mast: the shape, the edges and the view from the mast stay the same.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)

LEDGE_M = 60.0                   # a ledge: the line is the top of a surface no farther than this
EYE_UP_M = 1.0                   # what an eye this much higher still cannot see over the ledge is left as it is
BEHIND = (1.1, 0.5)              # behind: farther than the ledge by this factor and this many meters
SEEN = (0.97, 0.1)               # a point is seen when the first surface toward it is no nearer than this factor of its distance less these meters
UNDER_LINE_DEG = 0.2             # the ledge's distance is taken this far under the line
AT_LINE_DEG = 0.35               # on the line: no farther than this under it
GAP_DEG = 1.5
STEP_DEG = 0.25
SKY_OVER_DEG = 0.7               # the sky's color this far above the line (the smooth sky alone: sky.LINE_BLEND_DEG)


def _angles(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(azimuth east of north, elevation, level distance) of points about the pivot (x east, y up, z south), in deg and m."""
    P = np.asarray(P, np.float64)
    h = np.hypot(P[:, 0], P[:, 2])
    return np.degrees(np.arctan2(P[:, 0], -P[:, 2])) % 360.0, np.degrees(np.arctan2(P[:, 1], h)), h


def _directions(az: np.ndarray, el: np.ndarray) -> np.ndarray:
    a, e = np.radians(az), np.radians(el)
    return np.stack([np.cos(e) * np.sin(a), np.sin(e), -np.cos(e) * np.cos(a)], axis=1)


class _Rays:
    """The first surface from the pivot in any direction."""

    def __init__(self, meshes: Sequence[Tuple[np.ndarray, np.ndarray]]):
        import open3d as o3d
        self.o3d, self.scene = o3d, o3d.t.geometry.RaycastingScene()
        for V, F in meshes:
            self.scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))

    def first(self, d: np.ndarray) -> np.ndarray:
        rays = np.concatenate([np.zeros_like(d), d], axis=1).astype(np.float32)
        return self.scene.cast_rays(self.o3d.core.Tensor(rays))["t_hit"].numpy().astype(np.float64)


def ledges(first: Callable[[np.ndarray], np.ndarray], line_at: Callable[[np.ndarray], np.ndarray]) -> Dict[str, np.ndarray]:
    """Per STEP_DEG of azimuth the line's elevation and the level distance of the ledge that makes it (inf where the line is not a
    ledge's); a bin counts only with both its neighbors, so that no land seen beside a ledge is taken.  (What is seen through a gap
    in a ledge stays by itself: :func:`sky_behind` changes no triangle that was seen.)"""
    az = (np.arange(int(round(360.0 / STEP_DEG))) + 0.5) * STEP_DEG
    el = line_at(az)
    r = first(_directions(az, el - UNDER_LINE_DEG)) * np.cos(np.radians(el))
    r = np.where(np.isfinite(r) & (r <= LEDGE_M), r, np.inf)
    # a gap narrower than GAP_DEG between two parts of a ledge is the ledge's too, with the farther of its two sides; then the ends come in
    m = max(1, int(round(GAP_DEG / STEP_DEG)))
    left, right = r.copy(), r.copy()
    for _ in range(m):
        left, right = np.where(np.isfinite(left), left, np.roll(left, 1)), np.where(np.isfinite(right), right, np.roll(right, -1))
    r = np.where(np.isfinite(r), r, np.maximum(left, right))
    return {"el": el, "range": np.maximum(r, np.maximum(np.roll(r, 1), np.roll(r, -1)))}


def sky_behind(meshes: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]], skyline_deg: Sequence[Optional[float]], step_deg: float,
               uv_of: Callable[[np.ndarray], np.ndarray], rays: Optional[Any] = None) -> Tuple[List[Tuple[np.ndarray, np.ndarray, np.ndarray]], Dict[str, Any]]:
    """The ``meshes`` (V, F, uv; one texture) of a model about its pivot with the hidden ground behind its ledges in the color of the
    sky (see the module), and a record.  ``uv_of``: the texture's place of directions."""
    from .one_surface import skyline_height
    def line_at(az: np.ndarray) -> np.ndarray:
        return -skyline_height(_directions(az, np.zeros(len(az))), skyline_deg, step_deg)
    rays = rays if rays is not None else _Rays([(m[0], m[1]) for m in meshes])
    L = ledges(rays.first, line_at)
    rec: Dict[str, Any] = {"ledge_deg": round(float(np.isfinite(L["range"]).sum()) * STEP_DEG, 1), "ledge_m": LEDGE_M, "eye_up_m": EYE_UP_M, "triangles": 0}
    out: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    n = len(L["range"])
    for V, F, uv in meshes:
        V, F, uv = np.asarray(V, np.float32), np.asarray(F), np.asarray(uv, np.float32)
        az, el, h = _angles(V)
        k = np.minimum((az / STEP_DEG).astype(np.int64), n - 1)
        rc, le = L["range"][k], line_at(az)
        far = np.isfinite(rc) & (h > BEHIND[0] * rc + BEHIND[1])
        top = rc * np.tan(np.radians(le))                        # the ledge's top over the pivot
        with np.errstate(invalid="ignore"):
            high = far & (V[:, 1] > EYE_UP_M + (top - EYE_UP_M) * h / rc) & (el <= le + 0.05)
        T = np.flatnonzero(high[F].any(axis=1))
        if not len(T):
            out.append((V, F, uv))
            continue
        used = np.unique(F[T])
        d = V[used].astype(np.float64)
        r = np.linalg.norm(d, axis=1)
        seen = np.zeros(len(V), bool)
        seen[used] = rays.first(d / np.maximum(r, 1e-9)[:, None]) >= SEEN[0] * r - SEEN[1]
        # a triangle may hang on the ledge's own points, and on those on the line, where the far land was cut: from the mast they are just seen
        mine = np.isfinite(rc) & (~far | (el > le - AT_LINE_DEG))
        T = T[(high & (~seen | mine))[F[T]].any(axis=1) & ~(seen & ~mine)[F[T]].any(axis=1)]
        used, idx = np.unique(F[T], return_inverse=True)
        sky_uv = uv_of(_directions(az[used], le[used] + SKY_OVER_DEG))
        F2 = F.copy()
        F2[T] = (len(V) + idx.reshape(-1, 3)).astype(F.dtype)
        out.append((np.concatenate([V, V[used]]), F2, np.concatenate([uv, np.asarray(sky_uv, np.float32)])))
        rec["triangles"] += int(len(T))
    return out, rec
