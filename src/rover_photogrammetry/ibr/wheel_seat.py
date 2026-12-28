"""
rover_photogrammetry.ibr.wheel_seat - the terrain held below the rover model's wheels (1.1.1).

4 Dec 2026, the frames against their renders (Christian: "Use the comparison of the original and rendered images to
know if the process is really working and how to improve it"): at Sol1965 the front Hazcam renders showed the ground
inside the front wheels, where the frames show the inside of the tread.  The terrain sheet under the rover is laid
over ground no frame sees - under the wheels it is interpolated from the ground around them, which stands higher than
where a wheel presses in - and it ran through the bottom of the model's wheels: 1-3 cm above the treads at Sol1965
(the four wheels the rover fit did not move; the two it moved onto their own points sat on it), up to 5 cm at Sol0052
and Sol0477.  The renders and the viewer draw the nearer surface, so the terrain covered the inside of the wheels'
bottoms (the "holes" in the wheels; 0.6-0.8 % of the model's pixels in the two front Hazcam frames).

Here a vertex of the terrain inside a wheel's outline (seen along the rover's z, the axis the suspension carries the
wheels on) and above the wheel's lower surface goes down onto that surface, :data:`BELOW_M` under it - the ground is
where the tread rests.  A vertex more than :data:`MAX_M` inside a wheel is left where it is: the model's wheel is then
somewhere else than the rover's (a steered wheel, a rocker the model does not follow).  The rover model and its pose
are those of the station's rover-shown run (:func:`rover_photogrammetry.ibr.cli.fitted_rover_pose`, the rover fit's wheel moves
included).
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

SEAT = True
CELL_M = 0.01                 # the wheels' lower surface on this grid (the rover frame's x and y)
BELOW_M = 0.003               # the terrain set this far below it
MAX_M = 0.06                  # deeper inside a wheel than this: left as it is
SAMPLES = 120000              # points drawn on each wheel's faces (by area) for its lower surface
_cache: Dict[Any, Any] = {}


def lower_surfaces(pose: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Per wheel of the model at ``pose`` (its moves applied): {"lo" (x, y) of the grid's corner, "z" the lower surface
    (RMECH z, down; -inf where the wheel is not)} on :data:`CELL_M`."""
    from . import rover_model
    key = repr(sorted((k, tuple(np.round(np.asarray(v, float), 5).tolist())) for k, v in (pose.get("moves") or {}).items()))
    if key in _cache:
        return _cache[key]
    from scipy.ndimage import maximum_filter
    Va, Fa, Pa, meta = rover_model.load_with_parts(None)
    V = rover_model.apply_moves(Va, Fa, Pa, meta, pose.get("moves") or {})
    groups = rover_model.wheel_groups(V, Fa, Pa, meta)
    pw = meta["parts"].index("wheels")
    rng = np.random.default_rng(0)
    out = {}
    for g, faces in groups.items():
        fi = faces[Pa[faces] == pw]
        if not len(fi):
            continue
        tri = V[Fa[fi]]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        k = rng.choice(len(fi), size=SAMPLES, p=area / area.sum())
        a, b = rng.random(SAMPLES), rng.random(SAMPLES)
        f = a + b > 1
        a[f], b[f] = 1 - a[f], 1 - b[f]
        P = np.concatenate([tri[k, 0] + a[:, None] * (tri[k, 1] - tri[k, 0]) + b[:, None] * (tri[k, 2] - tri[k, 0]),
                            tri.reshape(-1, 3)])
        lo = P[:, :2].min(axis=0)
        ij = np.floor((P[:, :2] - lo) / CELL_M).astype(np.int64)
        z = np.full(tuple(ij.max(axis=0) + 1), -np.inf)
        np.maximum.at(z, (ij[:, 0], ij[:, 1]), P[:, 2])
        gap = ~np.isfinite(z)                                   # a cell no sample fell in: its neighbors' lowest
        if gap.any():
            z = np.where(gap, maximum_filter(z, size=3, mode="constant", cval=-np.inf), z)
        out[g] = {"lo": lo, "z": z}
    _cache[key] = out
    return out


def seat_wheels(V: np.ndarray, pose: Dict[str, Any], below_m: float = BELOW_M, max_m: float = MAX_M) -> Tuple[np.ndarray, Dict[str, Any]]:
    """``V`` (block frame, (n, 3)) with the vertices inside the model's wheels moved down onto them (a new array), and
    the record {"vertices", "wheels": {wheel: {"vertices", "max_mm", "median_mm"}}, "left_deeper"}."""
    from .rover_deck import block_to_mech, mech_to_block
    V = np.array(V, float, copy=True)
    M = block_to_mech(V, pose)
    changed = np.zeros(len(V), bool)
    rec: Dict[str, Any] = {"vertices": 0, "wheels": {}, "left_deeper": 0}
    for g, s in lower_surfaces(pose).items():
        z, lo = s["z"], s["lo"]
        ij = np.floor((M[:, :2] - lo) / CELL_M).astype(np.int64)
        inb = np.all((ij >= 0) & (ij < np.array(z.shape)), axis=1)
        q = np.flatnonzero(inb)
        if not len(q):
            continue
        zw = z[ij[q, 0], ij[q, 1]]
        depth = zw + below_m - M[q, 2]                       # > 0: the vertex above the wheel's lower surface (z down)
        sel = np.isfinite(zw) & (depth > 1e-6)
        deep = sel & (depth > max_m)
        rec["left_deeper"] += int(deep.sum())
        sel &= ~deep
        if not sel.any():
            continue
        M[q[sel], 2] = zw[sel] + below_m
        changed[q[sel]] = True
        d = depth[sel]
        rec["wheels"][g] = {"vertices": int(sel.sum()), "max_mm": round(float(1000 * d.max()), 1),
                            "median_mm": round(float(1000 * np.median(d)), 1)}
        rec["vertices"] += int(sel.sum())
    if changed.any():
        V[changed] = mech_to_block(M[changed], pose)
    return V, rec
