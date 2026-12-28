"""
rover_photogrammetry.ibr.rover_model - the Perseverance model in the station mesh (0.96.1, Christian 10 Nov 2026: "take this model
of perseverance's, simplify it, add it to the mesh, and project the images onto it. The arm is stowed").

``rover_photogrammetry/data/rover/perseverance_rmech.npz`` is NASA's glTF model "Mars Perseverance Rover, 3D Model" (credit
NASA/JPL-Caltech, https://science.nasa.gov/resource/mars-perseverance-rover-3d-model/) with NASA's own triangles (197,539;
0.96.1-0.97.6: simplified to 59,000-71,000) in the rover mechanical frame RMECH (x forward, y right, z down, z 0 = the deck top; see
:mod:`rover_photogrammetry.ibr.rover_deck`), built by ``scripts/build_rover_model.py``.  What RPP changed (docs/rover-model.md has
the numbers): the model is placed by seven deck fiducial discs (2.2 mm rms); the arm is turned to its stowed pose
from the arm joint angles of the image labels (:func:`arm_model_angles_deg`); the rear deck block, the high-gain
antenna (the part "antenna", one neutral pose) and the UHF antenna can are adjusted to the Navcam images; the mast
tube with its booms ("mast") and the camera head ("head", 0.97.7) are parts of their own and are not put into the
station mesh - the head turns with every image (:func:`head_in_mech`), and both cast shadows (:func:`shadow_casters`).  The model is one pose: a deployed
arm, the antenna's pointing of a sol and the suspension on rough ground are not followed.

With the rover shown, ``rpp mesh`` then
1. drops the fused points within ``NEAR_M`` of the model (the model stands for them) - what is farther stays and is
   meshed as before (the antenna, cables, anything the model lacks);
2. adds the model's triangles, placed in the block by the station's rover pose (:func:`rover_photogrammetry.ibr.rover_deck.rover_pose`),
   to ``mesh.ply``.
The images are then projected onto it like onto any other surface of the mesh.  The suspension and the wheels are in
the model's level-ground pose: on rough ground they are off by the rocker-bogie's articulation (``parts`` to leave
them out).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

FILE = Path(__file__).resolve().parents[1] / "data" / "rover" / "perseverance_rmech.npz"
NEAR_M = 0.04                     # fused points this close to the model are dropped
SAMPLE_SPACING_M = 0.012          # the model's surface sampled about this densely for the distance test
_cache: Dict[str, Any] = {}


# 1.0.1 (Christian, 21 Nov 2026, Van Zyl: "the back middle horizontal piece of the rover behind the rtg can go down a
# little and rotate to the right"; "try a quick manual nudge of 1 cm down, 2 deg clockwise and see if that improves it";
# then, with the piece marked in a picture - the wide edge at the stern, beyond the white box: "no, I mean this part"):
# pieces of a part moved down and turned clockwise (seen from above) about their common center.  A piece is the
# connected pieces of ``part`` that lie wholly inside ``box`` (RMECH: x forward, y right, z down; min corner, max
# corner).  The stern cross piece: the 0.72 m wide one at x -1.71..-1.47 with its fittings.  (For an hour the nudge
# was on the high-gain antenna - the wrong piece.)
PART_NUDGE = [{"name": "stern cross piece", "part": "body", "box": ((-1.73, -0.37, -0.48), (-1.43, 0.37, -0.04)),
               "down_m": 0.01, "clockwise_deg": 2.0},
              # 1.0.7 (Christian, 22 Nov 2026, Van Zyl, circled: "a pole that needs to go down one cm in the model"): the
              # 9.4 cm pole on its square plate at the back right of the deck (x -0.62, y 0.60), beside the panel of
              # colored dots; its plate and nut stay
              {"name": "pole at the back right", "part": "body", "box": ((-0.63, 0.585, -0.28), (-0.608, 0.607, -0.181)),
               "down_m": 0.01}]


# 1.0.7 (Christian, 22 Nov 2026, Sol0461 in the phone view, circled: "there's a cylinder in the 3d rover model in red
# that should be removed"; then "Remove the cylinders if they are not in the images"): pieces of a part dropped from
# the model - the connected pieces of ``part`` that lie wholly inside ``box`` (RMECH, as for PART_NUDGE).  The circled
# one is a cylinder 8 cm long, 3 cm across, with its end cap (92 + 44 triangles) on the deck at x 0.25..0.32,
# y 0.35..0.43 (0.67 m below the pivot, 0.49 m off the mast's axis, next to the dark box with the round knob).  The
# model has two more of the same, at the same height: on the left of the deck and at the back on the center line -
# the three points the rover hung from under the descent stage.  The panoramas' own range cannot tell whether they
# are in the images (the rover-shown runs take the model's depth there), but the circled one is not, and the three
# are one design: all three go.
PART_REMOVE = [{"name": "deck cylinder by the mast", "part": "body", "box": ((0.25, 0.345, -0.225), (0.325, 0.435, -0.170))},
               {"name": "deck cylinder, left", "part": "body", "box": ((0.155, -0.49, -0.225), (0.233, -0.397, -0.170))},
               # 4 Dec 2026 (Christian's circles on a Navcam render: "The yellow is an extra cylinder that should be
               # removed"): the pin through the high-gain antenna's hold-down bracket (11 cm long, 7 cm across, at
               # x -0.39..-0.28, y -0.45..-0.38).  The frames of Sol0052, Sol0477 and Sol1965 show a round hole in
               # the bracket there - the launch lock, released when the antenna was deployed
               {"name": "pin of the high-gain antenna's hold-down bracket", "part": "antenna",
                "box": ((-0.397, -0.456, -0.113), (-0.273, -0.378, -0.029))},
               # ... and "The red should be cut out and modified so that it is not a flat surface": the solid wedge
               # under the plate of the antenna post on the right side of the deck box (5.6 cm, x -0.647..-0.591,
               # y 0.568..0.624).  In the frames it is an open triangular bracket - black bars with the ground seen
               # through - so the wedge goes and two bar triangles (PART_ADD) take its place
               {"name": "solid wedge under the antenna post's plate", "part": "body",
                "box": ((-0.650, 0.565, -0.172), (-0.588, 0.627, -0.110))}]
# 1.0.8 (Christian, 26 Nov 2026: "The third cylinder in the middle back is real, so leave that one in"): the one at
# the back on the center line (x -0.52..-0.44, y 0.03..0.07) is in the model again; the two at the front stay out.


# 3 Dec 2026: pieces the rover has and NASA's model does not, as simple primitives (RMECH meters; "part": the part they
# join).  Kinds (see _primitive):
#   "visor": a curved brim - its front edge an arc of radius "radius_m" about "center_xy" at height "edge_z_m", over
#            the arc angles "phi_deg"; from the edge it runs "depth_m" back toward the center, rising "rise_m" on a
#            quarter-sine (steep at the edge); a closed sheet "thick_m" thick
#   "box": "min", "max" corners;  "cylinder": "a", "b" (axis end points), "radius_m";  "tube": a polyline "points"
#   with "radius_m" (cables);  "frame": an open rectangular frame - "corner", "u", "v" (edge vectors), "bar_m";
#   "mesh": a measured shape, the arrays "v_<key>", "f_<key>" of the file "file" in data/rover (see ADDED_FILE).
# The front Hazcam sunshade (Christian, 3 Dec 13:50: "The dark band across the top is a sun shade added late.  Put a
# curved privative just Infront and above of the camera lens that matches the shape in the images"; 13:55: "The sun
# shade is something simpler above the visible arm, so don't conflate the two"): fitted to the lower edge of the dark
# band in Sol0052's FLF and FRF (az -34..50 and -57..16 of the cameras - not the arm and SHERLOC's target below it,
# nor the arm's edge right of the strut in FRF, which sits 2.5 deg under the shade's arc): an arc of 0.389 m about
# (0.717, 0.065), 0.385 below the deck top - 6.5 / 8.6 cm in front of the right / left lens and 1.3 / 2.0 cm above
# their centers - fits both edges at 0.59 / 0.22 deg rms.  The arc angles cover what either Hazcam can see (-31.5 ..
# 41.9 deg) and some.  It sits under the deck's front edge, out of the mast's sight.
PART_ADD = [{"name": "front Hazcam sunshade", "part": "body", "kind": "visor", "center_xy": (0.717, 0.065),
             "radius_m": 0.389, "edge_z_m": 0.385, "phi_deg": (-40.0, 50.0), "depth_m": 0.16, "rise_m": 0.05,
             "thick_m": 0.004},
            # 3 Dec 2026 (Christian, 13:55: "the front hazcam has a part of the arm and sherlock caltarget, which are
            # visible from the mast. Make sure this view and that of the ncam agree"): the dark tube that runs from
            # the bracket in front of the right Hazcam toward the right edge of FRF, missing from NASA's model, which
            # the front Navcam pair also shows (the hardware the Navcam silhouette test flagged at the bottom of
            # NLF/NRF_0052_0671564132).  Placed by a space carve over FRF and that pair (Sol0052): 97 % of its pixels
            # in FRF and 74 % in NRF fall on the frames' hardware; NLF sees it hidden behind the model, as it should.
            # Body-fixed here; if it is the arm's, it moves to the part "arm" (then it follows the arm's pose)
            {"name": "tube right of the right front Hazcam", "part": "body", "kind": "tube",
             "points": [(1.08, 0.58, 0.375), (1.20, 0.535, 0.355), (1.34, 0.525, 0.345)], "radius_m": 0.025},
            # 4 Dec 2026: the open triangular bracket under the antenna post's plate (see PART_REMOVE): a bar triangle
            # at each end of the removed wedge, in its outline - along the plate, down the box's side, and the
            # diagonal between; bars 8 mm across, as wide as the black outline is in the frames of Sol0052 and
            # Sol1965 at 1.3 m.  Two triangles are an assumption: the frames show the near one and bars behind it
            {"name": "antenna post bracket, front triangle", "part": "body", "kind": "tube", "radius_m": 0.004,
             "points": [(-0.595, 0.569, -0.168), (-0.595, 0.623, -0.167), (-0.595, 0.570, -0.114), (-0.595, 0.569, -0.168)]},
            {"name": "antenna post bracket, back triangle", "part": "body", "kind": "tube", "radius_m": 0.004,
             "points": [(-0.643, 0.569, -0.168), (-0.643, 0.623, -0.167), (-0.643, 0.570, -0.114), (-0.643, 0.569, -0.168)]}]

# 3 Dec 2026 (Christian's circles on Sol1965's NRF_0841394485: the deck's cables and connectors NASA's model lacks;
# 15:02: "align many sations rover deck images together because the deck does not move"): measured shapes, not
# primitives - the Navcam stereo of the deck pairs of Sol0052, Sol0477 and Sol1965 (rectified by rays from each
# station's own cameras, SGBM with a left-right check), each station's points put on the model by ICP (1-2 mm,
# 0.06-0.13 deg), the points in front of the model that two stations agree on (or the only station that saw the
# spot) voxelized at 6 mm, thickened up to 2 cm away from the mast but never past the model behind them, and carved
# by every station's sight lines to surfaces seen on the model (so they hide nothing the frames show); marching cubes
# (scripts/dev/rover_model_study/added_hardware.py).  Built without Sol0477 and checked on it: 65-87 % of its points
# in front of the model at circles 0, 1, 2, 4, 5, 6 and 11 fall on them, hiding at most 0.6 % of what it sees on the
# model; the big harness (9) only a third, hiding 6 % (one other station sees it) - rebuild it from every station.  Not here: circle 7 (the cables on the right rocker:
# the rocker turns from station to station, which the model does not follow yet), 3 (the stereo puts that spot
# behind the model's bracket, not in front), 8 and 10 (the open frames: within 1 cm of the stereo on 90-93 % of
# their pixels).  Body-fixed; c01 sits by the high-gain antenna's gimbal, which the model keeps fixed too.
ADDED_FILE = "perseverance_added_hardware.npz"
ADDED_KEYS = [("c00", "connector on a post top, back left"), ("c01", "connector by the high-gain antenna's gimbal"),
              ("c02", "cables with connectors, middle of the deck"), ("c04", "cable loop, middle of the deck"),
              ("c05", "small connector, left side below the deck"), ("c06", "connector cluster, front left of the deck"),
              ("c09", "cable harness, left front"), ("c11", "connector and cable, right front of the deck"),
              ("c12", "connectors, right front edge of the deck"), ("c13", "connector, right side below the deck edge")]
PART_ADD += [{"name": name, "part": "body", "kind": "mesh", "file": ADDED_FILE, "key": key} for key, name in ADDED_KEYS]


def _quad_grid(P: np.ndarray) -> np.ndarray:
    """Faces of a (nu, nv, 3) grid of points (two triangles per cell)."""
    nu, nv = P.shape[:2]
    i = np.arange(nu * nv).reshape(nu, nv)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    return np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def _closed_sheet(P: np.ndarray, n: np.ndarray, thick: float) -> Tuple[np.ndarray, np.ndarray]:
    """A sheet on the grid ``P`` (nu, nv, 3) with unit normals ``n`` made ``thick`` thick: both faces and the rim."""
    top, bot = P + 0.5 * thick * n, P - 0.5 * thick * n
    nu, nv = P.shape[:2]
    V = np.concatenate([top.reshape(-1, 3), bot.reshape(-1, 3)])
    Ft = _quad_grid(top)
    Fb = _quad_grid(bot)[:, ::-1] + nu * nv
    rim = []
    ring = [(i, 0) for i in range(nu)] + [(nu - 1, j) for j in range(1, nv)] + [(i, nv - 1) for i in range(nu - 2, -1, -1)] + \
           [(0, j) for j in range(nv - 2, 0, -1)]
    for k in range(len(ring)):
        (i0, j0), (i1, j1) = ring[k], ring[(k + 1) % len(ring)]
        a, b = i0 * nv + j0, i1 * nv + j1
        rim += [[a, b, b + nu * nv], [a, b + nu * nv, a + nu * nv]]
    return V, np.concatenate([Ft, Fb, np.asarray(rim, np.int64)])


def _added_file(name: str) -> Dict[str, np.ndarray]:
    """The arrays of a measured-shape file in data/rover (PART_ADD kind "mesh"), read once."""
    key = ("added", name)
    if key not in _cache:
        with np.load(FILE.with_name(name)) as z:
            _cache[key] = {k: z[k] for k in z.files}
    return _cache[key]


def _primitive(spec: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """(V, F) of one PART_ADD primitive (RMECH)."""
    k = spec["kind"]
    if k == "visor":
        cx, cy = spec["center_xy"]
        phi = np.radians(np.linspace(spec["phi_deg"][0], spec["phi_deg"][1], 73))
        s = np.linspace(0.0, 1.0, 9)
        rad = spec["radius_m"] - spec["depth_m"] * s
        z = spec["edge_z_m"] - spec["rise_m"] * np.sin(0.5 * np.pi * s)       # up is -z
        P = np.stack([cx + rad[None, :] * np.cos(phi)[:, None], cy + rad[None, :] * np.sin(phi)[:, None],
                      np.broadcast_to(z[None, :], (len(phi), len(s)))], axis=-1)
        du = np.gradient(P, axis=0)
        dv = np.gradient(P, axis=1)
        n = np.cross(du, dv)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        return _closed_sheet(P, n, spec.get("thick_m", 0.004))
    if k == "box":
        lo, hi = np.asarray(spec["min"], float), np.asarray(spec["max"], float)
        V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                      [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        return V, F
    if k in ("cylinder", "tube"):
        pts = np.asarray(spec["points"] if k == "tube" else [spec["a"], spec["b"]], float)
        r, m = float(spec["radius_m"]), int(spec.get("sides", 12))
        Vs, Fs, off = [], [], 0
        for a, b in zip(pts[:-1], pts[1:]):
            ax = b - a
            L = np.linalg.norm(ax)
            if L < 1e-9:
                continue
            ax /= L
            e1 = np.cross(ax, [0, 0, 1.0] if abs(ax[2]) < 0.9 else [1.0, 0, 0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(ax, e1)
            t = 2 * np.pi * np.arange(m) / m
            ring = np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2
            V = np.concatenate([a + r * ring, b + r * ring, [a, b]])
            F = []
            for i in range(m):
                j = (i + 1) % m
                F += [[i, j, m + j], [i, m + j, m + i], [2 * m, j, i], [2 * m + 1, m + i, m + j]]
            Vs.append(V)
            Fs.append(np.asarray(F) + off)
            off += len(V)
        return np.concatenate(Vs), np.concatenate(Fs)
    if k == "mesh":
        z = _added_file(spec["file"])
        return z["v_" + spec["key"]].astype(float), z["f_" + spec["key"]].astype(np.int64)
    if k == "frame":
        c0, u, v, bar = np.asarray(spec["corner"], float), np.asarray(spec["u"], float), np.asarray(spec["v"], float), float(spec["bar_m"])
        corners = [c0, c0 + u, c0 + u + v, c0 + v, c0]
        return _primitive({"kind": "tube", "points": corners, "radius_m": bar / 2, "sides": 8})
    raise ValueError(f"rover model: unknown primitive kind {k!r}")


def _outward(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """The faces of a closed shape wound so its normals point out (a positive signed volume, as NASA's parts are):
    the viewer draws front faces only, so a shape wound the other way would show its far inside.  3 Dec 2026: the
    sunshade's sheet and the measured meshes (marching cubes) came out wound inward."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return F[:, ::-1].copy() if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0 else F


def _add_primitives(V0: np.ndarray, F0: np.ndarray, P0: np.ndarray, meta0: Dict[str, Any]):
    """The model with PART_ADD's primitives joined to their parts (wound outward); meta0["added"] lists them."""
    Vs, Fs, Ps, rec = [V0], [F0], [P0], []
    n = len(V0)
    for spec in PART_ADD:
        V, F = _primitive(spec)
        F = _outward(V, F)
        Vs.append(V)
        Fs.append(F + n)
        Ps.append(np.full(len(F), meta0["parts"].index(spec["part"]), P0.dtype))
        rec.append({"name": spec["name"], "part": spec["part"], "kind": spec["kind"], "faces": int(len(F))})
        n += len(V)
    meta0["added"] = rec
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Ps), meta0


def _remove_mask(V0: np.ndarray, F0: np.ndarray, P0: np.ndarray, meta0: Dict[str, Any]) -> np.ndarray:
    """True for the faces of :data:`PART_REMOVE`; what was dropped goes into ``meta0["removed"]``."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    drop = np.zeros(len(F0), bool)
    for spec in PART_REMOVE:
        if spec["part"] not in meta0["parts"]:
            continue
        sel = np.flatnonzero(P0 == meta0["parts"].index(spec["part"]))
        if not len(sel):
            continue
        Fp = F0[sel]
        _, inv = np.unique(np.round(V0 * 1e4).astype(np.int64), axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        Fw = inv[Fp]
        n = int(inv.max()) + 1
        g = coo_matrix((np.ones(3 * len(Fw)), (np.r_[Fw[:, 0], Fw[:, 1], Fw[:, 2]], np.r_[Fw[:, 1], Fw[:, 2], Fw[:, 0]])), shape=(n, n))
        _, lab = connected_components(g, directed=False)
        fl = lab[Fw[:, 0]]
        lo, hi = np.asarray(spec["box"][0], float), np.asarray(spec["box"][1], float)
        vmin = np.full((n, 3), np.inf)
        vmax = -vmin
        np.minimum.at(vmin, lab[inv], V0)
        np.maximum.at(vmax, lab[inv], V0)
        inside = np.unique(fl[((vmin[fl] >= lo) & (vmax[fl] <= hi)).all(axis=1)])
        hit = sel[np.isin(fl, inside)]
        drop[hit] = True
        meta0.setdefault("removed", {})[spec["name"]] = {"pieces": int(len(inside)), "faces": int(len(hit))}
    return drop


def _nudge(V0: np.ndarray, F0: np.ndarray, P0: np.ndarray, meta0: Dict[str, Any]) -> None:
    """:data:`PART_NUDGE` applied to ``V0`` in place; what was moved goes into ``meta0["nudged"]``."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    for spec in PART_NUDGE:
        if spec["part"] not in meta0["parts"] or not (spec.get("down_m") or spec.get("clockwise_deg")):
            continue
        sel = np.flatnonzero(P0 == meta0["parts"].index(spec["part"]))
        if not len(sel):
            continue
        Fp = F0[sel]
        _, inv = np.unique(np.round(V0 * 1e4).astype(np.int64), axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        Fw = inv[Fp]
        n = int(inv.max()) + 1
        g = coo_matrix((np.ones(3 * len(Fw)), (np.r_[Fw[:, 0], Fw[:, 1], Fw[:, 2]], np.r_[Fw[:, 1], Fw[:, 2], Fw[:, 0]])), shape=(n, n))
        _, lab = connected_components(g, directed=False)
        fl = lab[Fw[:, 0]]
        lo, hi = np.asarray(spec["box"][0], float), np.asarray(spec["box"][1], float)
        vmin = np.full(n, np.inf)[:, None].repeat(3, 1)
        vmax = -vmin
        np.minimum.at(vmin, lab[inv], V0)
        np.maximum.at(vmax, lab[inv], V0)
        inside = np.unique(fl[((vmin[fl] >= lo) & (vmax[fl] <= hi)).all(axis=1)])
        own = np.unique(Fp[np.isin(fl, inside)])
        if not len(own):
            continue
        c = 0.5 * (V0[own].min(axis=0) + V0[own].max(axis=0))
        a_ = np.radians(float(spec.get("clockwise_deg") or 0.0))   # clockwise seen from above: x (forward) toward y (right)
        R = np.array([[np.cos(a_), -np.sin(a_), 0.0], [np.sin(a_), np.cos(a_), 0.0], [0.0, 0.0, 1.0]])
        V0[own] = (V0[own] - c) @ R.T + c + np.array([0.0, 0.0, float(spec.get("down_m") or 0.0)])     # z is down
        meta0.setdefault("nudged", {})[spec["name"]] = {"down_m": float(spec.get("down_m") or 0.0), "clockwise_deg": float(spec.get("clockwise_deg") or 0.0),
                                                        "pieces": int(len(inside)), "vertices": int(len(own)),
                                                        "bounds": [[round(float(x), 3) for x in V0[own].min(axis=0)], [round(float(x), 3) for x in V0[own].max(axis=0)]]}


def available() -> bool:
    return FILE.is_file()


# 1.0.9 (Christian, 28 Nov 2026, the rover model study: "tweak the rover surfaces until multiple images hit the rover
# at the same points ... traceable to the fiducial surveyed locations and to the VF locations"; then "Implement 1
# through 4"): the model refined on five stations' own Navcam frames, triangulated on the rover and placed by
# rover_photogrammetry.ibr.rover_fit (claude/rover-model-study-2026-11-28-...; scripts/dev/rover_model_study/build_refined.py).  The
# file holds the whole model (vertices, faces, part) after PART_NUDGE and PART_REMOVE and its refinements: pieces of
# the body moved rigidly where held-out stations confirmed it, the surfaces raised or lowered where the hardware
# stands off NASA's at every station (the faces there subdivided), the stowed arm's turret and forearm moved onto the
# 63 stowed-arm VFs.  It is taken only when it was made from this base (its "base" key, :func:`base_key`); else the
# base model is, with a warning.  ROVER_REFINED off: the base model.
REFINED_FILE = FILE.with_name("perseverance_rmech_refined.npz")
ROVER_REFINED = False       # 28 Nov 2026, evening (Christian: "are you certain that this is an improvement over the base
#                             nasa 3d model?"): it is not, measured.  At the same placement the frames land as far apart
#                             on the refined model as on NASA's (median 1.84 / 1.15 / 1.45 / 1.08 / 1.40 mm on NASA's
#                             against 1.86 / 1.05 / 1.48 / 1.06 / 1.40 mm refined at Sol0052 / 0474 / 0960 / 1308 / 1411;
#                             the worst tenth is worse at two), and the deck's sharpness is the same within 1 %.  Off
#                             until a change shows on the images; the file stays for the study.


def base_key() -> str:
    """The base model's key: the NASA file and the pieces nudged and removed by hand."""
    import hashlib
    h = hashlib.sha1(FILE.read_bytes())
    h.update(json.dumps([PART_NUDGE, PART_REMOVE], sort_keys=True, default=str).encode())
    if FIDUCIAL_DISCS:                                       # 1.1.4
        h.update(b"fiducial discs on the survey")
        h.update(json.dumps([FIDUCIAL_EYE_M, FIDUCIAL_BY_EYE_M], sort_keys=True).encode())
    if PART_ADD:                                             # (no change to the key while there are none)
        h.update(json.dumps(PART_ADD, sort_keys=True, default=str).encode())
        h.update(b"outward")                                 # 3 Dec 2026: the added shapes wound outward
        for name in sorted({spec["file"] for spec in PART_ADD if spec.get("kind") == "mesh"}):
            h.update(FILE.with_name(name).read_bytes())     # the measured shapes themselves
    return h.hexdigest()[:16]


# 1.1.4 (Christian, 12 Dec 2026: "Deck fiducial models moved to match the images"): NASA's model carries the deck
# targets as discs of 24 mm radius.  Through the label cameras of Sol0461 and Sol2022 the surveyed positions fall on
# the targets in the frames; the model's discs do not all: RPFA2 sits 18 mm off its target (11.4 mm aft, 13.7 mm to
# the left), RPFA1 8 mm (7.5 mm high on its panel, 3.6 mm to the right), AFT1 1 mm, TDF1-4 within 1 mm.  Each disc of
# the body is moved in its own plane to where the mast sees its surveyed position (data/rover/rover_vf_points.json, RNAV; TDF4 as
# fitted).  The discs on the differential (LDIFF, RDIFF: part "suspension", within 1.3 mm) and AFT2 (no disc in the
# model; behind the antenna from the mast) are left.  FIDUCIAL_DISCS = False: the model's discs as NASA has them.
FIDUCIAL_DISCS = True
FIDUCIAL_DISC_M = (0.044, 0.052)          # a disc: two extents in this range ...
FIDUCIAL_THICK_M = 0.012                  # ... the third under this
FIDUCIAL_NEAR_M = 0.03                    # ... and its center this near a surveyed target
# Christian, 12 Dec 2026, 14:45, on the frames with AFT1's disc at its surveyed sight line: "Move 1 another 5mm forward"
FIDUCIAL_BY_EYE_M = {"AFT1": (0.005, 0.0, 0.0)}      # RMECH, added in the disc's plane after the survey's placement
FIDUCIAL_EYE_M = (0.711, 0.557, -0.84)     # RMECH: the mast head (between the Navcams), from where the discs are seen
RNAV_OF_RMECH_M = (0.09002, 0.0, -1.13338)    # the RMECH origin in RNAV (RIMFAX CDR SIS 3.3.2, Table 7)


def _place_discs(V0: np.ndarray, F0: np.ndarray, P0: np.ndarray, meta0: Dict[str, Any]) -> None:
    """:data:`FIDUCIAL_DISCS`: the body's target discs moved in their planes onto the surveyed positions, in place;
    what was moved goes into ``meta0["fiducial_discs"]`` (mm, RMECH)."""
    f = FILE.with_name("rover_vf_points.json")
    if not FIDUCIAL_DISCS or "body" not in meta0["parts"] or not f.is_file():
        return
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    pts = json.loads(f.read_text(encoding="utf-8")).get("points") or {}
    T = {k: np.asarray(v["rnav_m"], float) - np.asarray(RNAV_OF_RMECH_M) for k, v in pts.items() if "target" in str(v.get("kind"))}
    sel = np.flatnonzero(P0 == meta0["parts"].index("body"))
    if not T or not len(sel):
        return
    Fp = F0[sel]
    _, inv = np.unique(np.round(V0 * 1e4).astype(np.int64), axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    Fw = inv[Fp]
    n = int(inv.max()) + 1
    g = coo_matrix((np.ones(3 * len(Fw)), (np.r_[Fw[:, 0], Fw[:, 1], Fw[:, 2]], np.r_[Fw[:, 1], Fw[:, 2], Fw[:, 0]])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    fl = lab[Fw[:, 0]]
    vmin = np.full((n, 3), np.inf)
    vmax = -vmin
    np.minimum.at(vmin, lab[inv], V0)
    np.maximum.at(vmax, lab[inv], V0)
    with np.errstate(invalid="ignore"):                      # the labels of other parts stay at +-inf
        ext = np.sort(vmax - vmin, axis=1)
        cen = 0.5 * (vmax + vmin)
    disc = np.flatnonzero((ext[:, 2] > FIDUCIAL_DISC_M[0]) & (ext[:, 2] < FIDUCIAL_DISC_M[1]) & (ext[:, 1] > FIDUCIAL_DISC_M[0])
                          & (ext[:, 0] < FIDUCIAL_THICK_M) & np.isin(np.arange(n), np.unique(fl)))
    rec: Dict[str, Any] = {}
    for name, t in sorted(T.items()):
        if not len(disc):
            break
        d = np.linalg.norm(cen[disc] - t, axis=1)
        c = int(disc[int(np.argmin(d))])
        if d.min() > FIDUCIAL_NEAR_M:
            continue
        own = np.unique(Fp[fl == c])
        X = V0[own]
        cc = X.mean(axis=0)
        nrm = np.linalg.svd(X - cc)[2][2]                         # the disc's own plane (AFT1's is tilted 10 deg)
        # where the mast cameras see the surveyed point on the disc's plane (12 Dec, Christian on AFT1: "needs to
        # come ~4 mm toward the front" - its plate is 2.5 mm high in the model, which the mast sees as 4 mm aft)
        eye = np.asarray(FIDUCIAL_EYE_M, float)
        ray = t - eye
        den = float(ray @ nrm)
        hit = eye + ray * (float((cc - eye) @ nrm) / den) if abs(den) > 1e-9 else t
        mv = hit - cen[c] + np.asarray(FIDUCIAL_BY_EYE_M.get(name, (0.0, 0.0, 0.0)), float)
        mv = mv - (mv @ nrm) * nrm                                # in the disc's plane: it stays on its surface
        V0[own] += mv
        rec[name] = {"moved_mm": [round(1000 * float(x), 1) for x in mv], "vertices": int(len(own))}
    meta0["fiducial_discs"] = rec


def _base() -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    d = np.load(FILE)
    V0, F0, P0, meta0 = d["vertices"].astype(float), d["faces"].astype(np.int64), d["part"], json.loads(str(d["meta"]))
    _nudge(V0, F0, P0, meta0)                                # 1.0.1: a piece set by eye against the Navcam frames
    _place_discs(V0, F0, P0, meta0)                          # 1.1.4: the deck target discs on their surveyed positions
    keep = ~_remove_mask(V0, F0, P0, meta0)                  # 1.0.7: pieces the rover does not have
    return _add_primitives(V0, F0[keep], P0[keep], meta0)    # 3 Dec 2026: pieces NASA's model does not have


def _raw() -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    if "raw" not in _cache:
        got = None
        if ROVER_REFINED and REFINED_FILE.is_file():
            try:
                d = np.load(REFINED_FILE)
                rmeta = json.loads(str(d["meta"]))
                if rmeta.get("base") == base_key():
                    meta0 = json.loads(str(np.load(FILE)["meta"]))
                    meta0["refined"] = {k: v for k, v in rmeta.items() if k != "parts"}
                    got = (d["vertices"].astype(float), d["faces"].astype(np.int64), d["part"], meta0)
                else:
                    import logging
                    logging.getLogger("rover_photogrammetry.ibr").warning("rover model: %s was made from another base model - the base "
                                                         "model is used", REFINED_FILE.name)
            except Exception as e:                           # noqa: BLE001 - the base model
                import logging
                logging.getLogger("rover_photogrammetry.ibr").warning("rover model: %s not read (%s) - the base model is used", REFINED_FILE.name, e)
        _cache["raw"] = got if got is not None else _base()
    return _cache["raw"]


def load(parts: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """(vertices (n, 3) in RMECH meters, faces (m, 3), meta) of the model, or of the named ``parts`` of it (body,
    arm, arm_base, suspension, wheels, mast, antenna; ``meta["parts"]``)."""
    V, F, P, meta = _raw()
    if parts is not None:
        ids = [meta["parts"].index(p) for p in parts]
        F = F[np.isin(P, ids)]
    return V, F, meta


def load_with_parts(parts: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """As :func:`load`, with the part index of every face returned (V, F, P, meta)."""
    V, F, P, meta = _raw()
    if parts is not None:
        sel = np.isin(P, [meta["parts"].index(p) for p in parts])
        F, P = F[sel], P[sel]
    return V, F, P, meta


def part_index() -> Dict[str, int]:
    return {p: i for i, p in enumerate(_raw()[3]["parts"])}


# 1.0.9: the six wheels (with the suspension's faces at each: hub, steering actuator), for the per-station moves of
# rover_photogrammetry.ibr.rover_fit - the model's suspension is in its level-ground pose, the rover's follows the ground.  Front,
# middle and rear by RMECH x (the wheel centers are at about +1.1, -0.2 and -1.2 m); left is -y.
WHEEL_X_SPLITS_M = (-0.73, 0.43)
WHEEL_SUSPENSION_MARGIN_M = 0.03


def wheel_groups(V: np.ndarray, F: np.ndarray, P: np.ndarray, meta: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """{"LF", "LM", "LR", "RF", "RM", "RR": the indices (into F) of that wheel's faces and of the suspension's faces
    within its bounds}."""
    pw, ps = meta["parts"].index("wheels"), meta["parts"].index("suspension")
    cen = V[F].mean(axis=1)
    out = {}
    for side, sgn in (("L", -1.0), ("R", 1.0)):
        for pos, lo, hi in (("R", -np.inf, WHEEL_X_SPLITS_M[0]), ("M", WHEEL_X_SPLITS_M[0], WHEEL_X_SPLITS_M[1]), ("F", WHEEL_X_SPLITS_M[1], np.inf)):
            w = np.flatnonzero((P == pw) & (np.sign(cen[:, 1]) == sgn) & (cen[:, 0] > lo) & (cen[:, 0] <= hi))
            if not len(w):
                continue
            vv = V[np.unique(F[w])]
            a, b = vv.min(axis=0) - WHEEL_SUSPENSION_MARGIN_M, vv.max(axis=0) + WHEEL_SUSPENSION_MARGIN_M
            s = np.flatnonzero((P == ps) & np.all((V[F] >= a) & (V[F] <= b), axis=(1, 2)))
            out[side + pos] = np.r_[w, s]
    return out


ARM_GROUP = "ARM"                # 1.1.0: the stowed arm's per-station move (rover_photogrammetry.ibr.rover_fit.fit_arm)
# 1.1.3 (Christian, 9 Dec 2026: "build the arm fix"; 7 Dec: the arm's movements "must always move the joints with
# correct kinematics (no free translations of parts)"): the stowed arm's five joint angles corrected per station, in
# degrees about the stow pose (pose "moves" ARM_JOINTS, rover_photogrammetry.ibr.rover_fit.fit_arm_joints) - the links turned through
# NASA's chain (arm_posed), not moved as one block.
ARM_JOINTS_GROUP = "ARM_JOINTS"


def arm_group(F: np.ndarray, P: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """1.1.0: the faces of the part "arm" (the stowed arm with its turret - not "arm_base", which is on the deck)."""
    return np.flatnonzero(P == meta["parts"].index("arm")) if "arm" in meta["parts"] else np.zeros(0, np.int64)


def rigid_move(Vg: np.ndarray, mv: Sequence[float], center: np.ndarray) -> np.ndarray:
    """The points ``Vg`` turned by the rotation vector mv[3:6] about ``center``, then moved by mv[0:3] (m)."""
    from scipy.spatial.transform import Rotation
    mv = np.asarray(mv, float)
    return (Vg - center) @ Rotation.from_rotvec(mv[3:6]).as_matrix().T + center + mv[:3]


def apply_moves(V: np.ndarray, F: np.ndarray, P: np.ndarray, meta: Dict[str, Any], moves: Dict[str, Sequence[float]]) -> np.ndarray:
    """``V`` with each wheel group's vertices translated by its move (RMECH m; rover_photogrammetry.ibr.rover_fit) - and (1.1.0) the
    arm's ("ARM": six numbers, a move and a rotation vector about the arm's own vertex centroid)."""
    V = np.array(V, float, copy=True)
    groups = wheel_groups(V, F, P, meta) if any(k not in (ARM_GROUP, ARM_JOINTS_GROUP, HGA_GROUP) for k in (moves or {})) else {}
    for k, mv in (moves or {}).items():
        if k == HGA_GROUP:                                      # 1.1.4: the antenna at its label's pose
            if len(mv) == 2:
                V = hga_posed(V, F, P, meta, mv)
            continue
        if k == ARM_JOINTS_GROUP:
            if len(mv) == 5 and arm_chain_available():
                V = arm_posed(V, F, P, meta, np.asarray(ARM_LABEL_STOW_DEG, float) + np.asarray(mv, float))
            continue
        if k == ARM_GROUP:
            ag = arm_group(F, P, meta)
            if len(ag) and len(mv) == 6:
                vi = np.unique(F[ag])
                V[vi] = rigid_move(V[vi], mv, V[vi].mean(axis=0))
        elif k in groups:
            vi = np.unique(F[groups[k]])
            V[vi] += np.asarray(mv, float)
    return V


def surface_samples(parts: Optional[Sequence[str]] = None, spacing_m: float = SAMPLE_SPACING_M) -> np.ndarray:
    """Points on the model's surface about ``spacing_m`` apart (RMECH)."""
    key = ("samples", tuple(parts) if parts else None, spacing_m)
    if key not in _cache:
        V, F, _ = load(parts)
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        n = int(max(1000, area.sum() / spacing_m ** 2))
        rng = np.random.default_rng(0)
        f = rng.choice(len(F), size=n, p=area / area.sum())
        u, v = rng.random(n), rng.random(n)
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        _cache[key] = a[f] + u[:, None] * (b[f] - a[f]) + v[:, None] * (c[f] - a[f])
    return _cache[key]


def near_model(points: np.ndarray, pose: Dict[str, Any], near_m: float = NEAR_M, parts: Optional[Sequence[str]] = None) -> np.ndarray:
    """The block-frame points within ``near_m`` of the model's surface."""
    from scipy.spatial import cKDTree
    from .rover_deck import block_to_mech
    M = block_to_mech(points, pose)
    S = surface_samples(parts)
    lo, hi = S.min(axis=0) - near_m, S.max(axis=0) + near_m
    box = np.all((M >= lo) & (M <= hi), axis=1)
    out = np.zeros(len(M), bool)
    if box.any():
        d, _ = cKDTree(S).query(M[box], distance_upper_bound=near_m + SAMPLE_SPACING_M)
        out[np.flatnonzero(box)] = d <= near_m + 0.5 * SAMPLE_SPACING_M
    return out


def model_in_block(pose: Dict[str, Any], parts: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(vertices in the block frame, faces) of the model at the station's rover pose (only the vertices in use).
    1.0.9: with the pose's wheel moves ("moves", rover_photogrammetry.ibr.rover_fit)."""
    from .rover_deck import mech_to_block
    V, F, P, meta = load_with_parts(parts)
    if pose.get("moves"):
        Va, Fa, Pa, _ = load_with_parts(None)
        V = apply_moves(Va, Fa, Pa, meta, pose["moves"])
    used = np.unique(F)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    return mech_to_block(V[used], pose), remap[F]


# 1.1.4 (Christian, 12 Dec 2026: the high-gain antenna "rotated with the real antenna"): the antenna posed from the
# image label's HGA_ARTICULATION_STATE (AZIMUTH, ELEVATION; rover_photogrammetry.ibr.frame_state).  The model's neutral pose (0.97.0:
# arm toward +y, the dish tilted 45 deg) IS the labels' parked pose: on sols 52, 461, 477, 1411, 1454, 1965 and 2022
# the label reads azimuth 65.0, elevation -45.0 deg, and with azimuth = label + HGA_ZERO_AZ_DEG (the arm's direction
# in NASA's model, 25 deg), tilt = label elevation, the dish's outline falls on the dish through the label cameras of
# six stations (a free fit moves it 4 mm, 0.6 deg - inside the label cameras' own error).  A station whose label
# reads another pose gets the antenna turned to it (pose "moves" HGA: [label azimuth, label elevation] deg).  The
# sense of the two angles away from the parked pose is NOT checked on images (no frame of another pose was at hand).
HGA_GROUP = "HGA"
HGA_FILE = FILE.with_name("perseverance_hga.npz")
HGA_AXIS_XY_M = (-0.46, -0.475)          # RMECH: the gimbal's vertical (azimuth) axis  (scripts/build_rover_model.py)
HGA_GIMBAL_M = (-0.436, -0.463, -0.25)   # RMECH: the top of the gimbal, where the dish's arm starts
HGA_ZERO_AZ_DEG = 25.0                   # the arm's direction in NASA's model = label azimuth 0
HGA_PARKED_LABEL_DEG = (65.0, -45.0)     # the label's pose the model is built in
HGA_POSED_FROM_DEG = 0.5                 # a label this far from the parked pose turns the antenna


def hga_pose_points(X0: np.ndarray, groups: np.ndarray, az_deg: float, tilt_deg: float) -> np.ndarray:
    """The antenna's points ``X0`` (RMECH, NASA's pose) with the arm toward ``az_deg`` (from +x toward +y) and the
    dish turned ``tilt_deg`` about the arm; ``groups``: 0 fixed, 1 turns in azimuth, 2 also tilts."""
    from scipy.spatial.transform import Rotation as R
    ax = np.array([HGA_AXIS_XY_M[0], HGA_AXIS_XY_M[1], 0.0])
    g0 = np.asarray(HGA_GIMBAL_M, float)
    Rz = R.from_euler("z", np.radians(az_deg - HGA_ZERO_AZ_DEG)).as_matrix()
    a = np.array([np.cos(np.radians(az_deg)), np.sin(np.radians(az_deg)), 0.0])
    g = (g0 - ax) @ Rz.T + ax
    Rt = R.from_rotvec(a * np.radians(tilt_deg)).as_matrix()
    V = np.array(X0, float, copy=True)
    groups = np.asarray(groups)
    m = groups >= 1
    V[m] = (V[m] - ax) @ Rz.T + ax
    m = groups == 2
    V[m] = (V[m] - g) @ Rt.T + g
    return V


def hga_label_differs(label_deg: Optional[Sequence[float]], within_deg: float = HGA_POSED_FROM_DEG) -> bool:
    """True when the label's (azimuth, elevation) is another pose than the one the model is built in."""
    if label_deg is None or len(label_deg) != 2 or not np.isfinite(np.asarray(label_deg, float)).all():
        return False
    d = np.asarray(label_deg, float) - np.asarray(HGA_PARKED_LABEL_DEG, float)
    d[0] = (d[0] + 180.0) % 360.0 - 180.0
    return bool(np.abs(d).max() > within_deg)


def hga_posed(V: np.ndarray, F: np.ndarray, P: np.ndarray, meta: Dict[str, Any], label_deg: Sequence[float]) -> np.ndarray:
    """``V`` with the antenna at the label's (azimuth, elevation) in degrees.  The antenna's vertices are found by
    their places in the parked pose (HGA_FILE: "parked", "x0", "group"); a vertex not found there stays."""
    if "antenna" not in meta["parts"] or not HGA_FILE.is_file():
        return V
    from scipy.spatial import cKDTree
    if "hga" not in _cache:
        d = np.load(HGA_FILE)
        _cache["hga"] = (cKDTree(d["parked"]), d["x0"].astype(float), d["group"])
    tree, x0, grp = _cache["hga"]
    vi = np.unique(F[P == meta["parts"].index("antenna")])
    dist, j = tree.query(V[vi], k=1)
    ok = dist < 1e-4
    V = np.array(V, float, copy=True)
    V[vi[ok]] = hga_pose_points(x0[j[ok]], grp[j[ok]], float(label_deg[0]) + HGA_ZERO_AZ_DEG, float(label_deg[1]))
    return V


MAST_DILATE_FRAC = 0.012          # the mast mask grown by this share of the frame's width (pose and model error)
MAST_NEAR_M = 0.06                # fused points this close to the mast and its booms are dropped


def mast_masks(sources, pose: Dict[str, Any], dilate_frac: float = MAST_DILATE_FRAC):
    """Per source frame (:class:`rover_photogrammetry.ibr.ods.SourceImage`) the pixels of the mast and its wind-sensor booms (the
    model's part "mast"), True = hardware, or None where it is not in the frame (Christian, 10 Nov: "use this to
    predict the location of the wind booms and remove them from the 360").  The mast below the head is fixed to
    the rover - only the head turns - so the part is placed by the rover pose alone and its triangles are projected
    through each frame's own camera; at Van Zyl the white boom in the frames at azimuth 105 deg falls on the
    prediction.  The mask is grown by ``dilate_frac`` of the width."""
    return silhouettes(sources, pose, ["mast"], dilate_frac)


MODEL_DILATE_FRAC = 0.01          # the whole rover's silhouette grown by this share of the width (pose and model error)


def model_masks(sources, pose: Dict[str, Any], dilate_frac: float = MODEL_DILATE_FRAC):
    """0.98.22 (Christian, 16 Nov 2026: "for the z34 ods, somehow the z34 frames are not projecting on to the rover very
    well"): per source frame the pixels of the whole rover model at the station's rover pose (True = rover), or None
    where the rover is not in the frame - for frames whose learned mask leaves the rover in (Three Forks north's
    ZCAM08692 and the sol 688 Navcam 360 are unmasked on purpose, for the deck-fiducial work).  The rover is always
    the nearest thing to the mast, so its silhouette is its mask."""
    _, _, meta = load()
    parts = [p for p in meta["parts"] if p != "head"]          # the head turns with every image: not in one pose
    return silhouettes(sources, pose, parts, dilate_frac, max_triangle_frac=0.6)


def silhouettes(sources, pose: Dict[str, Any], parts: Optional[Sequence[str]] = None, dilate_frac: float = MODEL_DILATE_FRAC,
                max_triangle_frac: float = 0.6):
    """The model's parts ``parts`` (None: all) at ``pose`` projected through each source's camera and filled: per
    source a bool image (True = model) grown by ``dilate_frac`` of the width, or None where none of it is in view.
    Triangles wider than ``max_triangle_frac`` of the frame are left out (0.6 for the mast; 2 for the whole rover,
    whose deck fills a Mastcam-Z frame)."""
    import cv2
    from .rover_deck import mech_to_block
    V, F, _ = load(parts)
    used = np.unique(F)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    Vb, Fm = mech_to_block(V[used], pose), remap[F]
    out = []
    for src in sources:
        uv, z, _ = src.project(Vb)
        ok = np.isfinite(uv).all(axis=1) & (z > 0.02)
        big = 3.0 * max(src.W, src.H)
        ok &= (np.abs(uv) < big).all(axis=1)
        tri = Fm[ok[Fm].all(axis=1)]
        if not len(tri):
            out.append(None)
            continue
        p = uv[tri]                                              # (n, 3, 2)
        lo, hi = p.min(axis=1), p.max(axis=1)
        vis = (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < src.W) & (lo[:, 1] < src.H) & ((hi - lo).max(axis=1) < max_triangle_frac * max(src.W, src.H))
        if not vis.any():
            out.append(None)
            continue
        m = np.zeros((src.H, src.W), np.uint8)
        cv2.fillPoly(m, list(np.rint(p[vis]).astype(np.int32)), 255)
        if not m.any():
            out.append(None)
            continue
        r = max(3, int(round(dilate_frac * src.W)))
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        out.append(m > 0)
    return out


# 0.97.0 (12 Nov 2026): NASA's model's arm joint angles from the labels' resolver angles (scripts/build_rover_model.py,
# where the signs and offsets are derived): model = sign * label + offset, degrees.
ARM_LABEL_SIGN = (1.0, -1.0, -1.0, -1.0, -1.0)
ARM_LABEL_OFFSET_DEG = (0.0, 0.0, -90.0, 90.0, 0.0)
ARM_LABEL_STOW_DEG = (90.09, -16.37, -161.66, 178.18, 278.52)
ARM_STOWED_WITHIN_DEG = 3.0


def arm_model_angles_deg(label_deg):
    """The model's five arm joint angles (deg, each in (-180, 180]) for the label's resolver angles (deg)."""
    import numpy as np
    a = np.asarray(ARM_LABEL_SIGN) * np.asarray(label_deg, float) + np.asarray(ARM_LABEL_OFFSET_DEG)
    return -((-a + 180.0) % 360.0 - 180.0)


def arm_is_stowed(label_deg, within_deg: float = ARM_STOWED_WITHIN_DEG) -> bool:
    """Whether every joint is within ``within_deg`` of the stow pose (the pose of the shipped model)."""
    import numpy as np
    d = (np.asarray(label_deg, float) - np.asarray(ARM_LABEL_STOW_DEG) + 180.0) % 360.0 - 180.0
    return bool(np.all(np.abs(d) <= within_deg))



# 1.1.0 (Christian, 2 Dec 2026: "Include the rover mast in that shadow model, preferably with the rsm pointed how it
# was when the frame taken. Same with the robotic arm. model the shadows with the rover in the correct position it was
# in when the frame taken"): the arm turned to the joint angles of a frame's label.  perseverance_arm_chain.npz
# (scripts/build_arm_chain.py) holds NASA's chain - each link's local transform L_k, the axis it turns about and the
# transform A from NASA's frame to RMECH - and points of each link in the stow pose; the arm faces of the model are
# given to their links by the nearest of those points.  The link k at the model angles a is at
#     A W_k(a) W_k(stow)^-1 A^-1   (RMECH, applied to the stowed link),   W_k(a) = prod_{j <= k} L_j Rot_axis_j(a_j).
# The stowed arm's per-station move (pose "moves" ARM, rover_photogrammetry.ibr.rover_fit) is for the stowed pose: a posed arm starts
# from NASA's stowed arm.  ARM_POSED_FROM_DEG: a joint this far from the stow pose poses the arm (else stowed, as the
# station's model has it).
ARM_CHAIN_FILE = FILE.with_name("perseverance_arm_chain.npz")
ARM_POSED_FROM_DEG = ARM_STOWED_WITHIN_DEG


def arm_chain_available() -> bool:
    return ARM_CHAIN_FILE.is_file()


def _arm_chain() -> Dict[str, Any]:
    if "arm_chain" not in _cache:
        z = np.load(ARM_CHAIN_FILE)
        meta = json.loads(str(z["meta"]))
        _cache["arm_chain"] = {"L": z["L"].astype(float), "A": z["A"].astype(float), "points": z["points"].astype(float),
                               "link": z["link"].astype(int), "axes": meta["axes"], "stow_deg": meta["stow_deg"]}
    return _cache["arm_chain"]


def arm_link_transforms(model_deg: Sequence[float]) -> List[np.ndarray]:
    """The 4 x 4 RMECH motions of the five links from the stow pose to the model joint angles ``model_deg``."""
    from scipy.spatial.transform import Rotation
    ch = _arm_chain()
    A, Ai = ch["A"], np.linalg.inv(ch["A"])
    Ws, Wt, out = np.eye(4), np.eye(4), []
    for L, ax, s, a in zip(ch["L"], ch["axes"], ch["stow_deg"], model_deg):
        Ds, Dt = np.eye(4), np.eye(4)
        Ds[:3, :3] = Rotation.from_euler(ax, np.radians(s)).as_matrix()
        Dt[:3, :3] = Rotation.from_euler(ax, np.radians(float(a))).as_matrix()
        Ws, Wt = Ws @ L @ Ds, Wt @ L @ Dt
        out.append(A @ Wt @ np.linalg.inv(Ws) @ Ai)
    return out


def arm_vertex_links(V: np.ndarray) -> np.ndarray:
    """The link (0 shoulder azimuth ... 4 turret) of each stowed-arm vertex (RMECH), by the nearest chain point."""
    from scipy.spatial import cKDTree
    ch = _arm_chain()
    key = ("arm_tree",)
    if key not in _cache:
        _cache[key] = cKDTree(ch["points"])
    _, j = _cache[key].query(np.asarray(V, float))
    return ch["link"][j]


def arm_posed(V: np.ndarray, F: np.ndarray, P: np.ndarray, meta: Dict[str, Any], label_deg: Sequence[float]) -> np.ndarray:
    """``V`` (RMECH) with the vertices of the part "arm" turned to the label's arm resolver angles ``label_deg``
    (degrees, joints 1-5).  The other parts as they are."""
    if "arm" not in meta["parts"]:
        return V
    V = np.array(V, float, copy=True)
    vi = np.unique(F[P == meta["parts"].index("arm")])
    if not len(vi):
        return V
    T = arm_link_transforms(arm_model_angles_deg(label_deg))
    links = arm_vertex_links(V[vi])
    for k, Tk in enumerate(T):
        sel = vi[links == k]
        V[sel] = V[sel] @ Tk[:3, :3].T + Tk[:3, 3]
    return V


def arm_needs_pose(label_deg: Optional[Sequence[float]], within_deg: float = ARM_POSED_FROM_DEG) -> bool:
    """True when the label's arm angles are known and some joint is more than ``within_deg`` from the stow pose."""
    if label_deg is None or len(label_deg) != 5 or any(a is None for a in label_deg):
        return False
    return not arm_is_stowed(label_deg, within_deg)


# ---------------------------------------------------------------------------------------------------------------
# 0.97.7 (Christian, 13 Nov 2026: "find how the mast resolver angles relate to the mast's articulation in the 3d
# model"): the camera head (the part "head": the head, the Navcams, the Mastcam-Z, SuperCam's window and the
# microphone) turns about two axes; the mast tube and the wind-sensor booms (the part "mast") are fixed to the deck.
#
# The axes are those of the fitted mast chain (rpp_studies/calibration/data/deck_joint_mast_model_DJ32_20261107.json,
# 32 stations; the label's RSM resolver azimuth az and elevation el, ROVER_NAV_FRAME).  A point x of the head, in the
# head frame, is at
#
#     X_rnav = P + Rot(G) Rz(az) (h + Ry(-el) x)
#
# P: where the azimuth axis meets z = 0 (m); G: the axis' tilt and the azimuth zero (rotation vector, rad); h: the
# elevation axis from P in the azimuth-turned frame (m); Rz, Ry: right-handed rotations about z (down) and y.
# In the labels' convention az = 180 deg looks forward (+x), el = 90 deg is level, el = 0 looks straight down.
#
# NASA's model has the head at az = 180 deg, el = 90 deg (HEAD_MODEL_AZ_EL_DEG): looking forward, level.  Checked
# against the chain's Navcam centers at that pose: the model's two Navcam housings are centered 17 mm inside the
# chain's camera centers in y (the model's stereo base is short by about 34 mm, or the lenses are not centered in
# their housings), 1 mm in z, the lens front 14 mm ahead of the centers in x; the model's mast tube is centered 5 mm
# from the chain's azimuth axis.  So the head is good to about 2 cm - enough for its shadow, not for anything else.
MAST_P_XY_RNAV_M = (0.8011894511997478, 0.5568794458630825)
MAST_G_ROTVEC_RAD = (0.0015152142044422285, -0.0023839926438474776, -0.019291570441226168)
MAST_H_M = (-0.0003506674984743533, 0.0, -1.9177004015584642)
MAST_W_ROTVEC_RAD = (0.003913956929754023, 0.00266991321087316, -3.122261291130396)
NAVCAM_Q_ROTVEC_RAD = {"L": (-0.0571317210820025, -0.05495643684105014, 4.713989481400855),
                       "R": (0.017207252511186724, 0.01762287619051183, -1.5693821313696412)}
HEAD_MODEL_AZ_EL_DEG = (180.0, 90.0)


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot(v) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(v, float)).as_matrix()


def head_transform_mech(az_deg: float, el_deg: float) -> np.ndarray:
    """The 4 x 4 rigid motion (RMECH) that takes the head from the model's pose to the label's RSM resolver angles
    ``az_deg``, ``el_deg`` (180, 90: forward and level - the identity)."""
    from .rover_deck import MECH_IN_RNAV_M
    P, G, h = np.r_[MAST_P_XY_RNAV_M, 0.0], _rot(MAST_G_ROTVEC_RAD), np.asarray(MAST_H_M)

    def pose(az, el):                                    # head frame -> RNAV: X = A x + b
        A = G @ _rz(az) @ _ry(-el)
        return A, P + G @ _rz(az) @ h
    A1, b1 = pose(np.radians(az_deg), np.radians(el_deg))
    A0, b0 = pose(*np.radians(HEAD_MODEL_AZ_EL_DEG))
    T = np.eye(4)
    T[:3, :3] = A1 @ A0.T
    T[:3, 3] = b1 - T[:3, :3] @ b0 + (T[:3, :3] - np.eye(3)) @ MECH_IN_RNAV_M      # RNAV -> RMECH: the same axes
    return T


def head_in_mech(az_deg: float, el_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """(vertices in RMECH, faces) of the camera head at the label's RSM resolver angles."""
    V, F, _ = load(["head"])
    used = np.unique(F)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    T = head_transform_mech(az_deg, el_deg)
    return V[used] @ T[:3, :3].T + T[:3, 3], remap[F]


def head_angles_deg(R_cam_from_rnav: np.ndarray, eye: Optional[str] = None) -> Tuple[float, float]:
    """The RSM (azimuth, elevation) in the labels' convention (deg) of a frame from its camera rotation in
    ROVER_NAV_FRAME - what the resolvers read, to the 9 mdeg of the chain's fit.  ``eye`` "L" / "R": a Navcam frame,
    through the chain (R_cam_from_rnav = Rot(Q_eye) Ry(el)^T Rz(az)^T Rot(W)); None: any camera of the head, from its
    optical axis alone (a Navcam's or Mastcam-Z's axis is within a few degrees of the head's)."""
    R = np.asarray(R_cam_from_rnav, float)
    if eye in NAVCAM_Q_ROTVEC_RAD:
        M = (_rot(NAVCAM_Q_ROTVEC_RAD[eye]).T @ R @ _rot(MAST_W_ROTVEC_RAD).T).T        # Rz(az) Ry(el)
        return float(np.degrees(np.arctan2(-M[0, 1], M[1, 1])) % 360.0), float(np.degrees(np.arctan2(-M[2, 0], M[2, 2])))
    a = R.T @ np.array([0.0, 0.0, 1.0])                  # the optical axis in RNAV (x forward, y right, z down)
    return (float((np.degrees(np.arctan2(a[1], a[0])) + 180.0) % 360.0),
            float(90.0 + np.degrees(np.arcsin(np.clip(-a[2], -1, 1)))))


SHADOW_PARTS = ("body", "arm", "arm_base", "suspension", "wheels", "antenna", "mast")

# 3 Dec 2026 (Christian: "Include the wind sensor boom in the photometry renderings so that we accurately account for
# that shape instead of just letting it fade in and out"): the wind-sensor booms are faces of the part "mast" - the
# mast's faces whose centers stand more than BOOM_FROM_AXIS_M off the mast axis (meta "mast_axis_xy_m") at the booms'
# height (BOOM_Z_M, RMECH z: up is negative): two booms, at about 0 and 120 deg round the mast, reaching 0.43 m out.
# The mast tube itself holds the mast cameras and is never in their view; the booms are (Van Zyl: the white boom at
# azimuth 105 deg), so a frame's view of the rover takes them (:func:`booms_in_block`).
BOOM_FROM_AXIS_M = 0.12
BOOM_Z_M = (-0.58, -0.32)


def boom_faces(V: np.ndarray, F: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """True for the faces of ``F`` (the part "mast", RMECH) that are the wind-sensor booms (see BOOM_FROM_AXIS_M)."""
    ax = np.asarray(meta.get("mast_axis_xy_m", MAST_P_XY_RNAV_M)[:2], float)
    C = np.asarray(V, float)[np.asarray(F)].mean(axis=1)
    r = np.linalg.norm(C[:, :2] - ax, axis=1)
    return (r > BOOM_FROM_AXIS_M) & (C[:, 2] >= BOOM_Z_M[0]) & (C[:, 2] <= BOOM_Z_M[1])


def booms_in_block(pose: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """(vertices in the block frame, faces) of the wind-sensor booms at the station's rover pose."""
    from .rover_deck import mech_to_block
    V, F, P, meta = load_with_parts(("mast",))
    F = F[boom_faces(V, F, meta)]
    if not len(F):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    used = np.unique(F)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    return mech_to_block(V[used], pose), remap[F]


def shadow_casters(pose: Dict[str, Any], R_cam_from_block: Optional[np.ndarray] = None, eye: Optional[str] = None,
                   static_parts: Optional[Sequence[str]] = ("mast",), head: bool = True,
                   arm_label_deg: Optional[Sequence[float]] = None, head_az_el: Optional[Sequence[float]] = None
                   ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """What of the rover casts a shadow at the time of one frame and is not in the station mesh (Christian, 13 Nov
    2026: "when rendering the shadows, make sure to include the rover mast and booms"): ``static_parts`` (the mast
    and its booms; with a terrain-only mesh the whole rover, :data:`SHADOW_PARTS`) and the camera head where the
    frame's own camera had it (``R_cam_from_block``, ``eye`` as :func:`head_angles_deg`).  (vertices in the block
    frame, faces, {"az_deg", "el_deg", ...}).

    1.1.0 (Christian, 2 Dec 2026: "preferably with the rsm pointed how it was when the frame taken. Same with the
    robotic arm"): ``head_az_el`` - the RSM resolver angles of the frame's label (deg) - turns the head instead of
    the camera's rotation; ``arm_label_deg`` - the label's arm resolver angles (deg) - poses the arm when a joint is
    away from the stow pose (:func:`arm_posed`; the station's stowed-arm move is then not applied)."""
    from .rover_deck import mech_to_block
    Vs, Fs, off, info = [], [], 0, {}
    if static_parts:
        if "arm" in static_parts and arm_chain_available() and arm_needs_pose(arm_label_deg):
            Vf, Ff, Pf, meta = load_with_parts(None)
            mv = {k: v for k, v in (pose.get("moves") or {}).items() if k != ARM_GROUP}
            if mv:
                Vf = apply_moves(Vf, Ff, Pf, meta, mv)
            Vf = arm_posed(Vf, Ff, Pf, meta, arm_label_deg)
            F = Ff[np.isin(Pf, [meta["parts"].index(q) for q in static_parts if q in meta["parts"]])]
            used = np.unique(F)
            remap = np.full(len(Vf), -1, np.int64)
            remap[used] = np.arange(len(used))
            V, F = mech_to_block(Vf[used], pose), remap[F]
            info["arm"] = "posed at the label's joint angles"
        else:
            V, F = model_in_block(pose, parts=tuple(static_parts))
            if "arm" in static_parts:
                info["arm"] = "stowed" if arm_label_deg is not None else "stowed (no label angles)"
        Vs.append(V), Fs.append(F)
        off += len(V)
    if head and (head_az_el is not None or R_cam_from_block is not None) and "head" in load()[2]["parts"]:
        if head_az_el is not None:
            az, el = float(head_az_el[0]), float(head_az_el[1])
            info["head_from"] = "label"
        else:
            R_cr = np.asarray(R_cam_from_block, float) @ np.asarray(pose["R_block_from_rnav"], float)
            az, el = head_angles_deg(R_cr, eye)
            info["head_from"] = "camera"
        V, F = head_in_mech(az, el)
        Vs.append(mech_to_block(V, pose)), Fs.append(F + off)
        info.update({"az_deg": az, "el_deg": el})
    if not Vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), info
    return np.vstack(Vs), np.vstack(Fs), info
