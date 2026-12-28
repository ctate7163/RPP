"""The station as a textured 3D surface: the terrain within 20 m (10 m until 0.99.39) and the rover (0.99.26).

Christian, 18 Nov 2026: "I do want a simplified medium poly mesh of the 10m radius area to be textured. The texture
should be 8kx8k and projected onto the terrain largely from the perspective of the viewer so that the near terrain
gets higher res than the outer area" ... "the texture projection center might be better a little above the pivot
point without the rover. Add this as a fourth mode in rpv as 3D terrain and rover. It should include the 3D rover.
The 3D rover surfaces should be textured if they are visible anywhere from 1m of the pivot and viewed by the ncams."
Answers: the center 0.5 m above the pivot; the terrain-only stereo panorama as the backdrop beyond 10 m; head motion
held within 1 m of the pivot.

**The terrain** (the rover-masked run of a station: ``rpp ods ... --station-mesh``):

* the mesh of the station folder (``mesh.ply``, without the rover model) within ``RADIUS_M`` of the mast axis,
  simplified to about ``TARGET_TRIANGLES`` triangles (quadric decimation, no smoothing);
* a ``TEXTURE_PX`` square texture.  A texel stands for a direction from the projection center C, ``CENTER_ABOVE_M``
  above the pivot: the texture's center is straight down, the distance from the center grows evenly with the angle
  from straight down (an azimuthal equidistant map; north up, east right), the disc's rim is the angle of the farthest
  vertex.  So every texel covers the same angle seen from C, and the near terrain gets the most texels per square
  meter.  A vertex's texture coordinates are its direction from C, so the disc has no seam;
* the triangles C does not see (behind a rock, an overhang) or sees almost edge on are given cells of their own in the
  texture's corners (0.99.39: those within ``CELL_RADIUS_M``; farther ones take the disc) (outside the disc: a shelf packing at one texel size, the largest that fits), each colored from
  the frames that see it;
* every texel is colored by the panorama's blend (:func:`rpp.ibr.ods.shade_rays`): a disc texel along its ray from C,
  a cell texel along the surface normal onto its point.  What no frame colored is filled from the texels around it.

**The rover** (the rover-shown run: the Perseverance model of ``mesh.ply``, ``scene.rover_triangles``):

* a triangle is textured when it can be seen from somewhere within ``VIEW_RADIUS_M`` of the pivot (from the pivot and
  from ``VIEWPOINTS`` points on spheres of 0.5 and 1 m about it, those inside the model left out) - the space the
  viewer may move in - and the Navcam frames (``ROVER_FAMILIES``) color it; it gets a place in a chart of the
  ``ROVER_TEXTURE_PX`` texture (1.0: connected triangles that face about the same way share one, :func:`layout_charts`;
  before, every triangle had a cell of its own), colored as the terrain's cells are.  In a Mastcam-Z run (0.99.27) the Mastcam-Z frames color it first and
  the Navcam frames where they do not (:func:`rover_families`); the terrain of such a run is the same: the Mastcam-Z
  frames are its regular sources, the Navcam and front Hazcam frames fill in as the Mastcam-Z frames' weight goes out;
* the other triangles are the rover gray of the panoramas, shaded a little by their slope.

The two runs write ``<prefix>_station_mesh_terrain.npz`` / ``.jpg`` / ``.json`` and ``<prefix>_rover_station_mesh_rover...``
beside their panoramas; :func:`assemble` puts them into one binary glTF, ``<prefix>_station_mesh.glb`` in the terrain
folder: two meshes in meters about the pivot (x east, y up, z south: the viewer's frame), each with its unlit texture.
The viewer shows it as the fourth mode, "3D terrain and rover" (:mod:`rpp.ibr.web`), over the terrain-only
panorama.
"""
from __future__ import annotations

import json
import logging
import struct
import time
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .. import env as rpp_env

PathLike = Union[str, Path]
log = logging.getLogger("rpp.ibr")

RADIUS_M = 40.0                 # the terrain within this horizontal distance of the mast axis (0.99.39, Christian, 19 Nov
#                                 2026: "the 3d terrain should go out to 20 m instead of 10 m"; 10 m before.  1.1.0,
#                                 Christian, 1 Dec 2026: "The full-3d should fade to the panarama at twice the distances
#                                 than it does" - 40 m, with near detail kept: TARGET_TRIANGLES)
CENTER_ABOVE_M = 0.0            # the terrain texture's projection center above the pivot.  1.0.1 (Christian, 21 Nov 2026:
#                                 "dark strips on the terrain ... from the ods pivot being rendered from a position
#                                 higher than the ncam views"; "use the same projection on the ods and full-3d
#                                 texture"): the pivot itself, the panorama's center (0.5 m above it until 1.0) - from
#                                 there the disc holds what the mast cameras saw, and no sliver of unseen ground
#                                 behind each rock, colored from other frames, outlines it
# 1.1.0 (Christian, 1 Dec 2026: "700k trianlges for the whole terrain from near to the horizon and sky mesh. Texture it
# all from one 8k or 16k texture"): the full 3D model's land and sky - the near terrain and the shell (horizon and sky) -
# hold at most MODEL_TRIANGLES together, on the one disc texture (TEXTURE_PX, 16384 at the Mastcam-Z and full-resolution
# Navcam stations); the rover is apart (its own triangles and picture)
MODEL_TRIANGLES = 700_000
SHELL_MIN_TRIANGLES = 80_000    # the shell's least share (rpp.ibr.shell.shell_share)
TERRAIN_MAX_TRIANGLES = MODEL_TRIANGLES - SHELL_MIN_TRIANGLES   # 3 Dec 2026 (Christian: "Triangle budget should be
#                                 simplified to under 700k"): the terrain part's ceiling AFTER the rocks and the carving
#                                 (Sol0474/0477: 686k with the sheet at 544k - the carving put in 148k mesh triangles)
TERRAIN_BUDGET_ROUNDS = 2       # the sheet simplified further (from its simplified self) at most this many times
SHELL_TRIANGLES = 150_000       # the shell's share (rpp.ibr.shell: a coarser azimuth step when it would hold more)
TARGET_TRIANGLES = MODEL_TRIANGLES - SHELL_TRIANGLES   # the simplified near terrain, within RADIUS_M ("medium poly";
#                                 300,000 within 10 m until 0.99.39; 500,000 within 20 m until 1.1.0)
TEXTURE_PX = 8192               # the terrain texture's side
ROVER_TEXTURE_PX = 8192         # the rover texture's side as it is made and kept (1.0.1, Christian, 21 Nov 2026: "A 8k rover
#                                 texture is useful, but we probably want to serve 4k in vr"; 4096 until 1.0)
ROVER_GLB_PX = 4096             # ... and its side in the viewer's .glb files (reduced from the kept one)
VIEW_RADIUS_M = 1.0             # the rover is textured where it can be seen from within this distance of the pivot
VIEWPOINTS = 32                 # directions of the viewpoints on each sphere (0.5 m and VIEW_RADIUS_M)
ROVER_FAMILIES = "N"            # the frames that color the rover ("viewed by the ncams")
GRAZING_COS = 0.30              # a terrain triangle C sees at more than about 73 deg from its normal gets a cell (1.0.9;
#                                 0.12, 83 deg, until 30 Nov: a rock's wall seen from C at 73-83 deg kept the disc, a
#                                 handful of texels drawn down a meter of wall - the streaks on the Skinner Ridge rock)
WALL_MIN_COS = 0.26             # 1.0.9: a cell texel is colored only by frames that see its surface within 75 deg of
#                                 head on (ods.shade_rays "facing"); the rest is filled from the texels around it
CELL_RADIUS_M = 10.0            # 0.99.39: ... and one C does not see, only within this of the mast axis; beyond, every
#                                 triangle takes the disc (flat ground is edge on from about 20 m, and the cells share
#                                 one texel size: 10-20 m of hidden ground would make every cell about 3x coarser)
GUTTER_PX = 4                   # texels around every cell and the disc, colored as if the surface went on (2 until
#                                 0.99.51: JPEG's 8 x 8 blocks and the viewer's mipmaps reached past them)
BORDER_PX = 16                  # 0.99.51 (Christian, 20 Nov 2026: "they should be a neutral color with its surroundings so
#                                 that jpg compress blurring does not bleed over to the actual mesh"): the texels this
#                                 near a cell or the disc take the colors about them (pull-push), not white or black
WARP_MAX_M2 = 0.01              # 0.99.51 ("could you warp the UV a little so that slightly occluded spots are included in
#                                 the main texture ... Only larger and more continuous back faces should go to the
#                                 corners"): a connected patch of triangles C does not see (or sees edge on) smaller
#                                 than this keeps the disc - its inner vertices' texture coordinates are spread between
#                                 those of the seen triangles about it (a harmonic map); a larger one gets cells
MAX_CELL_PX = 384               # a cell's longest side; a larger triangle is given coarser texels
TERRAIN_CHARTS = True           # 4 Dec 2026 (Christian: "in the station scape texture images, make the islands larger and
#                                 fewer"): the hidden triangles share charts (:func:`layout_charts`, connected triangles that
#                                 face about the same way) in place of a cell each - fewer islands, fewer seams and gutters
TERRAIN_CHART_MAX_DEG = 50.0    # ... a chart's triangles face within this angle of its first (largest) one
TERRAIN_CHART_MAX_M = 3.0       # ... and its longest side, in its plane
TERRAIN_DETAIL_ONE_FRAME = 64.0  # 1.0.9: the textures' detail band from the best-resolved frame (ods.shade_rays); None: blended.
#                                 Ground mosaic at Pico Turquino Sol1308, 2 - 3.3 m at 2 mm: 18 % sharper than the blend, seams
#                                 alike (2.53 / 2.50 levels); 2 - 5.5 m at 4 mm: the same (scripts/dev/full3d_clean/ground_mosaic.py)
TERRAIN_OFFSET_M = 0.05         # a cell texel's ray starts this far off the simplified surface (it may lie below
ROVER_OFFSET_M = 0.005          # the measured one); the rover model is exact
INSIDE_HITS = 5                 # a viewpoint whose rays meet the rover model in this many of six directions is inside it
JPEG_QUALITY = 90
GRAY_STRIP = (4, 64)            # the rover gray's cell: width, height (the shade by slope down the strip)
# 1.0 (Christian, 20 Nov 2026: "the mesh_rover texture should also have larger texture islands if possible"): the rover's
# triangles share charts (:func:`triangle_charts`) in place of a cell each - fewer seams and less of the texture spent
# on gutters
CHART_MAX_DEG = 50.0            # a chart's triangles face within this angle of its first (largest) triangle (1.0.1,
#                                 Christian, 21 Nov 2026: "Larger patches (merge neighbors facing the same way)"; 35 deg
#                                 and 0.6 m until 1.0: on the rover model 21,800 charts, 13 % of its area in charts of
#                                 one triangle - with 50 deg and 1 m 14,200 and none; 70 deg gives only 13,000: the
#                                 model is made of small parts)
CHART_MAX_M = 1.0               # a chart's longest side, in its plane
MAX_CHART_PX = 1024             # a chart's longest side in texels; a larger chart is given coarser texels
WELD_M = 1e-4                   # vertices nearer than this are one (the model repeats them along its hard edges)
CHART_OVERLAP_TOL = 0.03        # a chart whose triangles cover more than its outline by this share folds over itself
SUFFIX = "station_mesh.glb"
PART = {"terrain": "station_mesh_terrain", "rover": "station_mesh_rover", "scape": "station_scape_terrain"}
# 0.99.32 (Christian, 18 Nov 2026: "expanding the mesh to the horizon with a low poly mesh ... continuous from below the
# rover to infinity ... One square uv mapping could go from the point below the prime pivot point, and extend outwards
# to the horizon which lies on a circle about 90% of the max size of circle that will fit in the square. Beyond that
# horizon circle, the uv ... goes to the sky"): the fifth mode's surface - see :func:`horizon_shell`
SCAPE = True                    # the masked run also makes the fifth mode's terrain (a second 8k texture)
SCAPE_SUFFIX = "station_scape.glb"
HORIZON_FRAC = 0.97             # the skyline's circle: this share of the texture's inscribed circle (0.99.41, Christian,
#                                 19 Nov 2026: "the full 3d texture can cut out some sky to make more room for center
#                                 detail" - and the sky is solid white now: 0.90 before)
SKYLINE_MARGIN_DEG = 1.5        # the full-density zone ends this far above the highest mesh seen from C ...
SKYLINE_MIN_DEG = 5.0           # ... and at least this far above the horizontal: the scene's far surface (beyond the
#                                 mesh) does not tell far hills from the sky, and hills seldom stand higher than this
#                                 (10 deg until 0.99.41: with HORIZON_FRAC the terrain gets about 13 % more texels a
#                                 degree)
SKY_WHITE = True                # 0.99.41 (Christian, 19 Nov 2026: "the sky still has too many blemishes. That can be
#                                 solid white"; "assuming the black area does not map to the mesh, make it white"): in
#                                 the fifth mode's texture the sky's texels (:func:`sky_texels`: the bright far texels
#                                 joined to the zenith - not the hills beyond the mesh) and the texels no triangle
#                                 uses are white
POLE_WHITE_EL_DEG = 60.0        # 0.99.52: the fifth mode's texture is sky white above this elevation (no hill rises so high)
SHELL_NEAR_TOL_M = 0.25         # 1.0.5: the scene this much nearer than the drawn terrain along a ray is not the terrain
SHELL_FROM_M = 35.0             # the shell starts this far from the mast axis (the near mesh fades out over FADE_M; 7 m
#                                 until 0.99.39, 17 m until 1.1.0)
FADE_M = (36.0, 40.0)           # the near terrain's opacity: 1 at the first, 0 at the second (horizontal m from the axis;
#                                 8-10 m until 0.99.39, 18-20 m until 1.1.0)
SHELL_AZ_STEP_DEG = 0.5
SHELL_STEP_DEG = 0.25           # the shell's rings below the skyline
SHELL_SKY_RINGS = 8             # ... and above it, to the zenith
DOME_M = 3000.0                 # the sky's distance (and the farthest a terrain vertex is put)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def page_frame(X: np.ndarray, pivot, east, up, north) -> np.ndarray:
    """Block coordinates -> the viewer's frame: meters about the pivot, x east, y up, z south."""
    d = np.asarray(X, float) - np.asarray(pivot, float)
    return np.stack([d @ _unit(east), d @ _unit(up), -(d @ _unit(north))], axis=1).astype(np.float32)


# ------------------------------------------------------------------------------------------- geometry
TOP_SHEET = True                # 1.0.5: the viewer's terrain is the mesh's top surface, one sheet (see top_sheet)
TOP_STEP_M = 0.025              # ... sampled on a grid of this step
TOP_PIT_WIDTH_M = 0.12          # a pit narrower than this ...
TOP_PIT_DEPTH_M = 0.04          # ... and deeper than this is a crack between two sheets: raised to its rim
TOP_NEAR_M = 2.0                # the simplified triangles are of one size within this of the mast axis ...
TOP_RANGE_POWER = 0.6           # ... and grow with the range to this power beyond (0: one size everywhere)
TOP_ROCKS_TO_M = 6.0            # the rocks by the rover: the places within this of the mast axis ...
TOP_ROCK_RELIEF_M = 0.08        # ... where the surface rises or falls this much within 0.25 m
TOP_ROCK_P95_MM = 3.0           # the simplified sheet is within this of the sampled surface at 95 % of them, or the
TOP_ROCK_MORE = 1.3             # simplification is done again with this many times the triangles (twice at most)


def _range_warp(X: np.ndarray, P: np.ndarray, back: bool = False) -> np.ndarray:
    """The points about ``P`` scaled by (range / TOP_NEAR_M) ** -TOP_RANGE_POWER beyond ``TOP_NEAR_M`` (range in 3D
    from P), or back.  Simplifying in the scaled space leaves triangles that grow with the range: more of them near
    the rover."""
    near_m, power = float(TOP_NEAR_M), float(TOP_RANGE_POWER)
    v = np.asarray(X, float) - P
    r = np.linalg.norm(v, axis=1)
    if back:
        r0 = np.where(r > near_m, near_m * (np.maximum(r, 1e-12) / near_m) ** (1.0 / (1.0 - power)), r)
        return P + v * (r0 / np.maximum(r, 1e-12))[:, None]
    return P + v * np.where(r > near_m, (np.maximum(r, 1e-12) / near_m) ** -power, 1.0)[:, None]


TOP_FLOATERS = True             # 1.0.5: the top surface is not taken where it floats (see under_floaters)
TOP_FLOATER_AIR_M = 0.4         # ... with this much air under it
TOP_FLOATER_THICK_M = 0.6       # ... and is no thicker than this itself (a hill's overhang is thicker)
TOP_FLOATER_LAYERS = 4          # the surfaces looked at under the top one
TOP_FLOATER_MIN_M2 = 0.05       # a floating piece smaller than this stays (a rock's rim)
TOP_FLOATER_JOIN_M = 0.15       # the ground beside a piece is joined to it when their heights differ by less ...
TOP_FLOATER_BROAD_M = 1.5       # ... and holds it when it is no narrower than this (a post or a pillar holds nothing)
TOP_FLOATER_PROUD_M = 0.3       # (narrower: it stands this much above the ground opened at that width)
TOP_FLOATER_HELD = 0.1          # a piece held along less than this share of its rim ...
TOP_FLOATER_OVER = 2.0          # ... and this many times larger than the narrow thing it stands on is a floater ...
TOP_FLOATER_SEEN = 0.5          # ... when the mast sees the surface beneath it under this share of it or more
TOP_POST_NEAR_M = 0.5           # what held a floater - within this of where it was - is lowered when it is ...
TOP_POSTS = ((0.35, 0.2), (0.7, 0.7), (1.4, 2.1))    # ... narrower than (width m) and taller than (height m): a post


def under_floaters(rc, base: np.ndarray, h: np.ndarray, hit: np.ndarray, inside: np.ndarray, pivot: np.ndarray,
                   up: np.ndarray, step_m: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    """1.0.5 (Christian, 22 Nov 2026, Wildcat Ridge Sol0502: "a bad floater attached to the ground in front of the
    rover" - a sheet 5.4 m long and 1.3 m wide hanging 2 m over the slope at the mast's height, held to the ground
    by a thin post, so that no rule for loose pieces took it; Rockytop has one 17 m out on a pillar).  ``h`` (n,):
    the top surface's height above the pivot along ``up`` over the places ``base`` (n, 3; at the pivot's level),
    which are the True cells of the grid ``inside``; returned lowered to the surface beneath where the top one
    FLOATS:

    * a place floats when under it, within ``TOP_FLOATER_THICK_M``, the mesh ends and ``TOP_FLOATER_AIR_M`` or more
      of air follows before the next surface (up to ``TOP_FLOATER_LAYERS`` surfaces are looked at);
    * the floating places that touch are one piece, and a piece is a floater when the ground does not hold it:
      along its rim, the cells beside it that are at its height (``TOP_FLOATER_JOIN_M``) AND are broad ground
      (not narrower than ``TOP_FLOATER_BROAD_M``) are less than ``TOP_FLOATER_HELD`` of the rim, AND the piece
      is more than ``TOP_FLOATER_OVER`` times as large as the narrow thing it is joined to.  A ledge of an outcrop
      floats too, but the hill holds it along its back, and a boulder's overhang is smaller than the boulder: both
      stay whole (the first rule lowered every floating place the mast saw under - Skinner Ridge's ledges came out
      as teeth; the second took the overhang off a boulder 3.5 m from the rover there);
    * and the mast SEES the surface beneath it under ``TOP_FLOATER_SEEN`` of the piece or more: the ground under a
      floater was measured through the place where the floater would be solid - so it is not.  What lies inside or
      beneath a solid thing (another sheet of the mesh, the fill) is hidden by the thing and does not pass;
    * what held a floater is lowered with it: within ``TOP_POST_NEAR_M`` of where it was, a thing narrower and
      taller than a pair of ``TOP_POSTS`` goes down to the ground around it.

    Returns (h, record)."""
    from scipy import ndimage as ndi
    n = len(h)
    cur = np.asarray(h, float).copy()                           # the surface the walk is at
    roof = cur.copy()                                           # the top one
    out = cur.copy()
    alive = np.asarray(hit, bool).copy()
    low = np.zeros(n, bool)
    seen = np.zeros(n, bool)
    for _ in range(int(TOP_FLOATER_LAYERS)):
        i = np.flatnonzero(alive)
        if not len(i):
            break
        o = base[i] + (cur[i] - 0.02)[:, None] * up
        t, _ = _cast(rc, o, np.broadcast_to(-up, o.shape))
        nxt = cur[i] - 0.02 - t
        got = np.isfinite(t)
        air = got & (t + 0.02 >= TOP_FLOATER_AIR_M) & (roof[i] - cur[i] <= TOP_FLOATER_THICK_M)
        j = i[air]
        out[j] = nxt[air]
        low[j] = True
        roof[j] = out[j]                                        # the walk goes on from there: a floater over a floater
        if len(j):                                              # does the mast see the surface beneath?
            seen[j] = seen_from(rc, base[j] + (out[j] + 0.03)[:, None] * up, pivot)
        cur[i] = np.where(got, nxt, cur[i])
        alive[i] = got
    rec: Dict[str, Any] = {"floating_places": int(low.sum()), "air_m": TOP_FLOATER_AIR_M, "thick_m": TOP_FLOATER_THICK_M,
                           "held": TOP_FLOATER_HELD, "pieces": 0, "pieces_kept": 0, "places": 0, "m2": 0.0, "posts_lowered": 0}
    if not low.any():
        return np.asarray(h, float).copy(), rec
    g = float(step_m)
    H = np.full(inside.shape, -1e4)
    H[inside] = np.asarray(h, float)
    Hl = H.copy()
    Hl[inside] = out
    M = np.zeros(inside.shape, bool)
    M[inside] = low
    Sn = np.zeros(inside.shape, bool)
    Sn[inside] = seen
    have = H > -5e3

    def opening(Z, k):                                          # an opening (gray level) that leaves the grid's edge alone: no
        er = ndi.grey_erosion(np.where(have, Z, 1e4), size=(k, k))     # cell outside the disc pulls the ground down
        return ndi.grey_dilation(np.where(have, er, -1e4), size=(k, k))
    kb = max(3, int(round(TOP_FLOATER_BROAD_M / g)) | 1)
    Hop = opening(H, kb)                                        # the ground without what is narrower than "broad"
    lab, k = ndi.label(M, structure=np.ones((3, 3), bool))
    sizes = np.bincount(lab.ravel(), minlength=k + 1)
    least = max(2, int(np.ceil(TOP_FLOATER_MIN_M2 / (g * g))))
    gone = np.zeros(inside.shape, bool)
    took = []
    pad = kb // 2 + 2
    proud_all = have & (H - Hop > TOP_FLOATER_PROUD_M)          # what stands on the ground and is narrower than "broad"
    for c, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None or sizes[c] < least:
            continue
        sl = tuple(slice(max(0, a.start - pad), min(dim, a.stop + pad)) for a, dim in zip(sl, inside.shape))
        comp = lab[sl] == c
        stand = 0.0
        rim = ndi.binary_dilation(comp, structure=np.ones((3, 3), bool)) & ~comp & have[sl]
        if not rim.any():
            held = 0.0
        else:
            beside = ndi.grey_dilation(np.where(comp, H[sl], -1e4), size=(3, 3))      # the piece's height next to a rim cell
            joined = rim & (np.abs(H[sl] - beside) <= TOP_FLOATER_JOIN_M)
            broad = joined & (H[sl] - Hop[sl] <= TOP_FLOATER_PROUD_M)
            held = float(broad.sum()) / float(rim.sum())
            if held < TOP_FLOATER_HELD and (joined & ~broad).any():      # the narrow thing it is joined to: how large?
                body, _ = ndi.label(proud_all[sl] & ~comp, structure=np.ones((3, 3), bool))
                ids = np.unique(body[joined & ~broad])
                stand = float(np.isin(body, ids[ids > 0]).sum())
        under = float(Sn[sl][comp].mean())
        if held >= TOP_FLOATER_HELD or float(comp.sum()) <= TOP_FLOATER_OVER * stand or under < TOP_FLOATER_SEEN:
            rec["pieces_kept"] += 1
            continue
        gone[sl] |= comp
        ii, jj = np.nonzero(comp)
        took.append({"m2": round(float(comp.sum()) * g * g, 2), "held": round(held, 2), "stands_on_m2": round(stand * g * g, 2),
                     "seen_under": round(under, 2),
                     "lowered_by_m_max": round(float((H[sl] - Hl[sl])[comp].max()), 2),
                     "cell": [int(ii.mean()) + sl[0].start, int(jj.mean()) + sl[1].start]})
    if not gone.any():
        return np.asarray(h, float).copy(), rec
    H2 = np.where(gone, Hl, H)
    near = ndi.binary_dilation(gone, iterations=max(1, int(round(TOP_POST_NEAR_M / g)))) & have
    posts = np.zeros(inside.shape, bool)
    for width_m, tall_m in TOP_POSTS:                           # the narrowest first: a thin post, then a pillar
        ks = max(3, int(round(width_m / g)) | 1)
        Ho = opening(H2, ks)
        post = near & (Ho > -5e3) & (H2 - Ho > tall_m)
        H2 = np.where(post, Ho, H2)
        posts |= post
    took.sort(key=lambda r: -r["m2"])
    rec.update(pieces=len(took), places=int(gone.sum()), m2=round(float(gone.sum()) * g * g, 2),
               posts_lowered=int(posts.sum()), largest=took[:5])
    return H2[inside], rec


SKY_CEILING = True              # 1.0.6: the terrain is held under the mast's skyline (see pano_skyline, sky_ceiling)
SKY_CEILING_MARGIN_DEG = 0.1    # ... this much above it at the crest (where the terrain meets the skyline) ...
SKY_CEILING_BEHIND_DEG = 0.3    # ... and this much under it behind the crest (seen from the mast it is then hidden)
SKY_CEILING_BEHIND_M = 0.25     # behind: farther than the crest of its azimuth by this much
SKY_CEILING_BIN_DEG = 0.25      # the crest's range is found per this much azimuth
SKY_CEILING_SMOOTH_DEG = 0.3    # the skyline smoothed over this much azimuth (Gaussian sigma) before it is used
SKY_CEILING_MEDIAN_DEG = 0.5    # ... after a median over this much (a speck of sky or terrain in one column)
SKY_CEILING_FROM_M = 3.0        # nearer than this nothing is carved (the rover's own parts, the deck, the mast's shadow)
SKY_CEILING_MIN_EL_DEG = 0.0    # ... nor under a skyline lower than this (below the horizon a bright far slope looks like sky)


def pano_skyline(pano: np.ndarray) -> Optional[np.ndarray]:
    """1.0.6: the skyline of an equirectangular eye (row 0 the zenith; linear or 8-bit): per column, the elevation (deg)
    of the highest pixel that is not sky.  The sky is what is joined to the zenith through pixels as bright as the
    sky - brighter than midway (log) between the sky high up and the ground below the horizon - and not much redder
    than the sky's own color in that row (the terrain is redder).  None when the eye has too little sky or ground."""
    import cv2
    from scipy import ndimage as ndi
    P = np.ascontiguousarray(np.asarray(pano, np.float32)[..., :3])
    H0, W0 = P.shape[:2]
    W = min(W0, 8192)
    H = max(2, int(round(H0 * W / W0)))
    small = cv2.resize(P, (W, H), interpolation=cv2.INTER_AREA) if W != W0 else P
    el = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    lum = np.log1p(small.mean(axis=2))
    rb = np.log1p(small[..., 0]) - np.log1p(small[..., 2])
    hi, lo = el >= 45.0, (el < -5.0) & (el > -40.0)
    if not hi.any() or not lo.any():
        return None
    sky_l, gnd_l = float(np.median(lum[hi])), float(np.median(lum[lo]))
    if not sky_l > gnd_l + 0.05:
        return None
    cut = 0.5 * (sky_l + gnd_l)
    rb_sky = np.median(np.where(lum > cut, rb, np.nan)[el > 10.0], axis=1)        # the sky's red / blue by row
    rb_sky = np.where(np.isfinite(rb_sky), rb_sky, float(np.nanmedian(rb_sky)) if np.isfinite(rb_sky).any() else 0.0)
    rb_gnd = float(np.median(rb[lo]))
    rb_cut = np.full(H, np.inf)
    rows10 = np.flatnonzero(el > 10.0)
    if rb_gnd > float(np.median(rb_sky)) + 0.03:                 # the sky is told from the terrain by color too
        rb_cut[rows10] = rb_sky + 0.5 * (rb_gnd - rb_sky)
        rb_cut[el <= 10.0] = float(rb_sky[-1]) + 0.5 * (rb_gnd - float(rb_sky[-1]))
    cand = (lum > cut) & (rb < rb_cut[:, None]) & (el > -10.0)[:, None]
    lab_, n = ndi.label(cand)
    ids = np.unique(lab_[0][lab_[0] > 0])
    if not len(ids):
        return None
    sky = np.isin(lab_, ids)
    first = np.where(sky.all(axis=0), H - 1, np.argmax(~sky, axis=0))
    sk = el[first]
    k = max(3, int(round(SKY_CEILING_MEDIAN_DEG / 360.0 * W)) | 1)
    sk = ndi.median_filter(sk, size=k, mode="wrap")
    sk = ndi.gaussian_filter1d(sk, max(SKY_CEILING_SMOOTH_DEG / 360.0 * W, 0.5), mode="wrap")
    return sk.astype(np.float64)


class SkyCeiling:
    """1.0.6 (Christian, 22 Nov 2026: "the white fill behind Skinner's crest" - the mesh's top surfaces behind the crest
    stand up to a meter above the line where the frames see sky; seen from the mast they take the sky's white): free-
    space carving from the mast.  Where the panorama shows sky in a direction, nothing solid lies along that ray.

    ``skyline_deg`` per panorama column (:func:`pano_skyline`), ``azimuth0_deg`` the azimuth of column 0's left edge.
    :meth:`limit` gives, for points (n, 3) with heights ``h`` above the pivot, the height each may have:

    * at the crest of its azimuth (the nearest place where the terrain reaches the skyline's ray) and before it,
      the ray plus ``SKY_CEILING_MARGIN_DEG``: the crest that makes the skyline stays;
    * behind the crest (farther by ``SKY_CEILING_BEHIND_M``), ``SKY_CEILING_BEHIND_DEG`` under the ray: what the mast
      did not see stays hidden from it - the ridge's top beyond takes the crest's colors, not the sky's;
    * nothing nearer than ``SKY_CEILING_FROM_M``, nor under a skyline lower than ``SKY_CEILING_MIN_EL_DEG``."""

    def __init__(self, skyline_deg, azimuth0_deg: float, pivot, up, north, east):
        self.sk = np.asarray(skyline_deg, float)
        self.az0 = float(azimuth0_deg)
        self.P, self.u, self.n, self.e = (np.asarray(x, float) for x in (pivot, up, north, east))

    def where(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(horizontal distance r, azimuth from column 0 in deg, the skyline's elevation there in deg) of points."""
        v = np.asarray(X, float) - self.P
        x, y = v @ self.e, v @ self.n
        r = np.hypot(x, y)
        az = (np.degrees(np.arctan2(x, y)) - self.az0) % 360.0
        W = len(self.sk)
        c = az / 360.0 * W - 0.5
        i0 = np.floor(c).astype(np.int64)
        f = c - i0
        return r, az, self.sk[i0 % W] * (1.0 - f) + self.sk[(i0 + 1) % W] * f

    def limit(self, X: np.ndarray, h: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        r, az, el = self.where(X)
        h = np.asarray(h, float)
        use = (r >= SKY_CEILING_FROM_M) & (el >= SKY_CEILING_MIN_EL_DEG)
        e_pt = np.degrees(np.arctan2(h, np.maximum(r, 1e-6))) - el          # the point's elevation over the skyline
        nb = int(round(360.0 / SKY_CEILING_BIN_DEG))
        b = np.minimum((az / 360.0 * nb).astype(np.int64), nb - 1)
        crest = np.full(nb, np.inf)
        touch = use & (e_pt > -0.05)
        np.minimum.at(crest, b[touch], r[touch])
        crest = np.minimum.reduce([np.roll(crest, k) for k in (-2, -1, 0, 1, 2)])    # (a neighbor bin's crest counts)
        behind = r > crest[b] + SKY_CEILING_BEHIND_M
        lim = r * np.tan(np.radians(np.clip(el + np.where(behind, -SKY_CEILING_BEHIND_DEG, SKY_CEILING_MARGIN_DEG), -80.0, 80.0)))
        lim = np.where(use, lim, np.inf)
        over = h > lim
        return lim, {"cells": int(over.sum()), "behind_the_crest": int((over & behind).sum())}


def deep_pits(rc, H: np.ndarray, inside: np.ndarray, A: np.ndarray, B: np.ndarray, P: np.ndarray, u: np.ndarray, e1: np.ndarray,
              e2: np.ndarray, g: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    """1.0.9 (the quality figure's F2 and G: shafts 3 to 20 m deep and a meter or two wide - Enchanted Lake Sol0565 12.9 m
    at 12 m from the mast, Sol0422 10.9 m, Rockytop Sol0474 3 m - where the mesh fell through to its fill or underlay):
    the grid ``H`` (the top surface's height above the pivot; -1e4 off it) with its deep, narrow pits raised to their
    rim.  A pit no wider than a width of ``TOP_DEEP_PITS`` and deeper than its depth (a gray closing at that width) is
    a hole in the mesh, not ground, when the mast sees its floor at under ``TOP_DEEP_PIT_SEEN`` of it: a real hollow
    that deep and narrow would hide its floor, and the mesh's floor there was not measured by the frames - it is the
    fill or a surface beneath.  A pit the mast sees into stays (a real one).  Returns (H, record)."""
    from scipy import ndimage as ndi
    have = H > -5e3
    Hc = np.where(have, H, -1e4).astype(np.float32)
    raised = np.zeros(H.shape, bool)
    rim = np.full(H.shape, -1e4, np.float32)
    for width_m, depth_m in TOP_DEEP_PITS:
        k = max(3, int(round(width_m / g)) | 1)
        di = ndi.grey_dilation(Hc, size=(k, k))
        cl = ndi.grey_erosion(np.where(have, di, 1e4), size=(k, k))          # the closing; the grid's edge left alone
        pit = have & (cl - Hc > depth_m) & (cl < 5e3)
        rim = np.where(pit & ~raised, cl, rim)                   # the narrowest width that finds it: its lowest rim (a
        raised |= pit                                            # wider closing reaches up a rock beside the pit)
    rec: Dict[str, Any] = {"widths_depths_m": [list(x) for x in TOP_DEEP_PITS], "pits": 0, "kept_seen": 0, "m2": 0.0}
    if not raised.any():
        return H, rec
    lab, k = ndi.label(raised, structure=np.ones((3, 3), bool))
    ii = np.flatnonzero(raised.ravel())
    pts = P + A.ravel()[ii][:, None] * e1 + B.ravel()[ii][:, None] * e2 + (Hc.ravel()[ii].astype(float) + 0.03)[:, None] * u
    seen = seen_from(rc, pts, P, tol_rel=3e-3, tol_m=0.02)
    share = np.bincount(lab.ravel()[ii], weights=seen.astype(float), minlength=k + 1) / np.maximum(np.bincount(lab.ravel()[ii], minlength=k + 1), 1)
    keep = share >= TOP_DEEP_PIT_SEEN
    keep[0] = True
    up_ = raised & ~keep[lab]
    out = np.where(up_, rim, Hc).astype(np.float32)
    out[~have] = H[~have]
    dz = (rim - Hc)[up_]
    rec.update(pits=int(k - (keep[1:]).sum()), kept_seen=int(keep[1:].sum()), m2=round(float(up_.sum()) * g * g, 2),
               raised_by_m_max=round(float(dz.max()), 2) if len(dz) else 0.0)
    return out, rec


TOP_SYNTH_SLOPE = False         # 3 Dec 2026 (Christian: "If they aren't in the original mvs mesh, then they are not real
#                                 and should NOT be added by any subsequent processing step"): the sheet's cells that no
#                                 measured surface gave (the mesh's fill) are kept within a cone of slope
#                                 SYNTH_SLOPE about the measured cells - no cliff between a measured crest and the fill
SYNTH_SLOPE = 0.75              # rise over run (37 deg, about the angle of repose of loose sand)
# 3 Dec 2026 (Christian, 08:33: "If they aren't in the original mvs mesh, then they are not real and should NOT be added
# by any subsequent processing step"): the sheet's cells are judged by the MVS points themselves (the block's fused
# cloud, rpp.ibr.station_mesh.load_support), not by which surface of the mesh lies under them.  A cell is SUPPORTED
# when a fused point lies in its column within SUPPORT_TOL of its height (the column grown by SUPPORT_GROW_FRAC of the
# range: the points thin out with range); every other cell - fill, Poisson surface beyond the points, a raised pit -
# is synthetic and kept within the slope cone of the supported cells (slope_limit_synthetic); the carving takes no mesh
# triangle without a fused point near it.  Sol0477: 2,031 of its 2,074 spike-like triangles had no MVS depth behind
# them - walls between a Poisson slab at +5 m (30-37 m out, behind the crest, seen by none of the station's frames)
# and the fill bowl beside it.
SUPPORT_GATE = True
SUPPORT_TOL = (0.05, 0.01)      # a point supports a cell within this of its height (m, + x the range)
SUPPORT_GROW_FRAC = 0.004       # the column a point supports: its cell and the cells within this x the range (>= 1 cell)
SUPPORT_MAX_POINTS = 12_000_000
SUPPORT_READ_CHUNK = 2_000_000   # fused points read at a time (load_support) # the support points kept (every n-th beyond this)


def drop_known(X: np.ndarray, f: Path) -> np.ndarray:
    """1.1.3: ``X`` (float32 (n, 3)) without the points the mesh step dropped (one-place and free-space: the file it
    wrote beside mesh_report.json), matched exactly on their float32 coordinates; X as it is when the file is not
    there."""
    try:
        D = np.load(f).astype(np.float32)
    except (OSError, ValueError):
        return X
    if not len(D) or not len(X):
        return X
    X = np.ascontiguousarray(X, np.float32)
    vt = np.dtype((np.void, 12))
    keep = ~np.isin(X.view(vt).ravel(), np.ascontiguousarray(D).view(vt).ravel())
    log.info("station mesh: %d of %d support points left out (dropped by the mesh step: %s)", int((~keep).sum()), len(X), f.name)
    return X[keep]


def load_support(folder, pivot, up, radius_m: float = RADIUS_M + 1.0) -> Optional[np.ndarray]:
    """The fused MVS points (block frame, float32 (n, 3)) within ``radius_m`` of the mast axis, from the cloud the
    station's mesh was made of (``mesh_report.json``: ``points_file``, a COLMAP fused.ply); None when it is not there."""
    import json as _json
    d = Path(folder)
    for mr in (d / "mesh_report.json", d / "with_rover" / "mesh_report.json"):
        if not mr.is_file():
            continue
        try:
            mrec = _json.loads(mr.read_text(encoding="utf-8"))
            pf = Path(mrec.get("points_file") or "")
        except (ValueError, OSError):
            continue
        if not pf.is_file():
            continue
        try:
            # 3 Dec 2026: the package's one header reader (COLMAP on Windows ends the header lines with \r\n - a
            # test for b"end_header\n" read the whole 970 MB cloud one "line" at a time), then the vertices through a
            # memory map in chunks: about 100 MB at a time, not the whole cloud and its copies
            from ..sfm.dense import _PLY_TYPES, read_ply_header
            with open(pf, "rb") as f:
                hdr = read_ply_header(f, pf)
            props, n, inside = [], 0, False
            for ln in hdr.decode("ascii", "replace").splitlines():
                q = ln.split()
                if q[:2] == ["element", "vertex"]:
                    n, inside = int(q[2]), True
                elif q[:1] == ["element"]:
                    inside = False
                elif inside and q[:1] == ["property"] and len(q) == 3:
                    props.append((q[2], _PLY_TYPES[q[1]]))
            a = np.memmap(pf, dtype=np.dtype(props), mode="r", offset=len(hdr), shape=(n,))
            P, u = np.asarray(pivot, np.float64), _unit(up).astype(np.float64)
            parts = []
            for i0 in range(0, n, SUPPORT_READ_CHUNK):
                b = a[i0:i0 + SUPPORT_READ_CHUNK]
                Xc = np.stack([b["x"], b["y"], b["z"]], 1).astype(np.float64)
                v = Xc - P
                h = np.linalg.norm(v - (v @ u)[:, None] * u, axis=1)
                parts.append(Xc[h <= float(radius_m)].astype(np.float32))
                del b
            del a                                                # (the map's file handle closes with it)
            X = np.concatenate(parts) if parts else np.zeros((0, 3), np.float32)
            X = drop_known(X, mr.parent / str(mrec.get("dropped_points_file") or "")) if mrec.get("dropped_points_file") else X
            if len(X) > SUPPORT_MAX_POINTS:
                X = X[:: len(X) // SUPPORT_MAX_POINTS + 1]
            log.info("station mesh: %d fused MVS points within %.0f m from %s (the sheet's support)", len(X), radius_m, pf.name)
            return X
        except Exception as e:                                  # noqa: BLE001 - no support: the sheet as before
            log.warning("station mesh: the fused points were not read (%s)", e)
    return None


SUPPORT_GROW_BY_HEIGHT = True    # 3 Dec 2026: the support spreads to nearby cells only at heights the supported cells allow
SUPPORT_GROW_SLOPE = 1.0         # ... give or take this slope over the spreading distance


def support_grid(support: np.ndarray, H: np.ndarray, ok: np.ndarray, P, u, e1, e2, R: float, g: float) -> np.ndarray:
    """(n, n) bool: the sheet's cells (heights ``H``, step ``g``, centered on P) with a fused point in their column
    within SUPPORT_TOL of their height, grown by SUPPORT_GROW_FRAC of the range."""
    from scipy import ndimage as ndi
    n = H.shape[0]
    v = np.asarray(support, np.float64) - np.asarray(P, float)
    a, b, hh = v @ e1, v @ e2, v @ u
    ia = np.rint((a + R) / g).astype(np.int64)
    ib = np.rint((b + R) / g).astype(np.int64)
    inb = (ia >= 0) & (ib >= 0) & (ia < n) & (ib < n)
    ia, ib, hh, rr = ia[inb], ib[inb], hh[inb], np.hypot(a[inb], b[inb])
    Hc = H[ib, ia]
    near = np.abs(hh - Hc) <= SUPPORT_TOL[0] + SUPPORT_TOL[1] * rr
    sup = np.zeros(H.shape, bool)
    sup[ib[near], ia[near]] = True
    # grown with the range: rings of the disc, each dilated by its own radius
    ax = -R + g * np.arange(n)
    A, B = np.meshgrid(ax, ax)
    rad = np.hypot(A, B)
    out = sup.copy()
    if SUPPORT_GROW_BY_HEIGHT:
        hi_s = np.where(sup & ok, H, -np.inf)
        lo_s = np.where(sup & ok, H, np.inf)
    for r0, r1 in ((0, 5), (5, 10), (10, 20), (20, 30), (30, R + 1)):
        k = max(1, int(round(SUPPORT_GROW_FRAC * r1 / g)))
        if k > 1:
            band = (rad >= r0) & (rad < r1)
            if SUPPORT_GROW_BY_HEIGHT:
                # 3 Dec 2026: a cell near a supported one counts as supported only at a height between the supported
                # cells around it (give or take the tolerance and SUPPORT_GROW_SLOPE over the distance).  Grown by
                # position alone, the station's fused cloud (75 % of Sol0477's cells supported) handed the support
                # to the tops of walls next to measured ground: 95 m2 of steep faces with no fused points on them
                # stayed, against 4 m2 with the sparser station points
                w = 2 * k + 1
                hi = ndi.maximum_filter(hi_s, size=w, mode="constant", cval=-np.inf)
                lo = ndi.minimum_filter(lo_s, size=w, mode="constant", cval=np.inf)
                slack = SUPPORT_TOL[0] + SUPPORT_TOL[1] * rad + SUPPORT_GROW_SLOPE * k * g
                with np.errstate(invalid="ignore"):
                    grown = (H <= hi + slack) & (H >= lo - slack)
            else:
                grown = ndi.binary_dilation(sup, structure=np.ones((3, 3), bool), iterations=k)
            out |= grown & band
    return out & ok
SYNTH_STEP_M = 0.10             # the cones are worked out on a grid of this step
SYNTH_CUT_TO_FLOOR = True       # 3 Dec 2026: the peaks are cut no lower than the floor (slope_limit_synthetic)
SYNTH_CROSSED_KEEP = True       # 3 Dec 2026: crossed bounds keep the cell's height between them (slope_limit_synthetic)
SYNTH_CONE_EUCLID = True        # 3 Dec 2026: the cones spread a diagonal step at sqrt(2) x the slope (see _cone_step)
_CONE_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
_CONE_DIAG = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]], bool)


def _cone_step(a: np.ndarray, d: float, up: bool) -> np.ndarray:
    """One spreading step of the slope cones on a grid: ``up`` (a floor) max(a, neighbor - cost), else (a ceiling)
    min(a, neighbor + cost), the cost ``d`` to the four side neighbors and sqrt(2) d to the four diagonal ones.

    3 Dec 2026: with one cost for all eight (a 3 x 3 filter) the cone was a square pyramid - a diagonal step cost one
    side step, so along the diagonals the slope was 0.75 x sqrt(2) = 1.06 and a measured cell 8.5 m off on Sol0477
    (H 6.1 m) set a floor of 1.55 m on synthetic holes in measured ground at 0.55 m: single 5 cm cells raised 1 m,
    which the simplification turned into the needles left after the fused-cloud gate (the Euclidean floor there
    was -0.3 m).  The side-and-diagonal costs make an octagon, within 8 % of the Euclidean distance and never under it."""
    from scipy import ndimage as ndi
    if not SYNTH_CONE_EUCLID:
        if up:
            return np.maximum(a, ndi.maximum_filter(a, size=3) - d)
        return np.minimum(a, ndi.minimum_filter(a, size=3) + d)
    dd = np.float32(d * np.sqrt(2.0))
    if up:
        return np.maximum(np.maximum(a, ndi.maximum_filter(a, footprint=_CONE_CROSS) - d),
                          ndi.maximum_filter(a, footprint=_CONE_DIAG) - dd)
    return np.minimum(np.minimum(a, ndi.minimum_filter(a, footprint=_CONE_CROSS) + d),
                      ndi.minimum_filter(a, footprint=_CONE_DIAG) + dd)
SYNTH_CUT_PEAKS = True          # 3 Dec 2026: synthetic peaks cut to the slope from their lower neighbors (see below)
SYNTH_SMOOTH = True             # 4 Dec 2026: the synthetic cells smoothed within their bounds (no cone fans; see below)
SYNTH_SMOOTH_ITERS = 40         # ... 3 x 3 passes (about 0.3 m at the sheet's 5 cm step)


MEMBRANE_FILL = True            # 4 Dec 2026: an unseen pocket behind a rock is pushed down to its ground rim (membrane_fill)
MEMBRANE_M2 = (0.05, 40.0)      # ... pockets of this area (smaller: left to the smoothing; larger: not a pocket)
MEMBRANE_RIM_M = 0.06           # the measured cells this far around a pocket are its rim
MEMBRANE_OPEN_M = 0.06          # pockets joined by channels of unseen cells narrower than twice this are taken apart
MEMBRANE_GROUND_TOL_M = 0.08    # a rim cell at most this far above the plane through the low rim is ground, else rock
MEMBRANE_MIN_GROUND = 0.4       # at least this share of the rim is ground (a cleft between rocks is left as it is)
MEMBRANE_MIN_DROP_M = 0.03      # pockets the membrane lowers by less than this anywhere are left as they are
MEMBRANE_ISLAND_M2 = 0.02       # 4 Dec 2026, evening: cells the pocket encloses (measured islands - the bubble's stray
#                                 fused points - and unseen cells its opening did not give back) up to this area are
#                                 lowered with it ...
MEMBRANE_ISLAND_TALL = 1.0      # ... when the membrane lowers them by more than this x their width (a needle; a small
#                                 rock whose top was seen over the big one, no taller than wide, keeps its height)
MEMBRANE_ISLAND_KEEP_M = 0.15   # ... and an island at most this over the membrane is seen ground: it holds the membrane


def _membrane_solve(comp: np.ndarray, ground: np.ndarray, Hw: np.ndarray):
    """The membrane over the pocket ``comp`` (bool grid): Laplace's equation on its cells, the ``ground`` cells next to
    them holding their heights ``Hw``; cells no ground cell reaches keep their own height (a vanishing pull to it).
    (ci, cj, heights) or None."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    idx = -np.ones(comp.shape, np.int64)
    ci, cj = np.nonzero(comp)
    if not len(ci):
        return None
    idx[ci, cj] = np.arange(len(ci))
    rows, cols, vals = [], [], []
    diag = np.zeros(len(ci))
    rhs = np.zeros(len(ci))
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ni, nj = ci + di, cj + dj
        inb = (ni >= 0) & (ni < comp.shape[0]) & (nj >= 0) & (nj < comp.shape[1])
        ni_, nj_ = np.clip(ni, 0, comp.shape[0] - 1), np.clip(nj, 0, comp.shape[1] - 1)
        unk = inb & comp[ni_, nj_]
        fix = inb & ground[ni_, nj_] & ~comp[ni_, nj_]
        diag += unk + fix
        rows.append(np.flatnonzero(unk))
        cols.append(idx[ni_[unk], nj_[unk]])
        vals.append(-np.ones(int(unk.sum())))
        rhs[fix] += Hw[ni_[fix], nj_[fix]]
    cur0 = Hw[ci, cj].astype(float)
    diag = diag + 1e-6
    rhs = rhs + 1e-6 * cur0
    Msp = coo_matrix((np.concatenate(vals + [diag]), (np.concatenate(rows + [np.arange(len(ci))]),
                                                      np.concatenate(cols + [np.arange(len(ci))]))),
                     shape=(len(ci), len(ci))).tocsc()
    try:
        mem = spsolve(Msp, rhs)
    except Exception:                                   # noqa: BLE001 - the pocket as it is
        return None
    if not np.all(np.isfinite(mem)):
        return None
    return ci, cj, mem


def membrane_fill(H: np.ndarray, synth: np.ndarray, ok: np.ndarray, g: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    """4 Dec 2026 (Christian, on the volume behind Betty's Rock at Rockytop: "I've seen that artifact in many sfm
    models ... Could you push it down so that it is continuous with the regolith on its three sides and on the fourth
    side not interfere with betty's rocks' side?"): the dense mesh closes the volume no camera saw behind a rock with
    a bubble from the rock's crest to the ground; the slope cone of :func:`slope_limit_synthetic` keeps of it a ramp
    at the angle of repose.  Here every enclosed pocket of synthetic cells (``synth``: no fused point; all its
    neighbors cells of the sheet) is lowered to a membrane stretched from its GROUND rim: the measured rim
    cells within MEMBRANE_GROUND_TOL_M above the plane through the low part of the rim.  The rim cells above it (the
    rock) are no support of the membrane - the surface meets them as it comes from the ground, so the sheet drops from
    the rock's last measured cell to the ground behind it, and nothing is laid against the rock's side.  Cells are
    only lowered (an unseen surface lowered hides nothing that was seen); measured cells are not changed, but for the
    small islands of them the pocket encloses (MEMBRANE_ISLAND_M2).

    4 Dec 2026, evening (the remade Sol0474: 719 needle-like triangles, up to 1.08 m tall and under 5 cm across, stood
    in the lowered pocket behind Betty's Rock): the bubble held stray fused points, so a few of its cells were
    measured; the pocket was lowered around them and they stood alone.  Small enclosed islands now go down with the
    pocket when they would stand taller than wide (MEMBRANE_ISLAND_TALL)."""
    from scipy import ndimage as ndi
    rec: Dict[str, Any] = {"pockets": 0, "lowered_pockets": 0, "lowered_cells": 0, "skipped_open": 0, "skipped_rock_rim": 0,
                           "drop_m_max": 0.0, "islands": 0, "islands_lowered": 0, "island_cells_lowered": 0}
    sel = ok & synth
    meas = ok & ~synth
    if not sel.any() or not meas.any():
        return H, rec
    rim_cells = max(1, int(round(MEMBRANE_RIM_M / g)))
    open_cells = max(1, int(round(MEMBRANE_OPEN_M / g)))
    # the pockets one by one: thin channels of unseen cells (cracks, the gaps between fused points) join them to each
    # other and to the unseen far field - Sol0474's sheet has 22 % of its cells without a fused point.  The cores left
    # by an opening are the pockets, each grown back into its own outline; the channels stay as they are
    core = ndi.binary_opening(sel, iterations=open_cells)
    lab, n = ndi.label(core)
    if n == 0:
        return H, rec
    grow = ndi.grey_dilation(lab, size=(2 * open_cells + 1, 2 * open_cells + 1))
    lab = np.where(sel & (lab == 0), grow, lab)
    area = ndi.sum(lab > 0, lab, index=np.arange(1, n + 1)) * g * g
    out = H.astype(np.float32).copy()
    n0, n1 = H.shape
    drops = []
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None or not (MEMBRANE_M2[0] <= area[k - 1] <= MEMBRANE_M2[1]):
            continue
        rec["pockets"] += 1
        r = rim_cells + 1
        a0, a1 = max(sl[0].start - r, 0), min(sl[0].stop + r, n0)
        b0, b1 = max(sl[1].start - r, 0), min(sl[1].stop + r, n1)
        comp = lab[a0:a1, b0:b1] == k
        okw, measw, Hw = ok[a0:a1, b0:b1], meas[a0:a1, b0:b1], out[a0:a1, b0:b1]
        ring1 = ndi.binary_dilation(comp, iterations=1) & ~comp
        touches_edge = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == n0 or sl[1].stop == n1
        if touches_edge or (ring1 & ~okw).any():        # open to where the sheet has nothing: not a pocket
            rec["skipped_open"] += 1
            continue
        isl = np.zeros(comp.shape, np.int32)                # 4 Dec 2026, evening: the small islands the pocket encloses
        n_isl = 0
        if MEMBRANE_ISLAND_M2:
            holes = ndi.binary_fill_holes(comp) & ~comp
            if holes.any():
                hl, hn = ndi.label(holes, structure=np.ones((3, 3), bool))
                if hn:
                    ids = np.arange(1, hn + 1)
                    hs = ndi.sum(holes, hl, index=ids) * g * g
                    allok = ndi.minimum(okw.astype(np.uint8), hl, index=ids) > 0
                    take = ids[(hs <= MEMBRANE_ISLAND_M2) & allok]
                    if len(take):
                        keep_ids = np.zeros(hn + 1, np.int32)
                        keep_ids[take] = np.arange(1, len(take) + 1)
                        isl = keep_ids[hl]
                        n_isl = int(len(take))
        rim = ndi.binary_dilation(comp, iterations=rim_cells) & measw & ~comp
        ii, jj = np.nonzero(rim)
        if len(ii) < 8:
            rec["skipped_open"] += 1
            continue
        h = Hw[ii, jj].astype(float)
        Amat = np.column_stack([ii * g, jj * g, np.ones(len(ii))])
        use = h <= np.median(h)
        for _ in range(4):                              # the plane through the low rim
            if use.sum() < 4:
                break
            coef = np.linalg.lstsq(Amat[use], h[use], rcond=None)[0]
            res = h - Amat @ coef
            lowq = np.percentile(res[use], 25) if use.any() else 0.0
            use2 = (res <= MEMBRANE_GROUND_TOL_M) & (res >= lowq - 4 * MEMBRANE_GROUND_TOL_M)
            if np.array_equal(use2, use):
                break
            use = use2
        ground = np.zeros(comp.shape, bool)
        ground[ii[use], jj[use]] = True
        if n_isl:                                       # an island on the ground is seen ground: it holds the membrane;
            on = isl > 0                                # one standing over it (any cell not ground) goes in the pocket
            raised = np.zeros(n_isl + 1, bool)
            np.logical_or.at(raised, isl[on], ~ground[on])
            raised[0] = False
            ids_new = np.zeros(n_isl + 1, np.int32)
            ids_new[raised] = np.arange(1, int(raised.sum()) + 1)
            isl = ids_new[isl]
            n_isl = int(raised.sum())
            if n_isl:
                comp = comp | (isl > 0)
                ground &= ~(isl > 0)
                rec["islands"] += n_isl
        if use.mean() < MEMBRANE_MIN_GROUND:
            rec["skipped_rock_rim"] += 1
            continue
        # Laplace on the pocket: the ground rim cells next to it hold their measured heights; the rock rim is no neighbor
        if not ground[ndi.binary_dilation(comp, iterations=1)].any():
            rec["skipped_rock_rim"] += 1                # the ground rim does not touch the pocket
            continue
        sol = _membrane_solve(comp, ground, Hw)
        if sol is None:
            continue
        ci, cj, mem = sol
        cur = Hw[ci, cj].astype(float)
        drop = cur - mem
        if n_isl:
            # 4 Dec 2026, evening: an island at most MEMBRANE_ISLAND_KEEP_M over the membrane is seen ground (Sol0477's
            # steep, sparsely seen slope: its measured cells stood 3 - 11 cm over the membrane that the low rim's plane
            # drew under them): it holds the membrane, solved again through it.  One standing higher is lowered when
            # it would stand taller than wide (a needle: the bubble's stray fused points behind Betty's Rock, 0.5 -
            # 1.1 m over the pocket's floor); a wider one keeps its height (a small rock whose top was seen)
            il = isl[ci, cj]
            on = il > 0
            dmax = np.full(n_isl + 1, -np.inf)
            np.maximum.at(dmax, il[on], drop[on])
            near = dmax <= MEMBRANE_ISLAND_KEEP_M
            near[0] = False
            if near.any():
                held = near[isl] & (isl > 0)
                comp = comp & ~held
                ground = ground | held
                rec["islands_held"] = rec.get("islands_held", 0) + int(near.sum())
                sol = _membrane_solve(comp, ground, Hw)
                if sol is None:
                    continue
                ci, cj, mem = sol
                cur = Hw[ci, cj].astype(float)
                drop = cur - mem
                il = isl[ci, cj]
                on = il > 0
                dmax = np.full(n_isl + 1, -np.inf)
                np.maximum.at(dmax, il[on], drop[on])
            cnt = np.bincount(il[on], minlength=n_isl + 1).astype(float)
            width = 2.0 * np.sqrt(cnt * g * g / np.pi)
            tall = (dmax > MEMBRANE_ISLAND_TALL * np.maximum(width, g)) & (cnt > 0)
            tall[0] = False
            drop = np.where(on & ~tall[il], 0.0, drop)
            rec["islands_lowered"] += int(tall.sum())
            rec["island_cells_lowered"] += int((on & tall[il] & (drop > 0)).sum())
        if drop.max() < MEMBRANE_MIN_DROP_M:
            continue
        low = drop > 0
        Hw[ci[low], cj[low]] = mem[low].astype(np.float32)   # (a view into out)
        rec["lowered_pockets"] += 1
        rec["lowered_cells"] += int(low.sum())
        drops.append(float(drop.max()))
    if drops:
        rec["drop_m_max"] = round(max(drops), 3)
        rec["drop_m_median_of_pockets"] = round(float(np.median(drops)), 3)
    return out, rec


def slope_limit_synthetic(H: np.ndarray, synth: np.ndarray, ok: np.ndarray, g: float, slope: float = SYNTH_SLOPE,
                          step_m: float = SYNTH_STEP_M) -> Tuple[np.ndarray, Dict[str, Any]]:
    """3 Dec 2026: the heights ``H`` (grid of step ``g``) of the synthetic cells (``synth``: no measured surface under
    them) kept between floor(x) = max over measured cells m (H_m - slope |x - m|) and ceil(x) = min (H_m + slope
    |x - m|), so a synthetic cell rises or falls from the measured surface at most at ``slope``.  On Sol0477 the
    walls the sheet made (2,031 spike-like triangles with no multi-view MVS depth behind them, median 1.5 m tall)
    stood between measured crests and the fill behind them, lowered up to 5 m under the mast's lines of sight; the
    measured cells are not changed.  Where the two bounds cross (a measured cliff on both sides), the cell keeps its
    height between them (SYNTH_CROSSED_KEEP; before 3 Dec 2026 the floor won)."""
    from scipy import ndimage as ndi
    meas = ok & ~synth
    rec: Dict[str, Any] = {"slope": slope, "synthetic_cells": int((ok & synth).sum()), "measured_cells": int(meas.sum())}
    if not meas.any() or not (ok & synth).any():
        return H, rec
    c = max(1, int(round(step_m / g)))
    n0, n1 = H.shape
    m0, m1 = -(-n0 // c), -(-n1 // c)
    pad = np.full((m0 * c, m1 * c), np.nan, np.float32)
    pad[:n0, :n1] = np.where(meas, H, np.nan)
    blk = pad.reshape(m0, c, m1, c)
    with np.errstate(all="ignore"):
        hi = np.nanmax(blk, axis=(1, 3))
        lo = np.nanmin(blk, axis=(1, 3))
    gc = c * g
    d = np.float32(slope * gc)
    fl = np.where(np.isfinite(hi), hi, -1e9).astype(np.float32)
    ce = np.where(np.isfinite(lo), lo, 1e9).astype(np.float32)
    for it in range(int(2 * max(m0, m1))):
        f2 = _cone_step(fl, d, True)
        c2 = _cone_step(ce, d, False)
        if np.array_equal(f2, fl) and np.array_equal(c2, ce):
            break
        fl, ce = f2, c2
    rec["iterations"] = it + 1
    # back to the fine grid: the coarse cell's bound at every fine cell (the cone is smooth; the block's own max/min
    # make it conservative by at most slope x one coarse cell)
    flf = np.repeat(np.repeat(fl, c, 0), c, 1)[:n0, :n1]
    cef = np.repeat(np.repeat(ce, c, 0), c, 1)[:n0, :n1]
    sel = ok & synth
    if SYNTH_CROSSED_KEEP:
        # 3 Dec 2026: where the bounds cross (measured surfaces nearer each other than the slope allows - a real
        # cliff, or a measured bench above measured ground), the synthetic cell keeps its own height between them
        # (or the nearer bound): the floor alone lifted holes in measured ground toward a crest meters away
        newH = np.minimum(np.maximum(H, np.minimum(flf, cef)), np.maximum(flf, cef))
    else:
        newH = np.minimum(np.maximum(H, flf), np.maximum(cef, flf))
    # 3 Dec 2026: the bounds change the synthetic cells only - the measured ones keep their heights here too, so the
    # peaks' envelope below is worked out from them as measured (it was worked out from them lifted to the floor,
    # which hid every peak the floor had made: the 1.5 m single cells of Sol0477 were never cut)
    newH = np.where(sel, newH, H).astype(np.float32)
    # 3 Dec 2026: and no wall between two synthetic cells either (Sol0477: a Poisson slab at +5 m beside the fill
    # bowl at 0, neither with a fused point) - the synthetic cells are cut down to the lower envelope of every cell,
    # min over c (H_c + slope |x - c|): a peak of synthetic surface comes down to the slope from its lower neighbors;
    # a valley stays (it hides nothing that was seen)
    if SYNTH_CUT_PEAKS:
        hv = np.where(ok, newH, np.nan).astype(np.float32)
        padv = np.full((m0 * c, m1 * c), np.nan, np.float32)
        padv[:n0, :n1] = hv
        with np.errstate(all="ignore"):
            env = np.nanmin(padv.reshape(m0, c, m1, c), axis=(1, 3))
        env = np.where(np.isfinite(env), env, 1e9).astype(np.float32)
        for it2 in range(int(2 * max(m0, m1))):
            e2 = _cone_step(env, d, False)
            if np.array_equal(e2, env):
                break
            env = e2
        envf = np.repeat(np.repeat(env, c, 0), c, 1)[:n0, :n1] + np.float32(slope * gc)   # (a coarse cell's spread)
        if SYNTH_CUT_TO_FLOOR:
            # 3 Dec 2026: and no lower than the floor - a hole in the measured crest's support is cut no deeper than
            # the slope from the measured cells beside it allows (cut from the ground below the crest, 419 holes of
            # Sol0477's sheet went more than 0.5 m under their neighbors)
            envf = np.maximum(envf, flf)
        cut = sel & (newH > envf)
        rec["peaks_cut_cells"] = int(cut.sum())
        newH = np.where(cut, envf, newH)
    if SYNTH_SMOOTH and sel.any():
        # 4 Dec 2026 (Christian: "fix the fans of triangles"): the cone bounds are ruled surfaces (every line through a
        # measured crest's apex), worked out on SYNTH_STEP_M blocks - the simplification represents such a cone
        # exactly by a fan of slivers from its apex (Sol0474: 61 triangles at one rock top, median aspect 13), seen
        # as radial fans behind the rocks from any other eye.  The synthetic cells are smoothed (the measured ones held
        # as the boundary) and kept within the bounds: a rounded skirt the simplification meshes with ordinary triangles
        lo_b = np.minimum(flf, cef) if SYNTH_CROSSED_KEEP else flf
        hi_b = envf if SYNTH_CUT_PEAKS else np.maximum(cef, flf)
        lo_b = np.minimum(lo_b, hi_b)
        Hs = newH.astype(np.float32).copy()
        valid = ok.astype(np.float32)
        for _ in range(SYNTH_SMOOTH_ITERS):
            num = ndi.uniform_filter(np.where(ok, Hs, 0.0).astype(np.float32), size=3, mode="nearest")
            den = ndi.uniform_filter(valid, size=3, mode="nearest")
            avg = np.where(den > 0, num / np.maximum(den, 1e-6), Hs)
            Hs = np.where(sel, np.clip(avg, lo_b, hi_b), Hs).astype(np.float32)
        rec["smoothed"] = {"iterations": SYNTH_SMOOTH_ITERS, "changed_m_p95": round(float(np.percentile(np.abs(Hs - newH)[sel], 95)), 3)}
        newH = Hs
    dh = (newH - H)[sel]
    rec["raised_cells"] = int((dh > 1e-3).sum())
    rec["lowered_cells"] = int((dh < -1e-3).sum())
    rec["changed_by_m_max"] = round(float(np.abs(dh).max()), 3) if len(dh) else 0.0
    rec["changed_by_m_p95"] = round(float(np.percentile(np.abs(dh), 95)), 3) if len(dh) else 0.0
    H = np.where(sel, newH, H).astype(np.float32)
    return H, rec


def top_sheet(V: np.ndarray, F: np.ndarray, pivot, up, radius_m: float, target: int, fill: Optional[np.ndarray] = None,
              step_m: Optional[float] = None, ceiling=None, max_triangles: Optional[int] = None,
              support: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """1.0.5 (Christian, 21 and 22 Nov 2026, Van Zyl: "the same rocks in van zyl have holes"; "Van zyl looks a lot
    better. There are still some holes though"): the viewer's terrain as ONE sheet - the top surface of the mesh
    (V, F), sampled straight down on a grid of ``step_m`` and simplified to ``target`` triangles.

    The station's mesh is several surfaces that are not sewn: the height field near the rover, the Poisson patches on
    its steep faces, the zones beyond, the fill and its underlay.  Simplified as they were (2.5 million triangles to
    500,000) their rims, cracks and overlaps became the arcs, flaps and see-through holes at Van Zyl's rocks, and the
    triangles came out one size (10 cm) from the wheels to 20 m.  A sheet with one height per place has no rims inside
    it and no second sheet to show through; what it gives up is the underside of an overhang.

    * a grid cell takes the highest surface under it; a narrow pit (a crack fell through to the sheet beneath) is
      raised to its rim (``TOP_PIT_WIDTH_M``, ``TOP_PIT_DEPTH_M``);
    * each cell is cut along the diagonal of the smaller height step, so a rock's edge stays straight;
    * the triangles are simplified in a space scaled by the range (:func:`_range_warp`): small near the rover, larger
      far off, where the texture is coarser too.

    ``fill``: True for the triangles of the fill (reported only).  Returns (V, F, record)."""
    import open3d as o3d
    from scipy import ndimage as ndi
    P, u = np.asarray(pivot, float), _unit(up)
    e1 = _unit(np.cross(u, [1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.cross(u, [0.0, 1.0, 0.0]))
    e2 = np.cross(u, e1)
    R, g = float(radius_m), float(TOP_STEP_M if step_m is None else step_m)
    n = int(2 * R / g) + 1
    ax = -R + g * np.arange(n)
    A, B = np.meshgrid(ax, ax)
    inside = np.hypot(A, B) <= R
    hv = (np.asarray(V, float) - P) @ u
    top = float(hv.max()) + 5.0
    o = P + A[inside][:, None] * e1 + B[inside][:, None] * e2 + top * u
    rc = _raycaster(V, F)
    t = np.empty(len(o))
    pid = np.empty(len(o), np.int64)
    for i in range(0, len(o), 2_000_000):
        t[i:i + 2_000_000], pid[i:i + 2_000_000] = _cast(rc, o[i:i + 2_000_000], np.broadcast_to(-u, o[i:i + 2_000_000].shape))
    hit = np.isfinite(t)
    h = np.where(hit, top - t, -1e4)
    rec: Dict[str, Any] = {"step_m": g, "cells": int(inside.sum()), "no_surface": int((~hit).sum())}
    if fill is not None and len(fill) == len(F):
        rec["on_fill"] = int(fill[pid[hit]].sum())
    if TOP_FLOATERS:
        try:
            h, rec["floaters"] = under_floaters(rc, o - top * u, h, hit, inside, P, u, g)
        except Exception as e:                                  # noqa: BLE001 - the top surface as it is
            log.warning("station mesh: the floaters' check failed (%s) - the top surface as it is", e)
    H = np.full(A.shape, -1e4, np.float32)
    H[inside] = h
    synth = np.zeros(A.shape, bool)                              # 3 Dec 2026: the cells whose height no measured
    if fill is not None and len(fill) == len(F):                 # surface gave (the mesh's fill under them)
        sf = np.zeros(len(o), bool)
        sf[hit] = fill[pid[hit]]
        synth[inside] = sf
    H_before_pits = H.copy()
    if TOP_DEEP_PITS:
        try:
            H, rec["deep_pits"] = deep_pits(rc, H, inside, A, B, P, u, e1, e2, g)
        except Exception as e:                                  # noqa: BLE001 - the pits as they are
            log.warning("station mesh: the deep pits were not raised (%s)", e)
    k = max(3, int(round(TOP_PIT_WIDTH_M / g)) | 1)
    Hc = ndi.grey_closing(H, size=(k, k))
    pit = (Hc - H > TOP_PIT_DEPTH_M) & (H > -5e3)
    if TOP_PIT_SEEN_KEEP and pit.any():                         # 1.0.8: a pit whose floor the mast sees is a real
        try:                                                    # hollow, not a crack - it stays
            pf = np.flatnonzero(pit.ravel())
            pts = P + A.ravel()[pf][:, None] * e1 + B.ravel()[pf][:, None] * e2 + H.ravel()[pf].astype(float)[:, None] * u
            seen = seen_from(rc, pts, P, tol_rel=3e-3, tol_m=0.01)
            pit.ravel()[pf[seen]] = False
            rec["pits_seen_kept"] = int(seen.sum())
        except Exception as e:                                  # noqa: BLE001 - every pit raised, as in 1.0.5
            log.warning("station mesh: the pits' visibility check failed (%s)", e)
    H = np.where(pit, Hc, H)
    rec["pits_raised"] = int(pit.sum())
    del H_before_pits                                            # (a raised pit is a crack closed to its rim - no
    #                                                              wall; tried as synthetic: its ceiling opened the
    #                                                              cracks again and the carving put in 347k triangles)
    if SUPPORT_GATE and support is not None and len(support):    # 3 Dec 2026: synthetic = no fused MVS point there
        try:
            okc = inside & (H > -5e3)
            supc = support_grid(support, H, okc, P, u, e1, e2, R, g)
            synth = okc & ~supc
            rec["mvs_support"] = {"points": int(len(support)), "cells": int(okc.sum()), "supported": int(supc.sum()),
                                  "tol": list(SUPPORT_TOL), "grow_frac": SUPPORT_GROW_FRAC}
            H, rec["synthetic_slope"] = slope_limit_synthetic(H, synth, okc, g)
            if MEMBRANE_FILL:                                   # 4 Dec 2026: the pockets behind rocks down to the ground
                try:
                    H, rec["membrane_fill"] = membrane_fill(H, synth, okc, g)
                except Exception as e:                          # noqa: BLE001 - the pockets as the slope limit left them
                    log.warning("station mesh: the pockets behind rocks were not lowered (%s: %s)", type(e).__name__, e)
        except Exception as e:                                  # noqa: BLE001 - the sheet as it is
            log.warning("station mesh: the MVS support gate failed (%s) - the sheet as it is", e)
    elif TOP_SYNTH_SLOPE:                                        # 3 Dec 2026: no wall the measured surface lacks
        try:
            H, rec["synthetic_slope"] = slope_limit_synthetic(H, synth, inside & (H > -5e3), g)
        except Exception as e:                                  # noqa: BLE001 - the sheet as it is
            log.warning("station mesh: the synthetic cells' slope was not limited (%s)", e)
    if ceiling is not None:                                     # 1.0.6: under the mast's skyline (SkyCeiling)
        try:
            ok_ = inside & (H > -5e3)
            top_h = np.full(A.shape, np.inf)
            top_h[ok_], info = ceiling.limit(P + A[ok_][:, None] * e1 + B[ok_][:, None] * e2, H[ok_])
            over = ok_ & (H > top_h)
            dh = (H - top_h)[over]
            H = np.where(over, top_h, H).astype(np.float32)
            rec["sky_ceiling"] = {"cells": int(over.sum()), "m2": round(float(over.sum()) * g * g, 2),
                                  "behind_the_crest_m2": round(info["behind_the_crest"] * g * g, 2),
                                  "lowered_by_m_median": round(float(np.median(dh)), 3) if len(dh) else 0.0,
                                  "lowered_by_m_max": round(float(dh.max()), 3) if len(dh) else 0.0,
                                  "margin_deg": SKY_CEILING_MARGIN_DEG, "behind_deg": SKY_CEILING_BEHIND_DEG,
                                  "from_m": SKY_CEILING_FROM_M}
        except Exception as e:                                  # noqa: BLE001 - the sheet as it is
            log.warning("station mesh: the sky ceiling was not applied (%s)", e)
    ok = inside & (H > -5e3)
    idx = np.full(A.shape, -1, np.int64)
    idx[ok] = np.arange(int(ok.sum()))
    Vn = P + A[ok][:, None] * e1 + B[ok][:, None] * e2 + H[ok].astype(float)[:, None] * u
    a_, b_, c_, d_ = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    q = (a_ >= 0) & (b_ >= 0) & (c_ >= 0) & (d_ >= 0)
    dg = np.abs(H[:-1, :-1] - H[1:, 1:]) <= np.abs(H[:-1, 1:] - H[1:, :-1])
    q1, q2 = q & dg, q & ~dg
    Fn = np.concatenate([np.stack([a_[q1], d_[q1], c_[q1]], 1), np.stack([a_[q1], b_[q1], d_[q1]], 1),
                         np.stack([a_[q2], b_[q2], c_[q2]], 1), np.stack([b_[q2], d_[q2], c_[q2]], 1)])
    if float(np.cross(e1, e2) @ u) < 0:                         # the winding's normals up
        Fn = Fn[:, ::-1]
    rec["grid_triangles"] = int(len(Fn))
    # the rocks by the rover (Christian, 22 Nov 2026: "Make sure not to simply the rocks in front of the rover too
    # much"): the grid's own heights where the ground is rough within TOP_ROCKS_TO_M - the simplified sheet is held to
    # them, with more triangles when it strays
    rough = (ndi.maximum_filter(np.where(ok, H, -1e4), size=max(3, int(round(0.25 / g)) | 1))
             - ndi.minimum_filter(np.where(ok, H, 1e4), size=max(3, int(round(0.25 / g)) | 1))) > TOP_ROCK_RELIEF_M
    rock = ok & rough & (np.hypot(A, B) <= TOP_ROCKS_TO_M)
    rk = np.flatnonzero(rock.ravel())
    if len(rk) > 60000:
        rk = rk[:: len(rk) // 60000 + 1]
    Vg, Fg, goal = Vn, Fn, int(target)
    for attempt in range(3):
        Vn, Fn, rec["passes"] = simplify_in_steps(Vg, Fg, goal, P, u)
        if not len(rk):
            break
        pts2 = P + A.ravel()[rk][:, None] * e1 + B.ravel()[rk][:, None] * e2 + H.ravel()[rk].astype(float)[:, None] * u
        err = _raycaster(Vn, Fn).compute_distance(o3d.core.Tensor(np.ascontiguousarray(pts2, np.float32))).numpy().astype(float)
        err = err[np.isfinite(err)]                             # (the distance to the sheet: a wall moved sideways by a
        #                                                         centimeter is a centimeter off, not its height)
        if not len(err):
            break
        rec["near_rocks"] = {"within_m": TOP_ROCKS_TO_M, "places": int(len(err)), "p95_mm": round(1000 * float(np.percentile(err, 95)), 2),
                             "p99_mm": round(1000 * float(np.percentile(err, 99)), 2), "max_mm": round(1000 * float(err.max()), 1),
                             "limit_p95_mm": TOP_ROCK_P95_MM, "triangles": int(len(Fn))}
        if rec["near_rocks"]["p95_mm"] <= TOP_ROCK_P95_MM or attempt == 2 or len(Fg) <= goal:
            break
        goal = int(goal * TOP_ROCK_MORE)
        log.info("station mesh: the rocks by the rover are %.1f mm off at 95 %% of places (limit %.1f) - simplified again to %d triangles",
                 rec["near_rocks"]["p95_mm"], TOP_ROCK_P95_MM, goal)
    Hlim = np.where(ok, H, -1e4).astype(np.float32)
    Hlim = ndi.maximum_filter(Hlim, size=3)                      # (a rock's rim between two grid places)

    def cleaned(X):                                              # the cleaned sheet's height at points (n, 3)
        v = np.asarray(X, float) - P
        ia = np.clip(np.rint((v @ e1 + R) / g).astype(np.int64), 0, n - 1)
        ib = np.clip(np.rint((v @ e2 + R) / g).astype(np.int64), 0, n - 1)
        return Hlim[ib, ia].astype(float), v @ u

    cap = TERRAIN_MAX_TRIANGLES if max_triangles is None else int(max_triangles)
    Vs, Fs = Vn, np.asarray(Fn, np.int64)                        # the simplified sheet before the carving
    budget = []
    for rnd in range(TERRAIN_BUDGET_ROUNDS + 1):
        Vn, Fn = Vs, Fs
        if TOP_CARVE_SEEN:
            try:
                Vn, Fn, rec["seen_concave"] = carve_seen(Vs, Fs, V, F, P, u, R, fill=fill, cleaned=cleaned, support=support)
            except Exception as e:                              # noqa: BLE001 - the one sheet as it is
                log.warning("station mesh: the sheet was not carved where the mast saw past it (%s)", e)
        added = int(len(Fn)) - int(len(Fs))
        budget.append({"sheet": int(len(Fs)), "after_carving": int(len(Fn)), "added": added})
        if len(Fn) <= cap or rnd == TERRAIN_BUDGET_ROUNDS:
            break
        # the sheet takes what is over: simplified again from itself (one more "reduce, repair" pass, as
        # simplify_in_steps does), so the carving's mesh triangles - the seen undersides - are kept whole
        goal2 = int(len(Fs) - (len(Fn) - cap) * 1.03 - 1000)
        if goal2 < 0.5 * len(Fs):
            budget[-1]["stopped"] = "the sheet would lose more than half its triangles"
            break
        Vs, Fs, more = simplify_in_steps(Vs, Fs, goal2, P, u)
        Fs = np.asarray(Fs, np.int64)
        rec["passes"] = list(rec.get("passes") or []) + [dict(p, budget=True) for p in more]
        log.info("station mesh: the terrain holds %d triangles with the carving (over its %d) - the sheet simplified to %d",
                 len(Fn), cap, len(Fs))
    rec["budget"] = {"cap": int(cap), "rounds": budget}
    if len(rk) and budget and len(budget) > 1:                   # the rocks by the rover on the final sheet
        try:
            pts2 = P + A.ravel()[rk][:, None] * e1 + B.ravel()[rk][:, None] * e2 + H.ravel()[rk].astype(float)[:, None] * u
            err = _raycaster(Vs, Fs).compute_distance(o3d.core.Tensor(np.ascontiguousarray(pts2, np.float32))).numpy().astype(float)
            err = err[np.isfinite(err)]
            if len(err):
                rec["near_rocks_final"] = {"p95_mm": round(1000 * float(np.percentile(err, 95)), 2),
                                           "p99_mm": round(1000 * float(np.percentile(err, 99)), 2),
                                           "max_mm": round(1000 * float(err.max()), 1), "triangles": int(len(Fs))}
        except Exception:                                       # noqa: BLE001 - reported only
            pass
    if len(Fn) > cap:
        log.warning("station mesh: the terrain holds %d triangles, over its %d (budget rounds %s)", len(Fn), cap, budget)
    rec.update(triangles=int(len(Fn)), near_m=TOP_NEAR_M, range_power=TOP_RANGE_POWER)
    return Vn, np.asarray(Fn, np.int64), rec


TOP_DEEP_PITS = ((0.3, 0.45), (0.6, 0.9), (1.2, 1.8), (2.4, 3.6))   # 1.0.9: a pit no wider than (m) and deeper than (m) ...
TOP_DEEP_PIT_SEEN = 0.5         # ... whose floor the mast sees at under this share of it is a hole in the mesh: raised to its rim
TOP_CARVE_ABOVE = (0.05, 0.003)  # 1.0.9: the carving puts in no mesh triangle higher than the cleaned sheet by this (m, + x range)
TOP_PIT_SEEN_KEEP = False       # (tried in 1.0.8: a pit whose floor the mast sees kept - it reopened the 10 cm crack of the
#                                 Van Zyl test, whose floor the mast sees too; narrow pits stay raised as in 1.0.5)
TOP_CARVE_SEEN = True           # 1.0.8: the sheet is carved where the mesh is seen past it (see carve_seen)
CARVE_STEP_DEG = 0.1            # the rays, this far apart
CARVE_EL_DEG = (15.0, -88.0)    # ... from this elevation down to this
CARVE_TOL = (0.02, 0.004)       # the sheet blocks a ray when it is nearer than the mesh by this (m, x the range) or more
CARVE_MIN_M2 = 0.002            # a piece of blocked rays smaller than this (at the mesh's range) is noise
CARVE_OPEN_PX = (3, 5)          # ... after an opening of this many rays (from the pivot, from the other eyes): a crack
#                                 between two of the mesh's surfaces is a slit, and an opening takes it
CARVE_EYES = ((0.0, 0.0, 0.0),
              (1.5, 0.0, 0.0), (1.06, 1.06, 0.0), (0.0, 1.5, 0.0), (-1.06, 1.06, 0.0),
              (-1.5, 0.0, 0.0), (-1.06, -1.06, 0.0), (0.0, -1.5, 0.0), (1.06, -1.06, 0.0),
              (0.7, 0.7, -1.0), (-0.7, 0.7, -1.0), (-0.7, -0.7, -1.0), (0.7, -0.7, -1.0))
#                                 the eyes (m east-ish, north-ish, up from the pivot) the mesh is looked at from: the
#                                 viewer's volume - 2 m to the side, 1 m down, the mast's own height at most
CARVE_CHECK_EYES = CARVE_EYES + tuple((round(2.0 * np.cos(np.radians(a)), 3), round(2.0 * np.sin(np.radians(a)), 3), 0.1)
                                      for a in range(0, 360, 45)) + tuple((round(1.4 * np.cos(np.radians(a)), 3),
                                      round(1.4 * np.sin(np.radians(a)), 3), -0.5) for a in range(45, 360, 90))
#                                 the carving is checked from these too: 2 m to the side at 10 cm up, and lower
CARVE_ROUNDS = 2
CARVE_WALL_COS = 0.5           # a sheet triangle is a wall when its normal is this close to level (60 deg from up)
CARVE_GROW = 2                  # the mesh's triangles taken: those the rays reach, and this many rings of neighbors
CARVE_MAX_TRIANGLES = 400_000
CARVE_MAX_EDGE = (0.15, 0.01)   # a mesh triangle put in is at most this long (m, + x its range)
# 4 Dec 2026, z73: the sliver switch (CARVE_MAX_ASPECT 8 in z71) is off again.  Sol0477 rebuilt (15 m, same inputs,
# counts: fans / wall triangles hanging by one edge / open edges): before z71 53 / 437 / 17,749; z71 2 / 2,059 /
# 40,671 - the fans went, but with every sliver left out the carved patches came in ragged; with the fans left out
# (CARVE_FAN), each piece carved whole or not at all (CARVE_PIECE_MISSING) and no sliver rule 1 / 403 / 15,410
# (1 / 411 / 15,473 without the corner rule below, which therefore stays).
CARVE_VERTEX_SUPPORT = True     # a mesh triangle put in has a fused point near each corner (not only its centroid)
CARVE_MAX_ASPECT = None         # ... and is no sliver - longest edge over its height at most this (None: any)
CARVE_PIECE_MISSING = 0.03      # 1.1.1: a carved piece's rays reach allowed mesh triangles but for this share, else it is not carved
CARVE_FAN = (12, 4.0, 0.5)      # 1.1.1: ... nor part of a fan: (triangles at a vertex, their aspect, the share over it); None: off
CARVE_BACK_REACH = (1.5, 0.5)   # 26 Nov: a mesh triangle closes a hole only within this of the old sheet (x its range, + m)
CARVE_BACK_PUSH_M = 0.02        # 26 Nov: ... and moved back to this far behind the mesh seen from the pivot (None: not moved)
CARVE_BACK_RINGS = 4            # 26 Nov: a wall triangle put back brings this many rings of the wall around it
CARVE_SLIVER_RINGS = 6          # 1.0.8: the sheet's walls this many rings around what was carved ...
CARVE_SLIVER_OFF = (0.03, 0.004)  # ... and this far off the mesh (m, + x the range) are slivers, taken out too


def _eye_rays(P, u, e1, e2):
    st = float(CARVE_STEP_DEG)
    el = np.radians(np.arange(CARVE_EL_DEG[0], CARVE_EL_DEG[1], -st))
    az = np.radians(np.arange(0.0, 360.0, st))
    EL, AZ = np.meshgrid(el, az, indexing="ij")
    D = (np.cos(EL)[..., None] * (np.cos(AZ)[..., None] * e1 + np.sin(AZ)[..., None] * e2) + np.sin(EL)[..., None] * u).reshape(-1, 3)
    return D, EL.shape, np.cos(EL.ravel()), np.radians(st) ** 2 * np.cos(EL.ravel())


_CARVE_DEBUG: Dict[str, Any] = {}      # the last carving's masks, for the tests and for looking


def carve_seen(Vs: np.ndarray, Fs: np.ndarray, V: np.ndarray, F: np.ndarray, pivot, up, radius_m: float,
               fill: Optional[np.ndarray] = None, cleaned=None, support: Optional[np.ndarray] = None
               ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """1.0.8 (Christian, 25 Nov 2026: "It looks like overhanging rock surfaces are filled in ... We definitely want
    to keep real overhangs"; "the top should not be sampled straight down.  Still fill holes, but let rocks be
    concave.  It should be one sheet for the most part, but make sure the holes we saw at Van Zyl are still fixed"):
    the one sheet (Vs, Fs) made to agree with the mesh (V, F) wherever the mesh is SEEN past it.

    Sampled straight down, the sheet holds one height per place, so a rock's face that leans out over its foot, the
    hollow under a ledge, a scoop in a rock's side become a wall from the rim straight down.  From the pivot and from
    eyes over the viewer's volume (``CARVE_EYES``), a ray that reaches the mesh's surface farther than the sheet (by
    ``CARVE_TOL``) shows the sheet's wall is not there: the sheet's triangles that block such rays are taken out and the
    mesh's own triangles the rays reach (with ``CARVE_GROW`` rings of neighbors) put in.  A crack between two of the
    mesh's surfaces - the Van Zyl holes - is a slit; the opening (``CARVE_OPEN_PX``) and the least area
    (``CARVE_MIN_M2``) leave it filled.  Last, from the eyes ``CARVE_CHECK_EYES``, a ray that met the old sheet and
    meets nothing now gets the old sheet's triangle back: the carving makes no hole.

    1.0.9: ``cleaned(X) -> (height limit, height)`` (above the pivot along ``up``) - the sheet's heights after its
    floaters, posts, pits and sky ceiling were dealt with.  No mesh triangle higher than that by ``TOP_CARVE_ABOVE``
    comes in: the carving opens what is under the top surface (an overhang, a hollow) and never puts back what the
    cleaning took away (Sol0565: the posts 1.3 - 1.7 m tall 4 - 7 m from the rover were a floater's mesh, lowered by
    :func:`under_floaters` and put back by the no-hole pass).  Returns (V, F, record)."""
    import cv2
    P, u = np.asarray(pivot, float), _unit(up)
    e1 = _unit(np.cross(u, [1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.cross(u, [0.0, 1.0, 0.0]))
    e2 = np.cross(u, e1)
    D, shp, cosel, dO = _eye_rays(P, u, e1, e2)
    Vs, Fs = np.asarray(Vs, float), np.asarray(Fs, np.int64)
    rcm = _raycaster(V, F)

    def eye_at(e):
        return P + e[0] * e1 + e[1] * e2 + e[2] * u
    mesh_hits = {}
    for e in CARVE_EYES:
        mesh_hits[e] = _cast(rcm, eye_at(e), D)
    del rcm
    keepS = np.ones(len(Fs), bool)
    add_all = np.zeros(len(F), bool)
    # the mesh's triangles that may come in: not the fill or its underlay, inside the radius, and not long ones (an
    # underlay's triangles are a meter across; the measured surface's a centimeter or so)
    cen = V[F].mean(axis=1) - P
    rng_c = np.linalg.norm(cen, axis=1)
    hor = np.linalg.norm(cen - np.outer(cen @ u, u), axis=1)
    edge = np.max(np.linalg.norm(V[F] - np.roll(V[F], 1, axis=1), axis=2), axis=1)
    allowed = (hor < float(radius_m)) & (edge <= CARVE_MAX_EDGE[0] + CARVE_MAX_EDGE[1] * rng_c)
    n_sliver = n_fan = 0
    if CARVE_MAX_ASPECT or CARVE_FAN:                   # 4 Dec 2026 (Christian: "fix the fans of triangles"): Sol0474's 82
        A2 = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)   # fans were the
        aspect = edge * edge / np.maximum(A2, 1e-12)    # mesh's own (their rings 100 % from mesh.ply), put in by the
        if CARVE_MAX_ASPECT:                            # carving.  Longest edge over its height, as the fans measure it
            sliver = aspect > CARVE_MAX_ASPECT
            n_sliver = int((allowed & sliver).sum())
            allowed &= ~sliver
        if CARVE_FAN:                                   # the fans whole: a vertex of CARVE_FAN[0] or more
            val = np.bincount(F.ravel(), minlength=len(V))                 # triangles, CARVE_FAN[2] of them over
            thin = np.bincount(F[aspect > CARVE_FAN[1]].ravel(), minlength=len(V))   # aspect CARVE_FAN[1] (mesh.ply of
            apex = (val >= CARVE_FAN[0]) & (thin >= CARVE_FAN[2] * np.maximum(val, 1))   # Sol0474: 46 of the 82 fans'
            in_fan = apex[F].any(axis=1)                # apexes were its own vertices, at the same valence - median 15)
            n_fan = int((allowed & in_fan).sum())
            allowed &= ~in_fan
            del val, thin, apex, in_fan
        del A2, aspect
    if fill is not None and len(fill) == len(F):
        allowed &= ~np.asarray(fill, bool)
    unsupported = 0
    if SUPPORT_GATE and support is not None and len(support) and allowed.any():   # 3 Dec 2026: only mesh triangles
        try:                                                                         # with a fused point near them
            from scipy.spatial import cKDTree
            idx_a = np.flatnonzero(allowed)
            tree = cKDTree(np.asarray(support, np.float32))
            dd, _ = tree.query((cen[idx_a] + P).astype(np.float32), k=1, distance_upper_bound=0.5)
            tol_a = SUPPORT_TOL[0] + SUPPORT_TOL[1] * rng_c[idx_a]
            bad = ~(dd <= tol_a)
            if CARVE_VERTEX_SUPPORT:                     # 1.1.1 (4 Dec 2026, Sol0474's workspace rock: needles hanging
                vids = np.unique(F[idx_a].ravel())       # from every ledge after the carving): each corner too - a
                dv, _ = tree.query(V[vids].astype(np.float32), k=1, distance_upper_bound=0.5)   # needle's far tip has
                dmap = np.full(len(V), np.inf)           # no fused point near it, its centroid may
                dmap[vids] = dv
                bad |= ~(dmap[F[idx_a]].max(axis=1) <= tol_a)
            allowed[idx_a[bad]] = False
            unsupported = int(bad.sum())
        except Exception as e:                                  # noqa: BLE001 - the carving as before
            log.warning("station mesh: the carving's MVS support check failed (%s)", e)
    above_cleaned = 0
    if cleaned is not None:
        lim, hh = cleaned(cen + P)
        over = hh > lim + TOP_CARVE_ABOVE[0] + TOP_CARVE_ABOVE[1] * rng_c
        above_cleaned = int((allowed & over).sum())
        allowed &= ~over
    del cen, rng_c, hor, edge

    def combined():
        Fp = F[add_all]
        vids, inv = np.unique(Fp, return_inverse=True)
        sel = np.flatnonzero(keepS)
        return (np.vstack([Vs, V[vids]]), np.vstack([Fs[sel], inv.reshape(-1, 3) + len(Vs)]), sel)
    rec: Dict[str, Any] = {"step_deg": CARVE_STEP_DEG, "tol": list(CARVE_TOL), "min_m2": CARVE_MIN_M2, "eyes": len(CARVE_EYES), "rounds": [],
                           "mesh_triangles_above_the_cleaned_sheet": above_cleaned,
                           "mesh_triangles_without_mvs_support": unsupported, "mesh_slivers_left_out": n_sliver,
                           "mesh_fan_triangles_left_out": n_fan}
    for _r in range(CARVE_ROUNDS):
        Vc, Fc, sel = combined()
        rcs = _raycaster(Vc, Fc)
        steep = np.abs(triangle_normals(Vc, Fc)[0] @ u) < CARVE_WALL_COS     # only the sheet's WALLS are carved: a
        #                                                                        gently sloping triangle off the mesh is
        #                                                                        the simplification's error, not a fill
        out_r, in_r, pieces, m2, skipped = 0, 0, 0, 0.0, 0
        for k, e in enumerate(CARVE_EYES):
            tm, im = mesh_hits[e]
            ts, isv = _cast(rcs, eye_at(e), D)
            hd = tm * cosel
            valid = np.isfinite(tm) & (hd < float(radius_m) - 0.5)
            tol = np.maximum(CARVE_TOL[0], CARVE_TOL[1] * np.where(np.isfinite(tm), tm, 0.0))
            isheet = (isv >= 0) & (isv < len(sel))
            conf = valid & np.isfinite(ts) & (ts < tm - tol) & isheet                          # a SHEET triangle blocks ...
            conf[conf] = steep[isv[conf]]                                                      # ... and it is a wall
            ko = CARVE_OPEN_PX[0] if k == 0 else CARVE_OPEN_PX[1]
            Cm = cv2.morphologyEx(conf.reshape(shp).astype(np.uint8), cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8))
            n, lab = cv2.connectedComponents(Cm, connectivity=8)
            if n <= 1:
                continue
            area = np.bincount(lab.ravel(), weights=np.where(lab.ravel() > 0, np.nan_to_num(tm, posinf=0.0) ** 2 * dO, 0.0), minlength=n)
            keep = np.zeros(n, bool)
            keep[1:] = area[1:] >= CARVE_MIN_M2
            if CARVE_PIECE_MISSING is not None:
                # 1.1.1 (4 Dec 2026, Sol0477 rebuilt here): a piece is carved whole or not at all.  Where the mesh
                # triangles its rays reach are in part not allowed (no fused point, a sliver, a fan), the wall went and
                # only part of the mesh came in; the no-hole pass then put single wall triangles back - the needles
                # hanging from every ledge.  Such a piece keeps the sheet's wall
                lr = lab.ravel()
                hit = np.isfinite(tm) & (im >= 0) & (lr > 0)
                tot = np.bincount(lr[hit], minlength=n).astype(float)
                good = np.bincount(lr[hit], weights=allowed[im[hit]].astype(float), minlength=n)
                whole = good >= (1.0 - CARVE_PIECE_MISSING) * np.maximum(tot, 1.0)
                skipped += int((keep & ~whole).sum())
                keep &= whole
            K = keep[lab].ravel()
            if not K.any():
                continue
            pieces += int(keep.sum())
            m2 += float(area[keep].sum())
            rm = np.unique(isv[K])
            keepS[sel[rm[(rm >= 0) & (rm < len(sel))]]] = False
            out_r += len(rm)
            Kd = cv2.dilate(K.reshape(shp).astype(np.uint8), np.ones((5, 5), np.uint8)).ravel() > 0
            add = np.unique(im[Kd & np.isfinite(tm)])
            add = add[add >= 0]
            mark = np.zeros(len(V), bool)
            for _g in range(CARVE_GROW):
                mark[:] = False
                mark[F[add].ravel()] = True
                add = np.flatnonzero(mark[F].any(axis=1))
            add = add[allowed[add]]
            in_r += int((~add_all[add]).sum())
            add_all[add] = True
        rec["rounds"].append({"pieces": pieces, "m2": round(m2, 3), "sheet_triangles_out": out_r, "mesh_triangles_in": in_r,
                              "pieces_left_whole": skipped})
        if not pieces or add_all.sum() > CARVE_MAX_TRIANGLES:
            break
    # 1.0.8 (Sol0474: thin walls left standing across the opened ledges): a wall of the sheet near what was carved
    # that stands off the mesh is a sliver the rays passed between - out too (the no-hole pass below puts back any
    # whose going leaves a ray with nothing)
    slivers = 0
    if (~keepS).any() and CARVE_SLIVER_RINGS > 0:
        import open3d as o3d
        nS = triangle_normals(Vs, Fs)[0]
        wall = np.abs(nS @ u) < CARVE_WALL_COS
        near = np.zeros(len(Vs), bool)
        near[Fs[~keepS].ravel()] = True
        zone = np.zeros(len(Fs), bool)
        for _g in range(CARVE_SLIVER_RINGS):
            zone = near[Fs].any(axis=1)
            near[Fs[zone].ravel()] = True
        cand = np.flatnonzero(zone & keepS & wall)
        if len(cand):
            sc = o3d.t.geometry.RaycastingScene()
            sc.add_triangles(o3d.core.Tensor(np.asarray(V, np.float32)), o3d.core.Tensor(np.asarray(F, np.uint32)))
            c = Vs[Fs[cand]].mean(axis=1)
            dist = sc.compute_distance(o3d.core.Tensor(c.astype(np.float32))).numpy()
            off = dist > CARVE_SLIVER_OFF[0] + CARVE_SLIVER_OFF[1] * np.linalg.norm(c - P, axis=1)
            keepS[cand[off]] = False
            slivers = int(off.sum())
            del sc
    rec["slivers_out"] = slivers
    # no hole: a ray that met the old sheet and meets nothing now gets what the mesh has there (the ground under a
    # ledge); where the mesh has nothing either (a crack's slit), the old sheet's triangle back
    _CARVE_DEBUG.clear()
    _CARVE_DEBUG["before_check"] = keepS.copy()
    rco = _raycaster(Vs, Fs)
    rcm = _raycaster(V, F)
    back, more = 0, 0
    for _r in range(4):
        Vc, Fc, sel = combined()
        rcs = _raycaster(Vc, Fc)
        found = 0
        for e in CARVE_CHECK_EYES:
            o = eye_at(e)
            to, io = _cast(rco, o, D)
            tn, _ = _cast(rcs, o, D)
            lost = np.isfinite(to) & (to * cosel < float(radius_m) - 0.5) & ~np.isfinite(tn) & (io >= 0)
            if not lost.any():
                continue
            li = np.flatnonzero(lost)
            tm2, im2 = _cast(rcm, o, D[li])
            okm = np.isfinite(tm2) & (im2 >= 0) & (im2 < len(F))
            near_back = np.isfinite(tm2) & (tm2 <= CARVE_BACK_REACH[0] * to[li] + CARVE_BACK_REACH[1])   # not a far
            #                                                     surface met from below, through the ground (26 Nov)
            have = okm & near_back & ~add_all[np.where(okm, im2, 0)] & allowed[np.where(okm, im2, 0)]
            if have.any() and _r < 3:
                add = np.unique(im2[have])
                mark = np.zeros(len(V), bool)
                mark[F[add].ravel()] = True
                add = np.flatnonzero(mark[F].any(axis=1))
                add = add[~add_all[add] & allowed[add]]
                add_all[add] = True
                more += len(add)
                found += len(add)
                li = li[~have]
            ids = np.unique(io[li])
            ids = ids[(ids >= 0) & (ids < len(Fs))]
            ids = ids[~keepS[ids]]
            if len(ids) and CARVE_BACK_RINGS:                    # 26 Nov (Sol0474): one wall triangle put back is a
                pick = np.zeros(len(Fs), bool)                   # sliver standing in the opening - the wall around it
                pick[ids] = True                                 # comes back with it, a band of CARVE_BACK_RINGS rings
                gone = ~keepS
                for _g in range(CARVE_BACK_RINGS):
                    vm = np.zeros(len(Vs), bool)
                    vm[Fs[pick].ravel()] = True
                    pick |= gone & vm[Fs].any(axis=1)
                ids = np.flatnonzero(pick & gone)
            keepS[ids] = True
            back += len(ids)
            found += len(ids)
        if not found:
            break
    del rcm
    rec["mesh_triangles_for_holes"] = int(more)
    rec["sheet_triangles_put_back"] = int(back)
    rec["sheet_triangles_out"] = int((~keepS).sum())
    rec["mesh_triangles"] = int(add_all.sum())
    Vc, Fc, _sel = combined()
    # 26 Nov (Christian: the slivers "are definitely not in the depth maps or the fused mesh"): a wall put back does not
    # stand where the old sheet had it, in front of the hollow; it is moved back, along the pivot's line of sight, to
    # just behind the mesh's surface there - the mesh stays in front, and the wall only closes the hollow from behind
    pb = np.flatnonzero((~_CARVE_DEBUG.get("before_check", keepS)) & keepS)
    pushed = 0
    if len(pb) and CARVE_BACK_PUSH_M is not None:
        pos = np.full(len(Fs), -1, np.int64)
        pos[_sel] = np.arange(len(_sel))
        rows = pos[pb]
        rows = rows[rows >= 0]
        vids, inv = np.unique(Fc[rows], return_inverse=True)
        Vn = Vc[vids].copy()
        dvec = Vn - P
        dist = np.linalg.norm(dvec, axis=1)
        dirs = dvec / np.maximum(dist, 1e-9)[:, None]
        rcm = _raycaster(V, F)
        tm, _ = _cast(rcm, P, dirs)
        del rcm
        far = np.isfinite(tm) & (tm > dist)
        Vn[far] = P + dirs[far] * (tm[far] + CARVE_BACK_PUSH_M)[:, None]
        Fc[rows] = inv.reshape(-1, 3) + len(Vc)
        Vc = np.vstack([Vc, Vn])
        pushed = int(far.sum())
    rec["walls_moved_back_vertices"] = pushed
    _CARVE_DEBUG.update(after=keepS.copy(), sel=_sel)
    used = np.zeros(len(Vc), bool)
    used[Fc.ravel()] = True
    remap = np.cumsum(used) - 1
    return Vc[used], remap[Fc], rec


def repair_sheet(V: np.ndarray, F: np.ndarray, pivot, up) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """A simplified sheet put right before it is simplified further: triangles without area, repeated triangles and
    vertices and edges of more than two triangles are removed; a triangle folded over (its normal turned down) is
    smoothed out - its corners moved to the mean of their neighbors - and dropped if it stays folded, and the small
    holes these leave are closed with a fan.  Returns (V, F, counts)."""
    import open3d as o3d
    from .mesh import close_small_loops
    n0 = len(F)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(V, float)), o3d.utility.Vector3iVector(np.asarray(F, np.int32)))
    m.remove_degenerate_triangles()
    m.remove_duplicated_triangles()
    m.remove_duplicated_vertices()
    m.remove_non_manifold_edges()
    V2, F2 = np.asarray(m.vertices).copy(), np.asarray(m.triangles).astype(np.int64)
    removed = n0 - len(F2)
    u = _unit(up)
    fold = (triangle_normals(V2, F2)[0] @ u) <= 0.0
    folded = int(fold.sum())
    if folded:                                                   # a fold is first smoothed out: its corners to the
        from scipy.sparse import coo_matrix                      # mean of their neighbors (a few rounds) ...
        E = np.concatenate([F2[:, [0, 1]], F2[:, [1, 2]], F2[:, [2, 0]]])
        nv = np.int64(len(V2))
        ke = np.unique(np.concatenate([E[:, 0] * nv + E[:, 1], E[:, 1] * nv + E[:, 0]]))      # each neighbor once
        A = coo_matrix((np.ones(len(ke)), (ke // nv, ke % nv)), shape=(len(V2), len(V2))).tocsr()
        deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
        rim = np.zeros(len(V2), bool)                            # (the sheet's own edge stays where it is)
        kb, cb = np.unique(np.minimum(E[:, 0], E[:, 1]) * nv + np.maximum(E[:, 0], E[:, 1]), return_counts=True)
        rim[kb[cb == 1] // nv] = True
        rim[kb[cb == 1] % nv] = True
        for _ in range(REPAIR_SMOOTH_ROUNDS):
            mv = np.unique(F2[fold])
            mv = mv[~rim[mv]]
            if not len(mv):
                break
            V2[mv] = (A[mv] @ V2) / deg[mv][:, None]
            fold = (triangle_normals(V2, F2)[0] @ u) <= 0.0
            if not fold.any():
                break
    F2 = F2[~fold]                                               # ... and what is still folded is dropped
    V3, Fc, loops = close_small_loops(V2, F2, np.asarray(pivot, float), max_edges=REPAIR_LOOP_EDGES, max_diameter_m=REPAIR_LOOP_M)
    if len(Fc):
        F2 = np.vstack([F2, Fc])
    used = np.zeros(len(V3), bool)
    used[F2.ravel()] = True
    remap = np.cumsum(used) - 1
    return V3[used], remap[F2], {"removed": int(removed), "folded": folded, "folds_dropped": int(fold.sum()), "holes_closed": int(loops)}


REPAIR_SMOOTH_ROUNDS = 5        # rounds of moving a fold's corners to the mean of their neighbors
REPAIR_LOOP_EDGES = 60          # a hole the repair closes: at most this many edges ...
REPAIR_LOOP_M = 0.5             # ... and this wide (x (1 + range / 10 m))
SIMPLIFY_STEP = 0.5             # 1.0.5: each pass keeps this share of the triangles, then the sheet is repaired


def simplify_in_steps(V: np.ndarray, F: np.ndarray, target: int, pivot, up, step: float = SIMPLIFY_STEP
                      ) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, int]]]:
    """1.0.5 (Christian, 22 Nov 2026: "The simplification should simplify iteratively, reducing polygon count by ~50%
    repairing the mesh, then repeat until target poly count is met"): the sheet (V, F) simplified to ``target``
    triangles in passes that each keep ``step`` of the triangles (the last one what is left to the target); after
    every pass the sheet is repaired (:func:`repair_sheet`), so a fold or a hole is put right while it is one triangle
    and is not built upon.  Each pass works in the space scaled by the range (:func:`_range_warp`).  Returns
    (V, F, one record per pass)."""
    import open3d as o3d
    P = np.asarray(pivot, float)
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    passes: List[Dict[str, int]] = []
    target = int(target)
    while len(F) > target and len(passes) < 16:
        goal = int(len(F) * float(step))
        if goal <= target:                                       # the last pass: room for the repair's fans
            goal = int(target * (0.99 if not passes or passes[-1]["from"] > target * 1.02 else 0.97))
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(_range_warp(V, P)), o3d.utility.Vector3iVector(F.astype(np.int32)))
        m = m.simplify_quadric_decimation(target_number_of_triangles=max(goal, 4))
        n_in = len(F)
        V, F, fix = repair_sheet(_range_warp(np.asarray(m.vertices), P, back=True), np.asarray(m.triangles), P, up)
        passes.append(dict({"from": int(n_in), "to": int(len(F))}, **fix))
        if len(F) >= n_in:                                       # nothing went: no further pass would do better
            break
    return V, F, passes


WALL_GUARD = True                # 1.1.2 z84 (Christian, 5 Dec 2026, 17:42: "The 474 rock looks less spicky, but it still has
#                                  spikes. Please nip those in the bud wherever in the processing chain those are added"; the
#                                  rule of 3 Dec: "If they aren't in the original mvs mesh, then they are not real and should NOT
#                                  be added by any subsequent processing step")
WALL_STEEP_COS = 0.2             # a wall: |normal . up| below this ...
WALL_TALL_M = 0.10               # ... and taller than this
WALL_SAMPLES = 10                # points per triangle tested against the fused MVS points
WALL_SUPPORT_SHARE = 0.5         # supported: at least this share of its points within max(3 cm, 1 % of range) of one
WALL_RINGS = 2                   # the unsupported vertices this many rings around a wall move with it
WALL_ITER = 60                   # Laplacian steps (heights only, along up) on those vertices; the supported ones stay


def _wall_tol(r: np.ndarray) -> np.ndarray:
    return np.maximum(0.03, 0.01 * np.asarray(r, float))


def unsupported_walls(V: np.ndarray, F: np.ndarray, tree, pivot, up, rng=None) -> np.ndarray:
    """(m,) bool: the steep, tall triangles of the sheet (WALL_STEEP_COS, WALL_TALL_M) that the fused MVS points do
    not carry - fewer than WALL_SUPPORT_SHARE of WALL_SAMPLES points on the triangle lie within max(3 cm, 1 % of range)
    of a point (as rpp.ibr.model_check and the spike study of 3 Dec 2026 measure them)."""
    from .mesh import horizontal_distance
    P, u = np.asarray(pivot, float), _unit(up)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    nz = np.abs(n @ u) / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    hz = np.stack([a @ u, b @ u, c @ u], 1)
    cand = np.nonzero((nz < WALL_STEEP_COS) & (hz.max(1) - hz.min(1) > WALL_TALL_M))[0]
    out = np.zeros(len(F), bool)
    if not len(cand):
        return out
    w = (rng or np.random.default_rng(0)).dirichlet([1.0, 1.0, 1.0], WALL_SAMPLES)
    S = (w[None, :, 0:1] * a[cand, None] + w[None, :, 1:2] * b[cand, None] + w[None, :, 2:3] * c[cand, None]).reshape(-1, 3)
    d, _ = tree.query(S, distance_upper_bound=1.0)
    ok = (d <= _wall_tol(horizontal_distance(S, P, u))).reshape(len(cand), WALL_SAMPLES).mean(1)
    out[cand[ok < WALL_SUPPORT_SHARE]] = True
    return out


# 1.1.2 z95 (Christian, 6 Dec 2026: "fix the remaining side face problems"): an unsupported wall whose three corners
# all lie on measured points (the rock's top edge above, the ground below) has no vertex the wall guard may move, so it
# stayed - Rockytop's large flat triangles on the east side of the rock, over ground no camera measured (not even
# Sol0477's, 4 m east).  Such a wall is cut along its longest edge until its edges are short; the new vertices lie in
# the void, no point holds them, and the wall guard lets them down: a slope from the rock's edge to the ground.
WALL_SPLIT_ROUNDS = 6
WALL_SPLIT_EDGE_M = 0.06        # ... while its longest edge is longer than this
# The guard moves vertices along up only, so a curtain whose foot is held by the ground straight below its top edge
# stays a curtain however it is cut (seen on Rockytop).  So the pieces that are then still walls with almost no fused
# point on them, by the rocks of the mast, are taken out: where no camera measured the side of a rock it is left open,
# as an occluding edge is (z93) - the overhang, or the blind side, does not reach down to the ground
WALL_OPEN = True
WALL_OPEN_SHARE = 0.25          # a piece with less than this share of its samples near a fused point
WALL_OPEN_SAMPLES = 24


def split_held_walls(V: np.ndarray, F: np.ndarray, support: Optional[np.ndarray], pivot, up) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """1.1.2 z95: the unsupported walls (:func:`unsupported_walls`) with two or three corners held by fused points, cut
    (conforming longest-edge bisection, :func:`_bisect`) up to WALL_SPLIT_ROUNDS times while an edge is longer than
    WALL_SPLIT_EDGE_M, so :func:`relax_unsupported_walls` can let them down.  Returns (V, F, record)."""
    rec: Dict[str, Any] = {"on": bool(WALL_GUARD and support is not None and len(support) and len(F))}
    if not rec["on"]:
        return V, F, rec
    from scipy.spatial import cKDTree
    from .mesh import horizontal_distance
    P, u = np.asarray(pivot, float), _unit(up)
    tree = cKDTree(np.asarray(support, float))
    n0 = len(F)
    rec["walls_held"] = 0
    for k in range(int(WALL_SPLIT_ROUNDS)):
        walls = unsupported_walls(V, F, tree, P, u)
        if not walls.any():
            break
        d, _ = tree.query(V, distance_upper_bound=1.0)
        held = d <= _wall_tol(horizontal_distance(V, P, u))
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        L = np.max(np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], 1), 1)
        cut = walls & (held[F].sum(1) >= 2) & (L > WALL_SPLIT_EDGE_M)    # two held corners pin it as well
        if k == 0:
            rec["walls_held"] = int(cut.sum())
        if not cut.any():
            break
        V, F, _ = _bisect(V, F, np.nonzero(cut)[0])
    rec["triangles_added"] = int(len(F) - n0)
    if WALL_OPEN and len(F):
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        n = np.cross(b - a, c - a)
        ar = np.linalg.norm(n, axis=1) / 2.0
        nz = np.abs(n @ u) / np.maximum(2.0 * ar, 1e-12)
        hz = np.stack([a @ u, b @ u, c @ u], 1)
        cen = (a + b + c) / 3.0
        cand = np.nonzero((nz < WALL_STEEP_COS) & (hz.max(1) - hz.min(1) > WALL_TALL_M / 2)
                          & (horizontal_distance(cen, P, u) <= VIEW_TO_M) & (horizontal_distance(cen, P, u) >= VIEW_FROM_M))[0]
        if len(cand):
            w = np.random.default_rng(1).dirichlet([1.0, 1.0, 1.0], WALL_OPEN_SAMPLES)
            S_ = (w[None, :, 0:1] * a[cand, None] + w[None, :, 1:2] * b[cand, None] + w[None, :, 2:3] * c[cand, None]).reshape(-1, 3)
            d, _ = tree.query(S_, distance_upper_bound=1.0)
            share = (d <= _wall_tol(horizontal_distance(S_, P, u))).reshape(len(cand), WALL_OPEN_SAMPLES).mean(1)
            gone = cand[share < WALL_OPEN_SHARE]
            if len(gone):
                keep = np.ones(len(F), bool)
                keep[gone] = False
                rec["opened"] = int(len(gone))
                rec["opened_m2"] = round(float(ar[gone].sum()), 3)
                F = F[keep]
                used = np.unique(F)
                m_ = -np.ones(len(V), np.int64)
                m_[used] = np.arange(len(used))
                V, F = V[used], m_[F].astype(F.dtype)
    return V, F, rec


def relax_unsupported_walls(V: np.ndarray, F: np.ndarray, support: Optional[np.ndarray], pivot, up) -> Tuple[np.ndarray, Dict[str, Any]]:
    """1.1.2 z84: the sheet's walls that no MVS point carries let down to the surface round them.  The vertices of an
    unsupported wall (:func:`unsupported_walls`) that are themselves away from every fused point, and such vertices
    WALL_RINGS rings round them, take the mean height of their neighbors (along ``up`` only), WALL_ITER times; every
    vertex near a fused point stays where it is.  A wall the points measure stays (a rock's seen face); a sheet
    stretched over the blind side of a rock (Rockytop Sol0474: 278 such slivers at 2-4 m behind the rock, 0.6 m tall)
    becomes a slope from the rock's top to the ground behind it.  Returns (V, record)."""
    rec: Dict[str, Any] = {"on": bool(WALL_GUARD and support is not None and len(support) and len(F))}
    if not rec["on"]:
        return V, rec
    from scipy.spatial import cKDTree
    from .mesh import horizontal_distance
    P, u = np.asarray(pivot, float), _unit(up)
    tree = cKDTree(np.asarray(support, float))
    walls = unsupported_walls(V, F, tree, P, u)
    rec["walls_before"] = int(walls.sum())
    if not walls.any():
        rec["walls_after"] = 0
        return V, rec
    d, _ = tree.query(V, distance_upper_bound=1.0)
    free = d > _wall_tol(horizontal_distance(V, P, u))           # vertices no point holds
    mov = np.zeros(len(V), bool)
    mov[F[walls].ravel()] = True
    mov &= free
    # neighbors (undirected edges) for the rings and the Laplacian
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E = np.vstack([E, E[:, ::-1]])
    for _ in range(int(WALL_RINGS)):
        grow = np.zeros(len(V), bool)
        grow[E[mov[E[:, 0]], 1]] = True
        mov |= grow & free
    idx = np.nonzero(mov)[0]
    rec["vertices_moved"] = int(len(idx))
    if not len(idx):
        rec["walls_after"] = rec["walls_before"]
        return V, rec
    V = np.array(V, float, copy=True)
    h = V @ u
    deg = np.bincount(E[:, 0], minlength=len(V)).astype(float)
    h0 = h[idx].copy()
    for _ in range(int(WALL_ITER)):
        s_ = np.bincount(E[:, 0], weights=h[E[:, 1]], minlength=len(V))
        h[idx] = s_[idx] / np.maximum(deg[idx], 1.0)
    dh = h[idx] - h0
    V[idx] += dh[:, None] * u
    rec["moved_m_p95"] = round(float(np.percentile(np.abs(dh), 95)), 3)
    rec["moved_m_max"] = round(float(np.abs(dh).max()), 3)
    rec["walls_after"] = int(unsupported_walls(V, F, tree, P, u).sum())
    log.info("station mesh: %d unsupported walls -> %d (%d vertices let down, at most %.2f m)", rec["walls_before"],
             rec["walls_after"], rec["vertices_moved"], rec["moved_m_max"])
    return V, rec


# 1.1.2 z92 (Christian, 5 Dec 2026, 21:26: "The 2.5d drape on tall standing rocks is the issue. Treat large rocks as
# both 2.5d from above and 2.5d along the view direction to get most of the full 3d effect"): the sheet is a height
# field (2.5D from above); on a tall rock its faces are where the drape falls, not where the rock is.  A second 2.5D
# field - the range of the nearest measured surface along each ray from the pivot (the mast's own view) - places the
# rock's faces: a wall vertex of the sheet nearer the pivot than the measured surface on its ray is moved back along
# the ray onto it (the overhang's drape becomes the undercut face the mast saw).  Tops stay on the height field; the
# blind side is left to the wall guard.  Rockytop Sol0474 before: 46 rock-wall triangles (0.71 m2) in front of the
# surface the mast measured.
VIEW_FACES = True
VIEW_TO_M = 6.0                 # the rocks by the rover: within this of the mast axis (TOP_ROCKS_TO_M)
VIEW_FROM_M = 0.8               # ... and beyond this (the rover's own deck and wheels)
VIEW_STEP_DEG = 0.25            # the ray bins (azimuth x elevation about the pivot)
VIEW_MIN_POINTS = 3             # a bin with fewer fused points is no measurement
VIEW_PCT = 0.1                  # the bin's range: this quantile of its points' ranges (the nearest surface, not one outlier)
VIEW_MAX_PUSH = (0.30, 0.05)    # a vertex moves back at most this (m, + x its range): further is another surface behind


def view_range_image(points: np.ndarray, pivot, up, to_m: float = VIEW_TO_M, from_m: float = VIEW_FROM_M,
                     step_deg: float = VIEW_STEP_DEG) -> Dict[str, Any]:
    """The 2.5D field along the view direction: per ray bin about ``pivot`` the range (VIEW_PCT quantile) of the fused
    points in it, within ``from_m``-``to_m`` of the mast axis.  {"img" (nel, naz) range or inf, "e1", "e2", "u", "step"}."""
    P, u = np.asarray(pivot, float), _unit(up)
    e1 = np.cross(u, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 0.2:
        e1 = np.cross(u, [0.0, 1.0, 0.0])
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    d = np.asarray(points, float) - P
    h = np.hypot(d @ e1, d @ e2)
    d = d[(h >= from_m) & (h <= to_m)]
    naz, nel = int(round(360 / step_deg)), int(round(180 / step_deg))
    img = np.full((nel, naz), np.inf)
    if not len(d):
        return {"img": img, "e1": e1, "e2": e2, "u": u, "step": step_deg}
    r = np.linalg.norm(d, axis=1)
    ia, ie = _view_bins(d, r, e1, e2, u, step_deg, naz, nel)
    b = ie * naz + ia
    o = np.lexsort((r, b))
    b, r = b[o], r[o]
    first = np.r_[0, np.nonzero(np.diff(b))[0] + 1]
    cnt = np.diff(np.r_[first, len(b)])
    ok = cnt >= VIEW_MIN_POINTS
    pick = first[ok] + np.floor(VIEW_PCT * (cnt[ok] - 1)).astype(int)
    img.ravel()[b[first[ok]]] = r[pick]
    return {"img": img, "e1": e1, "e2": e2, "u": u, "step": step_deg}


def _view_bins(d, r, e1, e2, u, step_deg, naz, nel):
    az = np.degrees(np.arctan2(d @ e2, d @ e1)) % 360.0
    el = np.degrees(np.arcsin(np.clip((d @ u) / np.maximum(r, 1e-12), -1.0, 1.0)))
    return (az / step_deg).astype(int) % naz, np.clip(((el + 90.0) / step_deg).astype(int), 0, nel - 1)


VIEW_TALL_M = 0.02              # a face triangle: steep (WALL_STEEP_COS) and at least this tall - a rock face is many
#                                 small triangles near the rover, not one tall one
VIEW_SPLIT_ROUNDS = 4           # a face triangle whose middle hangs in front of the measured surface is cut this many times


def _view_lookup(X: np.ndarray, P: np.ndarray, vi: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """(range of X from P, the measured range on its ray - inf where none)."""
    d = np.asarray(X, float) - P
    r = np.linalg.norm(d, axis=1)
    img = vi["img"]
    ia, ie = _view_bins(d, r, vi["e1"], vi["e2"], vi["u"], vi["step"], img.shape[1], img.shape[0])
    return r, img[ie, ia]


def _bisect(V: np.ndarray, F: np.ndarray, tris: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Longest-edge bisection of the triangles ``tris`` (conforming: the neighbor across a cut edge is cut too; one
    edge per triangle per call).  Returns (V, F, the new vertices' indices)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    L = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], 1)
    k = L[tris].argmax(1)
    e = np.stack([F[tris, k], F[tris, (k + 1) % 3]], 1)
    e = np.unique(np.sort(e, 1), axis=0)
    # every triangle's three edges, to find who holds a cut edge; a triangle takes at most one cut
    E = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), 2)            # (m, 3, 2)
    key = lambda x: x[..., 0].astype(np.int64) * (len(V) + 1) + x[..., 1]
    ek = key(e)
    pos = {int(v): i for i, v in enumerate(ek)}
    Ek = key(E)
    hit = np.isin(Ek, ek)
    owners: Dict[int, List[Tuple[int, int]]] = {}
    for ti, s in zip(*np.nonzero(hit)):
        owners.setdefault(pos[int(Ek[ti, s])], []).append((int(ti), int(s)))
    used = np.zeros(len(F), bool)
    keep_edges = []
    for i in sorted(owners):                           # an edge is cut only if none of its triangles is cut already
        if not any(used[t_] for t_, _ in owners[i]):
            keep_edges.append(i)
            for t_, _ in owners[i]:
                used[t_] = True
    newV, newF, nidx = [], [], []
    nV = len(V)
    drop = np.zeros(len(F), bool)
    for i in keep_edges:
        ow = owners[i]
        m = nV + len(newV)
        newV.append((V[e[i, 0]] + V[e[i, 1]]) / 2.0)
        nidx.append(m)
        for t_, s in ow:
            drop[t_] = True
            f = F[t_]
            p0, p1, p2 = f[s], f[(s + 1) % 3], f[(s + 2) % 3]      # the cut edge is p0-p1, p2 opposite
            newF.append((p0, m, p2))
            newF.append((m, p1, p2))
    if not newV:
        return V, F, np.zeros(0, np.int64)
    V2 = np.vstack([V, np.asarray(newV)])
    F2 = np.vstack([F[~drop], np.asarray(newF, F.dtype)])
    return V2, F2, np.asarray(nidx, np.int64)


VIEW_OTHER_POINTS = False       # off until tested on a station with context frames: from a far viewpoint a ray through a
#                                 rock's unmeasured back meets the ground beyond, and the push would hollow the rock
VIEW_POINTS_WITHIN_M = 30.0     # other viewpoints: the camera centers of the panorama's sources (context and fill
VIEW_POINTS_MERGE_M = 1.0       # frames from other drives and sols) within this of the pivot, merged within this


def view_points(pivot, centers: Optional[Sequence[Sequence[float]]]) -> List[np.ndarray]:
    """The pivot, then the other places frames were taken from (``centers``), one per VIEW_POINTS_MERGE_M, nearest
    first, within VIEW_POINTS_WITHIN_M."""
    P = np.asarray(pivot, float)
    out = [P]
    if centers is None:
        return out
    C = np.asarray(list(centers), float).reshape(-1, 3)
    C = C[np.argsort(np.linalg.norm(C - P, axis=1))]
    for c in C:
        if np.linalg.norm(c - P) <= VIEW_POINTS_WITHIN_M and all(np.linalg.norm(c - q) > VIEW_POINTS_MERGE_M for q in out):
            out.append(c)
    return out


def view_faces(V: np.ndarray, F: np.ndarray, support: Optional[np.ndarray], pivot, up,
               views: Optional[Sequence[Sequence[float]]] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """1.1.2 z92: the sheet's rock faces onto the surface the mast measured (see VIEW_FACES).  Within VIEW_TO_M of the
    mast axis, the steep triangles (WALL_STEEP_COS, VIEW_TALL_M) whose vertices or middle lie nearer the pivot
    than the measured range on their ray (by more than max(3 cm, 1 % of the range)): their vertices move back along
    the ray onto it, and a triangle whose middle still hangs in front is cut along its longest edge, the new vertex
    put on the measured surface - VIEW_SPLIT_ROUNDS times.  No move larger than VIEW_MAX_PUSH (another surface
    behind).  Then the same along the rays from the other ``views`` (:func:`view_points`: where context frames were
    taken - the blind side of a rock from the pivot is the seen side from there); the rocks stay those within
    VIEW_TO_M of the mast axis.  Returns (V, F, record)."""
    rec: Dict[str, Any] = {"on": bool(VIEW_FACES and support is not None and len(support) and len(F))}
    if not rec["on"]:
        return V, F, rec
    from .mesh import horizontal_distance
    P0, u = np.asarray(pivot, float), _unit(up)
    V, F = np.array(V, float, copy=True), np.asarray(F)
    S = np.asarray(support, float)
    near = horizontal_distance(S, P0, u) <= VIEW_TO_M + 0.5
    S = S[near]
    rec["views"] = []
    tri0 = int(len(F))
    for P in view_points(P0, views if VIEW_OTHER_POINTS else None):
        V, F, r_ = _view_faces_from(V, F, S, P, P0, u)
        r_["from_m"] = round(float(np.linalg.norm(P - P0)), 2)
        rec["views"].append(r_)
    rec["triangles_added"] = int(len(F) - tri0)
    rec["vertices_moved"] = int(sum(x.get("vertices_moved", 0) for x in rec["views"]))
    rec["faces_in_front_before"] = rec["views"][0].get("faces_in_front_before")
    rec["faces_in_front_after"] = rec["views"][0].get("faces_in_front_after")
    log.info("station mesh: rock faces onto the measured surface from %d viewpoints - %d vertices moved, %d triangles "
             "added", len(rec["views"]), rec["vertices_moved"], rec["triangles_added"])
    return V, F, rec


def _view_faces_from(V, F, S, P, P0, u):
    """:func:`view_faces` along the rays from one viewpoint ``P``; the rocks are those within VIEW_TO_M of the mast
    axis through ``P0``."""
    from .mesh import horizontal_distance
    rec: Dict[str, Any] = {}
    vi = view_range_image(S, P, u, to_m=1e9, from_m=0.3)

    def faces_in_front(V, F):
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        n = np.cross(b - a, c - a)
        nz = np.abs(n @ u) / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
        hz = np.stack([a @ u, b @ u, c @ u], 1)
        cen = (a + b + c) / 3.0
        hd = horizontal_distance(cen, P0, u)
        w = (nz < WALL_STEEP_COS) & (hz.max(1) - hz.min(1) > VIEW_TALL_M) & (hd >= VIEW_FROM_M) & (hd <= VIEW_TO_M)
        r, rm = _view_lookup(cen, P, vi)
        return w, w & np.isfinite(rm) & (r < rm - _wall_tol(r)) & (rm - r <= VIEW_MAX_PUSH[0] + VIEW_MAX_PUSH[1] * r)

    def push(V, idx):
        if not len(idx):
            return 0
        r, rm = _view_lookup(V[idx], P, vi)
        go = np.isfinite(rm) & (r < rm - _wall_tol(r)) & (rm - r <= VIEW_MAX_PUSH[0] + VIEW_MAX_PUSH[1] * r)
        if go.any():
            k = idx[go]
            V[k] = P + (V[k] - P) * (rm[go] / r[go])[:, None]
        return int(go.sum())

    walls, front = faces_in_front(V, F)
    rec["faces_in_front_before"] = int(front.sum())
    rec["vertices_moved"] = push(V, np.unique(F[walls].ravel()))
    rec["triangles_before"] = int(len(F))
    for _ in range(int(VIEW_SPLIT_ROUNDS)):
        walls, front = faces_in_front(V, F)
        if not front.any():
            break
        V, F, new = _bisect(V, F, np.nonzero(front)[0])
        rec["vertices_moved"] += push(V, new)
    rec["faces_in_front_after"] = int(faces_in_front(V, F)[1].sum())
    rec["triangles_added"] = int(len(F) - rec["triangles_before"])
    return V, F, rec


# 1.1.2 z93 (Christian, 6 Dec 2026, 06:26: "along-the-view surface as real geometry: replace the draped face with a
# mesh built directly from the mast's range image, joined to the rock top along its edge. That removes the columns
# entirely"): where the mast's range image (view_range_image) shows a steep face - a rock's side seen from the mast -
# the sheet's triangles there (the drape's columns, and any in front of the measured surface) are taken out and a mesh
# made of the range image's own grid put in: a vertex per ray bin at its measured range, two triangles per bin square,
# none across a jump in range (an occluding edge: Turk & Levoy 1994's rule for meshing range images).  The ring
# between that patch and the sheet left around it - the rock top above, the ground below, the sides - is closed by
# triangles between the two edges (a Delaunay triangulation of both edges' vertices in the view's angles, kept where it
# falls in the ring).  The sheet's triangles behind the measured face (the blind side) stay, for the wall guard.
VIEW_PATCH = (rpp_env.get("RPP_VIEW_PATCH") or "1") != "0"     # RPP_VIEW_PATCH=0 turns it off without a new bundle
VIEW_PATCH_STEEP_COS = 0.5      # a bin square of the range image is a face where |normal . up| is below this
VIEW_PATCH_JUMP = (0.03, 4.0)   # no square across a range jump larger than max(m, x the bin's width at its range)
VIEW_PATCH_MIN_BINS = 30        # a face this many bins or more (smaller: a pebble's side, the sheet is fine)
VIEW_PATCH_MIN_TALL_M = 0.12    # ... and at least this tall
VIEW_PATCH_BEHIND_M = 0.03      # a sheet triangle more than max(this, 1 % of range) behind the face is behind it ...
VIEW_PATCH_FRONT_BINS = 4       # a steep sheet triangle within this many bins of a face and in front of the measured
#                                 surface goes, whatever its size
VIEW_PATCH_INSIDE_M = 0.20      # ... but a steep one less than this behind is the drape inside the rock (its columns
#                                 seen from the side): it goes too; further back is the blind side, kept
VIEW_PATCH_RING_EDGE_M = 0.10   # a ring triangle with an edge longer than this is left out (it would bridge too far)


def _bin_dirs(ie: np.ndarray, ia: np.ndarray, vi: Dict[str, Any]) -> np.ndarray:
    st = np.radians(vi["step"])
    az, el = (ia + 0.5) * st, (ie + 0.5) * st - np.pi / 2
    return (np.cos(el)[:, None] * (np.cos(az)[:, None] * vi["e1"] + np.sin(az)[:, None] * vi["e2"])
            + np.sin(el)[:, None] * vi["u"])


VIEW_PATCH_OTHER = True         # z95: then the same from the other places frames were taken (the side faces the mast
#                                 sees edge on or not at all), a face already in a patch not made twice
VIEW_PATCH_COVERED_M = 0.03     # a face square whose corners all lie this near an earlier patch is that face again


def view_face_patches(V: np.ndarray, F: np.ndarray, support: Optional[np.ndarray], pivot, up,
                      views: Optional[Sequence[Sequence[float]]] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """1.1.2 z93: the faces of the rocks by the mast from the mast's own range image (see VIEW_PATCH); z95: then
    from each other viewpoint (:func:`view_points`: where context frames were taken) - Rockytop's east faces, edge on
    from Sol0474's mast, face Sol0477's.  The rocks stay those within VIEW_TO_M of the mast axis.  Returns (V, F,
    record)."""
    rec: Dict[str, Any] = {"on": bool(VIEW_PATCH and support is not None and len(support) and len(F))}
    if not rec["on"]:
        return V, F, rec
    from scipy.spatial import cKDTree
    from .mesh import horizontal_distance
    P0, u = np.asarray(pivot, float), _unit(up)
    S = np.asarray(support, float)
    S = S[horizontal_distance(S, P0, u) <= VIEW_TO_M + 0.5]
    rec["views"] = []
    covered = None
    for k, Pv in enumerate(view_points(P0, views if VIEW_PATCH_OTHER else None)):
        before = len(V)
        V, F, r_ = _face_patch_from(V, F, S, Pv, P0, u, covered, first=(k == 0))
        r_["from_m"] = round(float(np.linalg.norm(Pv - P0)), 2)
        rec["views"].append(r_)
        new = r_.pop("_new_points", None)
        if new is not None and len(new):
            covered = cKDTree(np.vstack([covered.data, new]) if covered is not None else new)
        del before
    for key in ("faces", "face_bins", "sheet_removed", "patch_triangles", "ring_triangles"):
        rec[key] = int(sum(x.get(key, 0) for x in rec["views"]))
    return V, F, rec


def _face_patch_from(V, F, S, P, P0, u, covered, first=True):
    """:func:`view_face_patches` from one viewpoint ``P`` over the support ``S`` (the rocks by the mast axis
    through ``P0``); ``covered``: a KD-tree of the earlier patches' vertices."""
    from scipy import ndimage
    from scipy.spatial import Delaunay
    from .mesh import horizontal_distance
    rec: Dict[str, Any] = {}
    vi = view_range_image(S, P, u, to_m=1e9, from_m=0.3) if not first else view_range_image(S, P, u)
    img = vi["img"]
    nel, naz = img.shape
    st = np.radians(vi["step"])
    fin = np.isfinite(img)
    # the grid's vertices, and its squares (ie, ia) - (ie+1, ia+1), the azimuth wrapping
    gidx = -np.ones(img.shape, np.int64)
    ie, ia = np.nonzero(fin)
    gidx[ie, ia] = np.arange(len(ie))
    G = P + _bin_dirs(ie, ia, vi) * img[ie, ia][:, None]
    r00, r01 = img[:-1, :], np.roll(img, -1, 1)[:-1, :]
    r10, r11 = img[1:, :], np.roll(img, -1, 1)[1:, :]
    q4 = np.isfinite(r00) & np.isfinite(r01) & np.isfinite(r10) & np.isfinite(r11)
    with np.errstate(invalid="ignore"):
        rmin = np.minimum(np.minimum(r00, r01), np.minimum(r10, r11))
        rmax = np.maximum(np.maximum(r00, r01), np.maximum(r10, r11))
        jump_ok = q4 & (rmax - rmin <= np.maximum(VIEW_PATCH_JUMP[0], VIEW_PATCH_JUMP[1] * rmin * st))
    qe, qa = np.nonzero(jump_ok)
    if not len(qe):
        rec["faces"] = 0
        return V, F, rec
    i00, i01 = gidx[qe, qa], gidx[qe, (qa + 1) % naz]
    i10, i11 = gidx[qe + 1, qa], gidx[qe + 1, (qa + 1) % naz]
    nrm = np.cross(G[i01] - G[i00], G[i10] - G[i00]) + np.cross(G[i10] - G[i11], G[i01] - G[i11])
    steep = np.abs(nrm @ u) / np.maximum(np.linalg.norm(nrm, axis=1), 1e-12) < VIEW_PATCH_STEEP_COS
    face = np.zeros(jump_ok.shape, bool)                      # on the squares' grid: (nel - 1, naz)
    face[qe[steep], qa[steep]] = True
    face = ndimage.binary_closing(face, iterations=1) & jump_ok
    if not first:                                               # z95: only the rocks by the mast; no face twice
        qq = np.nonzero(face)
        cq = (G[gidx[qq[0], qq[1]]] + G[gidx[qq[0] + 1, (qq[1] + 1) % naz]]) / 2.0
        far_ = horizontal_distance(cq, P0, u) > VIEW_TO_M
        face[qq[0][far_], qq[1][far_]] = False
        if covered is not None:
            qq = np.nonzero(face)
            corners = [gidx[qq[0], qq[1]], gidx[qq[0], (qq[1] + 1) % naz], gidx[qq[0] + 1, qq[1]], gidx[qq[0] + 1, (qq[1] + 1) % naz]]
            d_ = np.max([covered.query(G[c])[0] for c in corners], axis=0)
            held = d_ <= VIEW_PATCH_COVERED_M
            face[qq[0][held], qq[1][held]] = False
    lab, nlab = ndimage.label(face)
    keep = np.zeros(nlab + 1, bool)
    hgt = G @ u
    for k in range(1, nlab + 1):
        ke, ka = np.nonzero(lab == k)
        if len(ke) < VIEW_PATCH_MIN_BINS:
            continue
        corners = np.r_[gidx[ke, ka], gidx[ke + 1, ka], gidx[ke, (ka + 1) % naz], gidx[ke + 1, (ka + 1) % naz]]
        if np.ptp(hgt[corners]) >= VIEW_PATCH_MIN_TALL_M:
            keep[k] = True
    face = keep[lab]
    rec["faces"] = int(keep.sum())
    rec["face_bins"] = int(face.sum())
    if not face.any():
        rec["_new_points"] = np.zeros((0, 3))
        return V, F, rec
    # the sheet's triangles in front of or on the faces go; those behind (the blind side) stay
    near = ndimage.binary_dilation(face, iterations=1)
    c = (V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]]) / 3.0

    def bins_of(X):
        d = X - P
        r = np.linalg.norm(d, axis=1)
        a_, e_ = _view_bins(d, r, vi["e1"], vi["e2"], u, vi["step"], naz, nel)
        return r, np.minimum(e_, nel - 2), a_
    rc, ce, ca = bins_of(c)
    rv, ve, va = bins_of(V)
    in_face = face[ce, ca] & near[ve[F[:, 0]], va[F[:, 0]]] & near[ve[F[:, 1]], va[F[:, 1]]] & near[ve[F[:, 2]], va[F[:, 2]]]
    rm = img[ce, ca]
    behind = rc > rm + np.maximum(VIEW_PATCH_BEHIND_M, 0.01 * rm)
    tn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    tsteep = np.abs(tn @ u) / np.maximum(np.linalg.norm(tn, axis=1), 1e-12) < VIEW_PATCH_STEEP_COS
    inside = behind & tsteep & (rc <= rm + VIEW_PATCH_INSIDE_M)
    # a steep sheet triangle by a face that hangs in front of what the mast measured is the drape reaching from the
    # face's top down to the ground in front (often one large triangle after the sheet's simplification): it goes too
    wide = ndimage.binary_dilation(face, iterations=VIEW_PATCH_FRONT_BINS)
    with np.errstate(invalid="ignore"):
        front = tsteep & np.isfinite(rm) & (rc < rm - np.maximum(VIEW_PATCH_BEHIND_M, 0.01 * rm)) & wide[ce, ca]
    drop = (in_face & (~behind | inside)) | front
    rec["sheet_front_removed"] = int((front & ~in_face).sum())
    rec["sheet_inside_removed"] = int((in_face & inside).sum())
    rec["sheet_removed"] = int(drop.sum())
    # the patch: the face squares, two triangles each, turned to face the mast
    fq = face[qe, qa]
    a0, b0, c0, d0 = i00[fq], i01[fq], i10[fq], i11[fq]
    PF = np.vstack([np.stack([a0, c0, b0], 1), np.stack([b0, c0, d0], 1)])
    used = np.unique(PF)
    remap = -np.ones(len(G), np.int64)
    remap[used] = len(V) + np.arange(len(used))
    V2 = np.vstack([V, G[used]])
    rec["_new_points"] = G[used]
    PF = remap[PF]
    Fk = F[~drop]
    # the ring: Delaunay of the hole's edge (sheet vertices of removed triangles still used by kept ones) and the
    # patch's edge, in the view's angles about the face; kept where it falls in the hole and outside the patch
    hole_v = np.intersect1d(np.unique(F[drop]), np.unique(Fk))
    E = np.sort(np.vstack([PF[:, [0, 1]], PF[:, [1, 2]], PF[:, [2, 0]]]), 1)
    ue, cnt = np.unique(E, axis=0, return_counts=True)
    patch_edge_v = np.unique(ue[cnt == 1])
    ring_v = np.r_[hole_v, patch_edge_v]
    RF = np.zeros((0, 3), np.int64)
    if len(hole_v) >= 2 and len(patch_edge_v) >= 2:
        d = V2[ring_v] - P
        r = np.linalg.norm(d, axis=1)
        az = np.arctan2(d @ vi["e2"], d @ vi["e1"])
        az0 = np.arctan2(np.mean(np.sin(az)), np.mean(np.cos(az)))
        az = np.angle(np.exp(1j * (az - az0)))                   # unwrapped about the faces' middle
        el = np.arcsin(np.clip((d @ u) / np.maximum(r, 1e-12), -1, 1))
        try:
            tri = Delaunay(np.c_[az, el]).simplices
        except Exception:                                        # noqa: BLE001 - degenerate: no ring
            tri = np.zeros((0, 3), np.int64)
        if len(tri):
            cand = ring_v[tri]
            cc = V2[cand].mean(1)
            _, cce, cca = bins_of(cc)
            in_hole = near[cce, cca]
            patch_cover = face[cce, cca]
            # not wholly on one edge (a triangle of three hole vertices or three patch vertices is not a bridge)
            on_patch = np.isin(cand, patch_edge_v).sum(1)
            mixed = (on_patch > 0) & (on_patch < 3)
            el_ = np.linalg.norm(V2[cand[:, [1, 2, 0]]] - V2[cand], axis=2).max(1)
            # Turk & Levoy's rule on the ring too: no triangle across a jump in range from the mast - the face's edge
            # against the ground behind or below it is an occluding edge, left open (an overhang does not reach down)
            rr = np.linalg.norm(V2[cand] - P, axis=2)
            jump = rr.max(1) - rr.min(1) > np.maximum(VIEW_PATCH_JUMP[0], VIEW_PATCH_JUMP[1] * rr.min(1) * st)
            ok = in_hole & ~patch_cover & mixed & (el_ <= VIEW_PATCH_RING_EDGE_M) & ~jump
            RF = cand[ok]
    rec["patch_triangles"] = int(len(PF))
    rec["ring_triangles"] = int(len(RF))
    NF = np.vstack([PF, RF]) if len(RF) else PF
    # turn every new triangle to face the mast
    n = np.cross(V2[NF[:, 1]] - V2[NF[:, 0]], V2[NF[:, 2]] - V2[NF[:, 0]])
    back = np.einsum("ij,ij->i", n, P - V2[NF].mean(1)) < 0
    NF[back] = NF[back][:, [0, 2, 1]]
    F2 = np.vstack([Fk, NF.astype(F.dtype)])
    used2 = np.unique(F2)                                        # the vertices only removed triangles held go
    m2 = -np.ones(len(V2), np.int64)
    m2[used2] = np.arange(len(used2))
    V2, F2 = V2[used2], m2[F2].astype(F.dtype)
    log.info("station mesh: %d rock face(s) from the range image %s - %d sheet triangles out, %d in (%d ring)",
             rec["faces"], "of the mast" if first else f"from {np.linalg.norm(P - P0):.1f} m away", rec["sheet_removed"],
             len(NF), rec["ring_triangles"])
    return V2, F2, rec


# 1.1.3 (Christian, 10 Dec 2026: "do not build surface as a height map.  That is the cause of all these issues.  Please
# reverse that architecture with the fix.  make direct decimation of the block mesh the new full-3D surface.  Decimate
# distant terrain more than close to the station's prime pivot"; and his principle of 11:35: "the full-3d surface should
# be a simplified version of the block mesh.  This simplification must not add problematic geometry like the spikes.  It
# should mainly fill holes smoothly and decrease triangle count far from the viewer.  Besides that, it should look a
# lot like the block mesh").  The one-sheet terrain of 1.0.5 (top_sheet: the mesh's top surface on a 2.5 cm grid of
# heights) cannot hold an overhang or a rock's side: under every ledge it drew needles and walls, and the steps added
# since to take them back (view_faces, view_face_patches, split_held_walls, relax_unsupported_walls) each moved the
# surface off the measured one.  Bell Island (Sol1454, bundle i) within 10 m, rpp.ibr.surface_checks: 1.10 m2 of steep
# surface on no block-mesh triangle, 47 such needles, 10 % of the block's measured surface not followed, 54 mm at the
# 99th percentile; the same block mesh decimated to the same count: 0, 0, 0 %, 2 mm.
SURFACE = (rpp_env.get("RPP_STATION_SURFACE") or "direct").strip().lower()      # "direct"; "sheet": the 1.0.5-1.1.2 terrain
DIRECT_MIN_PIECE_M2 = 0.02      # a piece of the mesh joined to nothing else and smaller than this is left out (a floater)
DIRECT_FLOAT_MAX_M2 = 0.25      # ... or smaller than this when it hangs DIRECT_AIR_M or more over the main piece (the
DIRECT_AIR_M = 0.30             #     mesh step has taken out the larger floaters; a rock's top that stands alone stays)
DIRECT_HIDDEN_FILL_M = 0.03     # a fill triangle this far or more under a measured one (straight up) fills no hole: left out
DIRECT_STEP = 0.5               # each decimation pass keeps this share (quadric error, in the range-scaled space)


# 1.1.4 (11 Dec 2026, the shell plan's step 1): the block mesh is Poisson per range zone (rpp.ibr.mesh.MESH_ZONES: 0-4,
# 4-12, 12-20, 20-30 m and beyond), each zone kept to ZONE_OVERLAP_M past its edges and the zones never joined.  The
# direct surface keeps the block mesh, so at 4, 12, 20 and 30 m two sheets overlap with open rims: thin cracks all
# round the station (Sol0052: about 4,000 m of open edge on the four circles against 1,900 m on every real hole
# together).  Here each circle's band (ZONE_SEAM_HALF_M either side) is cut out and the two clean rims are zipped
# together along the azimuth - only where both rims are there and close in height, so a real hole that reaches the
# circle stays open.
# OFF (12 Dec 2026, 06:00): on rough ground the zip refuses many sectors (Sol0477: 17.5 of 25.1 m joined at 4 m) but
# the 0.9 m band was cut away all round, so the seams opened into black rings (Sol0477, Sol0484_Z34: 300+ deg2 not
# drawn, 3.5 % holes).  To come back only with the cut limited to the sectors the zip joins.
STITCH_ZONE_SEAMS = False
ZONE_SEAM_HALF_M = 0.45          # the band cut out either side of a zone circle: past ZONE_OVERLAP_M (0.3 m) and the
#                                  other zone's triangles that end there (Sol0052: at 0.35 m its pieces still reached the cut)
ZONE_SEAM_REACH_M = 0.30         # a rim vertex lies within this outside the band
ZONE_SEAM_STEP_M = 0.25          # two neighbors on a rim farther apart than this (plus 1 % of the range) are not joined
ZONE_SEAM_RISE_M = 0.30          # nor a rim vertex to the other rim's when their heights differ by more than this (plus 2 %)
ZONE_SEAM_MAX_SLOPE_DEG = 45.0   # nor a strip triangle steeper than this that also rises more than ZONE_SEAM_WALL_M: a gap
ZONE_SEAM_WALL_M = 0.15          # stays open rather than become a wall (Sol0052: without it 8.6 % of the strips' area was
#                                  steeper than 45 deg, against 1.2 % of the block mesh at the circles - the start of the
#                                  spikes Christian asked never to see again).  Steep slivers a few cm high are kept: left
#                                  out, they open more cracks than they close


def _clip_cylinder(V: np.ndarray, F: np.ndarray, r: np.ndarray, rho: float, inside: bool):
    """The parts of the triangles ``F`` on one side of the vertical cylinder of radius ``rho`` (``r``: each vertex's
    horizontal distance): (new vertices (k, 3), triangles on V + new, rim edges (two indices on V + new each, the cut
    across every clipped triangle)).  A new vertex is made once per cut edge, so neighbors stay joined; its place is
    linear in the distance along the edge (the edges are centimeters)."""
    s = (r[F] <= rho) if inside else (r[F] >= rho)
    n_in = s.sum(axis=1)
    whole = F[n_in == 3]
    cut = F[(n_in == 1) | (n_in == 2)]
    sc = s[(n_in == 1) | (n_in == 2)]
    if not len(cut):
        return np.zeros((0, 3)), whole, np.zeros((0, 2), np.int64)
    # rotate each cut triangle so that its odd vertex (the one alone on its side) comes first
    odd = np.where(sc.sum(axis=1) == 1, np.argmax(sc, axis=1), np.argmin(sc, axis=1))
    idx = (odd[:, None] + np.arange(3)[None]) % 3
    T = np.take_along_axis(cut, idx, axis=1)
    lone_in = np.take_along_axis(sc, idx, axis=1)[:, 0]
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    ek = np.concatenate([np.sort(np.stack([a, b], 1), 1), np.sort(np.stack([a, c], 1), 1)])
    uk, inv = np.unique(ek, axis=0, return_inverse=True)
    inv = inv.ravel()
    ra, rb = r[uk[:, 0]], r[uk[:, 1]]
    w = np.clip((rho - ra) / np.where(np.abs(rb - ra) > 1e-12, rb - ra, 1e-12), 0.0, 1.0)
    NV = V[uk[:, 0]] * (1 - w)[:, None] + V[uk[:, 1]] * w[:, None]
    base = len(V)
    pab = base + inv[:len(T)]
    pac = base + inv[len(T):]
    tris = [whole]
    one = lone_in                                                # the lone vertex is kept: one triangle
    tris.append(np.stack([a[one], pab[one], pac[one]], 1))
    two = ~lone_in                                               # the two others are kept: a quad as two triangles
    tris.append(np.stack([pab[two], b[two], c[two]], 1))
    tris.append(np.stack([pab[two], c[two], pac[two]], 1))
    rim = np.stack([pab, pac], 1)
    return NV, np.concatenate(tris), rim


ZONE_SEAM_LAYER_M = 0.08         # a zone's Poisson surface has an underside 0.1 to 0.3 m below its top (Sol0052): only the
#                                  rim vertices within this of the highest at their azimuth are zipped (the top layer,
#                                  the one the viewer sees)


# True: every rim vertex of the top sheet, not one per bin (Sol0052: more fins, 1.9 % of the strip over 45 deg against 0.4 %)
ZONE_SEAM_ALL_TOP = False
ZONE_SEAM_LAYER_M_ALL = 0.05
ZONE_SEAM_BIN_M = 0.03           # the rim's upper edge: one vertex (the highest) every this much along the circle


def _top_layer(ids: np.ndarray, th: np.ndarray, h: np.ndarray, R: float) -> np.ndarray:
    """The rim's upper edge: in every ZONE_SEAM_BIN_M of the circle the highest rim vertex, if it is within
    ZONE_SEAM_LAYER_M of the highest in its wider neighborhood (so a bin that holds only the underside gives none).
    One vertex per bin makes the rim a single line along the azimuth: the zip between two such lines has no fins
    (Sol0052 at 20 m, where the top and the underside are under 10 cm apart: 5 to 10 cm high fins with the layers
    mixed)."""
    if not len(ids):
        return ids
    nb = max(8, int(np.ceil(2 * np.pi * R / ZONE_SEAM_BIN_M)))
    k = np.clip(((th[ids] + np.pi) / (2 * np.pi) * nb).astype(np.int64), 0, nb - 1)
    o = np.lexsort((-h[ids], k))                                 # by bin, highest first
    ks = k[o]
    first = np.r_[True, ks[1:] != ks[:-1]]
    best = ids[o[first]]
    kb = ks[first]
    wide = 5                                                     # the neighborhood: this many bins either side
    top = np.full(nb, -np.inf)
    top[kb] = h[best]
    from scipy.ndimage import maximum_filter1d
    env = maximum_filter1d(top, size=2 * wide + 1, mode="wrap")
    if not ZONE_SEAM_ALL_TOP:
        return best[h[best] >= env[kb] - ZONE_SEAM_LAYER_M]
    return ids[h[ids] >= np.maximum(env[k], h[ids]) - ZONE_SEAM_LAYER_M_ALL]


def _zip_rims(V, th, h, rim_a, rim_b, R: float, step: float, rise: float) -> Tuple[np.ndarray, float]:
    """The strip between two rims round a circle: their vertices in azimuth order, walked together; each step joins
    the vertex that comes next (on either rim) to the current pair, so every strip triangle shares an edge with the
    one before.  A step is left open where a rim's next vertex is farther than ``step`` from its last (a gap in that
    rim), where the two rims' current vertices are more than ``step`` apart along the circle, or where their heights
    differ by more than ``rise``.  -> (triangles (k, 3), length joined along the first rim, m)."""
    if not len(rim_a) or not len(rim_b):
        return np.zeros((0, 3), np.int64), 0.0
    A = _top_layer(np.unique(rim_a.ravel()), th, h, R)
    Bv = _top_layer(np.unique(rim_b.ravel()), th, h, R)
    if len(A) < 2 or len(Bv) < 2:
        return np.zeros((0, 3), np.int64), 0.0
    A = A[np.argsort(th[A], kind="stable")]
    Bv = Bv[np.argsort(th[Bv], kind="stable")]
    na, nb = len(A), len(Bv)
    tA = np.concatenate([th[A], th[A] + 2 * np.pi])             # once round, and the start again
    tB = np.concatenate([th[Bv], th[Bv] + 2 * np.pi])
    i = 0
    j = int(np.searchsorted(tB, tA[0]))
    j = max(0, min(j, nb - 1))
    out = []
    joined = 0.0
    ia_end = na                                                  # stop when rim A is once round
    guard = 2 * (na + nb) + 4
    while i < ia_end and guard > 0:
        guard -= 1
        a, b = A[i % na], Bv[j % nb]
        ta_next = tA[i + 1] if i + 1 < len(tA) else np.inf
        tb_next = tB[j + 1] if j + 1 < len(tB) else np.inf
        adv_a = ta_next <= tb_next
        if adv_a:
            a2 = A[(i + 1) % na]
            ok = (np.linalg.norm(V[a2] - V[a]) <= step and abs(tA[i] - tB[j]) * R <= step
                  and abs(h[a] - h[b]) <= rise and abs(h[a2] - h[b]) <= rise)
            if ok:
                out.append((a, a2, b))
                joined += float(np.linalg.norm(V[a2] - V[a]))
            i += 1
        else:
            b2 = Bv[(j + 1) % nb]
            ok = (np.linalg.norm(V[b2] - V[b]) <= step and abs(tA[i] - tB[j + 1]) * R <= step
                  and abs(h[a] - h[b]) <= rise and abs(h[a] - h[b2]) <= rise)
            if ok:
                out.append((a, b2, b))
            j += 1
    T = np.asarray(out, np.int64).reshape(-1, 3)
    if len(T):                                                   # once round can repeat the first steps: no duplicates
        T = np.unique(T, axis=0)
    return T, joined


def stitch_zone_seams(V: np.ndarray, F: np.ndarray, pivot, up, radii: Sequence[float],
                      half_m: float = ZONE_SEAM_HALF_M) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """(V, F, record): the mesh with each zone circle's band (``radii``, horizontal distance from the pivot, +-
    ``half_m``) cut out exactly on the two circles, and a strip of triangles zipping the two rims together along the
    azimuth.  The rims' vertices are new ones on the circles (the original vertices are kept and none moves).  A
    strip triangle is made only where both rims are there at that azimuth (ZONE_SEAM_STEP_M) and their heights agree
    (ZONE_SEAM_RISE_M): a real hole that reaches the circle stays open."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    P, u = np.asarray(pivot, float), _unit(up)
    e1 = _unit(np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0]))
    e2 = np.cross(u, e1)
    rec: Dict[str, Any] = {"radii_m": [float(R) for R in radii], "half_m": float(half_m), "seams": []}
    if not len(F) or not len(radii):
        return V, F, rec

    def polar(X):
        d = X - P
        x, y = d @ e1, d @ e2
        return np.hypot(x, y), np.arctan2(y, x), d @ u
    n_cut = 0
    for R in sorted(float(x) for x in radii):
        r, _, _ = polar(V)
        lo, hi = R - half_m, R + half_m
        rmin, rmax = r[F].min(axis=1), r[F].max(axis=1)
        clear = (rmax <= lo) | (rmin >= hi)
        touch = F[~clear]
        n_cut += int((~clear).sum())
        NV1, T1, rim1 = _clip_cylinder(V, touch, r, lo, inside=True)
        V = np.concatenate([V, NV1]) if len(NV1) else V
        r1 = np.concatenate([r, np.full(len(NV1), lo)]) if len(NV1) else r
        NV2, T2, rim2 = _clip_cylinder(V, touch, r1, hi, inside=False)
        V = np.concatenate([V, NV2]) if len(NV2) else V
        F = np.concatenate([F[clear], T1, T2])
        s: Dict[str, Any] = {"radius_m": R, "rim_edges": [int(len(rim1)), int(len(rim2))]}
        _, th, h = polar(V)
        step = ZONE_SEAM_STEP_M + 0.01 * R
        rise = ZONE_SEAM_RISE_M + 0.02 * R
        T, joined = _zip_rims(V, th, h, rim1, rim2, R, step, rise)
        if len(T):
            n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
            nn = np.linalg.norm(n, axis=1)
            hh = (V[T] - P) @ u
            tall = hh.max(axis=1) - hh.min(axis=1) > ZONE_SEAM_WALL_M
            flat = ((np.abs(n @ u) >= np.cos(np.radians(ZONE_SEAM_MAX_SLOPE_DEG)) * nn) | ~tall) & (nn > 0)
            s["steep_left_open"] = int((~flat).sum())
            T, n = T[flat], n[flat]
            dn = n @ u < 0
            T[dn] = T[dn][:, [0, 2, 1]]
            F = np.concatenate([F, T])
        s["triangles"] = int(len(T))
        if len(rim1):
            s["inner_rim_m"] = round(float(np.linalg.norm(V[rim1[:, 0]] - V[rim1[:, 1]], axis=1).sum()), 1)
        s["inner_rim_joined_m"] = round(joined, 1)
        s["arc_m"] = round(2 * np.pi * R, 1)
        rec["seams"].append(s)
    rec["triangles_touched"] = n_cut
    return V, F, rec


def _pieces(F: np.ndarray, n_vertices: int) -> np.ndarray:
    """The connected piece of every triangle (pieces share a vertex): labels (m,)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    F = np.asarray(F, np.int64)
    a = np.concatenate([F[:, 0], F[:, 1]])
    b = np.concatenate([F[:, 1], F[:, 2]])
    g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n_vertices, n_vertices))
    return connected_components(g, directed=False)[1][F[:, 0]]


def direct_surface(V: np.ndarray, F: np.ndarray, pivot, up, radius_m: float, target: int,
                   fill: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """The viewer's terrain as the block mesh itself, simplified: the triangles (V, F) - the mesh within the radius,
    without the rover model - less the fill that lies hidden under measured surface (``fill``: True on the mesh step's
    fill triangles) and less the small pieces joined to nothing; then quadric decimation to ``target`` triangles in
    passes, in the space scaled by the range from the pivot (:func:`_range_warp`: the triangles grow with the distance,
    most of them stay near the rover).  No vertex is created off the mesh's own surface beyond what the decimation's
    quadric error allows.  Returns (V, F, record)."""
    import open3d as o3d
    P, u = np.asarray(pivot, float), _unit(up)
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    rec: Dict[str, Any] = {"kind": "direct", "from": int(len(F))}
    if STITCH_ZONE_SEAMS:                                        # 1.1.4: the block mesh's zone circles joined (see above)
        from .mesh import MESH_ZONES
        radii = [float(z[1]) for z in MESH_ZONES if z[1] is not None and float(z[1]) < float(radius_m) - 1.0]
        n0 = len(F)
        if fill is not None:
            fill = np.asarray(fill, bool)
        if fill is not None:                                     # the cut re-forms the triangles near the circles: the
            d_ = V - P                                           # fill flags are kept for the triangles left whole
            rr = np.linalg.norm(d_ - np.outer(d_ @ u, u), axis=1)
            near = np.zeros(len(F), bool)
            for R in radii:
                near |= (rr[F].max(axis=1) > R - ZONE_SEAM_HALF_M) & (rr[F].min(axis=1) < R + ZONE_SEAM_HALF_M)
            fill_far = fill[~near]
        V, F2, srec = stitch_zone_seams(V, F, P, u, radii)
        if fill is not None:                                     # stitch_zone_seams keeps the untouched triangles first,
            fill = np.concatenate([fill_far, np.zeros(len(F2) - len(fill_far), bool)])     # in their order
        F = F2
        rec["zone_seams"] = dict(srec, triangles_before=int(n0), triangles_after=int(len(F)))
    keep = np.ones(len(F), bool)
    if fill is not None and fill.any() and (~fill).any():
        rc = _raycaster(V, F[~fill])
        c = V[F[fill]].mean(axis=1)
        t, _ = _cast(rc, c + u * 1e-4, np.broadcast_to(u, c.shape))
        hid = np.isfinite(t) & (t >= DIRECT_HIDDEN_FILL_M)
        keep[np.flatnonzero(fill)[hid]] = False
        rec["fill"] = {"triangles": int(fill.sum()), "hidden_under_measured_left_out": int(hid.sum())}
    F1 = F[keep]
    lab = _pieces(F1, len(V))
    T = V[F1]
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    _, inv = np.unique(lab, return_inverse=True)
    pa = np.bincount(inv, weights=area)
    main = int(np.argmax(pa))
    small = pa < DIRECT_MIN_PIECE_M2
    cand = np.flatnonzero((pa < DIRECT_FLOAT_MAX_M2) & ~small)
    floating = np.zeros(len(pa), bool)
    if len(cand):                                                # a larger piece is left out only when it hangs in the air
        rc = _raycaster(V, F1[inv == main])
        cm = np.isin(inv, cand)
        c = T[cm].mean(axis=1)
        t, _ = _cast(rc, c, np.broadcast_to(-u, c.shape))
        air = np.where(np.isfinite(t), t, 0.0)
        med = np.zeros(len(pa))
        cnt = np.bincount(inv[cm], minlength=len(pa))
        for k in cand:
            med[k] = float(np.median(air[inv[cm] == k])) if cnt[k] else 0.0
        floating[cand] = med[cand] > DIRECT_AIR_M
    drop = small | floating
    rec["pieces"] = {"pieces": int(len(pa)), "small_left_out": int(small.sum()), "floating_left_out": int(floating.sum()),
                     "left_out_m2": round(float(pa[drop].sum()), 3), "largest_m2": round(float(pa[main]), 1)}
    F1 = F1[~drop[inv]]
    used = np.unique(F1)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    V1, F1 = V[used], remap[F1]
    rec["cleaned"] = int(len(F1))
    passes = []
    target = int(target)
    while len(F1) > target and len(passes) < 16:
        goal = max(int(len(F1) * DIRECT_STEP), target)
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(_range_warp(V1, P)), o3d.utility.Vector3iVector(F1.astype(np.int32)))
        m = m.simplify_quadric_decimation(target_number_of_triangles=max(goal, 4))
        m.remove_degenerate_triangles()
        m.remove_unreferenced_vertices()
        n_in = len(F1)
        V1, F1 = _range_warp(np.asarray(m.vertices), P, back=True), np.asarray(m.triangles).astype(np.int64)
        passes.append({"from": int(n_in), "to": int(len(F1))})
        if len(F1) >= n_in:
            break
    rec.update(passes=passes, triangles=int(len(F1)))
    return V1, F1, rec


def terrain_mesh(scene, pivot, up, radius_m: float = RADIUS_M, target: int = TARGET_TRIANGLES, ceiling=None,
                 ceiling_key=None, support: Optional[np.ndarray] = None,
                 views: Optional[Sequence[Sequence[float]]] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """(V, F, record) of the scene's mesh within ``radius_m`` of the mast axis, without the rover model, simplified:
    as one sheet (1.0.5, :func:`top_sheet`), or - ``TOP_SHEET`` off, or the sheet failed - its triangles simplified."""
    from .mesh import decimate_and_smooth, horizontal_distance, keep_triangles
    V, F = np.asarray(scene.mesh_V, float), np.asarray(scene.mesh_F, np.int64)
    keep = np.ones(len(F), bool)
    rt = getattr(scene, "rover_triangles", None)
    if rt is not None:
        keep[rt[0]:rt[1]] = False
    near = horizontal_distance(V, pivot, up) <= float(radius_m)
    keep &= near[F].all(axis=1)
    live = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])     # 3 Dec 2026: the wall gate's
    keep &= live                                                                  # degenerate triangles (rpp.ibr.mesh)
    if not keep.any():
        raise ValueError(f"station mesh: no terrain within {radius_m:g} m of the mast axis")
    if SURFACE == "direct":
        try:
            key = ("direct", float(radius_m), int(target), tuple(np.round(np.asarray(pivot, float), 6)))
            cache = getattr(scene, "_top_sheet", None)
            if cache is not None and cache[0] == key:           # the terrain and the scape parts ask for the same surface
                Vt, Ft, top = cache[1]
            else:
                tt = getattr(scene, "terrain_triangles", None)
                fill = None
                if tt is not None:
                    fill = np.ones(len(F), bool)
                    fill[tt[0]:tt[1]] = False
                Vt, Ft, top = direct_surface(V, F[keep], pivot, up, radius_m, target, fill=None if fill is None else fill[keep])
                try:
                    scene._top_sheet = (key, (Vt, Ft, top))
                except Exception:                               # noqa: BLE001 - a scene that takes no attribute
                    pass
            if len(Ft):
                return Vt, Ft, {"triangles_within_radius": int(keep.sum()), "triangles": int(len(Ft)),
                                "radius_m": float(radius_m), "direct": top}
        except Exception as e:                                  # noqa: BLE001 - reported, then the sheet as before
            log.warning("station mesh: the direct surface failed (%s: %s) - the one-sheet terrain instead", type(e).__name__, e)
    if TOP_SHEET:
        try:
            tt = getattr(scene, "terrain_triangles", None)
            fill = None
            if tt is not None:
                fill = np.ones(len(F), bool)
                fill[tt[0]:tt[1]] = False
            wide = horizontal_distance(V, pivot, up) <= float(radius_m) + 0.5      # the sheet's rim has ground under it
            kw = wide[F].any(axis=1) & live
            if rt is not None:
                kw[rt[0]:rt[1]] = False
            key = (float(radius_m), int(target), TOP_STEP_M, TOP_RANGE_POWER, tuple(np.round(np.asarray(pivot, float), 6)),
                   ceiling_key, None if support is None else int(len(support)))
            cache = getattr(scene, "_top_sheet", None)
            if cache is not None and cache[0] == key:           # the terrain and the scape parts ask for the same sheet
                Vt, Ft, top = cache[1]
            else:
                Vt, Ft, top = top_sheet(V, F[kw], pivot, up, radius_m, target, fill=None if fill is None else fill[kw],
                                        ceiling=ceiling, support=support)
                if len(Ft):                                     # 1.1.2 z92: rock faces where the mast saw them
                    try:
                        Vt, Ft, top["view_faces"] = view_faces(Vt, Ft, support, pivot, up, views=views)
                    except Exception as e:                      # noqa: BLE001 - the sheet as it is
                        top["view_faces"] = {"failed": f"{type(e).__name__}: {e}"}
                if len(Ft):                                     # 1.1.2 z93: the faces from the mast's range image
                    try:
                        Vt, Ft, top["view_patches"] = view_face_patches(Vt, Ft, support, pivot, up, views=views)
                    except Exception as e:                      # noqa: BLE001 - the sheet as it is
                        top["view_patches"] = {"failed": f"{type(e).__name__}: {e}"}
                if len(Ft):                                     # 1.1.2 z95: held walls cut so the guard can act
                    try:
                        Vt, Ft, top["wall_split"] = split_held_walls(Vt, Ft, support, pivot, up)
                    except Exception as e:                      # noqa: BLE001 - the sheet as it is
                        top["wall_split"] = {"failed": f"{type(e).__name__}: {e}"}
                if len(Ft):                                     # 1.1.2 z84: no wall the MVS points do not carry
                    try:
                        Vt, top["wall_guard"] = relax_unsupported_walls(Vt, Ft, support, pivot, up)
                    except Exception as e:                      # noqa: BLE001 - the sheet as it is
                        top["wall_guard"] = {"failed": f"{type(e).__name__}: {e}"}
                try:
                    scene._top_sheet = (key, (Vt, Ft, top))
                except Exception:                               # noqa: BLE001 - a scene that takes no attribute
                    pass
            if len(Ft):
                return Vt, Ft, {"triangles_within_radius": int(keep.sum()), "triangles": int(len(Ft)),
                                "radius_m": float(radius_m), "top_sheet": top}
        except Exception as e:                                  # noqa: BLE001 - the mesh's own triangles, as before 1.0.5
            log.warning("station mesh: the one-sheet terrain failed (%s) - the mesh's triangles are simplified instead", e)
    V2, F2 = keep_triangles(V, F, keep)
    n0 = len(F2)
    V2, F2, rep = decimate_and_smooth(V2, F2, target_triangles=int(target), taubin_iterations=0)
    return np.asarray(V2, float), np.asarray(F2, np.int64), {"triangles_within_radius": int(n0), "triangles": int(len(F2)),
                                                            "radius_m": float(radius_m)}


def _raycaster(V: np.ndarray, F: np.ndarray):
    import open3d as o3d
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(np.asarray(V, np.float32)), o3d.core.Tensor(np.asarray(F, np.uint32)))
    return sc


def _cast(rc, o: np.ndarray, d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    import open3d as o3d
    rays = np.concatenate([np.broadcast_to(np.asarray(o, np.float32), np.shape(d)), np.asarray(d, np.float32)], axis=1)
    ans = rc.cast_rays(o3d.core.Tensor(np.ascontiguousarray(rays)))
    return ans["t_hit"].numpy().astype(np.float64), ans["primitive_ids"].numpy().astype(np.int64)


def triangle_normals(V: np.ndarray, F: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(unit normals, areas) of the triangles (the winding's normal)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    return n / np.maximum(ln, 1e-15)[:, None], 0.5 * ln


def test_points(V: np.ndarray, F: np.ndarray, shrink: float = 0.25) -> np.ndarray:
    """(m, 4, 3): the centroid and the three corners moved ``shrink`` of the way to it, per triangle."""
    tri = V[F]
    cen = tri.mean(axis=1)
    return np.concatenate([cen[:, None], tri + shrink * (cen[:, None] - tri)], axis=1)


UNDER_SHEET_M = 0.35            # 1.0.2: a triangle with the mesh this near straight above it lies under another sheet


def under_a_sheet(rc, pts: np.ndarray, up, max_m: float = UNDER_SHEET_M, off_m: float = 0.003) -> np.ndarray:
    """1.0.2: True where the mesh in ``rc`` lies within ``max_m`` straight above each point (k, 3) - the fill's
    underlay beneath the measured surface, the patch under the rover where the two overlap."""
    u = _unit(up)
    o = np.asarray(pts, float) + off_m * u
    t, _ = _cast(rc, o, np.broadcast_to(u, o.shape))
    return t < float(max_m)


def seen_from(rc, pts: np.ndarray, viewpoint: np.ndarray, tol_rel: float = 2e-3, tol_m: float = 2e-3) -> np.ndarray:
    """True where nothing of the mesh in ``rc`` lies between ``viewpoint`` and each point (k, 3)."""
    v = np.asarray(pts, float) - viewpoint
    r = np.linalg.norm(v, axis=1)
    t, _ = _cast(rc, viewpoint, v / np.maximum(r, 1e-12)[:, None])
    return ~(t < r * (1.0 - tol_rel) - tol_m)


# ------------------------------------------------------------------------------------------- the disc
def _theta_of_rho(rho: np.ndarray, rpx: float, theta_max: float, knee) -> np.ndarray:
    """The angle from straight down of a texel ``rho`` px from the map's center.  ``knee`` (0.99.32) = (angle, share):
    the angles up to it fill the share of the radius evenly, the rest - the sky, to the zenith - the remainder."""
    if not knee:
        return rho / rpx * theta_max
    tk, fr = float(knee[0]), float(knee[1])
    x = rho / rpx
    return np.where(x <= fr, x / fr * tk, tk + (np.clip(x, fr, 1.0) - fr) / (1.0 - fr) * (np.pi - tk))


def _rho_of_theta(th: np.ndarray, rpx: float, theta_max: float, knee) -> np.ndarray:
    if not knee:
        return th / theta_max * rpx
    tk, fr = float(knee[0]), float(knee[1])
    return rpx * np.where(th <= tk, th / tk * fr, fr + (th - tk) / (np.pi - tk) * (1.0 - fr))


def disc_dirs(rows: np.ndarray, cols: np.ndarray, size: int, rpx: float, theta_max: float, up, north, east, knee=None) -> Tuple[np.ndarray, np.ndarray]:
    """(unit directions (n, 3), texel radius (n,) px) of the texels (rows, cols) of the azimuthal map (see the module)."""
    c = size / 2.0
    dx = np.asarray(cols, float) + 0.5 - c
    dy = c - (np.asarray(rows, float) + 0.5)
    rho = np.hypot(dx, dy)
    th = _theta_of_rho(rho, rpx, theta_max, knee)
    ph = np.arctan2(dx, dy)
    s = np.sin(th)
    d = (np.cos(th)[:, None] * -_unit(up) + (s * np.sin(ph))[:, None] * _unit(east) + (s * np.cos(ph))[:, None] * _unit(north))
    return d, rho


def disc_uv(X: np.ndarray, C, size: int, rpx: float, theta_max: float, up, north, east, knee=None) -> np.ndarray:
    """Texture coordinates (0..1, v down from the top) of the points (n, 3) on the azimuthal map about C."""
    v = np.asarray(X, float) - np.asarray(C, float)
    r = np.linalg.norm(v, axis=1)
    v = v / np.maximum(r, 1e-12)[:, None]
    th = np.arccos(np.clip(v @ -_unit(up), -1.0, 1.0))
    ph = np.arctan2(v @ _unit(east), v @ _unit(north))
    rho = _rho_of_theta(th, rpx, theta_max, knee)
    c = size / 2.0
    return np.stack([(c + rho * np.sin(ph)) / size, (c - rho * np.cos(ph)) / size], axis=1)


# ------------------------------------------------------------------------------------------- the cells
def triangle_layout(V: np.ndarray, F: np.ndarray, normals: np.ndarray) -> Dict[str, np.ndarray]:
    """Each triangle laid flat in its own plane: "e1", "e2" (unit, in the plane; e1 along the first edge, e2 = n x e1),
    "a" (the first corner), "p" (m, 3, 2) the corners in (e1, e2) meters, "lo", "hi" (m, 2) their box."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1 = b - a
    e1 = e1 / np.maximum(np.linalg.norm(e1, axis=1), 1e-15)[:, None]
    e2 = np.cross(normals, e1)
    e2 = e2 / np.maximum(np.linalg.norm(e2, axis=1), 1e-15)[:, None]
    p = np.stack([np.zeros((len(F), 2)), np.stack([((b - a) * e1).sum(1), ((b - a) * e2).sum(1)], 1),
                  np.stack([((c - a) * e1).sum(1), ((c - a) * e2).sum(1)], 1)], axis=1)
    return {"e1": e1, "e2": e2, "a": a, "p": p, "lo": p.min(axis=1), "hi": p.max(axis=1)}


def cell_sizes(lay: Dict[str, np.ndarray], texel_m: float, gutter: int = GUTTER_PX, max_px: int = MAX_CELL_PX) -> Tuple[np.ndarray, np.ndarray]:
    """((m, 2) int cell width and height in texels, (m,) the texel size of each cell, m)."""
    ext = lay["hi"] - lay["lo"]
    s = np.full(len(ext), float(texel_m))
    big = ext.max(axis=1) / s > (max_px - 2 * gutter)
    s[big] = ext[big].max(axis=1) / (max_px - 2 * gutter)
    wh = np.ceil(ext / s[:, None]).astype(np.int64) + 1 + 2 * gutter
    return wh, s


def free_intervals(y0: int, y1: int, size: int, disc: Optional[Tuple[float, float]]) -> List[Tuple[int, int]]:
    """The column intervals [a, b) of the rows [y0, y1) that are clear of the disc (center, radius in px)."""
    if disc is None:
        return [(0, size)]
    c, R = disc
    lo, hi = float(y0), float(y1)
    dmin = 0.0 if lo <= c <= hi else min(abs(lo - c), abs(hi - c))
    if dmin >= R:
        return [(0, size)]
    half = float(np.sqrt(R * R - dmin * dmin))
    return [iv for iv in ((0, int(np.floor(c - half))), (int(np.ceil(c + half)), size)) if iv[1] > iv[0]]


def shelf_pack(wh: np.ndarray, size: int, disc: Optional[Tuple[float, float]] = None,
               reserved: Sequence[Tuple[int, int, int, int]] = ()) -> Optional[np.ndarray]:
    """(m, 2) top-left corners of the cells ``wh`` in a ``size`` square, shelves from the top, the tallest first, clear
    of the disc and of the ``reserved`` rectangles (x, y, w, h); None when they do not fit."""
    n = len(wh)
    pos = np.full((n, 2), -1, np.int64)
    order = np.argsort(-wh[:, 1], kind="stable")
    i, y = 0, 0
    while i < n:
        h = int(wh[order[i], 1])
        if y + h > size:
            return None
        ivs = free_intervals(y, y + h, size, disc)
        cut = []
        for a, b in ivs:                                        # the reserved rectangles split the intervals further
            parts = [(a, b)]
            for (rx, ry, rw, rh) in reserved:
                if ry < y + h and y < ry + rh:
                    nxt = []
                    for p0, p1 in parts:
                        if rx >= p1 or rx + rw <= p0:
                            nxt.append((p0, p1))
                        else:
                            nxt += [q for q in ((p0, rx), (rx + rw, p1)) if q[1] > q[0]]
                    parts = nxt
            cut += parts
        for a, b in cut:
            x = a
            while i < n and x + int(wh[order[i], 0]) <= b:
                pos[order[i]] = (x, y)
                x += int(wh[order[i], 0])
                i += 1
        y += h
    return pos


def layout_cells(lay: Dict[str, np.ndarray], areas: np.ndarray, size: int, disc: Optional[Tuple[float, float]] = None,
                 reserved: Sequence[Tuple[int, int, int, int]] = (), fill: float = 0.8) -> Dict[str, Any]:
    """The cells of the triangles of ``lay`` at the finest texel size that fits: {"pos", "wh", "s" (texel m per
    cell), "texel_m", "A" (m, 3, 3: texel center (x + 0.5, y + 0.5, 1) -> the point in the block), "uv" (m, 3, 2)}."""
    m = len(areas)
    if m == 0:
        return {"pos": np.zeros((0, 2), np.int64), "wh": np.zeros((0, 2), np.int64), "s": np.zeros(0), "texel_m": None,
                "A": np.zeros((0, 3, 3)), "uv": np.zeros((0, 3, 2))}
    free = size * size - (np.pi * disc[1] ** 2 if disc else 0.0) - sum(r[2] * r[3] for r in reserved)
    ext = lay["hi"] - lay["lo"]
    t = float(np.sqrt(max(2.2 * float((ext[:, 0] * ext[:, 1]).sum()), 1e-12) / max(fill * free, 1.0)))
    for _ in range(60):
        wh, s = cell_sizes(lay, t)
        pos = shelf_pack(wh, size, disc, reserved)
        if pos is not None:
            break
        t *= 1.12
    else:
        raise RuntimeError("station mesh: the cells do not fit the texture")
    g = GUTTER_PX
    ox = pos[:, 0] + g - lay["lo"][:, 0] / s                  # texel x of the plane's origin (corner a)
    oy = pos[:, 1] + g - lay["lo"][:, 1] / s
    A = np.zeros((m, 3, 3))
    A[:, :, 0] = lay["e1"] * s[:, None]
    A[:, :, 1] = lay["e2"] * s[:, None]
    A[:, :, 2] = lay["a"] - lay["e1"] * (ox * s)[:, None] - lay["e2"] * (oy * s)[:, None]
    px = ox[:, None] + lay["p"][:, :, 0] / s[:, None]
    py = oy[:, None] + lay["p"][:, :, 1] / s[:, None]
    uv = np.stack([px / size, py / size], axis=2)
    return {"pos": pos, "wh": wh, "s": s, "texel_m": float(t), "A": A, "uv": uv}


def band_cells(cells: Dict[str, Any], normals: np.ndarray, r0: int, r1: int) -> Dict[str, np.ndarray]:
    """The cells that meet the rows [r0, r1): {"rect" (k, 4) x, y, w, h, "A", "n"}.  1.0: of a chart layout
    (:func:`layout_charts`, "tri_map"), the band's texels by triangle instead: {"tmap" (r1 - r0, S) the band's own
    triangle numbers (-1: none), "tA" (k, 3, 3), "tn" (k, 3)}."""
    if cells.get("tri_map") is not None:
        rows = np.asarray(cells["tri_map"][r0:r1])
        ids = np.unique(rows[rows >= 0])
        tmap = np.full(rows.shape, -1, np.int32)
        tmap[rows >= 0] = np.searchsorted(ids, rows[rows >= 0])
        return {"rect": np.zeros((0, 4), np.int64), "A": np.zeros((0, 3, 3)), "n": np.zeros((0, 3)), "tmap": tmap,
                "tA": np.asarray(cells["tri_A"])[ids], "tn": np.asarray(normals)[ids]}
    if not len(cells["pos"]):
        return {"rect": np.zeros((0, 4), np.int64), "A": np.zeros((0, 3, 3)), "n": np.zeros((0, 3))}
    y, h = cells["pos"][:, 1], cells["wh"][:, 1]
    k = np.flatnonzero((y < r1) & (y + h > r0))
    return {"rect": np.concatenate([cells["pos"][k], cells["wh"][k]], axis=1), "A": cells["A"][k], "n": normals[k]}


# ------------------------------------------------------------------------------------------- the texels
def texture_rows(scene, sources: Sequence[Any], args: Dict[str, Any], r0: int, r1: int) -> Dict[str, Any]:
    """The rows [r0, r1) of a station mesh texture (the band of a worker, :mod:`rpp.ibr.parallel`): the fields of
    :data:`rpp.ibr.ods.BAND_FIELDS`, (r1 - r0, size) each."""
    from .ods import BAND_FIELDS, shade_rays
    S = int(args["size"])
    nrow = r1 - r0
    flat, O, D, FC = [], [], [], []
    dsc = args.get("disc")
    if dsc:
        rr, cc = np.mgrid[r0:r1, 0:S]
        d, rho = disc_dirs(rr.ravel(), cc.ravel(), S, dsc["rpx"], dsc["theta_max"], dsc["up"], dsc["north"], dsc["east"], knee=dsc.get("knee"))
        inside = rho <= dsc["rpx"] + GUTTER_PX
        flat.append(np.flatnonzero(inside))
        D.append(d[inside])
        O.append(np.broadcast_to(np.asarray(dsc["C"], float), (int(inside.sum()), 3)))
        FC.append(np.zeros(int(inside.sum()), bool))
    bc = args.get("cells") or {}
    off = float(args.get("offset_m", TERRAIN_OFFSET_M))
    for (x, y, w, h), A, n in zip(bc.get("rect", ()), bc.get("A", ()), bc.get("n", ())):
        ya, yb = max(int(y), r0), min(int(y + h), r1)
        if yb <= ya:
            continue
        yy, xx = np.mgrid[ya:yb, int(x):int(x + w)]
        q = np.stack([xx.ravel() + 0.5, yy.ravel() + 0.5, np.ones(xx.size)], axis=1)
        X = q @ np.asarray(A).T
        flat.append((yy.ravel() - r0) * S + xx.ravel())
        O.append(X + off * np.asarray(n))
        D.append(np.broadcast_to(-np.asarray(n, float), X.shape))
        FC.append(np.ones(len(X), bool))
    tm = bc.get("tmap")
    if tm is not None and len(bc.get("tA", ())):                # 1.0: a chart texel's point on its own triangle's plane
        yy, xx = np.nonzero(tm >= 0)
        tt = tm[yy, xx]
        q = np.stack([xx + 0.5, yy + r0 + 0.5, np.ones(len(xx))], axis=1)
        X = np.einsum("nij,nj->ni", np.asarray(bc["tA"])[tt], q)
        nn = np.asarray(bc["tn"], float)[tt]
        flat.append(yy * S + xx)
        O.append(X + off * nn)
        D.append(-nn)
        FC.append(np.full(len(X), bool(args.get("charts_facing")), bool))
    linear = bool(args.get("linear"))
    band: Dict[str, Any] = {"rgb": np.zeros((nrow * S, 3), np.float32 if linear else np.uint8),
                            "source": np.full(nrow * S, -1, np.int16), "label": np.zeros(nrow * S, np.uint8),
                            "range": np.zeros(nrow * S, np.float32), "hidden": np.zeros(nrow * S, bool),
                            "ground": np.zeros(nrow * S, bool), "rover": np.zeros(nrow * S, bool),
                            "rej_map": np.zeros(nrow * S, bool), "prov": np.zeros((nrow * S, 3), np.uint8),
                            "rejected": [0, 0], "neff": None}
    if flat:
        idx = np.concatenate(flat)
        o, d = np.concatenate(O).astype(float), np.concatenate(D).astype(float)
        fcs = np.concatenate(FC)
        only = args.get("only")
        if only is not None:                                     # 3 Dec 2026: only these texels (the shadow fill)
            sel = np.asarray(only, bool).ravel()[idx]
            idx, o, d, fcs = idx[sel], o[sel], d[sel], fcs[sel]
        fam = args.get("families")
        srcs = [s for s in sources if s.name[:1] in fam] if fam else list(sources)
        reg = args.get("regular_families") or ""                 # 3 Dec 2026: the Hazcams on the rover (ROVER_HAZCAM)
        fallback = bool(args.get("rover_fallback"))
        if fallback:                                             # 1.0.5: the station's own frames only (see rover_part)
            srcs = [s for s in srcs if not (getattr(s, "context", False) or getattr(s, "no_rover", False)
                                            or (getattr(s, "fill_only", False) and s.name[:1] not in reg))]
        if reg:
            srcs = _regular_for_rover(srcs, reg)
        if len(idx) and srcs:
            from . import ods as _ods
            keep_check = _ods.SURFACE_CHECK
            widened = []
            try:
                if fallback:                                     # ... with the rover mask's say widened (1.1.3: a
                    for s_ in srcs:                              # pixel within ROVER_NEAR_PX of hardware; before: the
                        if s_.rover_array() is not None:         # mask was not asked at all)
                            s_.sample_rover = _near_sampler(s_, ROVER_NEAR_PX)
                            widened.append(s_)
                wm = args.get("wall_min_cos", WALL_MIN_COS)
                res = shade_rays(scene, srcs, o, d, up=args.get("up", (0, 0, 1)), linear=linear,
                                 detail_one_frame=args.get("detail_one_frame", TERRAIN_DETAIL_ONE_FRAME),
                                 facing=fcs if wm else None, facing_min_cos=wm)
            finally:
                _ods.SURFACE_CHECK = keep_check
                for s_ in widened:
                    del s_.sample_rover                          # the class's own again
            for k in BAND_FIELDS:
                band[k][idx] = res[k]
            band["rejected"] = res["rejected"]
    for k in BAND_FIELDS:
        band[k] = band[k].reshape((nrow, S) + band[k].shape[1:])
    return band


# 1.1.3 (Christian, 9 Dec 2026, Van Zyl: "the plate [PERSEVERANCE] seems to be too wide in the 3D model and too much
# terrain gets projected onto it"): the rover's second coloring pass (rover_part, ROVER_UNMASKED_PASS) colors the
# model from a frame pixel only where the frame's rover mask calls it hardware or hardware lies within ROVER_NEAR_PX
# pixels (the thin parts and edges the mask misses).  Before it dropped the mask: the terrain beyond a plate the model
# draws too wide, or beyond an arm a few mm off, landed on the model.
ROVER_NEAR_PX = 1                 # 1.1.3 (Christian 9 Dec, "build the arm fix"): 4 px let half the arm's overhang take terrain


def _near_sampler(src, px: float):
    """``src.sample_rover`` widened: True where the rover mask holds the pixel or one within ``px`` of it (the pixel,
    then rings at px / 2 and px in eight directions)."""
    offs = [(0.0, 0.0)] + [(r * np.cos(a), r * np.sin(a)) for r in (px / 2.0, float(px)) for a in np.arange(8) * (np.pi / 4)]

    def sample(uv):
        rv = src.rover_array()
        if rv is None:
            return None
        uv = np.asarray(uv, float)
        H, W = rv.shape[:2]
        out = np.zeros(len(uv), bool)
        for du, dv in offs:
            i = np.clip(np.rint(uv[:, 0] + du).astype(int), 0, W - 1)
            j = np.clip(np.rint(uv[:, 1] + dv).astype(int), 0, H - 1)
            out |= rv[j, i]
        return out
    return sample


def render_texture(scene, sources: Sequence[Any], args: Dict[str, Any], pool=None, rows_per_chunk: int = 128) -> Dict[str, np.ndarray]:
    """{"rgb" (S, S, 3), "source" (S, S) int16} of a texture (``args`` as :func:`texture_rows` takes them, without
    "cells": ``args["all_cells"]`` and ``args["normals"]``)."""
    S = int(args["size"])
    spans = [(r0, min(S, r0 + rows_per_chunk)) for r0 in range(0, S, rows_per_chunk)]
    only = args.get("only")
    if only is not None:                                         # 3 Dec 2026: the rows holding wanted texels only
        spans = [(r0, r1) for r0, r1 in spans if np.asarray(only[r0:r1]).any()]
    base = {k: v for k, v in args.items() if k not in ("all_cells", "normals", "want_sky", "only")}
    per = [dict(base, cells=band_cells(args["all_cells"], args["normals"], r0, r1),
                **({"only": np.asarray(only[r0:r1], bool)} if only is not None else {})) for r0, r1 in spans]
    rgb = np.zeros((S, S, 3), np.float32 if args.get("linear") else np.uint8)
    src = np.full((S, S), -1, np.int16)
    sky = np.zeros((S, S), bool) if args.get("want_sky") else None      # 0.99.32: the far surface's texels
    hidden = np.zeros((S, S), bool) if only is not None else None       # the shadow fill: hidden views left out

    def here(todo):
        for r0, r1 in todo:
            yield r0, r1, texture_rows(scene, sources, per[spans.index((r0, r1))], r0, r1)

    bands = pool.run("texture", per, spans, S, S, bool(args.get("linear")), here, "texture") if pool is not None else here(spans)
    for r0, r1, band in bands:
        rgb[r0:r1] = band["rgb"]
        src[r0:r1] = band["source"]
        if hidden is not None:
            hidden[r0:r1] = band["hidden"]
        if sky is not None:                                      # 0.99.32: the sky's texels (not the far terrain's)
            from .raycast import LABEL_FAR                       # beyond the mesh and the plane: the sky and the far hills
            sky[r0:r1] = band["label"] == LABEL_FAR
    band = bands = None
    out = {"rgb": rgb, "source": src, "sky": sky}
    if hidden is not None:
        out["hidden"] = hidden
    return out


SKY_REF_EL_DEG = 15.0           # the sky's brightness: the far texels the frames colored above this elevation


def sky_texels(rgb: np.ndarray, far: np.ndarray, have: np.ndarray, in_disc: np.ndarray, size: int, rpx: float, knee) -> np.ndarray:
    """0.99.41: the texels of the fifth mode's texture that are sky.  ``far`` (the rays that met neither the mesh nor
    the ground plane) holds the sky AND the hills beyond the mesh, so it is not whitened whole: a far texel is sky
    when it is brighter than midway (in log) between the sky above SKY_REF_EL_DEG and the mesh's ground - or no frame
    colored it - and is joined through such texels to the zenith (the disc's rim).  Darker far texels (distant hills,
    a crater rim) keep their colors.  Without enough sky above SKY_REF_EL_DEG to measure: the far texels beyond the
    skyline's circle."""
    import cv2
    ax = (np.arange(size, dtype=np.float32) + 0.5 - size / 2.0) ** 2
    rho2 = ax[None, :] + ax[:, None]
    lum = rgb.mean(axis=2)
    r_ref = float(_rho_of_theta(np.array([np.pi / 2 + np.radians(SKY_REF_EL_DEG)]), rpx, np.pi, knee)[0])
    hi = far & have & (rho2 > np.float32(r_ref ** 2))
    ground = in_disc & have & ~far
    r_pole = float(_rho_of_theta(np.array([np.pi / 2 + np.radians(POLE_WHITE_EL_DEG)]), rpx, np.pi, knee)[0])
    if hi.sum() < 100 or ground.sum() < 100:
        return (far & (rho2 > np.float32((knee[1] * rpx + 1.0) ** 2))) | (in_disc & (rho2 > np.float32(r_pole ** 2)))
    cut = float(np.exp(0.5 * (np.log(max(float(np.median(lum[hi][::17])), 1e-6)) + np.log(max(float(np.median(lum[ground][::97])), 1e-6)))))
    like = (far & (~have | (lum > cut))).astype(np.uint8)
    del lum
    _, comp = cv2.connectedComponents(like, connectivity=8)
    ring = (rho2 > np.float32((rpx - 4.0) ** 2)) & (like > 0)      # the zenith: the disc's last texels
    ids = np.unique(comp[ring])
    # 0.99.52 (Christian, 20 Nov 2026: "the top pole in the ods and full 3d models are visible as a convergent
    # discolored point"): every texel above POLE_WHITE_EL_DEG is sky - the zenith is the disc's rim, one point
    out = np.isin(comp, ids[ids > 0]) | (in_disc & (rho2 > np.float32(r_pole ** 2)))
    # 0.99.52 (Christian, 20 Nov 2026: "the oeb enhanced tone skin has really bad sky artifacts" - a dark wavy band at the
    # frames' tops and patches afloat over the horizon, which the tone mapping brought out): beyond the skyline's
    # circle (the knee: the highest mesh plus its margin) every far texel is sky; inside it a far patch that is not
    # sky stays only when it stands on the ground (touches texels of the mesh) - a hill does, a floater does not
    out |= far & (rho2 > np.float32((knee[1] * rpx + 1.0) ** 2))
    rest = (far & ~out).astype(np.uint8)
    if rest.any():
        n, comp2 = cv2.connectedComponents(rest, connectivity=8)
        near = cv2.dilate(ground.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        stands = np.zeros(n, bool)
        stands[np.unique(comp2[near & (rest > 0)])] = True
        stands[0] = True
        out |= ~stands[comp2] & (rest > 0)
    if SKYLINE_ONE:
        out = one_skyline(rgb, out, far, have, in_disc, rho2, size, rpx, knee)
    return out


# 1.0 (Christian, 20 Nov 2026, Van Zyl: "the van zyl sky looks really bad here too" - the far hills' tops torn, white
# holes in them and hill patches standing in the sky; "Make sure to improve the horizon and sky boundary problem"):
# the white sky of the fifth mode's texture ends at ONE skyline - per SKYLINE_BIN_DEG of azimuth the highest texel that
# is not sky (the mesh, or a far hill), median filtered over SKYLINE_MEDIAN_BINS: above it every far texel is white,
# below it none is, and a far texel below it that was taken for sky takes the colors of the hills around it
SKYLINE_ONE = True
SKY_IMAGED = True                # 1.0.1: the sky as the frames show it (the panorama's own), not white - see smooth_sky
SKY_FEATHER_DEG = 1.5            # ... sharp to smoothed over this below the skyline's circle
SKY_SMOOTH_DEG = 3.0             # ... the Gaussian mean above it (the panoramas' enhanced views smooth their sky by 3 deg too)
SKYLINE_BIN_DEG = 0.25
SKYLINE_MEDIAN_BINS = 9          # 2.25 deg
SKYLINE_LOW_EL_DEG = -5.0        # the skyline is looked for above this elevation


def one_skyline(rgb: np.ndarray, sky: np.ndarray, far: np.ndarray, have: np.ndarray, in_disc: np.ndarray,
                rho2: np.ndarray, size: int, rpx: float, knee) -> np.ndarray:
    """The sky texels of :func:`sky_texels` made to end at one skyline (above); the far texels below it that were sky
    are filled from the hills (``rgb`` in place).  Returns the new sky mask."""
    from scipy.ndimage import median_filter
    lo = float(_rho_of_theta(np.array([np.pi / 2 + np.radians(SKYLINE_LOW_EL_DEG)]), rpx, np.pi, knee)[0])
    hi = (knee[1] * rpx + 1.0) if knee else rpx
    band = in_disc & (rho2 > np.float32(lo * lo)) & (rho2 < np.float32(hi * hi))
    ys, xs = np.nonzero(band & ~sky)
    if len(ys) < 100:
        return sky
    nb = int(round(360.0 / SKYLINE_BIN_DEG))
    c = size / 2.0

    def bins(yy, xx):
        return (((np.arctan2(c - (yy + 0.5), (xx + 0.5) - c) + np.pi) / (2 * np.pi) * nb).astype(np.int64)) % nb
    top = np.full(nb, lo, np.float64)
    np.maximum.at(top, bins(ys, xs), np.sqrt(rho2[ys, xs].astype(np.float64)))
    top = median_filter(top, size=SKYLINE_MEDIAN_BINS, mode="wrap")
    by, bx = np.nonzero(band | (far & in_disc & (rho2 >= np.float32(hi * hi))))
    above = np.sqrt(rho2[by, bx].astype(np.float64)) > top[bins(by, bx)]
    new = sky.copy()
    keep_far = far[by, bx]
    new[by[above & keep_far], bx[above & keep_far]] = True        # above the skyline: every far texel is sky
    new[by[~above], bx[~above]] = False                          # below it: none is
    holes = sky & ~new
    if holes.any():                                              # far texels below the skyline taken for sky: the hills'
        src = in_disc & have & ~new & ~holes                     # colors (all the texture's ground, pulled coarse to fine)
        push_pull(rgb, src, holes)
    log.info("station mesh: one skyline - %d far texels above it white, %d below it from the hills",
             int((new & ~sky).sum()), int(holes.sum()))
    return new


def pano_sky(pano: np.ndarray, azimuth0_deg: float, d: np.ndarray, up, north, east) -> np.ndarray:
    """1.0.2: the colors (n, 3) an equirectangular eye ``pano`` (row 0 the zenith, the left edge of column 0 at
    ``azimuth0_deg`` east of north) shows along the unit directions ``d`` (n, 3) - bilinear, wrapped in azimuth."""
    u, n_, e = _unit(up), _unit(north), _unit(east)
    H, W = pano.shape[:2]
    el = np.degrees(np.arcsin(np.clip(d @ u, -1.0, 1.0)))
    az = np.degrees(np.arctan2(d @ e, d @ n_))
    x = ((az - float(azimuth0_deg)) / 360.0 % 1.0) * W - 0.5
    y = np.clip((90.0 - el) / 180.0 * H - 0.5, 0.0, H - 1.0)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    xa, xb = x0 % W, (x0 + 1) % W
    ya, yb = y0, np.minimum(y0 + 1, H - 1)
    P = np.asarray(pano, np.float32)
    return (P[ya, xa, :3] * (1 - fx) + P[ya, xb, :3] * fx) * (1 - fy) + (P[yb, xa, :3] * (1 - fx) + P[yb, xb, :3] * fx) * fy


SKY_MODEL = True                # 1.0.5: above the skyline's circle the sky is a model of the panorama's (see sky_model)
SKY_MODEL_OUTLIER = 0.2         # a sky pixel this far (relative) from its row's median brightness is left out
SKY_MODEL_FADE_DEG = 12.0       # the sky's own color along the circle fades into the rows' color over this elevation


def sky_model(pano: np.ndarray, circle_el_deg: float) -> np.ndarray:
    """1.0.5 (Christian, 22 Nov 2026, Rockytop in the headset: "the top pole has artifacts in the sky" - a dark red
    patch by the zenith where the panorama has no sky of its own; Wildcat Ridge: a violet oval over the ridge, the
    sky the frames show beside the white the panorama fills in): the panorama's sky above ``circle_el_deg`` as a
    smooth model, (180, 360, 3) at one degree per pixel in the panorama's layout.

    * every degree of elevation has ONE color: the median of its pixels over all azimuths, without those that are
      empty or more than ``SKY_MODEL_OUTLIER`` off the row's brightness; a row with too few takes the row beneath;
    * along the circle the sky keeps the color the panorama has there in each direction (smoothed over azimuth), so
      it meets the imaged sky below the circle without a step, and that difference fades out over
      ``SKY_MODEL_FADE_DEG`` above it."""
    import cv2
    from scipy import ndimage as ndi
    P = np.ascontiguousarray(np.asarray(pano, np.float32)[..., :3])
    small = cv2.resize(P, (360, 180), interpolation=cv2.INTER_AREA).astype(np.float64)
    lum = small.sum(axis=2)
    ec = int(np.clip(round(90.0 - float(circle_el_deg)), 2, 178))        # the circle's row (row 0: the zenith)
    prof = np.full((180, 3), np.nan)
    for r in range(0, ec + 3):
        v = lum[r] > 0
        if v.sum() < 30:
            continue
        med = np.median(lum[r][v])
        inl = v & (np.abs(lum[r] - med) <= SKY_MODEL_OUTLIER * med)
        if inl.sum() >= 30:
            prof[r] = np.median(small[r][inl], axis=0)
    have = np.flatnonzero(np.isfinite(prof[:, 0]))
    if not len(have):
        raise ValueError("the panorama has no sky above the skyline's circle")
    for r in range(ec + 2, -1, -1):                              # an empty row: the row beneath it (toward the circle)
        if not np.isfinite(prof[r, 0]):
            below = have[have > r]
            prof[r] = prof[below.min()] if len(below) else prof[have.max()]
    prof[: ec + 3] = ndi.uniform_filter1d(prof[: ec + 3], size=5, axis=0, mode="nearest")
    # the sky's own color along the circle, by azimuth: a robust band just above it, smoothed around the compass
    band = small[max(ec - 3, 0): ec + 1]
    anchor = np.median(band, axis=0)                             # (360, 3)
    ref = prof[max(ec - 1, 0)]
    okc = (anchor.sum(axis=1) > 0) & (np.abs(anchor.sum(axis=1) - ref.sum()) <= 2 * SKY_MODEL_OUTLIER * ref.sum())
    delta = np.where(okc[:, None], anchor - ref, 0.0)
    wgt = ndi.gaussian_filter1d(okc.astype(float), 8.0, mode="wrap")
    delta = ndi.gaussian_filter1d(delta, 8.0, axis=0, mode="wrap") / np.maximum(wgt, 1e-3)[:, None] * (wgt > 0.05)[:, None]
    out = np.repeat(prof[:, None, :], 360, axis=1)
    rows = np.arange(180)
    fade = np.exp(-np.clip(ec - rows, 0, None) / float(SKY_MODEL_FADE_DEG))
    out += delta[None, :, :] * fade[:, None, None]
    return np.maximum(out, 0.0).astype(np.float32)


def eye_directions(d: np.ndarray, range_m: np.ndarray, eye_offset_m: float, up, north, east) -> np.ndarray:
    """1.1.0: the directions (n, 3) in which an ODS eye (its rays ``eye_offset_m`` to the side of the pivot: - left,
    + right) shows the points ``range_m`` along the unit directions ``d`` from the pivot (:func:`eye_azimuth_shift_deg`)."""
    u, n_, e = _unit(up), _unit(north), _unit(east)
    d = np.asarray(d, float)
    el = np.arcsin(np.clip(d @ u, -1.0, 1.0))
    az = np.arctan2(d @ e, d @ n_) + np.radians(eye_azimuth_shift_deg(range_m, eye_offset_m))
    return (np.cos(el) * np.sin(az))[:, None] * e + (np.cos(el) * np.cos(az))[:, None] * n_ + np.sin(el)[:, None] * u


def pano_fill(rgb: np.ndarray, have: np.ndarray, gap: np.ndarray, size: int, rpx: float, theta_max: float, knee,
              pano, frame, C=None, rc=None) -> int:
    """1.1.0 (see PANO_FILL): the ``gap`` texels (the disc's ground no frame colored) take the colors the panorama
    ``pano`` = (an eye, linear, in the texture's units; its azimuth0_deg[, the eye's offset from the pivot, m]) shows in
    their directions from C; ``have`` is set where they did, so the smearing fill leaves them.  ``frame`` = (up, north,
    east).  With the eye's offset, the terrain ``rc`` and C, each texel reads the eye where it shows the texel's ground
    point, not along the direction from C (the eye looks from beside the pivot: rpp.ibr.shell.EYE_PARALLAX).  Returns
    the texels filled."""
    ys_all, xs_all = np.nonzero(gap)
    n = 0
    img = np.asarray(pano[0])
    for k in range(0, len(ys_all), PANO_FILL_CHUNK):             # Sol1965: 37 million texels - in pieces
        ys, xs = ys_all[k:k + PANO_FILL_CHUNK], xs_all[k:k + PANO_FILL_CHUNK]
        try:
            d, _ = disc_dirs(ys, xs, size, rpx, theta_max, frame[0], frame[1], frame[2], knee=knee)
            d = np.asarray(d, float)
            off = float(pano[2]) if len(pano) > 2 and pano[2] else 0.0
            if off and rc is not None and C is not None:
                t, _ = _cast(rc, np.asarray(C, float), d)
                d = eye_directions(d, t, off, *frame)
            col = pano_sky(img, float(pano[1]), d, *frame)
        except Exception as e:                                   # noqa: BLE001 - then the smearing fill, as before
            log.warning("station mesh: the panorama did not fill the unseen ground (%s: %s)", type(e).__name__, e)
            return n
        ok = np.isfinite(col).all(axis=1) & (col.max(axis=1) > 0)
        rgb[ys[ok], xs[ok]] = col[ok].astype(rgb.dtype)
        have[ys[ok], xs[ok]] = True
        n += int(ok.sum())
    return n


def smooth_sky(rgb: np.ndarray, far: np.ndarray, size: int, rpx: float, knee, feather_deg: float = SKY_FEATHER_DEG,
               sigma_deg: float = SKY_SMOOTH_DEG, pano=None, frame=None) -> int:
    """1.0.1 (Christian, 21 Nov 2026: "use the panoramas own sky instead of white. Make sure that artifacts above the sky
    line are smoothed out"): the far texels (``far``: the sky and the hills beyond the mesh, colored by the frames or
    filled from them) keep their colors below the skyline's circle - the hills, as in the panorama - and above it are
    the far texels' own Gaussian mean (``sigma_deg`` at the circle's texel scale), which takes out the frames' edges
    and blemishes; the two are mixed over ``feather_deg`` below the circle.  ``rgb`` float in place.  Returns the
    texels changed.

    ``pano`` = (an eye of the station's panorama, linear, in the texture's units; its azimuth0_deg) with ``frame`` =
    (up, north, east): above the circle the texels take the PANORAMA'S sky in their direction, not the mean
    (Christian, 21 Nov 2026: "fix the streaks in the full-3d. it isn't an issue in the ods" - the panorama's sky is one
    smooth fit; the texture's own far texels, filled column by column where no frame saw the sky, ran as streaks to
    the zenith, tens of degrees wide - wider than any mean of a few degrees)."""
    import cv2
    if not knee or not far.any():
        return 0
    tk = float(knee[0])
    r1 = float(knee[1]) * rpx
    r0 = float(_rho_of_theta(np.array([tk - np.radians(feather_deg)]), rpx, np.pi, knee)[0])
    if not r1 > r0:
        return 0
    k = max(1, int(round(size / 1024.0)))                      # the mean at about 1024 px: the sky has no detail to keep
    n = size // k
    w = cv2.resize(far.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
    px_per_deg = (r1 / max(np.degrees(tk), 1e-6)) / k
    sig = float(max(sigma_deg * px_per_deg, 2.0))
    wb = cv2.GaussianBlur(w, (0, 0), sig)
    ys, xs = np.nonzero(far)
    c = size / 2.0
    rho = np.hypot(xs + 0.5 - c, c - (ys + 0.5))
    t = np.clip((rho - r0) / (r1 - r0), 0.0, 1.0).astype(np.float32)
    m = t > 0
    if not m.any():
        return 0
    ys, xs, t = ys[m], xs[m], t[m]
    t = t * t * (3.0 - 2.0 * t)                                 # smoothstep
    if pano is not None and frame is not None:
        try:
            d, _ = disc_dirs(ys, xs, size, rpx, np.pi, frame[0], frame[1], frame[2], knee=knee)
            src = pano[0]
            if SKY_MODEL:                                        # 1.0.5: not the panorama's pixels - a model of its sky
                try:
                    src = sky_model(pano[0], float(np.degrees(tk)) - 90.0)
                except Exception as e:                           # noqa: BLE001 - the panorama's own pixels
                    log.warning("station mesh: no model of the panorama's sky (%s) - its own pixels", e)
            col = pano_sky(src, float(pano[1]), np.asarray(d, float), *frame)
            ok = np.isfinite(col).all(axis=1) & (col.max(axis=1) > 0)
            t = np.where(ok, t, 0.0).astype(np.float32)          # where the panorama has nothing, the texel stays
            rgb[ys, xs] = rgb[ys, xs] * (1.0 - t[:, None]) + np.nan_to_num(col).astype(np.float32) * t[:, None]
            return int((t > 0).sum())
        except Exception as e:                                   # noqa: BLE001 - then the mean, as before
            log.warning("station mesh: the panorama's sky was not used (%s: %s) - the far texels' mean instead", type(e).__name__, e)
    gx, gy = np.clip(xs // k, 0, n - 1), np.clip(ys // k, 0, n - 1)
    den = np.maximum(wb[gy, gx], 1e-6)
    for ch in range(3):
        a = cv2.resize(np.where(far, rgb[..., ch], 0.0).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
        mean = cv2.GaussianBlur(a, (0, 0), sig)[gy, gx] / den
        rgb[ys, xs, ch] = rgb[ys, xs, ch] * (1.0 - t) + mean * t
    return int(len(ys))


def nadir_patch(gap: np.ndarray, center_px: int = None) -> np.ndarray:
    """1.1.3 (see NADIR_SMOOTH): the texels of ``gap`` (the disc's unseen ground) joined to those within
    ``center_px`` of the texture's center - the ground under the rover.  An empty mask when the center is seen."""
    import cv2
    center_px = NADIR_CENTER_PX if center_px is None else int(center_px)
    n = gap.shape[0]
    c = n // 2
    r = max(1, center_px)
    win = gap[max(0, c - r):c + r + 1, max(0, c - r):c + r + 1]
    if not win.any():
        return np.zeros(gap.shape, bool)
    nl, lab = cv2.connectedComponents(gap.astype(np.uint8), connectivity=8)
    ids = np.unique(lab[max(0, c - r):c + r + 1, max(0, c - r):c + r + 1])
    ids = ids[ids > 0]
    return np.isin(lab, ids) if len(ids) else np.zeros(gap.shape, bool)


def smooth_nadir(rgb: np.ndarray, patch: np.ndarray, sigma_frac: float = None, sigma_min_px: float = None,
                 feather_frac: float = None) -> Dict[str, Any]:
    """1.1.3 (see NADIR_SMOOTH): the ``patch`` texels (already filled from their rim) replaced by a wide Gaussian of
    the texture about them (the rim's seen texels take part), mixed in over a feather from the patch's edge: an even
    tone with no radial streaks.  ``rgb`` float (H, W, 3) in place.  Returns a record."""
    import cv2
    sigma_frac = NADIR_SIGMA_FRAC if sigma_frac is None else float(sigma_frac)
    sigma_min_px = NADIR_SIGMA_MIN_PX if sigma_min_px is None else float(sigma_min_px)
    feather_frac = NADIR_FEATHER_FRAC if feather_frac is None else float(feather_frac)
    npx = int(patch.sum())
    if not npx:
        return {"texels": 0}
    r_eq = float(np.sqrt(npx / np.pi))
    sig = max(sigma_min_px, sigma_frac * r_eq)
    ys, xs = np.nonzero(patch)
    pad = int(np.ceil(3 * sig)) + 2
    y0, y1 = max(0, ys.min() - pad), min(patch.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(patch.shape[1], xs.max() + pad + 1)
    sub = rgb[y0:y1, x0:x1].astype(np.float32)
    pm = patch[y0:y1, x0:x1]
    k = max(1, int(sig // 8))                                   # the blur at a coarser grid: the tone has no detail
    h, w = sub.shape[:2]
    small = cv2.resize(sub, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (0, 0), sig / k)
    blur = cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR)
    d = cv2.distanceTransform(pm.astype(np.uint8), cv2.DIST_L2, 5)
    feather = max(1.0, feather_frac * r_eq)
    t = np.clip(d / feather, 0.0, 1.0)
    t = (t * t * (3.0 - 2.0 * t))[..., None]
    out = sub * (1.0 - t) + blur * t
    sub[pm] = out[pm]
    rgb[y0:y1, x0:x1] = sub.astype(rgb.dtype)
    return {"texels": npx, "radius_px": round(r_eq, 1), "sigma_px": round(sig, 1), "feather_px": round(feather, 1)}


def push_pull(rgb: np.ndarray, have: np.ndarray, region: np.ndarray) -> np.ndarray:
    """The texels of ``region`` that are not ``have`` filled from the ones that are, coarse to fine (a pull-push
    pyramid); ``rgb`` float (H, W, 3) changed in place.  Returns the texels filled."""
    import cv2
    todo = region & ~have
    if not todo.any() or not have.any():
        return np.zeros(have.shape, bool)
    w = have.astype(np.float32)
    a = rgb.astype(np.float32) * w[..., None]
    pyr = [(a, w)]
    while min(pyr[-1][1].shape) > 8:
        a_, w_ = pyr[-1]
        size = (max(1, w_.shape[1] // 2), max(1, w_.shape[0] // 2))
        pyr.append((cv2.resize(a_, size, interpolation=cv2.INTER_AREA), cv2.resize(w_, size, interpolation=cv2.INTER_AREA)))
    a_, w_ = pyr[-1]
    mean = (rgb[have].mean(axis=0) if have.any() else np.zeros(3)).astype(np.float32)
    cur = np.where(w_[..., None] > 1e-6, a_ / np.maximum(w_, 1e-6)[..., None], mean)   # a coarsest cell without data: the mean
    for a_, w_ in reversed(pyr[:-1]):
        up_ = cv2.resize(cur, (w_.shape[1], w_.shape[0]), interpolation=cv2.INTER_LINEAR)
        k = np.clip(w_, 0, 1)[..., None]
        cur = np.where(w_[..., None] > 1e-6, a_ / np.maximum(w_, 1e-6)[..., None], 0) * k + up_ * (1 - k)
    rgb[todo] = cur[todo]
    return todo


def fill_cells(rgb: np.ndarray, have: np.ndarray, cells: Dict[str, Any], default: Sequence[float]) -> int:
    """A cell's texels no frame colored take the mean of its colored ones (``default`` where it has none)."""
    n = 0
    for (x, y), (w, h) in zip(cells["pos"], cells["wh"]):
        sl = (slice(int(y), int(y + h)), slice(int(x), int(x + w)))
        hv = have[sl]
        if hv.all():
            continue
        col = rgb[sl][hv].mean(axis=0) if hv.any() else np.asarray(default, np.float32)
        blk = rgb[sl]
        blk[~hv] = col
        n += int((~hv).sum())
    return n


# 1.1.0 (Christian, 2 Dec 2026, Sol1965 Marble Mountain: "Why is this region blurry with a sharp line?"): the full 3D
# texture's disc texels that no frame colored (17.6 % of Sol1965's disc, a band of ground 10-35 m out) were smeared in
# from their seen edges (push_pull) - blurry, with a sharp line where the frames' texels begin - though the station's
# panorama shows that ground sharp.  The disc is the view from C, the panorama the view from the pivot (C, 0 m above
# it): such a texel takes the panorama's pixel in its direction first, and only what neither has is smeared in
PANO_FILL = True
PANO_FILL_CHUNK = 4_000_000
GROW_COLORS = True              # 1.0.5: a cell's texels no frame colored take colors grown in from the patch's seen edges
# 1.1.3 (Christian, 11 Dec 2026, Sol0052 "the center of the full-3d textures have a star pattern. Why is this?"):
# the disc's center is the ground under the rover (0-1.5 m from the pivot), which no frame sees.  PANO_FILL gave it
# the panorama's nadir, itself filled column by column - and the panorama's columns are the disc's radii, so the
# fill came out as a star.  The unseen patch about the center (NADIR_SMOOTH) does not read the panorama: it is
# filled from its seen rim and then smoothed (a Gaussian NADIR_SIGMA_FRAC of the patch's equivalent radius, at
# least NADIR_SIGMA_MIN_PX), mixed in over NADIR_FEATHER_FRAC of that radius from the rim: one even ground tone.
NADIR_SMOOTH = True
NADIR_CENTER_PX = 6             # the patch is the unseen ground touching this many texels about the disc's center
NADIR_SIGMA_FRAC = 0.35
NADIR_SIGMA_MIN_PX = 8.0
NADIR_FEATHER_FRAC = 0.25


def _bilinear(rgb: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``rgb`` (H, W, 3) at the texel coordinates (x, y) of texel centers (x + 0.5 is a center), bilinear."""
    H, W = rgb.shape[:2]
    x = np.clip(np.asarray(x, float) - 0.5, 0, W - 1.001)
    y = np.clip(np.asarray(y, float) - 0.5, 0, H - 1.001)
    x0, y0 = x.astype(np.int64), y.astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return ((1 - fy) * ((1 - fx) * rgb[y0, x0] + fx * rgb[y0, x0 + 1])
            + fy * ((1 - fx) * rgb[y0 + 1, x0] + fx * rgb[y0 + 1, x0 + 1]))


def grown_vertex_colors(F: np.ndarray, vis: np.ndarray, color: np.ndarray, default: Sequence[float]) -> np.ndarray:
    """Colors (n, 3) for all the vertices: ``color`` at the vertices of the visible triangles (``vis``), and over the
    hidden triangles' other vertices the harmonic interpolation of those - every free vertex the mean of its
    neighbors along the hidden triangles' edges.  A patch that touches no visible triangle takes ``default``."""
    from scipy.sparse import coo_matrix, identity
    from scipy.sparse.linalg import spsolve
    n = len(color)
    out = np.asarray(color, np.float64).copy()
    fixed = np.zeros(n, bool)
    fixed[np.unique(F[vis])] = True
    Fh = F[~vis]
    free = np.unique(Fh)
    free = free[~fixed[free]]
    if not len(free):
        return out
    idx = np.full(n, -1, np.int64)
    idx[free] = np.arange(len(free))
    E = np.concatenate([Fh[:, [0, 1]], Fh[:, [1, 2]], Fh[:, [2, 0]]]).astype(np.int64)
    ke = np.unique(np.concatenate([E[:, 0] * np.int64(n) + E[:, 1], E[:, 1] * np.int64(n) + E[:, 0]]))    # each neighbor once
    E = np.stack([ke // n, ke % n], axis=1)
    E = E[idx[E[:, 0]] >= 0]
    to_free = idx[E[:, 1]] >= 0
    m = len(free)
    eps = 1e-4                                                  # a weak pull to the default: an island has a solution
    deg = np.bincount(idx[E[:, 0]], minlength=m).astype(np.float64)
    A = (coo_matrix((np.r_[deg, -np.ones(int(to_free.sum()))],
                     (np.r_[np.arange(m), idx[E[to_free, 0]]], np.r_[np.arange(m), idx[E[to_free, 1]]])), shape=(m, m)).tocsc()
         + eps * identity(m, format="csc"))
    b = eps * np.tile(np.asarray(default, np.float64), (m, 1))
    np.add.at(b, idx[E[~to_free, 0]], out[E[~to_free, 1]])
    out[free] = np.stack([spsolve(A, b[:, k]) for k in range(3)], axis=1)
    return out


def grow_cells(rgb: np.ndarray, have: np.ndarray, cells: Dict[str, Any], corner_colors: np.ndarray) -> int:
    """1.0.5 (Christian, 21 Nov 2026, Van Zyl: flat, jagged shards on the ground behind rocks): a cell's texels no
    frame colored take the color interpolated between its triangle's corners (``corner_colors`` (m, 3, 3), from
    :func:`grown_vertex_colors`), not one flat color per cell - neighboring hidden triangles then agree along their
    shared edges and with the seen surface around the patch.  Returns the texels colored."""
    n = 0
    size = rgb.shape[0]
    if cells.get("tri_map") is not None:                        # 4 Dec 2026: a chart layout - each texel by its triangle
        tm = cells["tri_map"]
        UV = np.asarray(cells["uv"]) * size
        for (x, y), (w, h) in zip(cells["pos"], cells["wh"]):
            sl = (slice(int(y), int(y + h)), slice(int(x), int(x + w)))
            hv = have[sl]
            if hv.all():
                continue
            yy, xx = np.nonzero(~hv)
            t = tm[sl][yy, xx]
            ok = t >= 0
            yy, xx, t = yy[ok], xx[ok], t[ok]
            if not len(t):
                continue
            p = UV[t]                                            # (k, 3, 2)
            px, py = xx + int(x) + 0.5, yy + int(y) + 0.5
            d = (p[:, 1, 1] - p[:, 2, 1]) * (p[:, 0, 0] - p[:, 2, 0]) + (p[:, 2, 0] - p[:, 1, 0]) * (p[:, 0, 1] - p[:, 2, 1])
            dd = np.where(np.abs(d) < 1e-9, 1.0, d)
            w0 = ((p[:, 1, 1] - p[:, 2, 1]) * (px - p[:, 2, 0]) + (p[:, 2, 0] - p[:, 1, 0]) * (py - p[:, 2, 1])) / dd
            w1 = ((p[:, 2, 1] - p[:, 0, 1]) * (px - p[:, 2, 0]) + (p[:, 0, 0] - p[:, 2, 0]) * (py - p[:, 2, 1])) / dd
            wgt = np.clip(np.stack([w0, w1, 1.0 - w0 - w1], 1), 0.0, 1.0)
            wgt[np.abs(d) < 1e-9] = 1.0 / 3.0
            wgt /= np.maximum(wgt.sum(1), 1e-9)[:, None]
            col = np.einsum("kj,kjc->kc", wgt, corner_colors[t])
            blk = rgb[sl]
            blk[yy, xx] = col.astype(rgb.dtype)
            n += len(yy)
        return n
    for k, ((x, y), (w, h)) in enumerate(zip(cells["pos"], cells["wh"])):
        sl = (slice(int(y), int(y + h)), slice(int(x), int(x + w)))
        hv = have[sl]
        if hv.all():
            continue
        p = cells["uv"][k] * size                               # the corners in texels
        d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
        yy, xx = np.nonzero(~hv)
        if abs(d) < 1e-9:
            col = corner_colors[k].mean(axis=0)[None]
        else:
            px, py = xx + int(x) + 0.5, yy + int(y) + 0.5
            w0 = ((p[1, 1] - p[2, 1]) * (px - p[2, 0]) + (p[2, 0] - p[1, 0]) * (py - p[2, 1])) / d
            w1 = ((p[2, 1] - p[0, 1]) * (px - p[2, 0]) + (p[0, 0] - p[2, 0]) * (py - p[2, 1])) / d
            wgt = np.clip(np.stack([w0, w1, 1.0 - w0 - w1], 1), 0.0, 1.0)      # the gutter: the nearest of the triangle
            wgt /= np.maximum(wgt.sum(1), 1e-9)[:, None]
            col = wgt @ corner_colors[k]
        blk = rgb[sl]
        blk[yy, xx] = col.astype(rgb.dtype)
        n += len(yy)
    return n


# ------------------------------------------------------------------------------------------- charts (1.0)
def _adjacency(F: np.ndarray, V: np.ndarray, weld_m: float = WELD_M) -> List[List[int]]:
    """For each triangle, the triangles that share an edge with it (vertices within ``weld_m`` are one)."""
    q = np.round(np.asarray(V, float) / weld_m).astype(np.int64)
    _, wid = np.unique(q, axis=0, return_inverse=True)
    Fw = wid.reshape(-1)[F]
    e = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]])
    e.sort(axis=1)
    tri = np.tile(np.arange(len(F)), 3)
    key = e[:, 0] * (int(Fw.max()) + 1) + e[:, 1]
    o = np.argsort(key, kind="stable")
    key, tri = key[o], tri[o]
    adj: List[List[int]] = [[] for _ in range(len(F))]
    cut = np.flatnonzero(np.diff(key)) + 1
    for grp in np.split(tri, cut):
        if 2 <= len(grp) <= 4:                                  # an edge of two (a seam of a few, at most)
            for i in grp:
                adj[int(i)].extend(int(j) for j in grp if j != i)
    return adj


def _clean_normals(normals: np.ndarray) -> np.ndarray:
    """1.0 (Van Zyl, 20 Nov 2026: "the station mesh's part was not made (OverflowError: int too big to convert)"): a
    triangle of no area has no normal (0 or NaN) - it takes +z, so its chart's size is not NaN."""
    nk = np.nan_to_num(np.asarray(normals, float), nan=0.0, posinf=0.0, neginf=0.0)
    bad = np.linalg.norm(nk, axis=1) < 1e-12
    if bad.any():
        nk = nk.copy()
        nk[bad] = (0.0, 0.0, 1.0)
    return nk


def _plane_basis(n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = np.nan_to_num(np.asarray(n, float))
    if float(np.linalg.norm(n)) < 1e-12:
        n = np.array([0.0, 0.0, 1.0])
    a = np.asarray(n, float) / max(float(np.linalg.norm(n)), 1e-15)
    h = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(a, h)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def triangle_charts(V: np.ndarray, F: np.ndarray, normals: np.ndarray, areas: np.ndarray, max_deg: float = CHART_MAX_DEG,
                    max_m: float = CHART_MAX_M) -> List[Dict[str, Any]]:
    """Charts of triangles: grown from the largest triangle not yet in one, over shared edges, while a triangle faces
    within ``max_deg`` of the first one's ``normals`` (the side that is seen) and the chart, projected along that
    normal, stays within ``max_m``.  Each chart: {"tris" (list), "axis" (3,), "u", "v" (its plane's axes, the longer
    side along u)}.  A chart that folds over itself in projection (its triangles cover more than its outline) is
    split into one chart per triangle."""
    from collections import deque
    import cv2
    m = len(F)
    if m == 0:
        return []
    VF = np.asarray(V, float)[np.asarray(F)]                     # (m, 3, 3)
    nk = _clean_normals(normals)
    adj = _adjacency(np.asarray(F), V)
    cosmax = float(np.cos(np.radians(max_deg)))
    owner = np.full(m, -1, np.int64)
    charts: List[Dict[str, Any]] = []
    for s in np.argsort(-np.asarray(areas), kind="stable"):
        s = int(s)
        if owner[s] >= 0:
            continue
        ax = nk[s] / max(float(np.linalg.norm(nk[s])), 1e-15)
        u, v = _plane_basis(ax)
        P = VF[s]
        lo = np.array([float((P @ u).min()), float((P @ v).min())])
        hi = np.array([float((P @ u).max()), float((P @ v).max())])
        cid = len(charts)
        owner[s] = cid
        tris = [s]
        todo = deque([s])
        while todo:
            t_ = todo.popleft()
            for nb in adj[t_]:
                if owner[nb] >= 0 or float(nk[nb] @ ax) < cosmax:
                    continue
                Q = VF[nb]
                qu, qv = Q @ u, Q @ v
                nlo = np.minimum(lo, (qu.min(), qv.min()))
                nhi = np.maximum(hi, (qu.max(), qv.max()))
                if float((nhi - nlo).max()) > max_m:
                    continue
                lo, hi = nlo, nhi
                owner[nb] = cid
                tris.append(nb)
                todo.append(nb)
        charts.append({"tris": tris, "axis": ax, "u": u, "v": v})
    out: List[Dict[str, Any]] = []
    for c in charts:
        tris = np.asarray(c["tris"])
        P2 = np.stack([VF[tris] @ c["u"], VF[tris] @ c["v"]], axis=-1)        # (k, 3, 2)
        if len(tris) >= 3:                                                   # the longer side along u
            X = P2.reshape(-1, 2) - P2.reshape(-1, 2).mean(axis=0)
            w_, vec = np.linalg.eigh(X.T @ X)
            d = vec[:, int(np.argmax(w_))]
            u2 = d[0] * c["u"] + d[1] * c["v"]
            c["u"], c["v"] = u2, np.cross(c["axis"], u2)
            P2 = np.stack([VF[tris] @ c["u"], VF[tris] @ c["v"]], axis=-1)
            lo2 = P2.reshape(-1, 2).min(axis=0)
            ext = float((P2.reshape(-1, 2).max(axis=0) - lo2).max())
            px = max(ext / 256.0, 1e-6)
            sz = (np.ceil((P2.reshape(-1, 2).max(axis=0) - lo2) / px).astype(int) + 3)
            img = np.zeros((int(sz[1]), int(sz[0])), np.uint8)
            pts = [np.round(((p - lo2) / px + 1.0) * 16).astype(np.int32) for p in P2]
            cv2.fillPoly(img, pts, 1, shift=4)
            e1, e2 = P2[:, 1] - P2[:, 0], P2[:, 2] - P2[:, 0]
            proj = float(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / 2.0) / (px * px)
            if proj > (1.0 + CHART_OVERLAP_TOL) * float(img.sum()) + 4.0:       # folds over itself: one chart per triangle
                for t_ in tris:
                    u_, v_ = _plane_basis(nk[t_])
                    out.append({"tris": [int(t_)], "axis": nk[t_] / max(float(np.linalg.norm(nk[t_])), 1e-15), "u": u_, "v": v_})
                continue
        out.append(c)
    return out


def layout_charts(V: np.ndarray, F: np.ndarray, normals: np.ndarray, areas: np.ndarray, size: int,
                  reserved: Sequence[Tuple[int, int, int, int]] = (), fill: float = 0.8,
                  max_deg: float = CHART_MAX_DEG, max_m: float = CHART_MAX_M,
                  disc: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
    """The triangles of (V, F) in charts (:func:`triangle_charts`), packed into a ``size`` square at the finest texel
    size that fits: {"pos", "wh" (the charts' rectangles), "s" (texel m per chart), "texel_m", "uv" (m, 3, 2),
    "tri_A" (m, 3, 3: a texel center (x + 0.5, y + 0.5, 1) -> the point on the triangle's own plane under it),
    "tri_map" (size, size) int32 (the triangle each texel of a chart's rectangle takes its point from: the one it is in,
    else the nearest; -1 outside the charts), "charts" (the number), "chart_of" (m,)}."""
    import cv2
    m = len(F)
    empty = {"pos": np.zeros((0, 2), np.int64), "wh": np.zeros((0, 2), np.int64), "s": np.zeros(0), "texel_m": None,
             "uv": np.zeros((0, 3, 2)), "tri_A": np.zeros((0, 3, 3)), "tri_map": None, "charts": 0,
             "chart_of": np.zeros(0, np.int64), "A": np.zeros((0, 3, 3))}
    if m == 0:
        return empty
    VF = np.asarray(V, float)[np.asarray(F)]
    nk = _clean_normals(normals)
    areas = np.nan_to_num(np.asarray(areas, float))
    charts = triangle_charts(V, F, nk, areas, max_deg, max_m)
    P2, lo, ext = [], [], []
    for c in charts:
        p = np.stack([VF[c["tris"]] @ c["u"], VF[c["tris"]] @ c["v"]], axis=-1)
        P2.append(p)
        lo.append(p.reshape(-1, 2).min(axis=0))
        ext.append(p.reshape(-1, 2).max(axis=0) - lo[-1])
    lo, ext = np.nan_to_num(np.asarray(lo)), np.nan_to_num(np.asarray(ext), nan=0.0, posinf=0.0, neginf=0.0)
    g = GUTTER_PX * max(1, int(size) // ROVER_GLB_PX)            # 1.0.1: GUTTER_PX texels are left in the reduced .glb texture
    mcp = MAX_CHART_PX * max(1, int(size) // ROVER_GLB_PX)
    free = size * size - sum(r[2] * r[3] for r in reserved) - (np.pi * disc[1] ** 2 if disc else 0.0)
    t = float(np.sqrt(max(1.3 * float((ext[:, 0] * ext[:, 1]).sum()), 1e-12) / max(fill * free, 1.0)))
    for _ in range(80):
        s = np.full(len(charts), t)
        big = ext.max(axis=1) / s > (mcp - 2 * g)
        s[big] = ext[big].max(axis=1) / (mcp - 2 * g)
        wh = np.ceil(ext / s[:, None]).astype(np.int64) + 1 + 2 * g
        pos = shelf_pack(wh, size, disc, reserved)
        if pos is not None:
            break
        t *= 1.08
    else:
        raise RuntimeError("station mesh: the charts do not fit the texture")
    uv = np.zeros((m, 3, 2))
    tri_A = np.zeros((m, 3, 3))
    chart_of = np.zeros(m, np.int64)
    tri_map = np.full((size, size), -1, np.int32)
    for ci, c in enumerate(charts):
        tris = np.asarray(c["tris"])
        chart_of[tris] = ci
        ox = float(pos[ci, 0]) + g - lo[ci, 0] / s[ci]
        oy = float(pos[ci, 1]) + g - lo[ci, 1] / s[ci]
        px = ox + P2[ci][..., 0] / s[ci]
        py = oy + P2[ci][..., 1] / s[ci]
        uv[tris] = np.stack([px / size, py / size], axis=-1)
        a, u, v = c["axis"], c["u"], c["v"]
        n = nk[tris] / np.maximum(np.linalg.norm(nk[tris], axis=1), 1e-15)[:, None]
        an = np.maximum(n @ a, 1e-6)
        k0 = (VF[tris, 0] * n).sum(1) / an
        ku, kv = (n @ u) / an, (n @ v) / an
        Eu = u[None, :] - a[None, :] * ku[:, None]
        Ev = v[None, :] - a[None, :] * kv[:, None]
        tri_A[tris, :, 0] = s[ci] * Eu
        tri_A[tris, :, 1] = s[ci] * Ev
        tri_A[tris, :, 2] = -ox * s[ci] * Eu - oy * s[ci] * Ev + a[None, :] * k0[:, None]
        x0, y0 = int(pos[ci, 0]), int(pos[ci, 1])
        w, h = int(wh[ci, 0]), int(wh[ci, 1])
        sub = np.full((h, w), -1.0, np.float32)
        for j, tt in enumerate(tris):                            # cv2 pixel centers are at whole numbers
            pts = np.stack([px[j] - x0 - 0.5, py[j] - y0 - 0.5], axis=1)
            cv2.fillPoly(sub, [np.round(pts * 16).astype(np.int32)], float(tt), shift=4)
        empty_ = sub < 0
        if empty_.all():                                         # a sliver smaller than a texel: its first corner's
            cx = int(np.clip(np.floor(px[0, 0] - x0), 0, w - 1))  # texel stands for it
            cy = int(np.clip(np.floor(py[0, 0] - y0), 0, h - 1))
            sub[cy, cx] = float(tris[0])
            empty_ = sub < 0
        if empty_.any():                                         # the gutter and the gaps: the nearest triangle's
            _, lab = cv2.distanceTransformWithLabels(empty_.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
            lut = np.full(int(lab.max()) + 1, -1.0, np.float32)
            lut[lab[~empty_]] = sub[~empty_]
            sub = lut[lab]
        tri_map[y0:y0 + h, x0:x0 + w] = sub.astype(np.int32)
    return {"pos": pos, "wh": wh, "s": s, "texel_m": float(t), "uv": uv, "tri_A": tri_A, "tri_map": tri_map,
            "charts": len(charts), "chart_of": chart_of, "A": np.zeros((0, 3, 3))}


def fill_charts(rgb: np.ndarray, have: np.ndarray, cells: Dict[str, Any], default: Sequence[float]) -> int:
    """A chart's texels no frame colored are filled from its colored ones (pull-push within the chart's rectangle;
    ``default`` where it has none)."""
    n = 0
    for (x, y), (w, h) in zip(cells["pos"], cells["wh"]):
        sl = (slice(int(y), int(y + h)), slice(int(x), int(x + w)))
        hv = have[sl]
        if hv.all():
            continue
        blk = rgb[sl]
        if hv.any():
            n += int(push_pull(blk, hv, np.ones(hv.shape, bool)).sum())
        else:
            blk[...] = np.asarray(default, np.float32)
            n += int(hv.size)
    return n


# ------------------------------------------------------------------------------------------- to the horizon (0.99.32)
def horizon_shell(scene, C, pivot, up, north, east, from_m: float = SHELL_FROM_M, az_step_deg: float = SHELL_AZ_STEP_DEG,
                  step_deg: float = SHELL_STEP_DEG, sky_rings: int = SHELL_SKY_RINGS, dome_m: float = DOME_M,
                  margin_deg: float = SKYLINE_MARGIN_DEG, near=None) -> Dict[str, Any]:
    """The surface seen from C beyond the near terrain, as one sheet: on rings of equal angle from straight down, a
    vertex per ``az_step_deg`` where its ray from C meets the scene (the mesh, the ground plane, the far surface -
    the sky sphere or the far field, which also carries the sky) or, where it meets nothing, at ``dome_m``.  The
    rings run from the angle of ``from_m`` on the ground up to the map's knee (the highest ray that meets the mesh
    or the plane plus ``margin_deg``, at least ``SKYLINE_MIN_DEG`` above the horizontal) every ``step_deg``, then
    ``sky_rings`` more to the zenith.  Seen from C the sheet has no fold; its parallax for a head off C is the true one out to the far
    field and none on the sky.  Returns {"V" (n, 3), "F" (m, 3) - the outer rings first, so a viewer that draws them
    in order without a depth buffer draws the near ones over the far ones -, "knee" rad, "theta0" rad, "rings", "az"}.

    ``near`` (1.0.5) = (a raycaster of the near terrain AS IT IS DRAWN, its radius about the mast axis): the scene's
    mesh can hold what the drawn terrain does not - a floater that :func:`under_floaters` took out (Wildcat Ridge:
    a sheet 6 m out at the mast's height).  A ray that met it was "near terrain" to the shell, the terrain drew
    nothing there, and the place was black.  With ``near`` a ray is followed to what IS drawn: where it meets the
    scene before the drawn terrain (by more than ``SHELL_NEAR_TOL_M``) the vertex is on the drawn terrain; where it
    meets the scene inside the radius and never the drawn terrain, it is cast again from where it leaves the radius."""
    from .raycast import LABEL_FAR, LABEL_MESH, LABEL_NONE
    C, up, north, east = np.asarray(C, float), _unit(up), _unit(north), _unit(east)

    def cast(th, ph):
        s = np.sin(th)
        d = np.cos(th)[:, None] * -up + (s * np.sin(ph))[:, None] * east + (s * np.cos(ph))[:, None] * north
        o = np.broadcast_to(C, d.shape).copy()
        h = scene.cast(o, d)
        t = np.asarray(h["t"], float).copy()
        label = np.asarray(h["label"]).copy()
        if near is not None:                                     # 1.0.5: to what the near terrain draws, or past it
            rc_t, rad = near[0], float(near[1])
            tt, _ = _cast(rc_t, o, d)
            hit = np.isfinite(t) & (label != LABEL_NONE)
            inside = hit & (t * s < rad - 1e-3)                  # (s: the ray's horizontal share - C is on the mast axis)
            before = inside & np.isfinite(tt) & (t < tt - SHELL_NEAR_TOL_M)
            t[before] = tt[before]
            label[before] = LABEL_MESH
            past = inside & ~np.isfinite(tt)
            if past.any():
                out_at = rad / np.maximum(s[past], 1e-9) + 0.01
                h2 = scene.cast(C + d[past] * out_at[:, None], d[past])
                t2 = np.asarray(h2["t"], float)
                t[past] = np.where(np.isfinite(t2), out_at + t2, np.inf)
                label[past] = np.asarray(h2["label"])
        open_ = (label == LABEL_NONE) | ~np.isfinite(t) | (t >= dome_m)             # nothing there: the dome
        return d, np.where(open_, dome_m, t), open_ | (label == LABEL_FAR)         # ..., beyond the mesh and the plane
    _, t_down, _ = cast(np.zeros(1), np.zeros(1))
    h_c = float(t_down[0]) if t_down[0] < dome_m else 2.5
    th0 = max(np.radians(20.0), float(np.arctan2(from_m, h_c)) - np.radians(3.0))
    ph_c = np.radians(np.arange(0.0, 360.0, 1.0))
    # 1.0.5 (Christian, 22 Nov 2026, Skinner Ridge and Wildcat Ridge: "a black semi circle"): the first ring was at
    # the angle of ``from_m`` on LEVEL ground under C, the same for every azimuth.  Where the ground falls away, the
    # surface at that angle is far beyond the near terrain's end (Skinner Ridge, to the south: 32 m at -10 deg, the
    # terrain ends at 20 m) and the band between had no triangle - black in the viewer from east through south to
    # west.  The first ring is now the lowest angle at which any azimuth's ray is ``from_m`` away (the quads nearer
    # than that are left out below, as before)
    th_s = np.arange(np.radians(20.0), th0 + 1e-9, np.radians(0.5))
    if len(th_s):
        TS, PS = np.meshgrid(th_s, ph_c, indexing="ij")
        d_s, t_s, _ = cast(TS.ravel(), PS.ravel())
        Xs = d_s * t_s[:, None]
        hd_s = np.linalg.norm(Xs - (Xs @ up)[:, None] * up, axis=1).reshape(TS.shape)
        reach = (hd_s >= from_m - 1.0) & (t_s.reshape(TS.shape) < dome_m)
        if reach.any():
            th0 = max(np.radians(20.0), float(th_s[np.flatnonzero(reach.any(axis=1)).min()]) - np.radians(1.0))
    th_c = np.arange(th0, np.pi - 1e-6, np.radians(0.25))
    TT, PP = np.meshgrid(th_c, ph_c, indexing="ij")
    _, _, sky_c = cast(TT.ravel(), PP.ravel())
    ground = ~sky_c.reshape(TT.shape)
    top = float(th_c[np.flatnonzero(ground.any(axis=1)).max()]) if ground.any() else np.pi / 2
    knee = float(np.clip(max(top + np.radians(margin_deg), np.pi / 2 + np.radians(SKYLINE_MIN_DEG)), th0 + np.radians(5.0),
                         np.pi - np.radians(20.0)))
    ths = np.r_[np.arange(th0, knee - 1e-9, np.radians(step_deg)), knee, np.linspace(knee, np.pi, int(sky_rings) + 1)[1:]]
    phs = np.radians(np.arange(0.0, 360.0, az_step_deg))
    nr, na = len(ths), len(phs)
    TT, PP = np.meshgrid(ths, phs, indexing="ij")
    d, t, sky_f = cast(TT.ravel(), PP.ravel())
    low = (t >= dome_m) & (TT.ravel() < np.pi / 2 - 1e-3)        # a ray below the horizontal that meets nothing (a gap
    t[low] = np.minimum(dome_m, h_c / np.cos(TT.ravel()[low]))   # in the scene): on the level ground under C, not the sky
    t2, low2 = t.reshape(nr, na), low.reshape(nr, na)            # 1.0.5: ... and not nearer than the ring beneath it -
    for i in range(1, nr):                                       # where the ground falls away, level ground under C is
        t2[i] = np.where(low2[i], np.maximum(t2[i], t2[i - 1]), t2[i])   # nearer than the terrain's end: a gap again
    V = C + d * t[:, None]
    hd = np.linalg.norm((V - np.asarray(pivot, float)) - ((V - np.asarray(pivot, float)) @ up)[:, None] * up, axis=1).reshape(nr, na)
    F = []
    j = np.arange(na)
    j1 = (j + 1) % na
    # 1.0.5: a corner on the far surface or the sky is the shell's however near the mast axis it is (Skinner Ridge: the
    # far surface is 105 m overhead, 15 m from the axis at 82 deg - no sky in a wedge at the zenith)
    beyond = sky_f.reshape(nr, na)
    for i in range(nr - 2, -1, -1):                              # the outer rings first
        a_, b_, c_, d_ = i * na + j, i * na + j1, (i + 1) * na + j1, (i + 1) * na + j
        far = (hd[i, j] >= from_m) | (hd[i, j1] >= from_m) | (hd[i + 1, j] >= from_m) | (hd[i + 1, j1] >= from_m)
        far |= beyond[i, j] | beyond[i, j1] | beyond[i + 1, j] | beyond[i + 1, j1]
        F.append(np.stack([a_[far], b_[far], c_[far]], 1))
        F.append(np.stack([a_[far], c_[far], d_[far]], 1))
    F = np.vstack(F).astype(np.int64)
    used = np.zeros(len(V), bool)
    used[F.ravel()] = True
    remap = np.cumsum(used) - 1
    return {"V": V[used], "F": remap[F], "knee": knee, "theta0": float(th0), "rings": int(nr), "az": int(na)}


# ------------------------------------------------------------------------------------------- 0.99.51: small hidden patches
def hidden_patches(F: np.ndarray, hidden: np.ndarray, area: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(component label per triangle, -1 where not ``hidden``; the area of each component) - the hidden triangles
    joined across their shared edges."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    h = np.flatnonzero(hidden)
    lab = np.full(len(F), -1, np.int64)
    if len(h) == 0:
        return lab, np.zeros(0)
    Fh = np.asarray(F, np.int64)[h]
    e = np.concatenate([Fh[:, [0, 1]], Fh[:, [1, 2]], Fh[:, [2, 0]]])
    e.sort(axis=1)
    t = np.tile(np.arange(len(h)), 3)
    key = e[:, 0] * (int(e.max()) + 1) + e[:, 1]
    o = np.argsort(key, kind="stable")
    ks, ts = key[o], t[o]
    same = ks[1:] == ks[:-1]
    a, b = ts[:-1][same], ts[1:][same]
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(h), len(h)))
    n, comp = connected_components(g, directed=False)
    lab[h] = comp
    return lab, np.bincount(comp, weights=np.asarray(area, float)[h], minlength=n)


def warp_small_patches(V: np.ndarray, F: np.ndarray, uv: np.ndarray, vis: np.ndarray, area: np.ndarray,
                       max_m2: float = WARP_MAX_M2) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """(uv, vis): the hidden patches smaller than ``max_m2`` that touch seen triangles join the disc - their vertices
    shared with seen triangles keep their texture coordinates, the others are the mean of their neighbors' (the
    harmonic map over the patch, solved at once), so a patch shows the disc's texels between its seen edges with no
    seam.  A patch with no seen neighbor keeps its cells."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    F = np.asarray(F, np.int64)
    lab, areas = hidden_patches(F, ~vis, area)
    rec = {"patches": int(len(areas)), "max_m2": float(max_m2)}
    if not len(areas):
        return uv, vis, dict(rec, warped_patches=0, warped_triangles=0)
    small_c = areas < float(max_m2)
    cand = (lab >= 0) & small_c[np.maximum(lab, 0)]
    on_seen = np.zeros(len(V), bool)
    on_seen[F[vis].ravel()] = True
    touch = np.zeros(len(areas), bool)                          # the patches with a vertex on a seen triangle
    ct = np.flatnonzero(cand)
    touch[np.unique(lab[ct][on_seen[F[ct]].any(axis=1)])] = True
    take = cand & touch[np.maximum(lab, 0)]
    if not take.any():
        return uv, vis, dict(rec, warped_patches=0, warped_triangles=0)
    Ft = F[take]
    verts = np.unique(Ft)
    inner = verts[~on_seen[verts]]
    uv = np.array(uv, float, copy=True)
    if len(inner):
        idx = -np.ones(len(V), np.int64)
        idx[inner] = np.arange(len(inner))
        e = np.concatenate([Ft[:, [0, 1]], Ft[:, [1, 2]], Ft[:, [2, 0]]])
        e = np.unique(np.sort(e, axis=1), axis=0)
        e = np.concatenate([e, e[:, ::-1]])                     # both ways: i's neighbor j
        i_in = idx[e[:, 0]] >= 0
        e = e[i_in]
        deg = np.bincount(idx[e[:, 0]], minlength=len(inner)).astype(float)
        jin = idx[e[:, 1]] >= 0
        rows = np.concatenate([np.arange(len(inner)), idx[e[jin, 0]]])
        cols = np.concatenate([np.arange(len(inner)), idx[e[jin, 1]]])
        vals = np.concatenate([deg, -np.ones(int(jin.sum()))])
        A = coo_matrix((vals, (rows, cols)), shape=(len(inner), len(inner))).tocsr()
        b = np.zeros((len(inner), 2))
        np.add.at(b, idx[e[~jin, 0]], uv[e[~jin, 1]])
        ok = deg > 0
        sol = np.column_stack([spsolve(A, b[:, k]) for k in range(2)]) if len(inner) > 1 else b / np.maximum(deg, 1)[:, None]
        sol = np.asarray(sol, float).reshape(len(inner), 2)
        good = ok & np.isfinite(sol).all(axis=1)
        uv[inner[good]] = sol[good]
    vis2 = vis | take
    return uv, vis2, dict(rec, warped_patches=int(np.unique(lab[take]).size), warped_triangles=int(take.sum()),
                          warped_m2=round(float(area[take].sum()), 4), inner_vertices=int(len(inner)))


def border_fill(rgb: np.ndarray, used: np.ndarray, border_px: int = BORDER_PX) -> Tuple[np.ndarray, int]:
    """0.99.51: the texels within ``border_px`` of the ``used`` ones (the disc and the cells) take the colors about
    them (:func:`push_pull`) - JPEG and the viewer's mipmaps blur into the surroundings' own colors, not white or
    black.  Returns (the texels farther out - the fifth mode's white; the texels filled)."""
    import cv2
    k = 2 * int(border_px) + 1
    near = cv2.dilate(used.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    band = near & ~used
    filled = push_pull(rgb, used, band)
    return ~near, int(filled.sum())


# ------------------------------------------------------------------------------------------- the two parts
def terrain_part(scene, sources, station, pool=None, size: int = TEXTURE_PX, radius_m: float = RADIUS_M,
                 center_above_m: float = CENTER_ABOVE_M, target: int = TARGET_TRIANGLES, linear: bool = False,
                 rows_per_chunk: int = 128, full: bool = False, sky_pano=None, photometry_dir=None) -> Dict[str, Any]:
    """The terrain mesh and its texture (see the module): {"V" block (n, 3), "F", "uv" (n, 2), "texture" (S, S, 3)
    float or uint8 as the sources, "record"}.

    ``full`` (0.99.32, the fifth mode): the texture's disc is the whole view from C - the angles up to the skyline on
    ``HORIZON_FRAC`` of its radius, the sky to the zenith on the rest - and the part also holds "shell", the surface
    from ``SHELL_FROM_M`` to the far field and the sky (:func:`horizon_shell`: {"V", "F", "uv"}), on the same texture."""
    t0 = time.time()
    P, up, north, east = (np.asarray(x, float) for x in (station.pivot, station.up, station.north, station.east))
    up = _unit(up)
    ceiling = ceiling_key = None
    if SKY_CEILING and sky_pano is not None:                    # 1.0.6: held under the mast's skyline
        try:
            sk = pano_skyline(sky_pano[0])
            if sk is not None:
                ceiling = SkyCeiling(sk, float(sky_pano[1]), P, up, north, east)
                ceiling_key = ("sky", round(float(np.sum(sk)), 3), float(sky_pano[1]))
        except Exception as e:                                  # noqa: BLE001 - the terrain as the mesh has it
            log.warning("station mesh: no skyline from the panorama (%s) - the terrain is not held under it", e)
    support = None                                               # 3 Dec 2026: the fused MVS points (SUPPORT_GATE)
    if SUPPORT_GATE and photometry_dir is not None:
        support = load_support(Path(photometry_dir).parent, P, up, float(radius_m) + 1.0)
    views = []                                                   # 1.1.2 z92: where the frames were taken from
    for s in sources or []:
        c = getattr(s, "C", None)
        if c is not None:
            views.append(np.asarray(c, float))
    V, F, rec = terrain_mesh(scene, P, up, radius_m, target, ceiling=ceiling, ceiling_key=ceiling_key, support=support,
                             views=views)
    rec["mvs_support_points"] = None if support is None else int(len(support))
    from . import wheel_seat as _ws
    if _ws.SEAT and photometry_dir is not None:                 # 4 Dec 2026: the sheet held below the model's wheels too
        try:                                                    # (the scene's terrain is, rpp.ibr.mesh.seat_scene_wheels;
            from .cli import fitted_rover_pose                  # the sheet is laid anew over the ground under the rover)
            pose = fitted_rover_pose(Path(photometry_dir).parent)
            if pose is not None:
                V, rec["wheel_seat"] = _ws.seat_wheels(V, pose)
        except Exception as e:                                  # noqa: BLE001 - the sheet as it is
            log.warning("station mesh: the terrain was not held below the rover's wheels (%s: %s)", type(e).__name__, e)
    C = P + float(center_above_m) * up
    nrm, area = triangle_normals(V, F)
    rc = _raycaster(V, F)
    pts = test_points(V, F)
    seen = np.ones(len(F), bool)
    for j in range(pts.shape[1]):
        seen &= seen_from(rc, pts[:, j], C)
    view = pts[:, 0] - C
    view /= np.maximum(np.linalg.norm(view, axis=1), 1e-12)[:, None]
    grazing = np.abs((nrm * view).sum(1)) < GRAZING_COS
    from .mesh import horizontal_distance
    # 1.0.2 (Christian, 21 Nov 2026, Van Zyl: "the mesh still has a hole in front of the rover"; "here is the mesh
    # discontinuity" - gray slivers along the outline of the patch under the rover): the mesh's sheets are not sewn
    # where the fill meets the measured ground, and through the cracks one saw the sheet beneath - hidden from C, so
    # textured from a cell, in a fill's tone (within 6 m of Van Zyl's mast 119 m2 of level ground was in cells).  A
    # hidden triangle that lies right under another sheet takes the disc like the sheet above it: seen through a
    # crack it shows the picture that belongs there
    under = np.ones(len(F), bool)
    for j in range(pts.shape[1]):
        under &= under_a_sheet(rc, pts[:, j], up)
    under &= ~seen
    if rec.get("top_sheet"):                                    # 1.0.5: one sheet has nothing beneath it - what is
        under[:] = False                                        # hidden there is a rock's far side, not a crack
    vis = (seen & ~grazing) | (under & ~grazing) | (horizontal_distance(pts[:, 0], P, up) > CELL_RADIUS_M)
    used = np.unique(F[vis])
    th = np.arccos(np.clip(((V[used] - C) / np.linalg.norm(V[used] - C, axis=1)[:, None]) @ -up, -1, 1))
    theta_max = float(min(np.pi * 0.995, th.max() + np.radians(0.5)))
    shell = knee = None
    if full:
        shell = horizon_shell(scene, C, P, up, north, east, near=(rc, float(radius_m)))
        knee = (max(shell["knee"], theta_max), HORIZON_FRAC)
        theta_max = float(np.pi)
    rpx = size / 2.0 - GUTTER_PX - 2
    disc = (size / 2.0, rpx + GUTTER_PX + 3)
    if float((nrm * area[:, None]).sum(0) @ up) < 0:            # the winding's normals point down: turned up (rays
        nrm = -nrm                                              # start above the surface)
    uv_v = disc_uv(V, C, size, rpx, theta_max, up, north, east, knee=knee)
    uv_v, vis, warp = warp_small_patches(V, F, uv_v, vis, area)  # 0.99.51: small hidden patches keep the disc
    # 1.0.5: the cells have to fit beside the disc.  A site of many rocks has more hidden triangles than the corners
    # hold (each cell has its gutter): then only those nearer the mast get cells, the others the disc's picture
    rh = horizontal_distance(pts[:, 0], P, up)
    cell_radius = CELL_RADIUS_M
    for cell_radius in (CELL_RADIUS_M, 7.5, 5.0, 3.5, 2.5, 0.0):
        v2 = vis | (rh > cell_radius)
        hid = np.flatnonzero(~v2)
        nh = nrm[hid].copy()
        try:
            if TERRAIN_CHARTS:                                   # 4 Dec 2026: charts, not a cell per triangle
                cells = layout_charts(V, F[hid], nh, area[hid], size, disc=disc, max_deg=TERRAIN_CHART_MAX_DEG,
                                      max_m=TERRAIN_CHART_MAX_M)
            else:
                cells = layout_cells(triangle_layout(V, F[hid], nh), area[hid], size, disc=disc)
        except RuntimeError:
            if cell_radius == 0.0:
                raise
            continue
        vis = v2
        break
    if cell_radius < CELL_RADIUS_M:
        log.info("station mesh: the hidden triangles' cells fit only within %.1f m of the mast axis (%d cells)", cell_radius, len(hid))
    args = {"size": size, "linear": linear, "up": tuple(up), "offset_m": TERRAIN_OFFSET_M,
            "disc": {"C": tuple(C), "rpx": rpx, "theta_max": theta_max, "up": tuple(up), "north": tuple(north), "east": tuple(east),
                     "knee": knee},
            "all_cells": cells, "normals": nh, "want_sky": bool(full)}
    tex = render_texture(scene, sources, args, pool, rows_per_chunk)
    rgb, have = np.asarray(tex.pop("rgb"), np.float32), tex.pop("source") >= 0
    sky = tex.pop("sky", None)
    shadow_rec = None
    from . import shadow_fill as _sf
    if _sf.relit_in_sources(sources):                           # 4 Dec 2026: relit in the frames themselves (RELIGHT_SOURCES)
        shadow_rec = {"relit_in_the_frames": int(sum(1 for s in sources if getattr(s, "relight", None) is not None))}
    elif _sf.SHADOW_FILL and photometry_dir is not None:        # 3 Dec 2026: the rover's shadow, relit (rpp.ibr.shadow_fill)
        try:
            want = _sf.near_texels(size, rpx, theta_max, knee, C, P, up, cells)
            if sky is not None:
                want &= ~sky
            shadow_rec = _sf.shadow_fill(scene, sources, args, rgb, have, want, photometry_dir, rows_per_chunk)
        except Exception as e:                                  # noqa: BLE001 - the texture as it was
            log.warning("station mesh: the rover's shadow was not filled (%s: %s)", type(e).__name__, e)
            shadow_rec = {"failed": f"{type(e).__name__}: {e}"}
    ax = (np.arange(size, dtype=np.float32) + 0.5 - size / 2.0) ** 2
    in_disc = (ax[None, :] + ax[:, None]) <= np.float32((rpx + GUTTER_PX) ** 2)
    del ax
    seen_disc = in_disc & have
    pano_filled = 0
    nadir = None
    if NADIR_SMOOTH:                                             # 1.1.3: the ground under the rover - not the panorama's
        nadir = nadir_patch(in_disc & ~have & (~sky if sky is not None else True))     # star-shaped nadir
    if PANO_FILL and full and sky_pano is not None:
        gap = in_disc & ~have & (~sky if sky is not None else True)
        if nadir is not None:
            gap &= ~nadir
        pano_filled = pano_fill(rgb, have, gap, size, rpx, theta_max, knee, sky_pano, (up, north, east), C=C, rc=rc)
        del gap
    if full and sky is not None and (sky & have & in_disc).any():
        # the sky's unseen texels from the seen sky, the ground's from the ground: no terrain color runs up the sky
        ground = in_disc & ~sky
        filled = push_pull(rgb, have & ground, ground)
        filled |= push_pull(rgb, have & sky & in_disc, sky & in_disc)
        del ground
    else:
        filled = push_pull(rgb, have & in_disc, in_disc)
    nadir_rec = None
    if nadir is not None and nadir.any():
        try:
            nadir_rec = smooth_nadir(rgb, nadir)
        except Exception as e:                                  # noqa: BLE001 - the rim's fill as it is
            log.warning("station mesh: the ground under the rover was not smoothed (%s: %s)", type(e).__name__, e)
            nadir_rec = {"failed": f"{type(e).__name__}: {e}"}
    del nadir
    sky_white = None
    sky_smoothed = 0
    if full and SKY_IMAGED and sky is not None:                  # 1.0.1: the panorama's own sky, smoothed above the skyline
        sky_smoothed = smooth_sky(rgb, sky & in_disc, size, rpx, knee, pano=sky_pano, frame=(up, north, east))
    elif full and SKY_WHITE and sky is not None:                 # 0.99.41: the sky white
        sky_white = sky_texels(rgb, sky & in_disc, have, in_disc, size, rpx, knee)
    sky = None
    med = np.median(rgb[seen_disc][::97], axis=0) if seen_disc.any() else np.full(3, 128.0)
    cell_grown = 0
    if GROW_COLORS and len(hid):
        try:                                                    # 1.0.5: colors grown in from the patch's seen edges
            vcol = grown_vertex_colors(F, vis, _bilinear(rgb, uv_v[:, 0] * size, uv_v[:, 1] * size), med)
            cell_grown = grow_cells(rgb, have, cells, vcol[F[hid]])
        except Exception as e:                                  # noqa: BLE001 - the flat fill below
            log.warning("station mesh: growing the hidden cells' colors failed (%s) - they take one color each", e)
    cell_filled = cell_grown or fill_cells(rgb, have, cells, med)
    used = in_disc.copy()                                        # 0.99.51: a band about the disc and the cells takes
    for (x, y), (w, h) in zip(cells["pos"], cells["wh"]):        # their colors; beyond it, the fifth mode's white
        used[int(y):int(y + h), int(x):int(x + w)] = True
    far_out, border_filled = border_fill(rgb, used)
    del used
    white = None
    if full and SKY_WHITE:                                       # 0.99.41: what no triangle uses, and the sky
        white = far_out
        if sky_white is not None:
            white |= sky_white
    del far_out, sky_white
    # the mesh: the disc's triangles share their vertices (0.99.51: the small hidden patches' too, warped); a cell's
    # triangle has its own three
    Fv = F[vis]
    nv = len(V)
    Vo = np.concatenate([V, V[F[hid]].reshape(-1, 3)])
    UVo = np.concatenate([uv_v, cells["uv"].reshape(-1, 2)])
    Fo = np.concatenate([Fv, nv + np.arange(3 * len(hid)).reshape(-1, 3)])
    keep = np.zeros(len(Vo), bool)
    keep[Fo.ravel()] = True
    remap = np.cumsum(keep) - 1
    n_disc_texels = int(in_disc.sum())
    rec.update(texture_px=size, center_above_pivot_m=float(center_above_m), theta_max_deg=round(float(np.degrees(theta_max)), 2),
               triangles_from_center=int(vis.sum()), triangles_in_cells=int(len(hid)),
               hidden_from_center=int((~seen).sum()), edge_on_from_center=int((seen & grazing).sum()),
               under_a_sheet=int(under.sum()), cell_radius_m=float(cell_radius),
               cell_texel_mm=None if cells["texel_m"] is None else round(1000 * cells["texel_m"], 2),
               disc_texels_colored=round(float(seen_disc.sum() / max(n_disc_texels, 1)), 4),
               disc_texels_from_panorama=int(pano_filled), nadir_smoothed=nadir_rec,
               disc_texels_filled=int(filled.sum()), cell_texels_filled=int(cell_filled),
               cell_fill="grown in from the patch's seen edges" if cell_grown else "one color per cell",
               border_texels_filled=int(border_filled), warped=warp,
               mrad_per_texel=round(1000 * (knee[0] / (knee[1] * rpx) if knee else theta_max / rpx), 4))
    if shadow_rec is not None:
        rec["rover_shadow_fill"] = shadow_rec
    out_shell = None
    if shell is not None:
        out_shell = {"V": shell["V"], "F": shell["F"], "uv": disc_uv(shell["V"], C, size, rpx, theta_max, up, north, east, knee=knee)}
        rec.update(full=True, skyline_deg=round(float(np.degrees(knee[0])) - 90.0, 2), horizon_frac=HORIZON_FRAC,
                   texels_per_deg=round(float(knee[1] * rpx / np.degrees(knee[0])), 1),
                   texels_per_deg_around_horizon=round(float(2 * np.pi * knee[1] * rpx * (np.pi / 2 / knee[0]) / 360.0), 1),
                   shell={"triangles": int(len(shell["F"])), "from_m": SHELL_FROM_M, "rings": shell["rings"], "az": shell["az"],
                          "dome_m": DOME_M}, fade_m=list(FADE_M))
    rec["seconds"] = round(time.time() - t0, 1)
    log.info("station mesh: terrain %d triangles (%d from the center, %d in cells at %s mm), texture %d px, %.1f %% of the "
             "disc colored by the frames (%.0f s)", len(Fo), int(vis.sum()), len(hid), rec["cell_texel_mm"], size,
             100 * rec["disc_texels_colored"], rec["seconds"])
    if white is not None:
        rec.update(white_texels=int(white.sum()))
    if sky_smoothed:
        rec.update(sky=("as imaged below the skyline's circle; above it the panorama's sky" if sky_pano is not None else
                        "as imaged; the far texels above the skyline's circle smoothed"), sky_texels_smoothed=int(sky_smoothed))
    return {"V": Vo[keep], "F": remap[Fo], "uv": UVo[keep], "texture": rgb, "record": rec, "shell": out_shell, "white": white}


def viewpoints(pivot, radius_m: float = VIEW_RADIUS_M, n: int = VIEWPOINTS) -> np.ndarray:
    """The pivot and ``n`` points on spheres of half ``radius_m`` and ``radius_m`` about it (a Fibonacci sphere)."""
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    ph = np.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(1 - z * z)
    d = np.stack([r * np.cos(ph), r * np.sin(ph), z], axis=1)
    P = np.asarray(pivot, float)
    return np.concatenate([P[None], P + 0.5 * radius_m * d, P + radius_m * d])


def rover_families(sources) -> str:
    """The frames that color the rover: the Navcams.  0.99.27-0.99.45: and a Mastcam-Z run's own frames first.
    0.99.46 (Christian, 19 Nov 2026: "the rover texture should come from the ncam images unless and there is a dedicated
    zcam deck pan in stereo"): the run's own other cameras only for the sources marked as a deck pan - none are, unless
    the run is given ``--rover-zcam`` (rpp ods; then its Mastcam-Z frames color the rover, the Navcam ones where they do
    not see it); a source with ``no_rover`` never does."""
    own = "".join(sorted({s.name[:1] for s in sources if not getattr(s, "fill_only", False) and s.name
                          and not getattr(s, "no_rover", False)}))
    fam = ROVER_FAMILIES + "".join(f for f in own if f not in ROVER_FAMILIES and f != "F" and f != "R")
    haz = "".join(f for f in ROVER_HAZCAM if f not in fam and any(s.name[:1] == f for s in sources if s.name))
    return fam + haz


ROVER_UNMASKED_PASS = True      # 1.0.5: the rover's texels no frame colored, colored again without the rover masks
# 3 Dec 2026 (Christian: "Use the front hazcam images to place and texture the arm and wheels surfaces viewed from
# their perspective"): the station's front Hazcam frames color the rover too, as regular sources there (at the
# station they are fill-only: they color the terrain only where no Navcam sees it).  Their colors are the fill
# frames' color match (rpp.ibr.ods.estimate_fill_color); the blend's view-angle weight gives them the faces they see
# face-on - the turret's and the stowed arm's undersides, the front wheels' outer sides and treads, the rocker's
# front - and leaves the Navcams the deck and the tops
ROVER_HAZCAM = "F"


def _regular_for_rover(srcs: Sequence[Any], families: str) -> List[Any]:
    """``srcs`` with the fill-only frames of ``families`` (ROVER_HAZCAM) as regular sources (shallow copies)."""
    import copy
    out = []
    for s_ in srcs:
        if families and getattr(s_, "fill_only", False) and s_.name[:1] in families:
            c = copy.copy(s_)
            c.fill_only = False
            out.append(c)
        else:
            out.append(s_)
    return out


def rover_sources(sources, families: str) -> List[Any]:
    """1.0.5: the frames that may color the rover model: of ``families``, the station's own (not a context frame,
    not a fill-only one, not one marked ``no_rover``)."""
    return [s for s in sources if s.name[:1] in families and not (getattr(s, "context", False)
            or getattr(s, "no_rover", False) or (getattr(s, "fill_only", False) and s.name[:1] not in ROVER_HAZCAM))]


# 1.1.3 (Christian, 9 Dec 2026: "please make a xatlas version of van zyl. I like the four merge suggestions"): the rover's
# texture layout by xatlas, in place of :func:`layout_charts`'s planar charts (on Sol0052: 20,956 charts, median 2
# triangles, 23 % of the texture holding surface).  The four steps: (1) the mesh indexed (welded) and unwrapped with
# charts that may bend (xatlas' conformal parameterization), (2) neighboring charts merged by xatlas' cost (max_cost),
# (3) charts packed with rotation and a gutter of XATLAS_PADDING_PX texels at the kept size (half that in the GLB),
# its colors bled from the chart, (4) the charts left tiny (XATLAS_TINY_TRIANGLES or fewer triangles) packed at
# XATLAS_TINY_SCALE of the texel density.  "charts" keeps the old layout; RPP_ROVER_LAYOUT=xatlas switches.
# Christian, 9 Dec 2026, 09:53: "Make the xatlas default" (without the xatlas package: the charts, with a warning)
ROVER_LAYOUT = (rpp_env.get("RPP_ROVER_LAYOUT") or "xatlas").strip().lower()
XATLAS_WELD_M = 1e-4
XATLAS_MAX_COST = 4.0
XATLAS_CHART = {}            # more xatlas.ChartOptions (name: value), e.g. normal_deviation_weight
XATLAS_PACK = {}             # more xatlas.PackOptions, e.g. bruteForce
XATLAS_PADDING_PX = 4
XATLAS_TINY_TRIANGLES = 5
XATLAS_TINY_SCALE = 0.5


def layout_xatlas(V: np.ndarray, F: np.ndarray, size: int, reserved: Sequence[Tuple[int, int, int, int]] = (),
                  padding: int = XATLAS_PADDING_PX, tiny_triangles: int = XATLAS_TINY_TRIANGLES,
                  tiny_scale: float = XATLAS_TINY_SCALE) -> Dict[str, Any]:
    """The triangles of (V, F) unwrapped and packed by xatlas into a ``size`` square, beside the ``reserved``
    rectangles (they are kept in the texture's left columns): the same record as :func:`layout_charts` - "uv" (m, 3, 2),
    "tri_A", "tri_map" (the gutters filled with the nearest triangle within ``padding`` + 1 texels), "chart_of",
    "charts", "texel_m" - with "chart_map" (size, size) int32 (the chart of each texel, -1 outside) in place of the
    rectangles ("pos", "wh" are empty: xatlas packs the charts' shapes, whose rectangles overlap)."""
    import cv2
    import xatlas
    VF = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    m = len(F)
    q = np.round(VF / XATLAS_WELD_M).astype(np.int64)                 # (1) indexed: one vertex per place
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    Vw = VF[first].astype(np.float32)
    Fw = inv.reshape(-1)[F]
    ok = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])
    kept = np.flatnonzero(ok)
    x0 = max([r[0] + r[2] for r in reserved] + [0]) + 1               # the reserved strip's columns stay free
    room = int(size) - x0

    def unwrap():
        at = xatlas.Atlas()
        at.add_mesh(Vw, Fw[kept].astype(np.uint32))
        co = xatlas.ChartOptions()
        co.max_cost = XATLAS_MAX_COST                                  # (2) merged where the cost allows
        for k_, v_ in XATLAS_CHART.items():
            setattr(co, k_, v_)
        po = xatlas.PackOptions()
        po.padding, po.texels_per_unit, po.rotate_charts, po.bilinear = 0, 1000.0, True, True
        at.generate(co, po)
        vm, idx, uv = at[0]
        return vm.astype(np.int64), idx.astype(np.int64), uv.astype(np.float64) * np.array([at.width, at.height])

    vm, idx, uv1 = unwrap()                                            # uv1: texels at 1 mm
    if len(idx) != len(kept):
        raise RuntimeError(f"xatlas returned {len(idx)} faces for {len(kept)}")
    # the charts: the output's faces joined by a shared output vertex
    import scipy.sparse as _sp
    from scipy.sparse.csgraph import connected_components
    nf = len(idx)
    G = _sp.coo_matrix((np.ones(3 * nf), (np.repeat(np.arange(nf), 3), idx.ravel())), shape=(nf, len(vm))).tocsr()
    nch, chart = connected_components(G @ G.T, directed=False)
    nper = np.bincount(chart, minlength=nch)
    tiny = nper[chart] <= int(tiny_triangles)                         # per face
    # (4) the tiny charts' parameterization shrunk about their own centers: they pack at tiny_scale of the density
    vchart = np.zeros(len(vm), np.int64)
    vchart[idx.ravel()] = np.repeat(chart, 3)
    cen = np.zeros((nch, 2))
    np.add.at(cen, vchart, uv1)
    cnt = np.bincount(vchart, minlength=nch).astype(float)
    cen /= np.maximum(cnt, 1)[:, None]
    small_v = (nper <= int(tiny_triangles))[vchart]
    uvm = uv1 / 1000.0                                                 # meters
    uvm[small_v] = (cen[vchart[small_v]] + (uv1[small_v] - cen[vchart[small_v]]) * float(tiny_scale)) / 1000.0
    def _area2(T):                                                     # the summed area of 2D triangles (n, 3, 2)
        d1, d2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
        return 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    tpu = float(np.sqrt(0.75 * room * room / max(float(_area2(uvm[idx]).sum()) * 1.25, 1e-12)))
    for _ in range(40):                                                # (3) packed: the densest that fits one atlas
        at = xatlas.Atlas()
        at.add_mesh(Vw[vm], idx.astype(np.uint32), None, uvm.astype(np.float32))
        co = xatlas.ChartOptions()
        co.use_input_mesh_uvs = True
        po = xatlas.PackOptions()
        po.padding, po.texels_per_unit, po.resolution, po.rotate_charts, po.bilinear = int(padding), tpu, room, True, True
        for k_, v_ in XATLAS_PACK.items():
            setattr(po, k_, v_)
        at.generate(co, po)
        if at.atlas_count == 1 and at.width <= room and at.height <= room:
            break
        tpu *= 0.97
    else:
        raise RuntimeError("station mesh: xatlas could not pack the rover into one texture")
    vm2, idx2, uv2 = at[0]
    if len(idx2) != nf:
        raise RuntimeError(f"xatlas (packing) returned {len(idx2)} faces for {nf}")
    if not np.array_equal(vm[vm2.astype(np.int64)][idx2.astype(np.int64)], Fw[kept]):   # corners kept in order
        raise RuntimeError("station mesh: xatlas changed the rover's triangle corners")
    P = uv2.astype(np.float64) * np.array([at.width, at.height]) + np.array([x0, 0.0])   # texel coordinates
    Q = P[idx2.astype(np.int64)]                                       # (nf, 3, 2)
    uv = np.zeros((m, 3, 2))
    uv[kept] = Q / float(size)
    gx = (min(r[0] + r[2] for r in reserved) / 2.0) if reserved else 0.5   # a welded-away sliver: the gray strip
    uv[~ok] = np.array([gx, 0.5]) / float(size)
    # tri_A: a texel center (x, y, 1) -> the 3D point of the triangle under it (the affine map of its three corners)
    tri_A = np.zeros((m, 3, 3))
    Qh = np.concatenate([Q, np.ones((nf, 3, 1))], axis=2)             # rows [x, y, 1]
    P3 = VF[F[kept]]                                                   # (nf, 3, 3)
    det = np.linalg.det(Qh)
    good = np.abs(det) > 1e-9
    M = np.zeros((nf, 3, 3))
    M[good] = np.linalg.solve(Qh[good], P3[good])                      # Qh @ M = P3 -> rows of M: d/dx, d/dy, offset
    M[~good] = np.linalg.lstsq(Qh[~good].reshape(-1, 3), P3[~good].reshape(-1, 3), rcond=None)[0] if (~good).any() else 0
    tri_A[kept] = np.transpose(M, (0, 2, 1))                           # [:, :, 0] d/dx, [:, :, 1] d/dy, [:, :, 2] offset
    tri_map = np.full((size, size), -1, np.int32)
    for j in range(nf):
        cv2.fillPoly(tri_map, [np.round((Q[j] - 0.5) * 16).astype(np.int32)], int(kept[j]), shift=4)
    empty_ = tri_map < 0
    dist, lab = cv2.distanceTransformWithLabels(empty_.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.full(int(lab.max()) + 1, -1, np.int32)
    lut[lab[~empty_]] = tri_map[~empty_]
    near = empty_ & (dist <= float(padding) + 1.0)
    tri_map[near] = lut[lab[near]]
    for r in reserved:                                                 # the strip is the caller's
        tri_map[int(r[1]):int(r[1] + r[3]), int(r[0]):int(r[0] + r[2]) + 1] = -1   # and its one-column margin
    chart_of = np.full(m, -1, np.int64)
    chart_of[kept] = chart
    chart_map = np.where(tri_map >= 0, chart_of[np.maximum(tri_map, 0)], -1).astype(np.int32)
    s = np.full(nch, 1.0 / tpu)
    s[nper <= int(tiny_triangles)] /= float(tiny_scale)
    a3 = 0.5 * np.linalg.norm(np.cross(P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0]), axis=1)
    a2 = _area2(Q)
    return {"pos": np.zeros((0, 2), np.int64), "wh": np.zeros((0, 2), np.int64), "s": s, "texel_m": 1.0 / tpu,
            "uv": uv, "tri_A": tri_A, "tri_map": tri_map, "chart_map": chart_map, "charts": int(nch), "chart_of": chart_of,
            "A": np.zeros((0, 3, 3)), "layout": "xatlas",
            "xatlas": {"charts": int(nch), "tiny_charts": int((nper <= int(tiny_triangles)).sum()),
                       "tiny_area_share": round(float(a3[tiny].sum() / max(a3.sum(), 1e-12)), 4),
                       "texture_share": round(float(a2.sum() / float(size * size)), 4),
                       "texel_mm": round(1000.0 / tpu, 3), "padding_px": int(padding), "max_cost": XATLAS_MAX_COST,
                       "welded_away": int((~ok).sum()), "vertices_indexed": int(len(Vw))}}


def fill_chart_masks(rgb: np.ndarray, have: np.ndarray, cells: Dict[str, Any], default: Sequence[float]) -> int:
    """:func:`fill_charts` for a layout without rectangles (:func:`layout_xatlas`): a chart's uncolored texels from its
    own colored ones, inside the chart's own texels only."""
    cm = cells["chart_map"]
    n = 0
    ys, xs = np.nonzero(cm >= 0)
    ids = cm[ys, xs]
    order = np.argsort(ids, kind="stable")
    ids, ys, xs = ids[order], ys[order], xs[order]
    cut = np.flatnonzero(np.diff(ids)) + 1
    for a_, b_ in zip(np.r_[0, cut], np.r_[cut, len(ids)]):
        yy, xx = ys[a_:b_], xs[a_:b_]
        y0, y1, x0, x1 = yy.min(), yy.max() + 1, xx.min(), xx.max() + 1
        sl = (slice(y0, y1), slice(x0, x1))
        region = np.zeros((y1 - y0, x1 - x0), bool)
        region[yy - y0, xx - x0] = True
        hv = have[sl] & region
        if (hv | ~region).all():
            continue
        blk = rgb[sl]
        if hv.any():
            got = push_pull(blk, hv, region)
            n += int(got.sum())
        else:
            blk[region] = np.asarray(default, np.float32)
            n += int(region.sum())
    return n


def rover_part(scene, sources, station, pool=None, size: int = ROVER_TEXTURE_PX, view_radius_m: float = VIEW_RADIUS_M,
               families: Optional[str] = None, linear: bool = False, rows_per_chunk: int = 128) -> Dict[str, Any]:
    """The rover model and its texture (see the module): {"V", "F", "uv", "texture", "record"}.  ``families``: the
    frames that color it (default :func:`rover_families`)."""
    t0 = time.time()
    if families is None:
        families = rover_families(sources)
    rt = getattr(scene, "rover_triangles", None)
    if rt is None:
        raise ValueError("station mesh: the scene holds no rover model (rpp mesh --rover)")
    up = _unit(station.up)
    Fall = np.asarray(scene.mesh_F, np.int64)[rt[0]:rt[1]]
    used = np.unique(Fall)
    remap = -np.ones(len(scene.mesh_V), np.int64)
    remap[used] = np.arange(len(used))
    V, F = np.asarray(scene.mesh_V, float)[used], remap[Fall]
    nrm, area = triangle_normals(V, F)
    rc_all = _raycaster(np.asarray(scene.mesh_V, float), np.asarray(scene.mesh_F, np.int64))   # terrain and rover
    rc_rov = _raycaster(V, F)
    vps = viewpoints(station.pivot, view_radius_m)
    axes = np.concatenate([np.eye(3), -np.eye(3)])
    good = []
    for vp in vps:                                              # a viewpoint inside the model sees its inside
        t, _ = _cast(rc_rov, vp, axes)
        if int(np.isfinite(t).sum()) < INSIDE_HITS:
            good.append(vp)
    good = np.asarray(good)
    pts = test_points(V, F)
    seen = np.zeros(len(F), bool)
    side = np.zeros(len(F))
    for vp in good:
        for j in range(pts.shape[1]):
            s = seen_from(rc_all, pts[:, j], vp)
            side[s] += np.sign(((vp - pts[s, j]) * nrm[s]).sum(1))
            seen |= s
    # 1.0.5 (Christian, 22 Nov 2026: the rover model has more gray surfaces than it should - "Texture every
    # surface that the ncams see"): a triangle a frame of the station sees - in the frame, nothing of the mesh
    # between - is textured too, wherever the viewer may stand
    seen_vp = seen.copy()
    cam_srcs = rover_sources(sources, families)
    cam = np.zeros(len(F), bool)
    for src in cam_srcs:
        for j in range(pts.shape[1]):
            _, z, inside = src.project(pts[:, j])
            q = np.flatnonzero(inside)
            if not len(q):
                continue
            v = seen_from(rc_all, pts[q, j], src.C)
            q = q[v]
            cam[q] = True
            side[q] += np.sign(((src.C - pts[q, j]) * nrm[q]).sum(1))
    seen = seen_vp | cam
    k = np.flatnonzero(seen)
    nk = nrm[k] * np.where(side[k] < 0, -1.0, 1.0)[:, None]    # the side that is seen
    gw, gh = GRAY_STRIP
    cells = None
    if ROVER_LAYOUT == "xatlas":                                 # 1.1.3: the xatlas layout (see layout_xatlas)
        try:
            import xatlas  # noqa: F401
            cells = layout_xatlas(V, F[k], size, reserved=[(0, 0, gw, gh)])
        except ImportError:
            print("station mesh: the xatlas package is not installed - the rover's texture keeps the planar charts "
                  "(pip install xatlas)", flush=True)
    if cells is None:
        cells = layout_charts(V, F[k], nk, area[k], size, reserved=[(0, 0, gw, gh)])      # 1.0: charts, not a cell each
    args = {"size": size, "linear": linear, "up": tuple(up), "offset_m": ROVER_OFFSET_M, "families": families, "wall_min_cos": None,
            "all_cells": cells, "normals": nk, "regular_families": "".join(f for f in ROVER_HAZCAM if f in families)}
    tex = render_texture(scene, sources, args, pool, rows_per_chunk)
    rgb, have = np.asarray(tex.pop("rgb"), np.float32), tex.pop("source") >= 0
    tex = None
    # 1.0.5: a texel of a triangle a frame sees that no frame colored - the frames' rover masks miss the thin parts
    # and the edges (a strut, a wheel's rim, the arm), and a pixel the mask calls terrain may not color the model -
    # is colored again by the station's own frames without that check (ROVER_UNMASKED_PASS)
    second = 0
    tm = cells.get("tri_map")
    if ROVER_UNMASKED_PASS and tm is not None and cam.any():
        want = (tm >= 0) & ~have
        want &= cam[k][np.where(tm >= 0, tm, 0)]
        if want.any():
            tex2 = render_texture(scene, sources, dict(args, all_cells=dict(cells, tri_map=np.where(want, tm, -1)),
                                                       rover_fallback=True), pool, rows_per_chunk)
            got = want & (tex2["source"] >= 0)
            rgb[got] = np.asarray(tex2["rgb"], np.float32)[got]
            have |= got
            second = int(got.sum())
            tex2 = None
    from .ods import ROVER_GRAY_REL
    from .rover_surface import GRAY_SHADE
    colored = np.zeros(have.shape, bool)
    if cells.get("chart_map") is not None:
        colored = cells["chart_map"] >= 0
    for (x, y), (w, h) in zip(cells["pos"], cells["wh"]):
        colored[int(y):int(y + h), int(x):int(x + w)] = True
    base = rgb[colored & have]
    g0 = ROVER_GRAY_REL * float(np.mean(base)) if len(base) else ROVER_GRAY_REL * 128.0
    gray = np.full(3, g0, np.float32)
    cell_filled = fill_chart_masks(rgb, have, cells, gray) if cells.get("chart_map") is not None else fill_charts(rgb, have, cells, gray)
    shade = 1.0 - GRAY_SHADE * (1.0 - (np.arange(gh) + 0.5) / gh)   # row j: |n . up| = (j + 0.5) / gh
    rgb[0:gh, 0:gw] = (gray[None, None, :] * shade[:, None, None])
    un = np.flatnonzero(~seen)
    ny = np.clip(np.abs(nrm[un] @ up), 0, 1)
    uv_un = np.stack([np.full(len(un), gw / 2.0 / size), np.clip(ny * gh, 0.5, gh - 0.5) / size], axis=1)
    Vo = np.concatenate([V[F[k]].reshape(-1, 3), V[F[un]].reshape(-1, 3)])
    UVo = np.concatenate([cells["uv"].reshape(-1, 2), np.repeat(uv_un, 3, axis=0)])
    Fo = np.arange(len(Vo)).reshape(-1, 3)
    rec = {"triangles": int(len(F)), "textured_triangles": int(len(k)),
           "seen_by_frames": int(cam.sum()), "seen_by_frames_only": int((cam & ~seen_vp).sum()),
           "hazcam_frames": [s_.name for s_ in cam_srcs if s_.name[:1] in ROVER_HAZCAM],
           "seen_from_viewpoints_only": int((seen_vp & ~cam).sum()), "frames": int(len(cam_srcs)),
           "texels_colored_without_rover_mask": second,
           "textured_area_share": round(float(area[k].sum() / max(area.sum(), 1e-12)), 4),
           "viewpoints": int(len(good)), "viewpoints_inside_the_model": int(len(vps) - len(good)),
           "view_radius_m": float(view_radius_m), "families": families, "texture_px": size,
           "texel_mm": None if cells["texel_m"] is None else round(1000 * cells["texel_m"], 2),
           "texels_colored": round(float((colored & have).sum() / max(colored.sum(), 1)), 4),
           "cell_texels_filled": int(cell_filled), "gray_rgb": [round(float(x), 1) for x in gray],
           "charts": int(cells["charts"]), "triangles_per_chart": round(len(k) / max(int(cells["charts"]), 1), 2),
           "chart_max_deg": CHART_MAX_DEG, "layout": cells.get("layout", "charts"), "xatlas": cells.get("xatlas"),
           "seconds": round(time.time() - t0, 1)}
    log.info("station mesh: rover %d of %d triangles textured (%.0f %% of the area; %d viewpoints within %.1f m) in %d charts, "
             "texel %s mm, %.0f %% of the texels colored by the frames (%.0f s)", len(k), len(F), 100 * rec["textured_area_share"],
             len(good), view_radius_m, rec["charts"], rec["texel_mm"], 100 * rec["texels_colored"], rec["seconds"])
    return {"V": Vo, "F": Fo, "uv": UVo, "texture": rgb, "record": rec}


def model_code() -> str:
    """1.0.5: a hash of this module - the code that makes the full 3D model's parts.  Every part's record carries it
    ("model_code"); the station runs (:mod:`rpp.ibr.single_sites`) make a station's model again when it differs, and
    leave the station's mesh and panoramas, which this module does not make, as they are."""
    import hashlib
    return hashlib.sha1(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def model_current(folder: PathLike, kinds: Sequence[str]) -> bool:
    """True when ``folder`` holds a part of each of ``kinds`` (keys of :data:`PART`) made by this code."""
    now = model_code()
    for kind in kinds:
        ok = False
        for f in Path(folder).glob(f"*{PART[kind]}.json"):
            try:
                ok = ok or json.loads(f.read_text(encoding="utf-8")).get("model_code") == now
            except (OSError, ValueError):
                pass
        if not ok:
            return False
    return True


ROVER_KNEE_8BIT = 200      # 1.1.0: the rover texture's highlights roll off from where the terrain's conversion gives 200 ...
ROVER_HEADROOM = 8.0       # ... and reach white only at this many times the white of the terrain's conversion
ROVER_WHITE_FROM = 0.8     # 1.1.0 (2 Dec): from this share of the roll-off on, a texel's color fades to white - neutral at
#                            the top - so a highlight ends in white, not in the white balance's tint, and meets the
#                            saturated pixels (white, ods.SourceImage.rgb) without a colored rim


def rover_rolloff(to8, knee_8bit: int = ROVER_KNEE_8BIT, headroom: float = ROVER_HEADROOM, white_from: float = ROVER_WHITE_FROM):
    """1.1.0 (Christian, 30 Nov 2026, Sol 1965: the washed-out white on the rover deck - "fix both"): the rover
    texture's own highlight roll-off.  The 8-bit conversion of the panoramas (``to8``) is set for the terrain, so the
    sunlit deck, much brighter than the ground, clipped: about 9 % of the rover texture had all three channels above
    235.  This wraps ``to8``.  Per texel, its brightness Y (the channels' mean, in the 16-bit linear units ``to8``
    takes) is shown as ``to8`` shows it up to K, the value ``to8`` turns into ``knee_8bit`` (200); above K the 8-bit
    level climbs on with the LOGARITHM of Y, from ``knee_8bit`` to 254 at ``headroom`` x W (W: the value ``to8`` turns
    into white), easing in - so the deck's highlights, up to 8 times the terrain's white, spread over the levels
    200-254 instead of all landing on 253-255.  The texel's three channels are scaled together to the Y that ``to8``
    turns into that level (its curve read back from a probe), so the hue stays.  The terrain, the panoramas and the
    shell keep ``to8`` as it is.

    1.1.0 (Christian, 2 Dec 2026, Sol0052: "Please make that white if it is saturated"): over the last part of the
    roll-off (u from ``white_from`` to 1) the three channels are drawn together to their mean, so the brightest
    highlights end neutral white (u: how far along the logarithmic roll-off the texel is).

    ``to8`` is first called on the whole texture as before - so the station's shared levels and exposure, where not
    set yet, come from the real texture and not from the probe - and only the texels above K are converted again."""

    def tone(x):
        x = np.asarray(x, np.float32)
        out = to8(x)
        probe = np.geomspace(1e-3, 1e7, 1200).astype(np.float32)
        g = to8(np.repeat(probe[:, None], 3, axis=1).reshape(-1, 1, 3)).reshape(-1, 3)[:, 1].astype(float)
        hit = np.flatnonzero(g >= 254)
        kn = np.flatnonzero(g >= knee_8bit)
        if not len(hit) or not len(kn):
            return out
        W, K = float(probe[hit[0]]), float(probe[kn[0]])
        top = max(headroom * W, 1.01 * K)
        Y = x.mean(axis=-1)
        sel = Y > K
        if not sel.any():
            return out
        y = Y[sel].astype(np.float64)
        u = np.clip(np.log(y / K) / np.log(top / K), 0.0, 1.0)
        a = 2.0
        level = knee_8bit + (254.0 - knee_8bit) * (1.0 - np.exp(-a * u)) / (1.0 - np.exp(-a))
        # the Y that to8 turns into that level: its curve read back, monotonic part only
        gm = np.maximum.accumulate(g)
        keep = np.concatenate([[True], np.diff(gm) > 0])
        yn = np.interp(level, gm[keep], probe[keep].astype(np.float64))
        xs = x[sel] * (yn / np.maximum(y, 1e-9)).astype(np.float32)[:, None]
        if white_from < 1.0:                     # the top of the roll-off fades to white (equal channels at that Y)
            fade = np.clip((u - white_from) / (1.0 - white_from), 0.0, 1.0).astype(np.float32)[:, None]
            m = xs.mean(axis=1, keepdims=True)
            xs = xs + fade * (m - xs)
        out[sel] = to8(xs.reshape(-1, 1, 3)).reshape(-1, 3)
        tone.record = {"white": W, "knee": K, "top": top, "texels_rolled_off": int(sel.sum()), "white_from": white_from}
        return out
    tone.record = {}
    return tone


def write_part(out_dir: PathLike, prefix: str, kind: str, part: Dict[str, Any], station, to8, to16=None,
               texture_of: Optional[str] = None) -> Dict[str, Any]:
    """``<prefix>_<PART[kind]>.npz`` (V in the viewer's frame, F, uv), ``.jpg`` (the texture, 8-bit by ``to8``), ``.json``.

    0.99.40 (Christian, 19 Nov 2026: "the ...mesh_terrain.jpg and full 3D texture should be made projected as 16-bit
    images and converted to 8-bit the same way as the ods"): the texture is projected from the 16-bit linear frames
    when the panoramas are (it was), and ``to16`` (the panoramas' 16-bit encoding: the linear value x 64 x exposure16)
    keeps it as ``<stem>_16.png`` beside the .jpg, so that ``rpp ods --retone`` (:func:`retone_textures`) makes the
    .jpg again from it with the panoramas' own 8-bit conversion."""
    import cv2
    out = Path(out_dir)
    stem = f"{prefix + '_' if prefix else ''}{PART[kind]}"
    white = part.get("white")                                    # 0.99.41: the fifth mode's sky and unused texels
    # 1.1.4.dev22 (Christian, 14 Dec 2026, "do 1 and 3"): ``texture_of`` - the kind of a part written just before with
    # the SAME texture, white and 8-bit conversion (the scape's for the terrain): its .jpg and _16.png are copied, not
    # encoded again (the same bytes; a 16384 px 16-bit PNG and JPEG encoded once instead of twice).
    src = f"{prefix + '_' if prefix else ''}{PART[texture_of]}" if texture_of else None
    if src and kind != "rover" and texture_of != "rover" and (out / (src + ".jpg")).is_file() and \
            ((out / (src + TEXTURE16_SUFFIX)).is_file() or to16 is None):
        files16 = []
        if to16 is not None:
            shutil.copyfile(out / (src + TEXTURE16_SUFFIX), out / (stem + TEXTURE16_SUFFIX))
            files16 = [stem + TEXTURE16_SUFFIX]
        shutil.copyfile(out / (src + ".jpg"), out / (stem + ".jpg"))
        return _write_part_rest(out, stem, kind, part, station, files16)
    t16 = to16(part["texture"]) if to16 is not None else None
    files16 = []
    if t16 is not None:
        if white is not None:
            t16[white] = 65535
        cv2.imwrite(str(out / (stem + TEXTURE16_SUFFIX)), np.ascontiguousarray(t16[..., ::-1]))
        files16 = [stem + TEXTURE16_SUFFIX]
        del t16
    tex8 = (rover_rolloff(to8) if kind == "rover" else to8)(part["texture"])   # 1.1.0: the rover's own highlights
    if white is not None:
        tex8[white] = 255
    ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(tex8[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("station mesh: the texture could not be encoded")
    (out / (stem + ".jpg")).write_bytes(enc.tobytes())
    return _write_part_rest(out, stem, kind, part, station, files16)


def _write_part_rest(out: Path, stem: str, kind: str, part: Dict[str, Any], station, files16) -> Dict[str, Any]:
    """The part's geometry (.npz) and record (.json), after its texture files."""
    Vp = page_frame(part["V"], station.pivot, station.east, station.up, station.north)
    extra = {}
    sh = part.get("shell")
    if sh is not None:                                           # 0.99.32: the surface to the horizon, on the same texture
        extra = {"shell_V": page_frame(sh["V"], station.pivot, station.east, station.up, station.north),
                 "shell_F": np.asarray(sh["F"], np.uint32), "shell_uv": np.asarray(sh["uv"], np.float32)}
    np.savez_compressed(out / (stem + ".npz"), V=Vp, F=np.asarray(part["F"], np.uint32), uv=np.asarray(part["uv"], np.float32), **extra)
    rec = dict(part["record"], kind=kind, files=[stem + ".npz", stem + ".jpg"] + files16, vertices=int(len(Vp)), mesh_triangles=int(len(part["F"])),
               model_code=model_code())
    (out / (stem + ".json")).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def copy_part(src_dir: PathLike, dst_dir: PathLike, prefix: str, kind: str = "rover") -> Optional[Dict[str, Any]]:
    """1.0.6 (Christian, 22 Nov 2026: "The z34 full 3d should use the ncam rover texture"): a part made by another run
    of the same station - the Navcam run's rover, for its Mastcam-Z version, whose own frames do not color the rover
    (they are not a deck pan) and whose context frames never do - copied in under this run's ``prefix``.  The two
    runs share the pivot (1.0.1) and the rover model, so the geometry is the same.  None when ``src_dir`` holds no
    such part."""
    src, dst = Path(src_dir), Path(dst_dir)
    recs = sorted(src.glob(f"*_{PART[kind]}.json"))
    if len(recs) != 1:
        return None
    sstem = recs[0].name[: -len(".json")]
    rec = json.loads(recs[0].read_text(encoding="utf-8"))
    dstem = f"{prefix + '_' if prefix else ''}{PART[kind]}"
    files = []
    for f in rec.get("files") or []:
        sf = src / f
        if not sf.is_file():
            if f.endswith((".npz", ".jpg")):
                return None
            continue
        df = dst / (dstem + f[len(sstem):] if f.startswith(sstem) else f)
        df.write_bytes(sf.read_bytes())
        files.append(df.name)
    rec = dict(rec, files=files, copied_from=str(recs[0]))
    (dst / (dstem + ".json")).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


TEXTURE16_SUFFIX = "_16.png"     # 0.99.40: a part's texture in the 16-bit panoramas' encoding


def retone_textures(folder: PathLike, tone8) -> List[str]:
    """0.99.40: the .jpg of every station mesh part in ``folder`` that has its 16-bit texture, made again by ``tone8``
    (a (h, w, 3) float array in the 16-bit units divided by 64 x exposure16 -> uint8: the panoramas' conversion,
    :func:`rpp.ibr.linear16.retone`).  The .glb files are put together again by the caller (:func:`assemble`)."""
    import cv2
    done = []
    rover8 = None
    for f in sorted(set(Path(folder).glob("*station_mesh_*" + TEXTURE16_SUFFIX)) | set(Path(folder).glob("*station_scape_*" + TEXTURE16_SUFFIX))):
        a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if a is None or a.dtype != np.uint16:
            continue
        if PART["rover"] in f.name:                              # 1.1.0: the rover's own highlight roll-off
            rover8 = rover8 or rover_rolloff(tone8)
            v = rover8(a[..., :3].astype(np.float32))
        else:
            v = tone8(a[..., :3].astype(np.float32))             # BGR in, BGR out
        v[(a[..., :3] == 65535).all(axis=-1)] = 255              # 0.99.41: the white sky and unused texels stay white
        dst = f.with_name(f.name[:-len(TEXTURE16_SUFFIX)] + ".jpg")
        ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(v), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            dst.write_bytes(enc.tobytes())
            done.append(dst.name)
        del a, v
    return done


SKIN_JPEG_QUALITY = 90


def write_skins(folder: PathLike, levels_file: Optional[PathLike] = None) -> Dict[str, Any]:
    """0.99.41: the color skins of the fifth mode's texture in ``folder`` - ``<stem>_<tag>.jpg`` beside
    ``<stem>.jpg`` for the tags of :data:`rpp.ibr.color_products.SKIN_TAGS` (enhanced color, enhanced tone, original
    color, decorrelation stretch), from its 16-bit texture with the station's own parameters
    (:func:`rpp.ibr.color_products.texture_products`).  The viewer puts a skin on the terrain and its shell in place of
    the file's texture, in the full 3D and the local 3D terrain.  {} when the folder has no 16-bit full 3D texture."""
    import cv2
    from .color_products import SKIN_TAGS, texture_products
    from .linear16 import UNITS_PER_8BIT, _exposure16
    d = Path(folder)
    done: Dict[str, Any] = {}
    for f in sorted(d.glob("*" + PART["scape"] + TEXTURE16_SUFFIX)):
        a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if a is None or a.dtype != np.uint16:
            continue
        stem = f.name[:-len(TEXTURE16_SUFFIX)]
        try:
            rec = json.loads((d / (stem + ".json")).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rec = {}
        tpd = rec.get("texels_per_deg") or (a.shape[1] / 2.0 * HORIZON_FRAC / 95.0)
        views = texture_products(a[..., :3], UNITS_PER_8BIT * _exposure16(d), d, levels_file, float(tpd))
        for tag, v in views.items():
            ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(v), [cv2.IMWRITE_JPEG_QUALITY, SKIN_JPEG_QUALITY])
            if ok:
                (d / f"{stem}_{tag}.jpg").write_bytes(enc.tobytes())
                done[SKIN_TAGS[tag]] = f"{stem}_{tag}.jpg"
        del a, views
    if done:
        log.info("station mesh: the full 3D texture's color skins %s", ", ".join(done.values()))
    return done


def skin_files(folder: PathLike) -> Dict[str, Path]:
    """0.99.41: {view key: file} of the color skins of the fifth mode's texture in ``folder`` (:func:`write_skins`)."""
    from .color_products import SKIN_TAGS
    d = Path(folder)
    out = {}
    for tex in sorted(d.glob("*" + PART["scape"] + ".jpg")):
        for tag, key in SKIN_TAGS.items():
            f = tex.with_name(tex.name[:-4] + f"_{tag}.jpg")
            if f.is_file():
                out[key] = f
        # 1.1.0: the normal map of the measured surface in the same layout (rpp.ibr.normal_bake) - the normal view's skin
        from .normal_bake import NORMAL_TAG, NORMAL_VIEW_KEY
        f = tex.with_name(tex.name[:-4] + f"_{NORMAL_TAG}.png")
        if f.is_file():
            out[NORMAL_VIEW_KEY] = f
    return out


# ------------------------------------------------------------------------------------------- the file
def glb_bytes(parts: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, bytes]], extras: Optional[Dict[str, Any]] = None) -> bytes:
    """A binary glTF 2.0 file of textured meshes ``(name, V, F, uv, jpeg)``: unlit, double-sided materials.  A part
    whose ``jpeg`` is a string uses the texture of the earlier part of that name."""
    chunks, views = [], []

    def add(b: bytes, target: Optional[int] = None) -> int:
        off = sum(len(p) for p in chunks)
        chunks.append(b + b"\x00" * (-len(b) % 4))
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(b)}
        if target:
            v["target"] = target
        views.append(v)
        return len(views) - 1
    acc, meshes, mats, texs, imgs, nodes = [], [], [], [], [], []
    by_name: Dict[str, int] = {}
    for name, V, F, uv, jpg in parts:
        V = np.ascontiguousarray(V, "<f4")
        uv = np.ascontiguousarray(uv, "<f4")
        F = np.ascontiguousarray(F, "<u4").reshape(-1)
        a_v = len(acc)
        acc.append({"bufferView": add(V.tobytes(), 34962), "componentType": 5126, "count": int(len(V)), "type": "VEC3",
                    "min": [float(x) for x in V.min(axis=0)], "max": [float(x) for x in V.max(axis=0)]})
        acc.append({"bufferView": add(uv.tobytes(), 34962), "componentType": 5126, "count": int(len(uv)), "type": "VEC2"})
        acc.append({"bufferView": add(F.tobytes(), 34963), "componentType": 5125, "count": int(len(F)), "type": "SCALAR"})
        if isinstance(jpg, str):                                 # 0.99.32: the texture of the part of that name
            ti = by_name[jpg]
        else:
            imgs.append({"bufferView": add(bytes(jpg)), "mimeType": "image/jpeg", "name": name})
            texs.append({"source": len(imgs) - 1, "sampler": 0})
            ti = by_name[name] = len(texs) - 1
        mats.append({"name": name, "doubleSided": True, "extensions": {"KHR_materials_unlit": {}},
                     "pbrMetallicRoughness": {"baseColorTexture": {"index": ti}, "metallicFactor": 0.0, "roughnessFactor": 1.0}})
        meshes.append({"name": name, "primitives": [{"attributes": {"POSITION": a_v, "TEXCOORD_0": a_v + 1}, "indices": a_v + 2,
                                                     "material": len(mats) - 1, "mode": 4}]})
        nodes.append({"mesh": len(meshes) - 1, "name": name})
    doc = {"asset": {"version": "2.0", "generator": "rpp.ibr.station_mesh"}, "extensionsUsed": ["KHR_materials_unlit"],
           "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes, "accessors": acc,
           "materials": mats, "textures": texs, "images": imgs,
           "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
           "bufferViews": views, "buffers": [{"byteLength": sum(len(p) for p in chunks)}]}
    from .xmp import author_fields, software                    # 0.99.53: the author and the RPP version
    doc["asset"]["generator"] = f"{software()} (rpp.ibr.station_mesh)"
    doc["asset"]["extras"] = dict(extras or {}, **author_fields())
    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    binary = b"".join(chunks)
    total = 12 + 8 + len(js) + 8 + len(binary)
    return (struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(js), b"JSON") + js
            + struct.pack("<I4s", len(binary), b"BIN\x00") + binary)


def _part_files(folder: Path, kind: str) -> Optional[Tuple[Path, Path, Path]]:
    for npz in sorted(Path(folder).glob(f"*{PART[kind]}.npz")):
        jpg, js = npz.with_suffix(".jpg"), npz.with_suffix(".json")
        if jpg.is_file():
            return npz, jpg, js
    return None


def glb_texture(path: PathLike, kind: str) -> bytes:
    """The JPEG bytes of a part's texture for a .glb: the file itself, or - the rover's, made at ROVER_TEXTURE_PX - a
    copy reduced to ROVER_GLB_PX (1.0.1: the 8k texture stays beside the .glb, a headset is served 4k)."""
    data = Path(path).read_bytes()
    if kind != "rover":
        return data
    import cv2
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None or max(img.shape[:2]) <= ROVER_GLB_PX:
        return data
    k = ROVER_GLB_PX / float(max(img.shape[:2]))
    small = cv2.resize(img, (int(round(img.shape[1] * k)), int(round(img.shape[0] * k))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return buf.tobytes() if ok else data


def assemble_scape(folder: PathLike, rover_folder: Optional[PathLike] = None, out: Optional[PathLike] = None) -> Optional[Dict[str, Any]]:
    """0.99.32: ``<prefix>_station_scape.glb`` in ``folder`` - the fifth mode's file: the meshes "terrain" (the near
    terrain), "horizon" (the shell, on the terrain's texture - so it comes after it in the file; the viewer draws it
    first, by its render order, without the depth test) and "rover" (the rover part of ``rover_folder``, default
    ``folder/with_rover``, with its own texture).  None without a scape part."""
    d = Path(folder)
    tp = _part_files(d, "scape")
    if tp is None:
        return None
    rp = _part_files(Path(rover_folder) if rover_folder else d / "with_rover", "rover")
    recs: Dict[str, Any] = {}
    with np.load(tp[0]) as z:
        if "shell_V" not in z:
            return None
        parts = [("terrain", z["V"], z["F"], z["uv"], tp[1].read_bytes()), ("horizon", z["shell_V"], z["shell_F"], z["shell_uv"], "terrain")]
    try:
        recs["terrain"] = json.loads(tp[2].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        recs["terrain"] = {}
    if rp is not None:
        with np.load(rp[0]) as z:
            parts.append(("rover", z["V"], z["F"], z["uv"], glb_texture(rp[1], "rover")))
        try:
            recs["rover"] = json.loads(rp[2].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            recs["rover"] = {}
    stem = tp[0].name[:-len(PART["scape"] + ".npz")]
    glb = Path(out) if out else d / (stem + SCAPE_SUFFIX)
    t = recs["terrain"]
    extras = {"station_scape": {"frame": "meters about the pivot: x east, y up, z south", "parts": [p[0] for p in parts],
                                "fade_m": t.get("fade_m") or list(FADE_M), "dome_m": (t.get("shell") or {}).get("dome_m", DOME_M),
                                "view_radius_m": (recs.get("rover") or {}).get("view_radius_m", VIEW_RADIUS_M)}}
    glb.write_bytes(glb_bytes(parts, extras))
    from .obj import write_beside as _obj                        # 1.1.3: the full 3D model in OBJ form too (not published)
    _obj(glb)
    rec = {"file": glb.name, "bytes": glb.stat().st_size, "parts": recs, "triangles": int(sum(len(p[2]) for p in parts)),
           "fade_m": extras["station_scape"]["fade_m"], "dome_m": extras["station_scape"]["dome_m"]}
    glb.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log.info("station mesh: %s - %s, %d triangles, %.1f MB", glb.name, " + ".join(p[0] for p in parts), rec["triangles"], rec["bytes"] / 1e6)
    return rec


def assemble(folder: PathLike, rover_folder: Optional[PathLike] = None, out: Optional[PathLike] = None) -> Optional[Dict[str, Any]]:
    """``<prefix>_station_mesh.glb`` in ``folder`` (the station's terrain-only folder) from its terrain part and the
    rover part of ``rover_folder`` (default ``folder/with_rover``; the rover is left out when it has none).  None
    without a terrain part."""
    d = Path(folder)
    tp = _part_files(d, "terrain")
    if tp is None:
        log.info("station mesh: no terrain part in %s (rpp ods --station-mesh)", d)
        return None
    rp = _part_files(Path(rover_folder) if rover_folder else d / "with_rover", "rover")
    parts, recs = [], {}
    for kind, files in (("terrain", tp), ("rover", rp)):
        if files is None:
            continue
        with np.load(files[0]) as z:
            parts.append((kind, z["V"], z["F"], z["uv"], glb_texture(files[1], kind)))
        try:
            recs[kind] = json.loads(files[2].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            recs[kind] = {}
    stem = tp[0].name[:-len(PART["terrain"] + ".npz")]
    glb = Path(out) if out else d / (stem + SUFFIX)
    extras = {"station_mesh": {"frame": "meters about the pivot: x east, y up, z south", "parts": list(recs),
                               "radius_m": recs["terrain"].get("radius_m"), "fade_m": list(FADE_M), "view_radius_m": (recs.get("rover") or {}).get("view_radius_m", VIEW_RADIUS_M)}}
    glb.write_bytes(glb_bytes(parts, extras))
    rec = {"file": glb.name, "bytes": glb.stat().st_size, "parts": recs,
           "triangles": int(sum(len(p[2]) for p in parts)), "fade_m": list(FADE_M)}
    glb.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log.info("station mesh: %s - %s, %d triangles, %.1f MB", glb.name, " + ".join(recs), rec["triangles"], rec["bytes"] / 1e6)
    return rec


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="the station mesh file (.glb) of a station's terrain and rover parts")
    ap.add_argument("folder", help="the station's terrain-only folder (its with_rover folder holds the rover part)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    one, two = assemble(a.folder), assemble_scape(a.folder)
    return 0 if (one or two) else 1


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------------------------------------------------
# 1.1.4: from rpp.ibr.shell (the shell goes; these are the terrain's): the eye's azimuth shift, the terrain's triangles
# without the skins that hang in the sky, and the hole closer
# ---------------------------------------------------------------------------------------------------------------------
def eye_azimuth_shift_deg(range_m: np.ndarray, eye_offset_m: float) -> np.ndarray:
    """1.1.0: how far (deg, + clockwise from above) an ODS eye's pixel lies from a point's direction seen from the pivot.
    The eye's rays start ``eye_offset_m`` to the side of the pivot (- left, + right: :func:`rpp.ibr.ods.ods_rays`, the
    separation times cos(elevation)) and look along the column's azimuth; the point at ``range_m`` from the pivot is in
    the eye's column azimuth + asin(-offset / range) - elevation drops out, as the horizontal range and the offset
    both scale with cos(elevation).  0 where the range is not finite or not positive (the sky)."""
    r = np.asarray(range_m, np.float64)
    ok = np.isfinite(r) & (r > abs(eye_offset_m))
    return np.where(ok, np.degrees(np.arcsin(np.clip(-float(eye_offset_m) / np.where(ok, r, 1.0), -1.0, 1.0))), 0.0)


def terrain_faces(d: Path, stem: str, V: np.ndarray, F: np.ndarray) -> Tuple[np.ndarray, int]:
    """1.0.7: the terrain part's triangles without the skins that hang in the sky (:func:`rpp.ibr.sky.drop_faces` - the
    surface the panorama's center sees in the pixels painted with the background); (F, the number left out).
    ``stem``: the files' prefix with its underscore."""
    dropped = 0
    try:
        from .sky import clean_masks, drop_faces
        m = clean_masks(d, stem[:-1] if stem.endswith("_") else stem)
        if m is not None and (m["painted"].any() or m["hanging"].any() or m["floating"].any()):
            with np.load(d / f"{stem}ods_centre_depth.npz") as zd:
                rng = zd["range"]
            try:
                az0 = float(json.loads((d / "ods.json").read_text(encoding="utf-8")).get("azimuth_of_column_0_deg") or 0.0)
            except (OSError, ValueError):
                az0 = 0.0
            keep = drop_faces(V, F, rng, m["painted"] | m["hanging"] | m["floating"], az0)
            dropped = int((~keep).sum())
            F = F[keep]
    except Exception as e:                                       # noqa: BLE001 - the terrain as it was made
        log.warning("shell: the terrain's sky side was not cleaned (%s: %s)", type(e).__name__, e)
    return F, dropped


# z110 (Christian, 7 Dec 2026: "black surfaces" - black jagged patches on and beside rocks in Full 3D at Van Zyl and Chal
# Rocks): open holes in the near terrain sheet (the cuts of the carving, the view patches and the wall guard leave
# boundary loops that are not sewn shut: Chal Rocks 81 loops inside the rim, up to 0.9 m across within 10 m of the mast).
# Through a hole the viewer shows its black background - there is nothing below the one sheet, and the shell begins at
# 35 m.  Each hole is closed here, where the viewer's file is put together: a fan from the hole's centroid over its
# rim, the new triangles textured from the disc in their own direction (the picture the pivot saw there).
CLOSE_HOLES = True
HOLE_MAX_RIM_M = 12.0           # a loop longer than this is not a hole (the outer rim, a large opening) and stays
HOLE_RIM_KEEP_M = 1.0           # nor one that reaches within this of the terrain's outer radius
HOLE_WELD_M = 1e-4              # vertices this close count as one when the rims are found
HOLE_MAX_SPAN_M = 1.5           # a rim that is not one simple loop (several loops touching at a corner, a T-junction's slit)
#                                 is closed too when it is this compact: Chal Rocks' largest visible hole is such a rim


# 1.1.5.dev24 bundle d (Christian, 16 Dec 2026, Sol0116: "some rpv stations show black surfaces"; "build the fix to
# the holes ... without adding spikes or other problems"): the fan above leaves a rim open when it is not one simple
# loop and wider than HOLE_MAX_SPAN_M, or long (Sol0116: 24 of 585, one of them 1.5 x 3.3 m on the wheel tracks 9 m
# from the mast, a black streak 8 deg wide in the viewer), and a fan from the centroid of a rim that is far from flat,
# seen at a low angle, does not cover its gap from the mast (33 more gaps at Sol0116).  After the fans, every rim
# inside the radius is therefore closed AS THE MAST SEES IT, with no walk along the rim (its triangles lie edge-on or
# turned away from the mast as often as not, so neither the rim's direction nor its inside can be told from them): the
# rim's vertices are laid on a plane across the mast's line of sight and joined by a Delaunay triangulation, and a
# triangle is kept only where the mast still sees NOTHING through it (a picture of what the sheet and the fans cover,
# made once), so what is added tiles the gap the mast looks through; what then still lies open between rims is closed
# the same way from every rim vertex at its edge.  The new triangles join rim
# vertices only: no vertex is made, so nothing can stand above or below
# the rim (no spike).  Left out: a triangle with an edge over HOLE_VIEW_MAX_EDGE_M, or whose corners' ranges differ by
# more than HOLE_VIEW_MAX_RANGE_RATIO (a sheet along the line of sight).  Not tried: a rim that reaches the outer
# radius, one wider than HOLE_VIEW_MAX_SPAN_M, one with more than HOLE_VIEW_MAX_VERTICES vertices, one that is not in
# front of the mast in one view or lies under HOLE_VIEW_MIN_EL_DEG (around the mast's foot: the rover stands there).
HOLE_VIEW = True
HOLE_VIEW_MAX_SPAN_M = 12.0
HOLE_VIEW_MAX_VERTICES = 3000
HOLE_VIEW_MIN_COS = 0.5         # every rim vertex within acos(this) of the rim's mean direction from the mast (60 deg:
#                                 a rim that spans more is a large opening near the mast, and stays as it is)
HOLE_VIEW_MIN_EL_DEG = -50.0    # ... and none below this (within 1.7 m of the mast's foot, under the rover): toward its
#                                 pole the cover picture draws a triangle wrongly (a fan that reaches the nadir)
HOLE_VIEW_MAX_EDGE_M = 6.0
HOLE_VIEW_MAX_RANGE_RATIO = 1.6
HOLE_VIEW_COVER_WIDTH = 8192    # the picture of what the sheet covers: equirectangular from the mast, this wide
HOLE_VIEW_OPEN_SHARE = 0.25     # a triangle is kept when the mast sees nothing through this share of it (drawn on the
HOLE_VIEW_OPEN_PX = 6           # cover picture), or through this many of its pixels: a sliver of the gap counts.  Where
#                                 it lies over surface the mast sees, it shows the same picture there (the disc's)
HOLE_VIEW_GAP_MAX_PX = 60000    # the last pass: a gap the mast sees through, up to this many pixels of the cover picture
#                                 (about 116 deg2; the sky and the ground beyond the radius are one far larger piece)


def view_cover(Vw: np.ndarray, Fw: np.ndarray, width: int = HOLE_VIEW_COVER_WIDTH) -> np.ndarray:
    """(width / 2, width) uint8: 1 where a ray from the origin (the mast) meets a triangle; row 0 straight up, column 0
    toward +z, turning toward +x."""
    import cv2
    W, H = int(width), int(width) // 2
    cov = np.zeros((H, W), np.uint8)
    r = np.maximum(np.linalg.norm(Vw, axis=1), 1e-9)
    x = (np.degrees(np.arctan2(Vw[:, 0], Vw[:, 2])) % 360.0) / 360.0 * W
    y = (90.0 - np.degrees(np.arcsin(np.clip(Vw[:, 1] / r, -1.0, 1.0)))) / 180.0 * H
    X, Y = x[Fw], y[Fw]
    ok = (X.max(axis=1) - X.min(axis=1)) < W / 2
    cv2.fillPoly(cov, list(np.rint(np.stack([X[ok], Y[ok]], -1) * 16).astype(np.int32)), 1, shift=4)
    Xw = X[~ok].copy()                                           # across column 0: drawn at both ends
    Xw[Xw < W / 2] += W
    for dx in (0, -W):
        cv2.fillPoly(cov, list(np.rint(np.stack([Xw + dx, Y[~ok]], -1) * 16).astype(np.int32)), 1, shift=4)
    return cov


def _open_px(cov: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """For the triangles (A, B, C: (n, 3) corners) drawn on the cover picture: (pixels, pixels through which the mast
    sees nothing).  A triangle smaller than a pixel counts as the pixel under its middle."""
    import cv2
    H, W = cov.shape

    def px(P):
        r = np.maximum(np.linalg.norm(P, axis=1), 1e-9)
        return ((np.degrees(np.arctan2(P[:, 0], P[:, 2])) % 360.0) / 360.0 * W,
                (90.0 - np.degrees(np.arcsin(np.clip(P[:, 1] / r, -1.0, 1.0)))) / 180.0 * H)
    xs, ys = zip(px(A), px(B), px(C))
    X, Y = np.stack(xs, 1), np.stack(ys, 1)
    wrap = (X.max(axis=1) - X.min(axis=1)) > W / 2               # across column 0: moved to one side, read modulo W
    X = np.where(wrap[:, None] & (X < W / 2), X + W, X)
    tot, opn = np.zeros(len(A), int), np.zeros(len(A), int)
    for i in range(len(A)):
        x0, x1 = int(np.floor(X[i].min())), int(np.ceil(X[i].max())) + 1
        y0, y1 = max(0, int(np.floor(Y[i].min()))), min(H, int(np.ceil(Y[i].max())) + 1)
        if y1 <= y0:
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(m, np.rint(np.stack([X[i] - x0, Y[i] - y0], 1) * 16).astype(np.int32), 1, shift=4)
        roi = cov[y0:y1][:, np.arange(x0, x1) % W]
        tot[i] = int(m.sum())
        opn[i] = int((m.astype(bool) & (roi == 0)).sum())
        if tot[i] == 0:
            tot[i] = 1
            opn[i] = int(cov[min(H - 1, max(0, int(Y[i].mean()))), int(X[i].mean()) % W] == 0)
    return tot, opn


def close_holes_in_view(Vw: np.ndarray, rim: np.ndarray, cov: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    """One rim (the ids ``rim`` of its vertices among ``Vw``) closed as the mast at the origin sees it (see HOLE_VIEW;
    ``cov``: :func:`view_cover` of the sheet).  -> (triangles (m, 3) of rim vertices, turned to face the mast;
    {"candidates", "kept", "covered", "long", "along_the_view"}), or no triangles with "not_in_one_view"."""
    from scipy.spatial import Delaunay
    rec = {"candidates": 0, "kept": 0, "covered": 0, "long": 0, "along_the_view": 0, "not_in_one_view": 0}
    none = np.zeros((0, 3), np.int64)
    P = Vw[rim]
    rng = np.maximum(np.linalg.norm(P, axis=1), 1e-9)
    D = P / rng[:, None]
    n0 = D.mean(axis=0)
    if len(rim) < 3 or np.linalg.norm(n0) < 1e-6:
        rec["not_in_one_view"] = 1
        return none, rec
    n0 = n0 / np.linalg.norm(n0)
    cosv = D @ n0
    if float(cosv.min()) < HOLE_VIEW_MIN_COS:
        rec["not_in_one_view"] = 1
        return none, rec
    e1 = np.cross(n0, [0.0, 1.0, 0.0] if abs(n0[1]) < 0.9 else [1.0, 0.0, 0.0])
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(n0, e1)
    xy = np.stack([D @ e1 / cosv, D @ e2 / cosv], axis=1)
    try:
        T = Delaunay(xy, qhull_options="QJ Qbb").simplices.astype(np.int64)
    except Exception:                                            # noqa: BLE001 - every point on one line: nothing to close
        return none, rec
    rec["candidates"] = int(len(T))
    A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    edge = np.maximum(np.maximum(np.linalg.norm(B - A, axis=1), np.linalg.norm(C - B, axis=1)), np.linalg.norm(A - C, axis=1))
    rr = rng[T]
    long_ = edge > HOLE_VIEW_MAX_EDGE_M
    along = (rr.max(axis=1) / rr.min(axis=1)) > HOLE_VIEW_MAX_RANGE_RATIO
    tot, opn = _open_px(cov, A, B, C)
    open_ = (opn >= HOLE_VIEW_OPEN_PX) | (opn >= HOLE_VIEW_OPEN_SHARE * tot) & (opn > 0)
    keep = open_ & ~long_ & ~along
    rec.update(kept=int(keep.sum()), covered=int((~open_).sum()), long=int((open_ & long_).sum()),
               along_the_view=int((open_ & ~long_ & along).sum()))
    T = T[keep]
    if len(T):                                                   # facing the mast (the viewer draws both sides)
        nrm = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        flip = np.einsum("ij,ij->i", nrm, P[T[:, 0]]) > 0
        T[flip] = T[flip][:, [0, 2, 1]]
    return rim[T], rec


def close_holes(V: np.ndarray, F: np.ndarray, uv: np.ndarray, uv_of, max_rim_m: float = HOLE_MAX_RIM_M,
                rim_keep_m: float = HOLE_RIM_KEEP_M, weld_m: float = HOLE_WELD_M) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """z110: the terrain sheet's holes closed.  The rims are the edges of one triangle only, found with the vertices
    welded (a cell's triangle has its own copies of its corners); each rim that is one simple loop, no longer than
    ``max_rim_m`` and not near the outer radius (or not simple but within ``HOLE_MAX_SPAN_M``), gets a fan of triangles
    from its centroid, on new vertices whose
    texture coordinates are ``uv_of`` (positions -> uv on the disc).  -> (V, F, uv, record)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    V = np.asarray(V)
    F = np.asarray(F, np.int64)
    q = np.round(np.asarray(V, float) / weld_m).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    Fw = inv[F]
    Vw = np.asarray(V, float)[first]
    E = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]])
    Es = np.sort(E, axis=1)
    key = Es[:, 0] * (len(Vw) + 1) + Es[:, 1]
    u, cnt = np.unique(key, return_counts=True)
    one = np.isin(key, u[cnt == 1])
    B = E[one]                                                   # directed as in their triangle
    rec: Dict[str, Any] = {"rim_edges": int(len(B)), "loops": 0, "closed": 0, "triangles_added": 0, "m2": 0.0,
                           "left_open": {"long": 0, "not_simple": 0, "at_the_rim": 0}}
    if not len(B):
        return V, F, uv, rec
    n = len(Vw)
    g = coo_matrix((np.ones(len(B)), (B[:, 0], B[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    comp = lab[B[:, 0]]
    outer = float(np.hypot(Vw[:, 0], Vw[:, 2]).max())
    newV, newUV, newF = [], [], []
    base = len(V)
    view: Dict[str, Any] = {"rims": 0, "closed": 0, "triangles_added": 0, "m2": 0.0, "longest_edge_m": 0.0,
                            "triangles_left_out": {"covered": 0, "long": 0, "along_the_view": 0},
                            "left_open": {"too_wide": 0, "too_many_vertices": 0, "not_in_one_view": 0}}
    cover: List[np.ndarray] = []
    pending: List[Tuple[np.ndarray, Optional[str]]] = []          # every rim inside the radius, for the view pass

    def in_view(e_, why: str) -> bool:
        """bundle d: rim vertices (a rim's edges, or the ids themselves) closed as the mast sees them (see
        HOLE_VIEW); False: nothing added."""
        if not HOLE_VIEW:
            return False
        vv_ = np.unique(np.asarray(e_).ravel())
        if len(vv_) < 3:                                         # (a gap with no rim at its edge: surface seen edge-on)
            view["gaps_without_a_rim"] = view.get("gaps_without_a_rim", 0) + 1
            return False
        P_ = Vw[vv_]
        view["rims"] += 1
        if float(np.degrees(np.arcsin(np.clip(P_[:, 1] / np.maximum(np.linalg.norm(P_, axis=1), 1e-9), -1.0, 1.0))).min()) < HOLE_VIEW_MIN_EL_DEG:
            view["left_open"]["under_the_mast"] = view["left_open"].get("under_the_mast", 0) + 1
            return False
        if float(np.linalg.norm(P_.max(axis=0) - P_.min(axis=0))) > HOLE_VIEW_MAX_SPAN_M:
            view["left_open"]["too_wide"] += 1
            return False
        if len(vv_) > HOLE_VIEW_MAX_VERTICES:
            view["left_open"]["too_many_vertices"] += 1
            return False
        T, r_ = close_holes_in_view(Vw, vv_, cover[0])
        for k_ in ("covered", "long", "along_the_view"):
            view["triangles_left_out"][k_] += r_[k_]
        if r_["not_in_one_view"]:
            view["left_open"]["not_in_one_view"] += 1
            return False
        if not len(T):
            view["nothing_to_add"] = view.get("nothing_to_add", 0) + 1
            return False
        used_ = np.unique(T)
        loc_ = {int(v): i for i, v in enumerate(used_)}
        k0_ = base + sum(len(x) for x in newV)
        pts_ = Vw[used_]
        newV.append(pts_)
        newUV.append(np.asarray(uv_of(pts_), np.float32))
        for a_, b_, c_ in T:
            newF.append((k0_ + loc_[int(a_)], k0_ + loc_[int(b_)], k0_ + loc_[int(c_)]))
        A_, B_, C_ = Vw[T[:, 0]], Vw[T[:, 1]], Vw[T[:, 2]]
        view["m2"] += float(0.5 * np.linalg.norm(np.cross(B_ - A_, C_ - A_), axis=1).sum())
        view["longest_edge_m"] = max(view["longest_edge_m"], float(max(np.linalg.norm(B_ - A_, axis=1).max(),
                                     np.linalg.norm(C_ - B_, axis=1).max(), np.linalg.norm(A_ - C_, axis=1).max())))
        view["triangles_added"] += len(T)
        view["closed"] += 1
        view[why] = view.get(why, 0) + 1
        return True

    for ci in np.unique(comp):
        sel = comp == ci
        e = B[sel]
        rec["loops"] += 1
        vv, deg = np.unique(e.ravel(), return_counts=True)
        P = Vw[vv]
        if np.hypot(P[:, 0], P[:, 2]).max() > outer - rim_keep_m:
            rec["left_open"]["at_the_rim"] += 1
            continue
        if np.any(deg != 2) and float(np.linalg.norm(P.max(axis=0) - P.min(axis=0))) > HOLE_MAX_SPAN_M:
            pending.append((e, "not_simple"))
            continue
        rec["not_simple_closed"] = rec.get("not_simple_closed", 0) + int(np.any(deg != 2))
        length = float(np.linalg.norm(Vw[e[:, 0]] - Vw[e[:, 1]], axis=1).sum())
        span = float(np.linalg.norm(P.max(axis=0) - P.min(axis=0)))
        if length > max_rim_m and span > HOLE_MAX_SPAN_M:        # a jagged slit (Van Zyl at 1.6 m: 15 m of rim, 0.7 m
            #                                                      across) is a hole by its span
            pending.append((e, "long"))
            continue
        c = Vw[vv].mean(axis=0)
        loc = {int(v): i for i, v in enumerate(vv)}
        k0 = base + sum(len(x) for x in newV)
        pts = np.vstack([Vw[vv], c[None]])
        newV.append(pts)
        newUV.append(np.asarray(uv_of(pts), np.float32))
        ic = k0 + len(vv)
        for a, b in e:                                           # opposite to the rim's own direction: the same side up
            newF.append((k0 + loc[int(b)], k0 + loc[int(a)], ic))
            rec["m2"] += 0.5 * float(np.linalg.norm(np.cross(Vw[a] - c, Vw[b] - c)))
        rec["closed"] += 1
        pending.append((e, None))
    # bundle d, the view pass: after the fans, on what the mast still sees nothing through.  The rims the fan left open
    # and the rims it closed alike: a fan from the centroid of a rim that is far from flat, seen at a low angle, does
    # not cover the gap from the mast (Sol0116: 33 of the gaps left were beside fanned rims)
    n_fan = len(newF)
    if HOLE_VIEW and pending:
        fanV = np.concatenate(newV) if newV else np.zeros((0, 3))
        allV = np.vstack([Vw, fanV])
        fanF = (np.asarray(newF, np.int64) - base + len(Vw)) if newF else np.zeros((0, 3), np.int64)
        cover.append(view_cover(allV, np.vstack([Fw, fanF])))
    for e_, why_ in pending:
        ok_ = in_view(e_, "were_" + why_ if why_ else "topped_up_fans")
        if why_ and not ok_:
            rec["left_open"][why_] += 1
    # ... and what is still open after that lies between rims (a piece of surface standing in a gap has its own rim):
    # each direction-connected gap the mast still sees through, with every rim vertex at its edge
    if HOLE_VIEW and pending:
        import cv2
        cov2 = cover[0]
        if len(newF) > n_fan:
            cov2 = view_cover(np.vstack([Vw, np.concatenate(newV)]), np.vstack([Fw, np.asarray(newF, np.int64) - base + len(Vw)]))
        Hc, Wc = cov2.shape
        rim_ids = np.unique(B.ravel())
        Pr = Vw[rim_ids]
        rr_ = np.maximum(np.linalg.norm(Pr, axis=1), 1e-9)
        cx = np.floor((np.degrees(np.arctan2(Pr[:, 0], Pr[:, 2])) % 360.0) / 360.0 * Wc).astype(int) % Wc
        cy = np.clip(np.floor((90.0 - np.degrees(np.arcsin(np.clip(Pr[:, 1] / rr_, -1.0, 1.0)))) / 180.0 * Hc).astype(int), 0, Hc - 1)
        inside = np.hypot(Pr[:, 0], Pr[:, 2]) < outer - rim_keep_m
        nlab, lab_, st_, _c = cv2.connectedComponentsWithStats((cov2 == 0).astype(np.uint8), connectivity=8)
        small = np.flatnonzero((st_[:, cv2.CC_STAT_AREA] >= HOLE_VIEW_OPEN_PX) & (st_[:, cv2.CC_STAT_AREA] <= HOLE_VIEW_GAP_MAX_PX))
        small = small[small > 0]
        if len(small):
            keep_lab = np.zeros(nlab, np.float32)
            keep_lab[small] = small
            near = cv2.dilate(keep_lab[lab_], np.ones((7, 7), np.uint8)).astype(np.int64)
            at = near[cy, cx]
            cover[0] = cov2
            for g_ in np.unique(at[(at > 0) & inside]):
                view["gaps"] = view.get("gaps", 0) + 1
                in_view(rim_ids[(at == g_) & inside], "gaps_between_rims")
    rec["fan_triangles"] = n_fan
    if newF:
        V = np.concatenate([V, np.concatenate(newV).astype(V.dtype)])
        uv = np.concatenate([np.asarray(uv), np.concatenate(newUV).astype(np.asarray(uv).dtype)])
        F = np.concatenate([F, np.asarray(newF, F.dtype)])
        rec["triangles_added"] = len(newF)
    rec["m2"] = round(rec["m2"], 3)
    view["m2"], view["longest_edge_m"] = round(view["m2"], 3), round(view["longest_edge_m"], 3)
    rec["closed_in_view"] = view
    return V, F, uv, rec
