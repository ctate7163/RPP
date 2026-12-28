"""rover_photogrammetry.ibr.skyline - one skyline for a station (1.2.1).

Christian, 22 Dec 2026, 12:08: "Yes to all three", to one skyline and one sky in place of the rules that told sky from land by
color and lost far hills in the haze (or left slabs of a frame's own sky standing).  A line, per direction, says where the land
ends.  Above it the display shows the fitted sky, below it nothing is painted (:mod:`rover_photogrammetry.ibr.sky`).

The witnesses:

1. **Hand points** (``data/skyline_points.json``) win.
2. **The frames themselves**: the step in color from sky to land (:func:`edges`: land is redder than the sky over it, also in the
   haze; a frame's shading and stray light have the sky's color), looked for *inside single frames*.  A step between two frames is a
   seam, never a skyline; that is what stood as gray slabs over the ridges.  The strip of the left eye that is kept from before the
   sky steps (``<prefix>_ods_left_presky_strip_16.png`` and ``..._frames.png``) shows what the frames saw.
3. **The orbital terrain** (:mod:`rover_photogrammetry.ibr.orbital_horizon`), seated on the picture, with the crests beyond its files
   (``data/far_land.json``): where it is known far enough out, the line lies within :data:`WINDOW_DEG` of it, or as near as the
   terrain and its seat can be trusted; where its files end sooner, higher land may stand behind, and it is only a floor.
4. **The measured surface** within NEAR_M: rocks and crests the orbital terrain does not have.  It widens the window up to its top and
   leads the line there; it does not hold it, because over a near crest the mesh swells into the sky.

The line is the closed path of least cost over the azimuths (:func:`closed_path`): it follows the highest edge, pays for edges it
leaves above itself, and keeps to its window.  Over far land it is found once more with a finer eye (:func:`upper_crest`): the upper
one of two crests that stand close over each other, also a faint one in the haze.  Then it is made sharp between the rows
(:func:`refine`), and over ground close by raised over light rocks it runs through (:func:`over_near_ground`).  In doubt it keeps the
land: a strip of a frame's own sky left standing is a smaller fault than a missing hill.  Stretches with little evidence are listed
("look").  Where the frames end below the terrain's horizon nobody saw the crest (:func:`cut_off`): there the line is that of another
station of the same place, when it saw the land (:mod:`rover_photogrammetry.ibr.same_place`, "lent"), else the top of the picture ("unseen").

``python -m rover_photogrammetry.ibr.skyline FOLDER [FOLDER ...]`` writes ``<prefix>_skyline.json`` beside a station's panoramas.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .sky_labels import STRIP_EL_DEG

log = logging.getLogger(__name__)
PathLike = Union[str, Path]

LINE_VERSION = 4                      # 2 (1.2.1.dev9): what is brighter below than above is glare, not land (BRIGHTER_FROM); 3 (dev13): edges_close_by;
#                                       4 (27 Dec 2026): no box (boxes), and cut-off hills lent by the same place's other station (cut_off)
STILL_GOOD = 3                        # a line of this version is kept when it has neither of the faults that 4 mends (:func:`_version_for`)
LINE_FILE = "skyline.json"
POINTS_FILE = "skyline_points.json"
COLUMNS = 4096                        # of the line: 0.088 deg

EDGE_DEG = 0.35                       # an edge: the mean over this far above it less the mean over this far below it ...
COLOR_FROM, COLOR_FULL = 0.02, 0.045  # ... in log blue / red, less the sky's own gradient: nothing under the first, a sure edge from the second
LIGHT_FROM, LIGHT_FULL = 0.10, 0.30   # ... in log brightness, for a sky without color (clipped to white) ...
BRIGHTER_FROM, BRIGHTER_FULL = 0.02, 0.06   # what is brighter below than above by this much (log brightness) is no land, whatever its color
LIGHT_WEIGHT = 0.5                    # ... which counts half: frames of two exposures meet in such steps too
EDGE_ALONG_DEG = 0.26                 # evened along the azimuth
LEFT_ABOVE = 1.0                      # what each sure edge left above the line costs, against 1 for the edge it follows
LEFT_ABOVE_MOST = 4.0
JUMP = 2.7                            # what a step of one degree from one column to the next costs, against what 0.1 deg of an edge gives
NO_EDGE = 0.1                         # a line where no edge can be seen: over a seam, or where no frame looked
GAP_DEG, GAP_DEEP_DEG = 4.0, 0.3      # a gap in the line up to this wide and deeper than this is looked at once more, up to the height of its sides
GAP_FINE_DEG = 0.15                   # ... and after the second pass one deeper than this
# A box: over far land the line steps up by this much from one column to the next, stays this far above the terrain, and steps down again
# within so many degrees.  Land has slopes.  It is the border of a frame that was blended into the sky (Sol0805_Z34), and the line is
# looked for again no higher than this above the ground.
BOX_STEP_DEG, BOX_OVER_DEG, BOX_WIDE_DEG = 0.4, 0.5, 6.0
BOX_ROOM_DEG = 0.3
# ... unless its top is a crest that the line fell off: one that goes on over so much azimuth beyond both sides, this near to the same
# height, with this part of the steps of the faintest ridge (FINE_LIGHT and FINE_COLOR).  The far rim at Sol1154, which the terrain files lack.
CREST_PAST_DEG, CREST_SAME_DEG, CREST_PART = 1.0, 0.15, 0.5
# A cut-off hill: no frame looked at the terrain's horizon, and the picture ends this far under it, and by what so many meters of height
# make at its distance ...
CUT_DEG, CUT_HEIGHT_M = 0.10, 0.3
CUT_WIDE_DEG, CUT_ALL_DEG = 0.5, 0.03  # ... over so much azimuth; the cut then goes as far as the picture ends under the horizon at all
# The second pass, over land farther off than NEAR_M: two crests 0.2 deg apart are one edge at EDGE_DEG, and the line is the upper one.
FINE_DEG = 0.10                       # the steps over this much above and below
FINE_COLOR, FINE_LIGHT = 0.015, 0.04  # a step in color and one in brightness this large together are a sure edge (a far ridge in the haze) ...
FINE_FROM, FINE_FROM_LIKELY = 0.6, 0.35  # ... and this part of both is none; the second where a crest is likely: ...
FINE_TRUST_DEG = 0.12                 # ... this near to the terrain, or in a gap between two higher sides (a far crest goes on behind it); ...
FINE_TINT = 0.25                      # ... the one in color at least this part of the one in brightness (a frame's own shading is hardly redder), ...
FINE_GLARE = 0.2                      # ... the one in brightness at least this part of a stronger one just below it: light bleeds over a dark crest
FINE_LEFT = 2.0                       # what each sure edge left above the line costs here
FINE_DOWN_DEG, FINE_UP_DEG = 0.2, 0.3  # looked for this far below and above the first path and the terrain ...
FINE_UNDER_DEG, FINE_UNDER = 0.45, 0.6  # ... and, at this cost, down to this far below the terrain: a far hill can be there and not be seen in the haze
FINE_PULL = 0.5                       # what a degree off the terrain costs (off the first path, where the terrain does not agree with it) ...
FINE_JUMP = 10.0                      # ... and a step of one degree against the terrain's shape (see JUMP)
HELD_GAP_DEG, HELD_STEP_DEG = 2.0, 1.0  # a first path with an edge on both sides of so short a gap holds there too, when they differ by no more
FIRST_WINDOW_DEG = (1.5, 3.0)         # below and above the terrain before it is seated ...
FIRST_SLOPE = 0.5                     # ... what a degree above it costs then: the frames' own shading stands higher
WINDOW_DEG = 0.5                      # ... after it is seated: at most this, and no more than the terrain can be off: ...
POINTING_DEG, HEIGHT_M = 0.12, 2.0    # ... this and twice the seat's own misfit, and this much height at its distance
KNOWN_M = 14000.0                     # where the terrain is known this far out nothing stands behind it
PULL = 0.3                            # ... where a degree below the terrain costs this: without an edge the line is the terrain's ...
ABOVE_DEG, ABOVE_SLOPE = 1.0, 0.6     # ... and a sure edge this far above it still counts (a far hill's own flank), at this cost a degree
RIM_M, RIM_EL_DEG = 8000.0, 1.5       # ... or where its horizon is this far off and this high: the crater's rim, nothing stands behind it
OPEN_ABOVE_DEG = 2.0                  # ... where the terrain ends sooner it is a floor, with this room for the land behind it
LEVEL_DEG = -1.0                      # ... which begins here at the lowest: the plain's own horizon from 500 m above it
OPEN_SLOPE = 0.20                     # ... what a degree above the floor costs
NEAR_M = 150.0                        # nearer land is not in the terrain: the measured surface and the picture decide
NEAR_WINDOW_DEG = (1.0, 6.0)          # below the lower and above the higher of the terrain and the measured surface's top
UNDER_MESH, UNDER_MESH_DEG = 0.25, 0.25  # a line that much under the measured surface's top costs a quarter of an edge: a light rock against a bright
#                                       sky has weak edges.  No more, because over a near crest the mesh swells into the sky by up to 3 deg
SEAM_LIGHT, SEAM_COLOR = 0.5, 0.08    # there a step this large from one frame to the next is the crest and not the frames' own difference (62 stations: in the
#                                       sky 0.06 % of the places on a seam have it, at the skyline 35 %) ...
SEAM_NEAR_DEG = 1.0                   # ... this near to the higher of the terrain and the measured surface's top
FAINT_LIGHT, FAINT_COLOR = 0.1, 0.25  # and a step with less than these parts of the brightness and the color of the strongest below it ...
FAINT = 0.3                           # ... counts so much: a blended border in the sky, not the edge of land close by
NEAR_SLOPE = 0.1                      # a degree above the terrain costs this up to the measured surface's top: that may have swelled into the sky
ALONE_WINDOW_DEG = (3.0, 20.0)        # without a terrain: below and above the measured surface's top ...
ALONE_SLOPE = 0.12                    # ... what a degree of it costs
OUTSIDE = 6.0                         # the cost outside a window
RISE_DEG, RISE_NEAR_DEG = 0.8, 0.5    # over ground close by the line is raised over what is not sky, by so much at most ...
RISE_SKY_DEG = (1.4, 2.4)             # ... against the sky this far above it ...
RISE_COLOR, RISE_LIGHT = 0.035, 0.09  # ... from which it differs by so much in log blue / red or in log brightness ...
RISE_STEP = (0.02, 0.05)              # ... up to a step of so much in the one or the other
WEAK_EDGE = 0.3                       # a line on a less sure edge than this is weak: "look" unless the terrain holds it
LOOK_MIN_DEG = 1.0
SEAM_DEG, SEAM_STEP_DEG = 3.0, 0.5    # a seam up to this wide is bridged when its two sides differ by no more than this
SPIKE_DEG, SPIKE_HIGH_DEG = 0.8, 0.2  # a step of the line narrower than half the first and higher than the second is no land (what stands
#                                       close by is in the measured surface, and the line is never below that)
CREST_DEG = 1.0                       # a line this little above the measured surface's top is the crest of that surface


# ------------------------------------------------------------------------------------------- what a station keeps
def read_strip(folder: PathLike, prefix: str) -> Optional[Dict[str, Any]]:
    """The left eye's horizon strip as the frames colored it: ``lum`` (log brightness), ``frame`` (0 none, else its number; a pixel
    over a seam counts as none), ``el`` (each row's center), at :data:`COLUMNS` columns.  None without the strip."""
    import cv2
    d, p = Path(folder), f"{prefix}_" if prefix else ""
    a = cv2.imread(str(d / f"{p}ods_left_presky_strip_16.png"), cv2.IMREAD_UNCHANGED)
    f = cv2.imread(str(d / f"{p}ods_left_presky_strip_frames.png"), cv2.IMREAD_UNCHANGED)
    if a is None or f is None or a.shape[:2] != f.shape[:2]:
        return None
    return strip_of(a, f)


def strip_of(bgr16: np.ndarray, frame: np.ndarray, columns: int = COLUMNS) -> Dict[str, Any]:
    """``lum`` (log brightness), ``blue`` (log blue over red), ``frame``, ``there`` (a frame looked, also on a seam), ``el`` of a strip: see
    :func:`read_strip`."""
    H, W = frame.shape
    x = bgr16[..., :3].astype(np.float32)
    f = frame.astype(np.int32)
    seen = f > 0
    k = max(1, W // columns)
    if k > 1:
        x = x[:, : W // k * k].reshape(H, W // k, k, 3).mean(axis=2)
        g = f[:, : W // k * k].reshape(H, W // k, k)
        seen = (g > 0).all(axis=2)
        f = np.where((g == g[..., :1]).all(axis=2), g[..., 0], 0)
    x = np.maximum(x, 1.0)
    top, bottom = STRIP_EL_DEG
    return {"lum": np.log(x.mean(axis=2)), "blue": np.log(x[..., 0] / x[..., 2]), "frame": f, "there": seen,
            "el": top - (np.arange(H) + 0.5) * (top - bottom) / H, "row_deg": (top - bottom) / H}


def measured_top(rng: np.ndarray, columns: int = COLUMNS) -> Tuple[np.ndarray, np.ndarray]:
    """Per column, the elevation (deg) of the highest measured surface that is joined to the ground (-90 where there is none) and how
    far off it is (m; inf where there is none)."""
    from .sky import ground_joined
    r = np.asarray(rng, np.float32)
    r = ground_joined(np.where(np.isfinite(r) & (r > 0), r, np.inf).astype(np.float32))
    H, W = r.shape
    land = np.isfinite(r)
    el = 90.0 - (np.arange(H) + 0.5) * 180.0 / H
    first = np.argmax(land, axis=0)
    top = np.where(land.any(axis=0), el[first], -90.0)
    far = np.where(land.any(axis=0), r[first, np.arange(W)], np.inf)
    from scipy import ndimage as ndi

    def even(v):                                                 # a single spike of the mesh is not land
        k = W // columns
        v = np.median(v[: W // k * k].reshape(-1, k), axis=1) if k > 1 else v
        v = ndi.median_filter(v, size=5, mode="wrap")
        return v if len(v) == columns else v[((np.arange(columns) + 0.5) * len(v) / columns).astype(int) % len(v)]
    return even(top), even(far)


# ------------------------------------------------------------------------------------------- the edge and the path
def contrast(lum: np.ndarray, frame: np.ndarray, n: int, least: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(edge, share): at each row's upper border the mean of the ``n`` rows above it less the mean of the ``n`` rows below it, all of
    one frame.  Near a seam the two means take what the frame has, at least ``least`` rows each (default ``n``); ``share`` is the
    shorter one's part of ``n``, 0 where the frame has fewer (the edge is 0 there)."""
    H, W = lum.shape
    least = n if least is None else min(least, n)
    y = np.arange(H)[:, None]
    new = np.concatenate([np.ones((1, W), bool), frame[1:] != frame[:-1]], axis=0)                     # a frame begins at this row
    start = np.maximum.accumulate(np.where(new, y, 0), axis=0)
    stop = np.minimum.accumulate(np.where(np.concatenate([new[1:], np.ones((1, W), bool)], axis=0), y + 1, H)[::-1], axis=0)[::-1]
    a, b = np.maximum(y - n, start), np.minimum(y + n, stop)
    seen = (frame > 0) & (y - a >= least) & (b - y >= least)
    c = np.concatenate([np.zeros((1, W)), np.cumsum(lum, axis=0, dtype=np.float64)], axis=0)
    x = np.arange(W)[None]
    e = (c[:H] - c[a, x]) / np.maximum(y - a, 1) - (c[b, x] - c[:H]) / np.maximum(b - y, 1)
    return np.where(seen, e, 0.0).astype(np.float32), np.where(seen, np.minimum(y - a, b - y) / n, 0.0).astype(np.float32)


def closed_path(cost: np.ndarray, jump: Union[float, np.ndarray] = 0.12) -> np.ndarray:
    """The row in each column of the closed path around the circle with the least sum of ``cost`` and ``jump`` per row of step (of any
    height: a rock's side can be upright; one price, or one for the step into each column)."""
    H, W = cost.shape
    over = max(8, W // 8)
    C = np.concatenate([cost, cost[:, :over]], axis=1).astype(np.float64)
    n = C.shape[1]
    least = np.empty((n, H))                                    # the least sum of a path that ends at a column's row
    least[0] = C[:, 0]
    rows = np.arange(H)
    J = np.broadcast_to(np.asarray(jump, float), (W,))
    J = np.concatenate([J, J[:over]])
    for x in range(1, n):
        a, ramp = least[x - 1], J[x] * rows
        down = np.minimum.accumulate(a - ramp) + ramp
        up = np.minimum.accumulate((a + ramp)[::-1])[::-1] - ramp
        least[x] = np.minimum(down, up) + C[:, x]
    y = np.empty(n, np.int64)
    y[-1] = int(least[-1].argmin())
    for x in range(n - 1, 0, -1):
        y[x - 1] = int((least[x - 1] + J[x] * np.abs(rows - y[x])).argmin())
    out = y[:W].copy()
    out[: over // 2] = y[W:W + over // 2]                       # past the seam the path no longer knows where it began
    return out


def windows(el: np.ndarray, floor: np.ndarray, ceiling: np.ndarray, slope: np.ndarray, base: np.ndarray, under: np.ndarray, terrain: np.ndarray) -> np.ndarray:
    """The cost of a line at each row: :data:`OUTSIDE` (growing with the distance) out of [floor, ceiling]; inside, ``slope`` a degree
    above ``base``, :data:`NEAR_SLOPE` a degree from ``terrain`` up to ``base``, and ``under`` a degree below ``terrain``."""
    E = el[:, None]
    ground = np.where(np.isfinite(terrain), np.minimum(terrain, base), base)
    out = np.maximum(floor[None] - E, E - ceiling[None])
    inside = (slope[None] * np.maximum(E - base[None], 0) + NEAR_SLOPE * np.clip(E - ground[None], 0, (base - ground)[None])
              + under[None] * np.maximum(np.where(under > 0, terrain, -90.0)[None] - E, 0))
    return np.where(out > 0, OUTSIDE + 2.0 * np.maximum(out, 0), inside).astype(np.float32)


def contrast_over_sky(v: np.ndarray, frame: np.ndarray, n: int, sigma: float) -> Tuple[np.ndarray, np.ndarray]:
    """(edge, share) of :func:`contrast` less the sky's own gradient (the mean contrast of the rows ``n`` to ``3 n`` above), evened by
    ``sigma`` columns along the azimuth, inside single frames.  The gradient only makes an edge smaller, down to nothing: where a sky
    changes and then stays even there is no edge."""
    from scipy import ndimage as ndi
    e, share = contrast(v, frame, n, max(2, n // 3))
    seen = share > 0
    H, W = e.shape
    y = np.arange(H)
    a, b = np.maximum(y - 3 * n, 0), np.maximum(y - n, 0)
    c = np.concatenate([np.zeros((1, W)), np.cumsum(e * seen, axis=0, dtype=np.float64)], axis=0)
    k = np.concatenate([np.zeros((1, W), np.int32), np.cumsum(seen, axis=0, dtype=np.int32)], axis=0)
    m = k[b] - k[a]
    own = np.where(m >= n, (c[b] - c[a]) / np.maximum(m, 1), 0.0)
    e = np.where(seen, np.sign(e) * np.maximum(np.abs(e) - np.maximum(np.sign(e) * own, 0.0), 0.0), 0.0).astype(np.float32)
    w = ndi.gaussian_filter1d(seen.astype(np.float32), sigma, axis=1, mode="wrap")
    return np.where(seen, ndi.gaussian_filter1d(e, sigma, axis=1, mode="wrap") / np.maximum(w, 1e-3), 0.0).astype(np.float32), share


def steps(S: Dict[str, Any], over_deg: float) -> Dict[str, Any]:
    """The steps of the picture over ``over_deg``: in ``color`` (log blue / red) and in ``light`` (log brightness), above less below, inside
    single frames; ``share``: how much of the window the frame has."""
    n = max(2, int(round(over_deg / S["row_deg"])))
    sg = EDGE_ALONG_DEG * S["lum"].shape[1] / 360.0
    color, share = contrast_over_sky(S["blue"], S["frame"], n, sg)
    return {"n": n, "color": color, "light": contrast_over_sky(S["lum"], S["frame"], n, sg)[0], "share": share}


def edges(q: Dict[str, Any], sure: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """What the picture says.  Land is redder than the sky over it, also a faint hill in the haze (the step in log blue / red is 0.05 to
    0.3), while a frame's own shading, stray light and the borders of blended frames have the sky's color (within 0.02 for 95 % of the
    sky at 19 stations).  So the step in color is the witness; a strong step in brightness alone counts half (a sky clipped to white has
    no color).  Land is darker than the sky over it: a step to something redder *and brighter* is the rim of a frame's glare or of the
    halo of a sharpened crest (Sol1154: a patch over 14 deg of azimuth, up to 4.7 deg above the rocks).  ``crest``: the places where the step is the strongest within a window's half (0 to 1: how sure an edge it is); ``left`` how
    many such edges lie above a row.  ``sure``: another measure of it (:func:`fine_sure`)."""
    from scipy import ndimage as ndi
    n, color, light = q["n"], q["color"], np.maximum(q["light"], 0.0)
    if sure is None:
        sure = np.maximum(_part(color, COLOR_FROM, COLOR_FULL), LIGHT_WEIGHT * _part(light, LIGHT_FROM, LIGHT_FULL))
        mag = np.maximum(color / COLOR_FULL, LIGHT_WEIGHT * light / LIGHT_FULL)
    else:
        mag = sure + 0.01 * np.maximum(color / COLOR_FULL, light / LIGHT_FULL)
    sure = sure * (1.0 - _part(-q["light"], BRIGHTER_FROM, BRIGHTER_FULL))
    sure = sure * q["share"]                                     # near a seam the color of two blended frames changes too
    crest = np.where((mag >= ndi.maximum_filter1d(mag, size=2 * (n // 2) + 1, axis=0) - 1e-9) & (sure > 0), sure, 0.0).astype(np.float32)
    left = np.cumsum(crest, axis=0)
    left = np.concatenate([np.zeros((n // 2 + 1, color.shape[1]), np.float32), left[:-(n // 2 + 1)]], axis=0)       # its own edge is not above a line
    return {"crest": crest, "left": left.astype(np.float32), "seen": q["share"] > 0}


def _part(v: np.ndarray, none: float, full: float) -> np.ndarray:
    return np.clip((v - none) / (full - none), 0, 1)


def fine_sure(q: Dict[str, Any], row_deg: float, none: Union[float, np.ndarray] = FINE_FROM) -> np.ndarray:
    """How sure an edge the fine steps ``q`` are: a far ridge in the haze is a little redder *and* a little darker than the sky behind it
    (0.015 and 0.04 at the faintest that can be seen, about ten times the picture's noise); a halo or a frame's border is one of them
    alone and has to be as strong as in the first pass."""
    from scipy import ndimage as ndi
    n = int(round(EDGE_DEG / row_deg))
    under = ndi.maximum_filter1d(q["light"], size=n + 1, origin=-(n // 2), axis=0, mode="nearest")            # the strongest from here down to EDGE_DEG lower
    both = np.minimum(q["color"] / np.maximum(FINE_COLOR, FINE_TINT * q["light"]), q["light"] / np.maximum(FINE_LIGHT, FINE_GLARE * under))
    return np.maximum(_part(both, none, 1.0), np.maximum(_part(q["color"], COLOR_FROM, COLOR_FULL), LIGHT_WEIGHT * _part(q["light"], LIGHT_FROM, LIGHT_FULL)))


def edge_cost(e: Dict[str, np.ndarray], el: np.ndarray, row_deg: float, floor: np.ndarray, ceiling: np.ndarray,
              left_above: float = LEFT_ABOVE) -> Tuple[np.ndarray, np.ndarray]:
    """(what a line costs at each row, how sure the edge there is) by the edges ``e`` (:func:`edges`) inside [floor, ceiling]."""
    # an edge outside the window draws nothing; one inside draws the line from a few rows off
    crest = np.where((el[:, None] >= floor[None] - 0.5 * row_deg) & (el[:, None] <= ceiling[None] + 0.5 * row_deg), e["crest"], 0.0)
    reward = crest.copy()
    for o, f in ((1, 0.85), (2, 0.55), (3, 0.25)):
        reward[o:] = np.maximum(reward[o:], f * crest[:-o])
        reward[:-o] = np.maximum(reward[:-o], f * crest[o:])
    # only the edges inside the window count as left above: the frames' own shading high up is not the line's business
    first = np.clip(np.searchsorted(-el, -ceiling), 0, len(el) - 1)
    left = np.maximum(e["left"] - e["left"][first, np.arange(len(first))][None], 0)
    return np.where(e["seen"], 0.0, NO_EDGE).astype(np.float32) - reward + np.minimum(left_above * left, LEFT_ABOVE_MOST), reward


def edges_close_by(S: Dict[str, Any], cols: np.ndarray, guide: np.ndarray, floor: np.ndarray) -> Dict[str, Any]:
    """The strip with its edges as they count in the columns ``cols``, where land close by is the horizon and the terrain model says
    little (1.2.1.dev13).  Two things that led the line astray at Sol1155_Z48: a crest that lies on the seam of two frames was no edge, and
    the line took the next one below it, 1 deg down in the rocks; a border of blended frames in the sky counted like the crest under it,
    and the line stood 1.7 deg too high.  ``guide``: where the crest is expected; ``floor``: the window's lower end.  The result's
    ``over_seam`` marks the edges that lie on a seam."""
    from scipy import ndimage as ndi
    H, W = S["lum"].shape
    n, el = S["n"], S["el"][:, None]
    seen = S["lum"] > 0.0
    y = np.arange(H)
    a, b = np.maximum(y - n, 0), np.minimum(y + n, H)
    m = np.concatenate([np.zeros((1, W)), np.cumsum(seen, axis=0)])
    ok = (m[y] - m[a] >= n) & (m[b] - m[y] >= n)

    def free(v):                                                 # above less below, whichever frames they are from
        v = ndi.gaussian_filter1d(v, EDGE_ALONG_DEG * W / 360.0, axis=1, mode="wrap")
        c = np.concatenate([np.zeros((1, W)), np.cumsum(v, axis=0, dtype=np.float64)])
        return np.where(ok, (c[y] - c[a]) / n - (c[b] - c[y]) / n, 0.0)
    light, color = free(S["lum"]), free(S["blue"])
    land = ok & (S["share"] < 1.0) & (light > SEAM_LIGHT) & (color > SEAM_COLOR) & (np.abs(el - guide[None]) <= SEAM_NEAR_DEG)
    best = land & (light >= ndi.maximum_filter1d(np.where(land, light, 0.0), size=2 * (n // 2) + 1, axis=0) - 1e-9)
    inside = el >= floor[None]
    under = {k: np.maximum.accumulate(np.where(inside, S[k], 0.0)[::-1], axis=0)[::-1] for k in ("light", "color")}
    faint = (under["light"] > LIGHT_FULL) & (under["color"] > 2 * COLOR_FULL) & (S["light"] < FAINT_LIGHT * under["light"]) & (S["color"] < FAINT_COLOR * under["color"])
    crest = np.where(cols[None], np.where(best, 1.0, np.where(faint, FAINT, 1.0) * S["crest"]), S["crest"]).astype(np.float32)
    left = np.cumsum(crest, axis=0)
    left = np.concatenate([np.zeros((n // 2 + 1, W), np.float32), left[:-(n // 2 + 1)]], axis=0).astype(np.float32)
    return dict(S, crest=crest, left=left, over_seam=best & cols[None], seen=S["seen"] | (best & cols[None]))


def solve(S: Dict[str, Any], floor: np.ndarray, ceiling: np.ndarray, slope: np.ndarray, base: np.ndarray, under: np.ndarray,
          terrain: np.ndarray, top: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(row per column, how sure the edge there is) of the best closed line inside the windows; ``top``: the measured surface's."""
    if "crest" not in S:
        S.update(steps(S, EDGE_DEG))
        S.update(edges(S))
    el = S["el"]
    cost, reward = edge_cost(S, el, S["row_deg"], floor, ceiling)
    cost += np.where(el[:, None] < top[None] - UNDER_MESH_DEG, UNDER_MESH, 0.0).astype(np.float32)
    y = closed_path(cost + windows(el, floor, ceiling, slope, base, under, terrain), JUMP * S["row_deg"] * len(floor) / 3600.0)
    return y, reward[y, np.arange(len(y))]


def upper_crest(S: Dict[str, Any], q: Dict[str, Any], y: np.ndarray, sure: np.ndarray, ceiling: np.ndarray, far: np.ndarray, terrain: np.ndarray,
                top: np.ndarray, none: float = FINE_FROM) -> Tuple[np.ndarray, np.ndarray]:
    """The path ``y`` (``sure``: how sure its edge is) over far land (``far``) once more, by the steps ``q`` over :data:`FINE_DEG`: the highest
    sure one near the first path, or near the terrain where that path had no edge to go by.  ``terrain``: its horizon where nothing stands
    behind it (else NaN); where the two agree the line keeps to its shape, a step against it has its price - the frames' own errors tear
    a far crest into pieces that stand 0.2 deg too high or too low.  Not where the ground close by (``top``: the measured surface's)
    reaches the terrain's horizon: rocks are not in the terrain."""
    from scipy import ndimage as ndi
    d, H, W = S["row_deg"], len(S["el"]), len(y)
    wide = lambda deg: max(1, int(round(deg * W / 360.0)))                                                 # noqa: E731
    here, known = STRIP_EL_DEG[0] - y * d, far & np.isfinite(terrain)
    ok = ndi.uniform_filter1d((sure > WEAK_EDGE).astype(float), wide(1.0), mode="wrap") > 0.4
    level = _bridge(np.where(ok, here, np.nan), ok, wide(HELD_GAP_DEG), HELD_STEP_DEG)                       # an edge on both sides holds a short gap
    level = np.where(np.isfinite(level), level, np.where(known, terrain, here))
    known &= np.abs(level - np.where(known, terrain, level)) <= WINDOW_DEG
    p = np.where(known, terrain, level)
    fl = np.where(far, np.minimum(np.minimum(level, p), here) - FINE_DOWN_DEG, here)
    fl = np.where(known, np.minimum(fl, p - FINE_UNDER_DEG), fl)
    ce = np.where(far, np.minimum(ceiling, sides(np.maximum(np.maximum(level, p), here)) + FINE_UP_DEG), here)
    # the rows about a course of its own: the terrain's, else the first path without its notches
    course = np.where(known, p, np.where(far, ndi.median_filter(level, size=2 * wide(1.5) + 1, mode="wrap"), here))
    row = np.round((STRIP_EL_DEG[0] - course) / d).astype(int)
    m = int(np.ceil(max((ce - course).max(), (course - fl).max()) / d)) + 2
    at = np.clip(row[None] + np.arange(-m, m + 1)[:, None], 0, H - 1)
    likely = known[None] & (np.abs(S["el"][:, None] - np.where(known, terrain, 0.0)[None]) <= FINE_TRUST_DEG)
    cost, reward = edge_cost(edges(q, fine_sure(q, d, np.where(likely, min(none, FINE_FROM_LIKELY), none))), S["el"], d, fl, ce, FINE_LEFT)
    E = STRIP_EL_DEG[0] - (row[None] + np.arange(-m, m + 1)[:, None]) * d
    out = np.maximum(fl[None] - E, E - ce[None]) - 0.5 * d
    cost = np.where(out > 0, OUTSIDE + 2.0 * np.maximum(out, 0), np.take_along_axis(cost, at, axis=0) + FINE_PULL * np.abs(E - p[None]))
    cost = cost + np.where(known[None] & (E < p[None] - FINE_DOWN_DEG), FINE_UNDER, 0.0)
    jump = np.where(known & (top < p - RISE_NEAR_DEG), FINE_JUMP, JUMP) * d * W / 3600.0
    out = np.where(far, row + closed_path(cost.astype(np.float32), jump) - m, y)
    return out, np.where(far, reward[np.clip(out, 0, H - 1), np.arange(W)], sure)


def sides(line_deg: np.ndarray) -> np.ndarray:
    """The line with each gap up to GAP_DEG wide filled to the lower one of its two sides (a slope stays what it is)."""
    from scipy import ndimage as ndi
    n = 2 * int(round(0.5 * GAP_DEG * len(line_deg) / 360.0)) + 1
    return ndi.minimum_filter1d(ndi.maximum_filter1d(line_deg, n, mode="wrap"), n, mode="wrap")


def boxes(line_deg: np.ndarray, ground_deg: np.ndarray, far: np.ndarray) -> np.ndarray:
    """The columns where the line stands on a box (BOX_STEP_DEG): a step up, a step down again within BOX_WIDE_DEG and more than
    BOX_OVER_DEG (median) over the ground between them, all of it over ``far`` land.  ``ground_deg``: the higher of the terrain's horizon
    and the measured surface's top.  A step the ground itself makes is none."""
    n = len(line_deg)
    out = np.zeros(n, bool)
    if not far.any():
        return out
    wide = int(round(BOX_WIDE_DEG * n / 360.0))
    step = np.roll(line_deg, -1) - line_deg                      # from a column to the next one
    own = np.abs(np.roll(ground_deg, -1) - ground_deg) > 0.5 * BOX_STEP_DEG
    up, down = (np.flatnonzero((s * step > BOX_STEP_DEG) & ~own) for s in (1.0, -1.0))
    for a in up:
        ends = np.sort((down - a) % n)
        for w in ends[(ends > 0) & (ends <= wide)]:              # the widest one that is a box all along
            k = np.arange(a + 1, a + w + 1) % n
            if far[k].all() and np.median(line_deg[k] - ground_deg[k]) > BOX_OVER_DEG:
                out[k] = True
    return out


def goes_on(q: Dict[str, Any], el: np.ndarray, line_deg: np.ndarray, box: np.ndarray) -> np.ndarray:
    """The columns of ``box`` whose top is a crest that goes on beyond both of its sides (CREST_PAST_DEG), by the steps ``q`` over FINE_DEG:
    there the line fell off a hill, and nothing stands in the sky.  Land does not end in the air, a frame does."""
    n, out = len(line_deg), np.zeros(len(line_deg), bool)
    i = np.flatnonzero(box & ~np.roll(box, 1))                   # where each begins
    past = max(1, int(round(CREST_PAST_DEG * n / 360.0)))
    for a in i:
        w = int(np.argmin(np.roll(box, -a))) if not box.all() else n
        k = np.arange(a, a + w) % n

        def crest(cols: np.ndarray, at: float) -> bool:
            r = np.abs(el - at) <= CREST_SAME_DEG
            both = np.minimum(q["light"][r][:, cols] / FINE_LIGHT, q["color"][r][:, cols] / FINE_COLOR)
            return bool(np.median(both.max(axis=0)) >= CREST_PART)
        m = min(3, w)
        before, after = np.arange(a - 2 - past, a - 2) % n, np.arange(a + w + 2, a + w + 2 + past) % n
        if w < n and crest(before, float(np.median(line_deg[k[:m]]))) and crest(after, float(np.median(line_deg[k[-m:]]))):
            out[k] = True
    return out


def cut_off(there: np.ndarray, row_deg: float, horizon_deg: np.ndarray, range_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(columns, elevation): where no frame looked at the terrain's horizon (``horizon_deg``, ``range_m`` off) and the picture (``there``)
    ends under it, so the crest was not seen, whatever edge is found below; and where the picture ends."""
    H, W = there.shape
    p = np.where(np.isfinite(horizon_deg), horizon_deg, -90.0)
    row = np.clip(np.floor((STRIP_EL_DEG[0] - p) / row_deg).astype(int), 0, H - 1)
    below = there & (np.arange(H)[:, None] > row[None])
    end = STRIP_EL_DEG[0] - np.argmax(below, axis=0) * row_deg
    depth = np.where(np.isfinite(horizon_deg) & (p > STRIP_EL_DEG[1] + 1.0) & ~there[row, np.arange(W)] & below.any(axis=0), p - end, 0.0)
    sure = depth >= CUT_DEG + np.degrees(CUT_HEIGHT_M / np.maximum(np.where(np.isfinite(range_m), range_m, 1e6), 1.0))
    out, i = np.zeros(W, bool), np.flatnonzero(depth > CUT_ALL_DEG)
    if len(i) == W:
        return sure | out, end
    first = int(np.flatnonzero(depth <= CUT_ALL_DEG)[0])         # begin at a whole column: a run may go over the picture's seam
    for r in np.split(np.sort((i - first) % W), np.flatnonzero(np.diff(np.sort((i - first) % W)) > 1) + 1) if len(i) else []:
        r = (r + first) % W
        if sure[r].sum() * 360.0 / W >= CUT_WIDE_DEG:
            out[r] = True
    return out, end


def _bridge(v: np.ndarray, good: np.ndarray, most: float, step: float) -> np.ndarray:
    """``v`` with each run of columns that are not ``good``, up to ``most`` wide (a seam that crosses the skyline), as a straight line
    between its two sides, where these differ by no more than ``step``.  Longer runs stay as they are."""
    if good.all() or not good.any():
        return v
    n, out = len(v), v.copy()
    i0 = int(np.argmax(good))                                    # begin at a good column: a run may cross the picture's seam
    idx = (np.arange(n) + i0) % n
    d = np.diff(np.concatenate([[0], (~good[idx]).astype(np.int8), [0]]))
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        p, q = v[idx[a - 1]], v[idx[b % n]]
        if b - a <= most and abs(p - q) <= step:
            out[idx[a:b]] = p + (q - p) * (np.arange(a, b) - a + 1) / (b - a + 1)
    return out


def refine(S: Dict[str, Any], y: np.ndarray, sure: np.ndarray, floor: np.ndarray, ceiling: np.ndarray, fine: np.ndarray) -> np.ndarray:
    """The line's elevation (deg) between rows: near the path and inside the window the place of the finest step (in brightness where
    that is strong, else in color), then where it crosses the middle between the sky above it and the land below.  ``sure``: the edge
    at the path (0: none, the path stays); ``fine``: where the path is one of :func:`upper_crest`, the next rows alone are looked at."""
    from scipy import ndimage as ndi
    n = max(2, int(round(EDGE_DEG / S["row_deg"])))
    H, W = S["lum"].shape
    x = np.arange(W)
    rows = np.clip(y, 0, H - 1)
    strong = np.abs(S["light"][rows, x]) > LIGHT_FROM
    blue = ndi.gaussian_filter1d(S["blue"], EDGE_ALONG_DEG * W / 360.0, axis=1, mode="wrap")
    v = np.where(strong[None], S["lum"] * np.where(S["light"][rows, x] < 0, -1.0, 1.0)[None], blue)
    f, _ = contrast(v, S["frame"], 2)
    if "over_seam" in S and S["over_seam"].any():                # an edge on the seam of two frames: the step from the one to the other
        on = ndi.maximum_filter1d(S["over_seam"].astype(np.uint8), size=7, axis=0)[rows, x] > 0
        strong = strong | on
        v = np.where(on[None], S["lum"], v)
        f = np.where(on[None], contrast(S["lum"], (S["lum"] > 0).astype(np.int32), 2)[0], f)
    off = np.arange(-(n // 2), n // 2 + 1)
    at = np.clip(y[None] + off[:, None], 0, H - 1)
    g = np.maximum(f[at, x[None]], 0.0) * np.exp(-0.5 * (off[:, None] / np.where(fine, max(1.0, 0.5 * FINE_DEG / S["row_deg"]), n / 3.0)[None]) ** 2)
    e = STRIP_EL_DEG[0] - at * S["row_deg"]
    g = np.where((e >= floor[None] - S["row_deg"]) & (e <= ceiling[None] + S["row_deg"]), g, 0.0)
    k = g.argmax(axis=0)
    good = (g[k, x] > 0.25 * COLOR_FROM) & (sure > 0)
    y1 = np.where(good, y + off[k], y)
    row = lambda o: v[np.clip(y1 + o, 0, H - 1), x]                               # noqa: E731
    sky, land = np.mean([row(o) for o in (-5, -4, -3)], axis=0), np.mean([row(o) for o in (2, 3, 4)], axis=0)
    mid = np.where(strong, np.log(0.5 * (np.exp(np.minimum(sky, 50.0)) + np.exp(np.minimum(land, 50.0)))), 0.5 * (sky + land))
    yy = y1.astype(np.float64)
    found = ~(good & (sky - land > 0.5 * COLOR_FROM))
    for o in range(-3, 3):                                        # the first crossing from above, between the centers of rows o and o + 1
        a, b = row(o) - mid, row(o + 1) - mid
        hit = ~found & (a >= 0) & (b < 0)
        yy = np.where(hit, y1 + o + a / np.maximum(a - b, 1e-9) + 0.5, yy)
        found |= hit
    yy = _bridge(yy, good, SEAM_DEG * W / 360.0, SEAM_STEP_DEG / S["row_deg"])
    # where a seam crosses the line the next edge below it can take its place: a notch.  The line goes straight on there.
    wide = ndi.median_filter(yy, size=2 * int(round(0.5 * SEAM_DEG * W / 360.0)) + 1, mode="wrap")
    at = np.clip(np.round(wide).astype(int), 1, H - 2)
    seam = ~(S["seen"][at - 1, x] & S["seen"][at, x] & S["seen"][at + 1, x])
    yy = _bridge(yy, ~(seam & (np.abs(yy - wide) * S["row_deg"] > SPIKE_HIGH_DEG)), SEAM_DEG * W / 360.0, SEAM_STEP_DEG / S["row_deg"])
    yy = ndi.median_filter(yy, size=3, mode="wrap")
    even = ndi.median_filter(yy, size=2 * int(round(0.5 * SPIKE_DEG * W / 360.0)) + 1, mode="wrap")
    yy = np.where(np.abs(yy - even) * S["row_deg"] > SPIKE_HIGH_DEG, even, yy)
    return STRIP_EL_DEG[0] - yy * S["row_deg"]                    # a border of rows: the sky begins there


# ------------------------------------------------------------------------------------------- the line
def over_near_ground(S: Dict[str, Any], q: Dict[str, Any], el: np.ndarray, near: np.ndarray) -> np.ndarray:
    """The line raised over what stands on it and is not sky: a light rock against a sky as bright has weaker edges at its top than in
    its face, and the line may run through it.  Only where the ground close by is the horizon and reaches the line (``near``: the
    measured surface's top there, less RISE_NEAR_DEG; -90 where the horizon is far), by RISE_DEG at most, against the sky a little higher
    in the same frame, and up to a step in the picture (``q``: :func:`steps` over FINE_DEG): a sky that changes by itself has none."""
    from scipy import ndimage as ndi
    H, W = S["lum"].shape
    d = S["row_deg"]
    n = lambda deg: max(1, int(round(deg / d)))                                                             # noqa: E731
    sg = 0.1 * W / 360.0
    seen = S["lum"] > 0
    blue, lum = (np.where(seen, ndi.gaussian_filter1d(S[k], sg, axis=1, mode="wrap"), S[k]) for k in ("blue", "lum"))
    up = np.array(el, float)
    for x in np.flatnonzero(near > el - RISE_NEAR_DEG):
        y0 = int(np.clip(round((STRIP_EL_DEG[0] - el[x]) / d), 0, H - 1))
        a, b = max(0, y0 - n(RISE_SKY_DEG[1])), max(0, y0 - n(RISE_SKY_DEG[0]))
        own = S["frame"][:, x] == S["frame"][min(H - 1, y0 + 1), x]
        k = own[a:b] & seen[a:b, x]
        if k.sum() < max(3, (b - a) // 2) or not seen[y0, x]:
            continue
        thing = own & ((np.abs(blue[:, x] - np.median(blue[a:b, x][k])) > RISE_COLOR) | (np.abs(lum[:, x] - np.median(lum[a:b, x][k])) > RISE_LIGHT))
        y, top, gap = min(H - 1, y0 + n(0.6)), max(0, y0 - n(RISE_DEG)), n(0.15)
        while y > top and thing[max(0, y - gap):y].any():
            y -= 1
        if y > top:                                              # (else the tone changes without an end: a frame's shading)
            y += gap - 1
            r = slice(max(0, y - n(0.1)), y + n(0.1) + 1)
            if np.maximum(np.abs(q["color"][r, x]) / RISE_STEP[0], np.abs(q["light"][r, x]) / RISE_STEP[1]).max() >= 1.0:
                up[x] = max(up[x], STRIP_EL_DEG[0] - y * d)
    lift = ndi.median_filter(up - el, size=max(3, 2 * int(round(0.15 * W / 360.0)) + 1), mode="wrap")
    return el + lift


def spans_of(mark: np.ndarray, az: np.ndarray, min_deg: float) -> List[Dict[str, float]]:
    from .gates import spans
    return spans(np.asarray(mark, bool), az, min_deg)


def both_eyes(el: np.ndarray, range_m: np.ndarray, ipd_m: float) -> np.ndarray:
    """The left eye's line ``el`` raised so that it stands on no land of the center or the right eye: what is ``range_m`` off lies
    2 asin(ipd / 2 / range) farther left there (0.4 deg at 10 m, nothing beyond 50 m)."""
    W = len(el)
    s = np.degrees(2 * np.arcsin(np.clip(0.5 * ipd_m / np.maximum(range_m, 0.5), 0, 0.5))) * W / 360.0
    out = np.asarray(el, float).copy()
    for k in range(1, int(np.ceil(s.max())) + 1 if np.isfinite(s).any() else 1):
        hit = np.flatnonzero(s >= k - 0.5)
        np.maximum.at(out, (hit - k) % W, el[hit])
    return out


def find_line(S: Dict[str, Any], top: np.ndarray, hz: Optional[Dict[str, Any]] = None, hand: Sequence[Dict[str, float]] = (),
              azimuth0_deg: float = 0.0, top_range_m: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """The skyline from the strip ``S`` (:func:`strip_of`), the measured surface's top per column and its distance, and the terrain's
    horizon (:func:`rover_photogrammetry.ibr.orbital_horizon.cast`; None: without it).  ``hand``: points {"az_deg", "el_deg"}, joined by straight
    lines when they are less than 10 deg apart.  {"az_deg", "el_deg", "witness", "range_m" (of the land at the line), "look",
    "seat", ...}."""
    from .orbital_horizon import seat as seat_on
    W = S["lum"].shape[1]
    az = (azimuth0_deg + (np.arange(W) + 0.5) * 360.0 / W) % 360.0
    top = np.maximum(np.asarray(top, float), STRIP_EL_DEG[1] + 1.0)
    q = np.arange(W) / 4.0
    every = az[::4]
    st: Dict[str, Any] = {"ok": False, "why": "no terrain"}
    # rocks close by are not in the terrain: they may stand over its window.  A surface measured far off may not (it hangs in the sky).
    near = top if top_range_m is None else np.where(np.asarray(top_range_m, float) <= NEAR_M, top, -90.0)

    def limits(p, rng, first: bool, known=None):
        """(floor, ceiling, slope, base, far, whole) of the line about the terrain's horizon ``p``."""
        far = rng > NEAR_M
        if first:
            whole, below, above, behind = np.zeros(W, bool), FIRST_WINDOW_DEG[0], FIRST_WINDOW_DEG[1], p
        else:
            whole = far & ((known >= KNOWN_M) | ((rng >= RIM_M) & (p >= RIM_EL_DEG)))
            below = np.minimum(POINTING_DEG + 2 * st["median_abs_deg"] + np.degrees(HEIGHT_M / np.maximum(rng, 1.0)), WINDOW_DEG)
            above, behind = np.where(whole, ABOVE_DEG, OPEN_ABOVE_DEG), np.where(whole, p, np.maximum(p, LEVEL_DEG))
        fl = np.where(far, p - below, np.minimum(p, top) - NEAR_WINDOW_DEG[0])
        b = np.maximum(np.where(far, behind, p), near)
        ce = np.maximum(np.where(far, behind + above, b + NEAR_WINDOW_DEG[1]), near + 0.5)
        return fl, ce, np.where(whole, ABOVE_SLOPE, FIRST_SLOPE if first else OPEN_SLOPE), b, far, whole

    if hz is not None and np.isfinite(hz["el_deg"]).any():
        ok = np.isfinite(hz["el_deg"]) & np.isfinite(hz["range_m"])
        p, rng = (np.interp(az, hz["az_deg"][ok], np.asarray(hz[k], float)[ok], period=360) for k in ("el_deg", "range_m"))
        for above in (FIRST_WINDOW_DEG[1], 1.0):                 # near the terrain as it is cast, then near it as it was seated
            fl, ce, slope, b, far, _w = limits(p, rng, True)
            ce = np.where(far, np.minimum(ce, np.maximum(p + above, near + 0.5)), ce)
            y, sure = solve(S, fl, ce, slope, b, np.zeros(W), p, near)
            first = STRIP_EL_DEG[0] - y * S["row_deg"]
            st = seat_on(hz, every, np.where(sure[::4] > WEAK_EDGE, first[::4], np.nan))
            if st.get("fit") is None:
                break
            p, rng = (np.interp(q, np.arange(len(every)), st[k], period=W / 4.0) for k in ("el_deg", "range_m"))
    if st["ok"]:
        known = np.interp(q, np.arange(len(every)), st["known_m"], period=W / 4.0)
        fl, ce, slope, b, far, whole = limits(p, rng, False, known)
    else:
        p = rng = np.full(W, np.nan)
        whole = far = np.zeros(W, bool)
        fl, ce, slope, b = top - ALONE_WINDOW_DEG[0], top + ALONE_WINDOW_DEG[1], np.full(W, ALONE_SLOPE), top
    ce = np.minimum(np.maximum(ce, fl + 0.5), STRIP_EL_DEG[0] - 1.0)
    pts = hand_line(hand, az)
    given = np.isfinite(pts)
    fl, ce = np.where(given, pts - 0.05, fl), np.where(given, pts + 0.05, ce)
    if st["ok"] and (~far & ~given).any():                       # 1.2.1.dev13: over land close by the picture decides, seams or not
        S = edges_close_by(S, ~far & ~given, np.maximum(p, near), fl)
    ground, no_land, q2 = np.where(np.isfinite(p), np.maximum(p, near), near), np.zeros(W, bool), steps(S, FINE_DEG)

    def lead(ce):
        """The path inside [fl, ce], looked for again under each box it stands on: (row, edge, ceiling)."""
        for _ in range(3):
            y, e = solve(S, fl, ce, np.where(given, 0.0, slope), b, np.where(whole & ~given, PULL, 0.0), p, np.where(given, -90.0, near))
            line = STRIP_EL_DEG[0] - y * S["row_deg"]
            box = boxes(line, ground, far & ~given)
            box &= ~goes_on(q2, S["el"], line, box)
            if not box.any():
                break
            no_land[box] = True
            ce = np.where(box, np.minimum(ce, np.maximum(ground + BOX_ROOM_DEG, fl + 0.1)), ce)
        return y, e, ce
    y, e, ce = lead(ce)
    # a hill can stand higher than the terrain has it: a gap between two higher sides is searched up to these
    line = STRIP_EL_DEG[0] - y * S["row_deg"]
    gap = ~given & ~no_land & (sides(line) - line > GAP_DEEP_DEG)
    if gap.any():
        ce = np.minimum(np.where(gap, np.maximum(ce, sides(line) + GAP_DEEP_DEG), ce), STRIP_EL_DEG[0] - 1.0)
        y, e, ce = lead(ce)
    fine = far & ~given
    if fine.any():
        first, sure, trusted = y, e, np.where(whole, p, np.nan)
        y, e = upper_crest(S, q2, first, sure, ce, fine, trusted, near)
        line = STRIP_EL_DEG[0] - y * S["row_deg"]
        gap = fine & (sides(line) - line > GAP_FINE_DEG)
        if gap.any():
            y2, e2 = upper_crest(S, q2, first, sure, ce, fine, trusted, near, FINE_FROM_LIKELY)
            y, e = np.where(gap & (y2 < y), y2, y), np.where(gap & (y2 < y), e2, e)
        fl = np.where(fine, np.minimum(fl, STRIP_EL_DEG[0] - y * S["row_deg"]), fl)
    el = over_near_ground(S, q2, refine(S, y, e, fl, ce, fine), np.where(far, -90.0, near))
    el = np.where(given, pts, el)
    # where the picture has nothing at the line (no frame looked there), the sky comes down to what it has below: nobody saw the crest
    H, x = len(S["el"]), np.arange(W)
    there = S["lum"] > 0.0
    yl = np.clip(np.round((STRIP_EL_DEG[0] - el) / S["row_deg"]).astype(int), 0, H - 1)
    alone = ~given & ~there[yl, x] & ~there[np.minimum(yl + 2, H - 1), x]
    below = there & (np.arange(H)[:, None] > yl[None])
    down = STRIP_EL_DEG[0] - np.argmax(below, axis=0) * S["row_deg"]
    el = np.where(alone & below.any(axis=0), np.minimum(el, down), el)
    if st["ok"]:                                                 # ... and where it ends under the terrain's horizon
        cut, end = cut_off(S.get("there", there), S["row_deg"], p, rng)
        cut &= ~given
        el, alone = np.where(cut, end, el), alone | cut
    weak = ~given & ~whole & ~alone & (e < WEAK_EDGE) & (np.abs(el - top) > 0.3)
    wit = np.where(given, "h", np.where(alone, "u", np.where(np.abs(el - top) <= 0.15, "m", np.where(whole, "w", np.where(far, "f", "p")))))
    off = np.where(far, rng, np.inf) if st["ok"] else np.full(W, np.inf)
    if top_range_m is not None:                                  # just above the measured surface's top: that surface's own crest
        off = np.where(el <= top + CREST_DEG, np.asarray(top_range_m, float), off)
    return {"az_deg": az, "el_deg": el, "witness": "".join(wit), "edge": e, "range_m": off, "look": spans_of(weak, az, LOOK_MIN_DEG),
            "unseen": spans_of(alone, az, LOOK_MIN_DEG), "boxes": spans_of(no_land, az, 0.0),
            "mesh_above": spans_of((top > el + 0.5) & ~alone, az, LOOK_MIN_DEG),
            "terrain_el_deg": p, "terrain_range_m": rng if st["ok"] else np.full(W, np.nan), "seat": {k: v for k, v in st.items() if k in ("ok", "why", "fit", "far_deg", "median_abs_deg", "agree_deg")}}


WITNESSES = {"h": "hand points", "m": "the measured surface", "w": "the picture's edge within the terrain's window",
             "f": "the picture's edge, the terrain a floor", "p": "the picture's edge alone", "u": "no frame looked: the top of the picture",
             "s": "another station of the same place"}


def hand_line(points: Sequence[Dict[str, float]], az: np.ndarray, most_deg: float = 10.0) -> np.ndarray:
    """The hand points as a line at the azimuths ``az``; NaN where none is near."""
    out = np.full(len(az), np.nan)
    pts = sorted((float(q["az_deg"]) % 360.0, float(q["el_deg"])) for q in points)
    if not pts:
        return out
    ring = pts + [(pts[0][0] + 360.0, pts[0][1])]
    for (a0, e0), (a1, e1) in zip(ring[:-1], ring[1:]):
        if a1 - a0 <= most_deg:
            d = (az - a0) % 360.0
            k = d <= a1 - a0
            out[k] = e0 + (e1 - e0) * d[k] / max(a1 - a0, 1e-6)
    return out


def hand_points(station: str, path: Optional[PathLike] = None) -> List[Dict[str, Any]]:
    f = Path(path) if path else Path(__file__).resolve().parents[1] / "data" / POINTS_FILE
    try:
        return list(json.loads(f.read_text(encoding="utf-8")).get("stations", {}).get(station, []))
    except (OSError, ValueError):
        return []


# ------------------------------------------------------------------------------------------- a station's file
def _stamp(files: Sequence[Path]) -> List[str]:
    return [f"{f.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}" for f in files if f.is_file()]


def line_file(folder: PathLike, prefix: str) -> Path:
    return Path(folder) / f"{prefix + '_' if prefix else ''}{LINE_FILE}"


def _on_file(folder: PathLike, prefix: str) -> Optional[Dict[str, Any]]:
    """The station's line as it was written, of any version."""
    try:
        r = json.loads(line_file(folder, prefix).read_text(encoding="utf-8"))
        return r if isinstance(r, dict) and len(r["el_deg"]) >= 720 else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def read_line(folder: PathLike, prefix: str) -> Optional[Dict[str, Any]]:
    """The station's line as it was written, or None."""
    r = _on_file(folder, prefix)
    return r if r is not None and r.get("version") in (LINE_VERSION, STILL_GOOD) else None


def _version_for(old: Optional[Dict[str, Any]]) -> int:
    """The version a station's line has to be of.  This one mends two faults (LINE_VERSION).  A line of the version before that has neither
    comes out the same, so it stands, and none of the station's views is made again."""
    from .gates import FAIL, outline
    good = old is not None and old.get("version") == STILL_GOOD and "u" not in old.get("witness", "") and outline(old)["answer"] != FAIL
    return STILL_GOOD if good else LINE_VERSION


def _files(folder: PathLike, prefix: str) -> List[Path]:
    p = f"{prefix}_" if prefix else ""
    return [Path(folder) / f"{p}{n}" for n in ("ods_left_presky_strip_16.png", "ods_left_presky_strip_frames.png", "ods_centre_depth.npz")]


def inputs(folder: PathLike, prefix: str, root: Optional[PathLike] = None, points: Optional[PathLike] = None) -> Optional[List[str]]:
    """What the station's line is made from: this version, the files' stamps, the terrain, the land beyond its files, the hand points,
    and where the frames cut off a hill the other stations of the same place.  None without the strip of the frames.  Quick: no picture is
    read."""
    return _made_from(Path(folder), prefix, root, points, _on_file(folder, prefix))


def _made_from(d: Path, prefix: str, root: Optional[PathLike], points: Optional[PathLike], line: Optional[Dict[str, Any]]) -> Optional[List[str]]:
    """:func:`inputs` for the ``line`` as it is known (only it says whether a hill is cut off), None for none."""
    from . import orbital_horizon as oh
    from . import same_place
    files = _files(d, prefix)
    if not all(f.is_file() for f in files):
        return None
    cut = line is not None and any(k in line.get("witness", "") for k in "us")
    return ([f"version {_version_for(line)}"] + _stamp(files) + [f"terrain {getattr(oh.terrain(root), 'name', '') or 'none'}", f"far land {oh.far_land_stamp()}",
                                                                f"hand {json.dumps(hand_points(d.name, points), sort_keys=True)}"]
            + (same_place.stamps(d) if cut else []))


def _found(d: Path, prefix: str, root: Optional[PathLike] = None, points: Optional[PathLike] = None) -> Optional[Dict[str, Any]]:
    """The line of the station of ``d`` from its own frames, the terrain and its hand points (:func:`find_line`), with "azimuth0_deg" and
    "ipd_m".  Nothing is written."""
    from . import orbital_horizon as oh
    S = read_strip(d, prefix)
    if S is None:
        return None
    try:
        ods = json.loads((d / "ods.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        ods = {}
    az0 = float(ods.get("azimuth_of_column_0_deg") or 0.0)
    with np.load(_files(d, prefix)[2]) as z:
        top, top_range = measured_top(z["range"], S["lum"].shape[1])
    dem = oh.terrain(root)
    hz, why = None, "no terrain files"
    if dem is not None:
        try:
            st = json.loads((d / "station.json").read_text(encoding="utf-8"))
            pv = oh.pivot_latlon(oh.waypoint(int(st["site"]), int(st["drive"])))
            hz = oh.with_far_land(oh.cast(dem, pv["lat"], pv["lon"], pv["h"], pv["radius"], az_step_deg=0.1))
        except (OSError, ValueError, KeyError) as e:
            why = f"the station's place is not known ({e})"
    r = find_line(S, top, hz, hand_points(d.name, points), az0, top_range)
    if hz is None:
        r["seat"]["why"] = why
    return dict(r, azimuth0_deg=az0, ipd_m=float(ods.get("ipd_m") or 0.064))


def station_line(folder: PathLike, prefix: str, root: Optional[PathLike] = None, force: bool = False,
                 points: Optional[PathLike] = None) -> Optional[Dict[str, Any]]:
    """The station's skyline, from its file when nothing it was made from has changed.  None without the strip of the frames (a
    station from before 1.0.9).  Without a terrain that fits (``seat``) it is the picture's alone, and the sky is not made by it
    (:func:`rover_photogrammetry.ibr.sky.the_line`).  Land that the frames cut off and another station of the same place saw is lent by that one
    (:mod:`rover_photogrammetry.ibr.same_place`), and is written beside the strip."""
    from . import same_place
    made_from = inputs(folder, prefix, root, points)
    if made_from is None:
        return None
    d = Path(folder)
    old = read_line(d, prefix)
    if old and not force and old.get("made_from") == made_from:
        return old
    t0 = time.time()
    r = _found(d, prefix, root, points)
    if r is None:
        return None

    def of(q: Path, p: str) -> Optional[Dict[str, Any]]:         # another station's: from its file when that is current; nothing is written there
        its = read_line(q, p)
        return its if its and its.get("made_from") == inputs(q, p, root, points) else _found(q, p, root, points)
    lent = same_place.lend(d, prefix, r, of) if r["seat"].get("ok") else None
    el, wit = r["el_deg"], np.array(list(r["witness"]))
    if lent is not None:
        el, wit[lent["taken"]] = lent["el_deg"], "s"
    same_place.write(d, prefix, lent["patches"] if lent else [], lent["record"] if lent else [])
    wit = "".join(wit)
    share = {WITNESSES[k]: round(wit.count(k) / len(wit), 3) for k in WITNESSES if k in wit}
    rec = {"version": LINE_VERSION, "made_from": None, "azimuth": "deg from north, east positive; one value per column's center",
           "azimuth0_deg": r["azimuth0_deg"], "el_deg": [round(float(v), 3) for v in el],
           "both_eyes_el_deg": [round(float(v), 3) for v in both_eyes(el, r["range_m"], r["ipd_m"])],
           "witness": wit, "witnesses": share,
           "terrain_el_deg": [None if not np.isfinite(v) else round(float(v), 2) for v in r["terrain_el_deg"][::4]],
           "terrain_range_m": [None if not np.isfinite(v) else round(float(v)) for v in r["terrain_range_m"][::4]],
           "look": r["look"], "unseen": spans_of(np.array([k == "u" for k in wit]), r["az_deg"], LOOK_MIN_DEG), "mesh_above": r["mesh_above"],
           "boxes": r["boxes"], "seat": r["seat"], **({"lent": lent["record"]} if lent else {})}
    rec["made_from"], rec["seconds"] = _made_from(d, prefix, root, points, rec), round(time.time() - t0, 1)
    rec["stamp"] = hashlib.sha1(json.dumps([LINE_VERSION, rec["both_eyes_el_deg"], rec["witness"]]).encode()).hexdigest()[:12]
    line_file(d, prefix).write_text(json.dumps(rec), encoding="utf-8")
    log.info("skyline: %s - %.1f to %.1f deg; %s; %s%s", d.name, min(rec["el_deg"]), max(rec["el_deg"]),
             ", ".join(f"{k} {100 * v:.0f} %" for k, v in share.items()),
             "terrain seated, median %.2f deg off" % rec["seat"]["median_abs_deg"] if rec["seat"]["ok"] else f"terrain not used ({rec['seat'].get('why')})",
             "; look at az " + ", ".join(f"{s['from_deg']:.0f}-{s['to_deg']:.0f}" for s in rec["look"]) if rec["look"] else "")
    return rec


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m rover_photogrammetry.ibr.skyline", description="Find the skyline of finished stations (writes <prefix>_skyline.json).")
    ap.add_argument("folders", nargs="+", help="stations' folders")
    ap.add_argument("--root", default=None, help="the folder that holds dem/ (default: RPP_SCAPES)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    bad = 0
    for f in map(Path, a.folders):
        r = station_line(f, f.name, a.root, a.force)
        if r is None:
            print(f"{f.name}: no strip of the frames; the line was not made")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
