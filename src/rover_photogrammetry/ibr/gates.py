"""rover_photogrammetry.ibr.gates - questions a finished station answers before its new version replaces the public one (1.2.1).

Christian, 22 Dec 2026, 12:08: "Yes to all three", to: one skyline and one sky; the orbital horizon tested first; and when a new
version fails a check, the last good version stays public and the new one goes on a review link.

Each gate gives an answer and says why: ``pass``, ``fail``, or ``not checked`` (no terrain, no picture, no fit).  "Not checked" is
never printed as a pass.  A gate reads finished products and changes nothing.

**Gate 1** asks two things of the left eye's picture, and one of both eyes together.

*The skyline* (:func:`skyline`): does the picture show sky where the orbital terrain has land?  Between 0.4 and 1.5 deg below the
terrain's horizon, over 1.5 deg of azimuth or more, a piece that looks like the sky above it is a hill that was painted over, that no
frame saw, or that is as bright as the sky in the haze.  The terrain has no land nearer than 150 m and ends 5 to 26 km out.

*The land* (:func:`land`): is the land that the frames saw in the picture?  Below the station's skyline the picture is compared with
the strip of its frames as they came: where its brightness and its color have gone over to the sky's, sky was painted on land.  This
needs no terrain and also finds a patch in the middle of a hillside.  Since 1.2.1.dev20 it is asked, as gates 2 and 3 are, also where the
terrain does not fit the frames; and what a frame's glare may take off a hill it works out by itself (:func:`under_glare`), no more with
the function that made the picture (the audit of 27 Dec 2026).

:func:`station` puts the two together: a stretch the terrain marks fails only when paint lies there or the station's skyline itself
runs under the terrain's; else it is a place to look at.  On the pictures that were public on 23 Dec 2026 it fails 16 of 61 stations:
all eight with hills known to be erased (Sol0073, 0090, 0369, 0425, 0449, 0477, 0484, 1947: 8 to 123 deg2 of land each) and Sol0009,
0011, 0265, 0362, 0454, 0784, 0960 and 1154.

*The two eyes* (:func:`two_eyes`): does one show sky where the other has far land?  Both see it at the same place.

**Gate 2, one line** (:func:`one_line`): were the pictures, the sky and the normal map's white made with the station's skyline as it
is now?  A picture of an older line, or a table more than 0.5 deg off it, fails.

**Gate 3, unseen ground** (:func:`unseen`): where is land below the skyline that no frame saw?  No remake can mend that, so it never
fails a station: a patch of 3 deg2 or more is a place to look at (Sol0449: 322 deg2, az 164 to 208; Sol0362: 421 deg2, az 76 to 133).

**Gate 4, outline** (:func:`outline`): can land have the skyline's shape?  The first two gates ask whether sky covers land.  They pass
where something that is no land stands in the sky, and where the frames end below a hill's crest and the sky begins there.  Found on
27 Dec 2026 on four public stations: a gray box on a crest (Sol0805_Z34), hills cut flat (Sol0784, 0797, 0422).  Both fail now.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

log = logging.getLogger(__name__)
PathLike = Union[str, Path]

PASS, FAIL, NOT_CHECKED = "pass", "fail", "not checked"

STRIP_TOP_DEG, STRIP_BOTTOM_DEG = 24.0, -6.0     # the part of the panorama a gate looks at
STRIP_SHAPE = (300, 1024)                         # rows, columns: 0.1 deg by 0.35 deg

SKY_FROM_DEG, SKY_TO_DEG = 1.0, 5.0               # the sky a column is compared with: this far above the terrain's horizon
LAND_FROM_DEG, LAND_TO_DEG = 0.4, 1.5             # the land looked at: this far below it
LIKE_SKY_LOG = 0.06                               # brightness and red / blue within this (log) of that sky
LIKE_SKY_SHARE = 0.5                              # of the land's pixels
EYE_SKY_LOG, EYE_LAND_LOG, EYE_CLEAR_LOG = 0.02, 0.04, 0.10       # the two eyes: nothing but sky, faint land, land beyond doubt (its contrast to the sky)
MIN_SPAN_DEG = 1.5
MIN_RANGE_M = 150.0

LAND_SHAPE = (380, 3600)                          # the grid of the second question: 0.1 deg, over the frames' strip
BELOW_LINE_DEG = 0.25                             # land is looked at from this far below the skyline
PAINT_SHARE = 0.6                                 # so much of the way from what the frames saw to the sky's look is paint ...
TELL_LIGHT_LOG, TELL_COLOR_LOG = 0.08, 0.04       # ... asked of brightness and of color where land and sky differ by this much (log)
GLARE_FROM = 1.05                                 # where the frames' own sky is this much brighter than the sky shown (toward the Sun), far land ...
HAZE_TELL_LOG, HAZE_LEFT = 0.03, 0.35             # ... follows the sky (sky.haze_under) and must differ from it by so much to be asked; less than this part of it left is paint
FADED_SHARE = 0.5                                 # land in glare that kept less of its contrast than this is a place to look at
HAZE_MOVED_LOG = 0.02                             # ... and so is land that step moved by this much (log): glare under another frame's sky
# that step's rule once more, with numbers of the gate's own (rover_photogrammetry.ibr.sky: HAZE_DEG, HAZE_SHARE, HAZE_GLARE, HAZE_BEHIND, HAZE_LAG).  Whoever
# changes the step has to change them too: tests/test_gates.py holds the two together
GLARE_REACH_DEG, GLARE_DARK, GLARE_RAMP, GLARE_BEHIND, GLARE_LAG = 5.0, (0.55, 0.8), (1.05, 1.2), (0.28, 0.42), 0.10
PATCH_DEG2 = 0.5                                  # a smaller patch is not counted
PAINT_FAIL_DEG2 = 3.0                             # paint on land, all patches together: the gate fails
PAINT_SPAN_SHARE = 0.2                            # less paint than PAINT_FAIL_DEG2 fails a stretch the terrain marks from this share of its width on
SAME_LINE_DEG = 0.5                               # the normal map's white and the station's skyline agree within this ...
SAME_LINE_WIDE_DEG = 1.5                          # ... but for stretches narrower than this
UNSEEN_DEG2 = 3.0                                 # a patch of land that no frame saw is worth a look from this size on
UNDER_TERRAIN_DEG = 0.4                           # a skyline this far under the terrain's over a marked stretch is wrong
CUT_UNDER_DEG, CUT_WIDE_DEG = 0.3, 1.5            # gate 4: a hill is cut off where the frames end this far under the terrain's horizon, over so much azimuth


def strip(pano: np.ndarray, top_deg: float = STRIP_TOP_DEG, bottom_deg: float = STRIP_BOTTOM_DEG,
          shape: Tuple[int, int] = STRIP_SHAPE) -> np.ndarray:
    """The part of a whole panorama (row 0 the zenith) between two elevations, float32 at ``shape`` (rows, columns)."""
    import cv2
    H = pano.shape[0]
    r0, r1 = int(round((90.0 - top_deg) / 180.0 * H)), int(round((90.0 - bottom_deg) / 180.0 * H))
    return cv2.resize(pano[r0:r1, :, :3], (shape[1], shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)


def azimuths(n: int = STRIP_SHAPE[1], azimuth0_deg: float = 0.0) -> np.ndarray:
    """The columns' centers (deg from north, east positive)."""
    return (azimuth0_deg + (np.arange(n) + 0.5) * 360.0 / n) % 360.0


def spans(mark: np.ndarray, az_deg: np.ndarray, min_deg: float) -> List[Dict[str, float]]:
    """The runs of marked columns at least ``min_deg`` wide; a run may go over north."""
    n = len(mark)
    step = 360.0 / n
    if mark.all():
        return [{"from_deg": float(az_deg[0]), "to_deg": float(az_deg[-1]), "width_deg": 360.0}]
    start = int(np.flatnonzero(~mark)[0])                      # begin at a free column, so that no run is cut at the seam
    m = np.roll(mark, -start)
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    out = []
    for i, j in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if (j - i) * step >= min_deg - 1e-9:
            a, b = az_deg[(i + start) % n], az_deg[(j - 1 + start) % n]
            out.append({"from_deg": round(float(a), 1), "to_deg": round(float(b), 1), "width_deg": round((j - i) * step, 1)})
    return sorted(out, key=lambda s: s["from_deg"])


def like_sky(picture: np.ndarray, el_deg: Sequence[float], range_m: Sequence[float], top_deg: float = STRIP_TOP_DEG,
             bottom_deg: float = STRIP_BOTTOM_DEG) -> Tuple[np.ndarray, np.ndarray]:
    """(where the terrain has far land that can be asked, how much of that land looks like the sky over it: 0 to 1) for each column of a
    strip (blue, green, red; rows from ``top_deg`` down to ``bottom_deg``)."""
    im = np.asarray(picture, np.float32) + 1.0
    H, W = im.shape[:2]
    p, rng = np.asarray(el_deg, float), np.asarray(range_m, float)
    el = top_deg - (np.arange(H) + 0.5) * (top_deg - bottom_deg) / H
    lum, rb = np.log(im.mean(axis=2)), np.log(im[..., 2] / im[..., 0])
    look = np.isfinite(p) & np.isfinite(rng) & (rng > MIN_RANGE_M) & (p < top_deg - 3.0) & (p - LAND_TO_DEG > bottom_deg)
    share = np.zeros(W)
    reach = max(1, int(round(8 * W / 1024)))
    for x in np.flatnonzero(look):
        xs = np.arange(x - reach, x + reach + 1) % W
        sky = np.ix_((el > p[x] + SKY_FROM_DEG) & (el < p[x] + SKY_TO_DEG), xs)
        land = (el > p[x] - LAND_TO_DEG) & (el < p[x] - LAND_FROM_DEG)
        like = (np.abs(lum[land, x] - np.median(lum[sky])) < LIKE_SKY_LOG) & (np.abs(rb[land, x] - np.median(rb[sky])) < LIKE_SKY_LOG)
        share[x] = like.mean()
    return look, share


def skyline(picture: np.ndarray, el_deg: Sequence[float], range_m: Sequence[float], top_deg: float = STRIP_TOP_DEG,
            bottom_deg: float = STRIP_BOTTOM_DEG, azimuth0_deg: float = 0.0) -> Dict[str, Any]:
    """Gate 1 on a strip (:func:`like_sky`), with the terrain's horizon seated on the picture (:func:`rover_photogrammetry.ibr.orbital_horizon.seat`:
    elevation and range at each column's center)."""
    look, share = like_sky(picture, el_deg, range_m, top_deg, bottom_deg)
    W = len(look)
    mark = share >= LIKE_SKY_SHARE
    mark |= np.roll(mark, 1) & np.roll(mark, -1)               # one missing column does not end a run
    found = spans(mark, azimuths(W, azimuth0_deg), MIN_SPAN_DEG)
    looked = float(look.mean() * 360)
    rec = {"gate": "skyline", "answer": FAIL if found else PASS, "spans": found, "looked_at_deg": round(looked, 1)}
    if looked < 30.0:
        return dict(rec, answer=NOT_CHECKED, why=f"far land over {looked:.0f} deg only")
    if found:
        rec["why"] = "sky where the terrain has land: az " + ", ".join(f"{s['from_deg']:.0f} to {s['to_deg']:.0f}" for s in found)
    return rec


def contrast(picture: np.ndarray, el_deg: Sequence[float], range_m: Sequence[float], top_deg: float = STRIP_TOP_DEG,
             bottom_deg: float = STRIP_BOTTOM_DEG) -> np.ndarray:
    """How far the terrain's far land differs from the sky over it, in brightness or in red / blue, the larger (log), for each column of
    a strip as :func:`like_sky` takes it; NaN where the terrain has none."""
    im = np.asarray(picture, np.float32) + 1.0
    H, W = im.shape[:2]
    p, rng = np.asarray(el_deg, float), np.asarray(range_m, float)
    el = top_deg - (np.arange(H) + 0.5) * (top_deg - bottom_deg) / H
    look = [np.log(im.mean(axis=2)), np.log(im[..., 2] / im[..., 0])]
    out, reach = np.full(W, np.nan), max(1, int(round(8 * W / 1024)))
    for x in np.flatnonzero(np.isfinite(p) & np.isfinite(rng) & (rng > MIN_RANGE_M) & (p < top_deg - 3.0) & (p - LAND_TO_DEG > bottom_deg)):
        xs = np.arange(x - reach, x + reach + 1) % W
        sky, ground = np.ix_((el > p[x] + SKY_FROM_DEG) & (el < p[x] + SKY_TO_DEG), xs), np.ix_((el > p[x] - LAND_TO_DEG) & (el < p[x] - LAND_FROM_DEG), xs)
        out[x] = max(abs(float(np.median(v[sky]) - np.median(v[ground]))) for v in look)
    return out


def two_eyes(left: np.ndarray, right: np.ndarray, el_deg: Sequence[float], range_m: Sequence[float], azimuth0_deg: float = 0.0) -> Dict[str, Any]:
    """Gate 1 for the two eyes together, on their strips: far land stands at the same place in both, so where one shows nothing but sky
    the other should not have a hill.  Clear land in the left eye that the right one lacks fails: all the other gates look at the left eye,
    whose frames' strip is kept, and until 1.2.1.dev20 a fault in the right one alone passed (the audit of 27 Dec 2026).  Faint land in
    either eye that the other lacks is a place to look at."""
    a, b = contrast(left, el_deg, range_m), contrast(right, el_deg, range_m)
    looked = float(np.isfinite(a).mean() * 360)
    if looked < 30.0:
        return not_checked("two eyes", f"far land over {looked:.0f} deg only")
    a, b = np.nan_to_num(a), np.nan_to_num(b)
    az, say = azimuths(len(a), azimuth0_deg), lambda q: ", ".join(f"{s['from_deg']:.0f} to {s['to_deg']:.0f}" for s in q)      # noqa: E731
    bad = spans((b < EYE_SKY_LOG) & (a > EYE_CLEAR_LOG), az, MIN_SPAN_DEG)
    look = [spans((v < EYE_SKY_LOG) & (o > EYE_LAND_LOG), az, MIN_SPAN_DEG) for v, o in ((a, b), (b, a))]
    look[1] = [] if bad else look[1]
    rec: Dict[str, Any] = {"gate": "two eyes", "answer": FAIL if bad else PASS, "spans": bad}
    if look[0] or look[1]:
        rec["look"] = look[0] + look[1]
    why = [f"{head}: az {say(q)}" for q, head in ((bad, "the right eye has sky where the left one has land"),
                                                   (look[0], "look at: the left eye has sky where the right one has land"),
                                                   (look[1], "look at: the right eye has sky where the left one has faint land")) if q]
    return dict(rec, why="; ".join(why)) if why else rec


def land(picture: np.ndarray, frames: np.ndarray, line_el_deg: Sequence[float], top_deg: float, bottom_deg: float,
         azimuth0_deg: float = 0.0) -> Dict[str, Any]:
    """Gate 1's second question on two strips of one shape (blue, green, red; rows from ``top_deg`` down to ``bottom_deg``): the picture
    (8 bit) and the frames as they came (16 bit, 0 where none looked), with the station's skyline at each column's center.  The frames
    are brought to the picture's scale by the display's own tone curve and one factor, the median over the land.
    ``painted_deg2`` and ``patches``: the land the frames saw that looks like the sky over it in the picture.
    Toward the Sun a frame's glare lies on the land too, and the picture takes it off with the sky's (1.2.1.dev9).  There the land is
    compared with the frames as that step shows them (1.2.1.dev13): what is left of their contrast to the sky is haze, what has none is paint.
    Land that would show there with less than HAZE_TELL_LOG of contrast is not asked.  Where it kept less than half of the contrast that the
    frames have between it and their own sky (``faded``) that is no failure, but a place to look at: the rule for glare may be wrong too."""
    from scipy import ndimage as ndi

    from .linear16 import PIPELINE_KNEE, tone_pipeline
    pub, fr, line = np.asarray(picture, np.float32), np.asarray(frames, np.float32), np.asarray(line_el_deg, float)
    H, W = pub.shape[:2]
    row, colm = (top_deg - bottom_deg) / H, 360.0 / W
    E = (top_deg - (np.arange(H) + 0.5) * row)[:, None]
    there, seen = pub.max(axis=2) > 0, fr.max(axis=2) > 0
    ground = there & seen & (E < line[None] - 0.1)
    up = there & (E > line[None] + 0.4) & (E < line[None] + 3.0)
    sky_there = up.any(axis=0)
    if ground.sum() < 2000 or sky_there.mean() < 0.1:
        return not_checked("land", "too little land or sky in the strip of the frames")
    k = ground & (pub.max(axis=2) < 0.8 * PIPELINE_KNEE)
    k = k if k.sum() > 0.2 * ground.sum() else ground
    P = np.log(pub + 1.0)
    scaled = fr * float(np.median(pub[k].sum(axis=1) / fr[k].sum(axis=1)))
    T = np.log(tone_pipeline(scaled) + 1.0)
    s = 0.15 / row
    w = np.maximum(ndi.gaussian_filter(ground.astype(np.float32), s, mode=("nearest", "wrap")), 1e-3)

    def even(v):
        return ndi.gaussian_filter(np.where(ground, v, 0).astype(np.float32), s, mode=("nearest", "wrap")) / w

    def of_sky(v, up=up):                                        # over the skyline in each direction
        m = np.full(W, np.nan)
        k = np.flatnonzero(up.any(axis=0))
        m[k] = np.nanmedian(np.where(up[:, k], v[:, k], np.nan), axis=0)
        m = np.interp(np.arange(W), k, m[k], period=W)
        return ndi.median_filter(m, size=2 * int(round(1.5 / colm)) + 1, mode="wrap")[None]
    ok = ground & (E < line[None] - BELOW_LINE_DEG)
    asked, faded = np.zeros((H, W), bool), np.zeros((H, W), bool)

    def patches_of(mark, least):
        lab, n = ndi.label(np.concatenate([mark] * 3, axis=1))   # three times round, so that a patch over north is one: those that
        out = []                                                 # begin in the second round are counted
        for i, (a, b) in enumerate(ndi.find_objects(lab), 1):
            if not (W <= b.start < 2 * W or b.stop - b.start == 3 * W):
                continue
            b = slice(b.start, min(b.stop, b.start + W))
            size = float((lab[a, b] == i).sum()) * row * colm
            if size >= least:
                az = [(azimuth0_deg + x * colm) % 360.0 for x in (b.start, b.stop)]
                out.append({"from_deg": round(az[0], 1), "to_deg": round(az[1], 1), "from_el_deg": round(top_deg - a.stop * row, 1),
                            "to_el_deg": round(top_deg - a.start * row, 1), "deg2": round(size, 1)})
        return sorted(out, key=lambda q: -q["deg2"])
    if (up & seen).any(axis=0).mean() >= 0.1:                    # the frames' own sky against the sky shown, both as linear values
        from .sky import SKY_WHITE_TOP
        x = np.linspace(0.0, SKY_WHITE_TOP, 2048, dtype=np.float32)                                      # (no smooth sky is brighter)
        y = np.maximum.accumulate(tone_pipeline(np.repeat(x[:, None, None], 3, axis=2))[:, 0, 0])
        shown = np.stack([np.exp(of_sky(P[..., c])[0]) - 1.0 for c in range(3)], axis=1)                  # 8 bit: the brightest channel is
        shown *= (np.interp(shown.max(axis=1), y, x) / np.maximum(shown.max(axis=1), 1.0))[:, None]      # rolled off, the others with it
        own = np.stack([np.exp(of_sky(np.log(scaled[..., c] + 1.0), up & seen)[0]) - 1.0 for c in range(3)], axis=1)
        glare = own.mean(axis=1) > GLARE_FROM * shown.mean(axis=1)
        hazed = under_glare(scaled, (line[None] - E).astype(np.float32), own, shown)
        moved = glare[None] | (np.abs(np.log((hazed + 1.0) / (scaled + 1.0))).max(axis=2) > HAZE_MOVED_LOG)
        if moved.any():
            sky = of_sky(P.mean(axis=2))
            left = sky - even(np.log(tone_pipeline(hazed) + 1.0).mean(axis=2))
            ok &= ~moved | ((left > HAZE_TELL_LOG) & (sky - even(P.mean(axis=2)) < HAZE_LEFT * left))
            # contrast to the sky over it, linear: in the frames to their own sky, in the picture to the sky shown
            had = np.log(own.mean(axis=1))[None] - even(np.log(scaled.mean(axis=2) + 1.0))
            has = np.log(shown.mean(axis=1))[None] - even(np.log(np.interp(pub.mean(axis=2), y, x) + 1.0))
            faded = ndi.binary_opening(moved & ground & (E < line[None] - BELOW_LINE_DEG) & (had > TELL_LIGHT_LOG) & (has < FADED_SHARE * had), np.ones((3, 3)))
    for look, tell in ((lambda v: v.mean(axis=2), TELL_LIGHT_LOG), (lambda v: v[..., 0] - v[..., 2], TELL_COLOR_LOG)):
        was, now, sky = even(look(T)), even(look(P)), of_sky(look(P))
        gap = sky - was
        told = np.abs(gap) > tell                                # land and sky can be told apart in this
        gone = (now - was) / np.where(told, gap, 1.0) >= PAINT_SHARE
        asked |= told
        ok &= ~(told & ~gone)
    paint = ndi.binary_opening(ok & asked, np.ones((3, 3)))
    patches = patches_of(paint, PATCH_DEG2)
    total = round(sum(q["deg2"] for q in patches), 1)
    rec = {"gate": "land", "answer": FAIL if total >= PAINT_FAIL_DEG2 else PASS, "painted_deg2": total, "patches": patches}
    if patches:
        rec["why"] = f"sky painted on {total:g} deg2 of land the frames saw: az " + ", ".join(f"{q['from_deg']:.0f} to {q['to_deg']:.0f}" for q in patches[:6])
    look = patches_of(faded & ~paint, UNSEEN_DEG2)
    if look:
        rec["look"], rec["faded_deg2"] = look, round(sum(q["deg2"] for q in look), 1)
        rec["why"] = (rec["why"] + "; " if patches else "") + (
            f"look at {rec['faded_deg2']:g} deg2 of land in glare that kept less than half of its contrast: az "
            + ", ".join(f"{q['from_deg']:.0f} to {q['to_deg']:.0f}" for q in look[:6]))
    return rec


def under_glare(land: np.ndarray, below_deg: np.ndarray, own_sky: np.ndarray, shown_sky: np.ndarray) -> np.ndarray:
    """What a picture may make of far land under a frame's glare, linear, h x w x 3 (blue, green, red): the rule of the sky step
    (:func:`rover_photogrammetry.ibr.sky.haze_under`) written a second time.  Until 1.2.1.dev20 the land gate asked that function itself, so a fault in it
    that erased a hill passed (the audit of 27 Dec 2026).  ``below_deg`` h x w: how far under the skyline; ``own_sky``, ``shown_sky`` w x 3.

    From GLARE_DARK of its frame's sky (or of the sky shown) upward, land keeps its place between that and the sky over it, and the frame's
    sky becomes the sky shown.  Green and red that hang far behind the blue are clipped: they come up to GLARE_LAG behind it.  What is then
    still brighter than the sky shown, in all three, is glare as a whole."""
    def ramp(v, a, b):
        return np.clip((v - a) / (b - a), 0.0, 1.0)
    depth = ramp(GLARE_REACH_DEG - below_deg, 0.0, 0.4 * GLARE_REACH_DEG)
    depth = np.where(below_deg >= 0.0, depth * depth * (3.0 - 2.0 * depth), 0.0)[..., None]
    own, sky = np.maximum(own_sky, 1.0), np.maximum(shown_sky, 1.0)
    brighter = np.maximum(own_sky.mean(axis=1) / sky.mean(axis=1), own_sky[:, 0] / sky[:, 0])
    share = depth * ramp(brighter, *GLARE_RAMP)[None, :, None]
    dark = np.minimum(GLARE_DARK[0] * own, GLARE_DARK[1] * sky)[None]
    place = np.clip((land - dark) / np.maximum(own[None] - dark, 1.0), 0.0, 1.0)
    lag = place[..., :1] - place
    place = place + ramp(lag, *GLARE_BEHIND) * np.maximum(lag - GLARE_LAG, 0.0)
    base = np.minimum(land, dark)
    out = land + share * (base + place * (sky[None] - base) - land)
    return out + depth * ramp((out / sky[None]).min(axis=2), *GLARE_RAMP)[..., None] * (sky[None] - out)


def _in(az: np.ndarray, a: float, b: float) -> np.ndarray:
    return (az >= a) & (az <= b) if a <= b else (az >= a) | (az <= b)


def judged(rec: Dict[str, Any], painted: Dict[str, Any], az: np.ndarray, line_el: np.ndarray, terrain_el: np.ndarray, unseen: np.ndarray) -> Dict[str, Any]:
    """The skyline gate's marks (``rec``) with the land gate's answer: a marked stretch stays a failure where paint lies in it (any of it
    when the land gate fails, else over PAINT_SPAN_SHARE of its width: 1 deg2 at a frame's border says nothing about the 14 deg of hill
    beside it, Sol0484_Z34) or where the station's skyline runs under the terrain's; where no frame saw the hill, or the frames saw it as
    bright as the sky, it goes to ``look``."""
    if rec["answer"] != FAIL or painted["answer"] == NOT_CHECKED:
        return rec
    bad, look = [], []
    for s in rec["spans"]:
        k = _in(az, s["from_deg"], s["to_deg"])
        paint = np.zeros(len(az), bool)
        for q in painted["patches"]:
            paint |= _in(az, q["from_deg"], q["to_deg"])
        if paint[k].mean() >= PAINT_SPAN_SHARE or (painted["answer"] == FAIL and paint[k].any()):
            bad.append(dict(s, why="painted over"))
        elif unseen[k].mean() > 0.5:
            look.append(dict(s, why="no frame saw it"))
        elif np.nanmedian(terrain_el[k] - line_el[k]) > UNDER_TERRAIN_DEG:
            bad.append(dict(s, why="the skyline runs under it"))
        else:
            look.append(dict(s, why="as bright as the sky in the frames"))
    out = dict(rec, spans=bad, look=look, answer=FAIL if bad else PASS)
    out["why"] = "; ".join(head + ", ".join(f"{s['from_deg']:.0f} to {s['to_deg']:.0f} ({s['why']})" for s in q)
                           for q, head in ((bad, "sky where the terrain has land: az "), (look, "look at az ")) if q)
    return out


def unseen(frames: np.ndarray, line_el_deg: Sequence[float], top_deg: float, bottom_deg: float,
           azimuth0_deg: float = 0.0) -> Dict[str, Any]:
    """Gate 3 on a strip that is 0 where no frame looked (which frame colored each pixel, or their colors as they came), with the station's skyline at each column's center:
    the patches of land below the skyline that no frame saw, those of :data:`UNSEEN_DEG2` or more under ``look``."""
    from scipy import ndimage as ndi
    fr, line = np.asarray(frames), np.asarray(line_el_deg, float)
    H, W = fr.shape[:2]
    row, colm = (top_deg - bottom_deg) / H, 360.0 / W
    E = (top_deg - (np.arange(H) + 0.5) * row)[:, None]
    nobody = (fr if fr.ndim == 2 else fr.max(axis=2)) == 0
    nobody &= E < line[None] - BELOW_LINE_DEG
    lab, n = ndi.label(nobody)
    name = np.arange(n + 1)                                      # a patch over north is one: its two labels get one name
    for a, b in sorted({(int(x), int(y)) for x, y in zip(lab[:, 0], lab[:, -1]) if x and y}):
        a, b = name[a], name[b]
        name[name == max(a, b)] = min(a, b)
    lab, look = name[lab], []
    size = np.bincount(lab.ravel(), minlength=n + 1) * row * colm
    for i in np.flatnonzero(size >= UNSEEN_DEG2):
        if i == 0:
            continue
        r, c = np.flatnonzero((lab == i).any(axis=1)), np.flatnonzero((lab == i).any(axis=0))
        gap = np.diff(np.r_[c, c[0] + W])                        # it begins after the widest gap in its columns
        k = (int(np.argmax(gap)) + 1) % len(c) if gap.max() > 1 else 0
        look.append({"from_deg": round(float(azimuth0_deg + c[k] * colm) % 360.0, 1),
                     "to_deg": round(float(azimuth0_deg + (c[k - 1] + 1) * colm) % 360.0, 1),
                     "from_el_deg": round(float(top_deg - (r[-1] + 1) * row), 1), "to_el_deg": round(float(top_deg - r[0] * row), 1),
                     "deg2": round(float(size[i]), 1)})
    kept = sorted(look, key=lambda q: -q["deg2"])
    rec: Dict[str, Any] = {"gate": "unseen ground", "answer": PASS, "look": kept, "unseen_deg2": round(sum(q["deg2"] for q in kept), 1)}
    if kept:
        rec["why"] = f"look at {rec['unseen_deg2']:g} deg2 of land that no frame saw: az " + ", ".join(
            f"{q['from_deg']:.0f} to {q['to_deg']:.0f}" for q in kept[:6])
    return rec


def outline(line: Dict[str, Any]) -> Dict[str, Any]:
    """Gate 4 on the station's skyline as it is on file: a box that stands on far land (:func:`rover_photogrammetry.ibr.skyline.boxes`; not where the
    measured surface makes part of it: rocks close by stand over the terrain too), and a hill cut off where no frame looked."""
    from .skyline import NEAR_M, boxes
    el, seen_by = np.asarray(line["el_deg"], float), np.array(list(line.get("witness") or ""))
    n = len(el)
    if not any(v is not None for v in line.get("terrain_el_deg") or []):
        return not_checked("outline", "no terrain under the skyline")
    if len(seen_by) != n:
        return not_checked("outline", "the skyline does not say what each part of it is from")
    num = lambda v: np.array([np.nan if x is None else float(x) for x in v])                              # noqa: E731
    every = n / len(line["terrain_el_deg"])
    p, rng = (np.interp(np.arange(n), np.arange(len(line[k])) * every, num(line[k]), period=n) for k in ("terrain_el_deg", "terrain_range_m"))
    az = azimuths(n, float(line.get("azimuth0_deg") or 0.0))
    bad = []
    for mark, why, least in ((boxes(el, np.where(np.isfinite(p), p, el), np.isfinite(p) & (rng > NEAR_M)), "a box on the crest", 0.0),
                             (np.isfinite(p) & (p - el > CUT_UNDER_DEG), "the hill goes on where no frame looked", CUT_WIDE_DEG)):
        for s in spans(mark, az, least):
            k = mark & _in(az, s["from_deg"] - 0.06, s["to_deg"] + 0.06)
            who = set(seen_by[k])
            if ("m" not in who) if least == 0.0 else bool(who & {"u", "h"}):
                bad.append(dict(s, why=why, deg=round(float(np.abs(el - p)[k].max()), 1)))
    rec: Dict[str, Any] = {"gate": "outline", "answer": FAIL if bad else PASS, "spans": bad}
    if bad:
        rec["why"] = "; ".join(f"az {s['from_deg']:.0f} to {s['to_deg']:.0f}: {s['why']} ({s['deg']:g} deg)" for s in bad)
    return rec


def one_line(line: Dict[str, Any], made_with: Dict[str, Optional[str]], table: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """Gate 2: ``line`` the station's skyline as it is (:func:`rover_photogrammetry.ibr.skyline.read_line`); ``made_with`` {product: the stamp of the
    line it was made with, or None when it does not say}; ``table`` the normal map's skyline (deg for equal steps of azimuth from
    north)."""
    old = [k for k, v in made_with.items() if v is not None and v != line["stamp"]]
    said = [k for k, v in made_with.items() if v is not None]
    rec: Dict[str, Any] = {"gate": "one line", "answer": PASS}
    if old:
        return dict(rec, answer=FAIL, why=f"made with an older skyline: {', '.join(old)}")
    if table is not None:
        t = np.asarray(table, float)
        n = len(t)
        el = np.asarray(line["both_eyes_el_deg"], float)
        az = (float(line.get("azimuth0_deg") or 0.0) + (np.arange(len(el)) + 0.5) * 360.0 / len(el)) % 360.0
        top = np.full(n, -90.0)
        np.maximum.at(top, (az * n / 360.0).astype(int) % n, el)
        off = spans(np.abs(t - top) > SAME_LINE_DEG, (np.arange(n) + 0.5) * 360.0 / n, SAME_LINE_WIDE_DEG)
        if off:
            return dict(rec, answer=FAIL, spans=off, why="the normal map's sky has another edge: az " + ", ".join(
                f"{s['from_deg']:.0f} to {s['to_deg']:.0f}" for s in off))
    elif not said:
        return not_checked("one line", "no product says which skyline it was made with")
    return rec


def _line_stamps(d: Path, p: str) -> Tuple[Dict[str, Optional[str]], Optional[List[float]]]:
    """({product: the stamp of the skyline it was made with}, the normal map's table) of a station's folder."""
    from .sky import SKYLINE_FILE

    def stamp(made: Any) -> Optional[str]:
        return next((str(x)[5:] for x in made or [] if str(x).startswith("line ")), None)
    out: Dict[str, Optional[str]] = {}
    f = d / f"{p}ods_sky_clean.npz"
    if f.is_file():
        try:
            with np.load(f, allow_pickle=False) as z:
                out["the sky"] = stamp(json.loads(str(z["record"])).get("made_from"))
        except (OSError, ValueError, KeyError):
            pass
    table = None
    try:
        c = json.loads((d / f"{p}{SKYLINE_FILE}").read_text(encoding="utf-8"))
        out["the normal map's white"] = stamp(c.get("made_from"))
        table = c.get("skyline_deg") if out["the normal map's white"] else None
    except (OSError, ValueError):
        pass
    return out, table


def not_checked(gate: str, why: str) -> Dict[str, Any]:
    return {"gate": gate, "answer": NOT_CHECKED, "why": why}


def line(rec: Dict[str, Any]) -> str:
    """One line for a log or a table."""
    return f"{rec['gate']}: {rec['answer']}" + (f" ({rec['why']})" if rec.get("why") else "")


def verdict(records: Sequence[Optional[Dict[str, Any]]]) -> str:
    """``fail`` when one gate fails; ``pass`` only when all were checked and passed; else ``not checked``."""
    a = [r["answer"] for r in records if r]
    return FAIL if FAIL in a else PASS if a and all(x == PASS for x in a) else NOT_CHECKED


# ------------------------------------------------------------------------------------------- a station
def station(folder: PathLike, prefix: Optional[str] = None, picture: Union[None, PathLike, np.ndarray] = None) -> Dict[str, Any]:
    """The gates of a finished station: {"verdict", "gates"}.  Its folder's skyline (:mod:`rover_photogrammetry.ibr.skyline`) holds the terrain's
    horizon seated on its frames; ``picture``: another left eye's panorama of the same place to look at (the public one, :mod:`rover_photogrammetry.ibr.review`)."""
    import cv2
    from .sky_labels import STRIP_EL_DEG
    from .skyline import read_line
    d = Path(folder)
    prefix = d.name if prefix is None else prefix
    line = read_line(d, prefix)
    if line is None:
        recs = [not_checked(g, "the station has no skyline file") for g in ("skyline", "land", "one line", "unseen ground", "outline", "two eyes")]
    else:
        unfit = None if line["seat"].get("ok") else f"the terrain is not used: {line['seat'].get('why')}"
        p = f"{prefix}_" if prefix else ""
        num = lambda v: np.array([np.nan if x is None else float(x) for x in v])                      # noqa: E731
        at = lambda v, n, mid=0.5: np.interp((np.arange(n) + 0.5) / n, (np.arange(len(v)) + mid) / len(v), num(v), period=1.0)       # noqa: E731
        az0 = float(line.get("azimuth0_deg") or 0.0)
        # which frame colored each pixel (0: none).  Not the strip's own black: places no frame saw were filled there before it was
        # kept (at Sol0449 little of them is black)
        by = cv2.imread(str(d / f"{p}ods_left_presky_strip_frames.png"), cv2.IMREAD_UNCHANGED)
        from .same_place import lent, mark, with_lent            # land that another station of the same place lent was seen: by that one
        patches = lent(d, prefix)
        if by is not None and patches:
            by = np.where(mark(by.shape, patches), 1, by).astype(by.dtype)
        rest = [not_checked("unseen ground", "no record of which frame saw what") if by is None else
                unseen(cv2.resize((by > 0).astype(np.float32), LAND_SHAPE[::-1], interpolation=cv2.INTER_AREA) >= 0.5,
                       at(line["el_deg"], LAND_SHAPE[1]), *STRIP_EL_DEG, az0)]
        own = picture is None
        f = next((x for x in (d / f"{p}ods_left.png", d / f"{p}ods_left.jpg") if x.is_file()), d / f"{p}ods_left.png") if own else picture
        im = f if isinstance(f, np.ndarray) else cv2.imread(str(f), cv2.IMREAD_COLOR)
        name = "the picture given" if isinstance(f, np.ndarray) else Path(f).name
        if im is None:
            recs, other = [not_checked(g, f"no picture {name}") for g in ("skyline", "land")], not_checked("two eyes", f"no picture {name}")
        else:
            n, terrain_el = STRIP_SHAPE[1], np.zeros(0)
            if unfit:
                one = not_checked("skyline", unfit)
                other = not_checked("two eyes", unfit)
            else:
                mid = 0.5 * len(line["terrain_el_deg"]) / len(line["el_deg"])                          # (every fourth of the line's columns)
                terrain_el = at(line["terrain_el_deg"], n, mid)
                rng, eye = at(line["terrain_range_m"], n, mid), strip(im)
                one = skyline(eye, terrain_el, rng, azimuth0_deg=az0)
                right = next((x for x in (d / f"{p}ods_right.png", d / f"{p}ods_right.jpg") if own and x.is_file()), None)
                right = None if right is None else cv2.imread(str(right), cv2.IMREAD_COLOR)
                other = not_checked("two eyes", "no picture of the right one") if right is None else two_eyes(eye, strip(right), terrain_el, rng, az0)
            fr = cv2.imread(str(d / f"{p}ods_left_presky_strip_16.png"), cv2.IMREAD_UNCHANGED)
            if fr is None:
                two = not_checked("land", "no strip of the frames")
            else:
                fr = cv2.resize(with_lent(fr[..., :3], patches), LAND_SHAPE[::-1], interpolation=cv2.INTER_AREA)
                two = land(strip(im, *STRIP_EL_DEG, LAND_SHAPE), fr, at(line["el_deg"], LAND_SHAPE[1]), *STRIP_EL_DEG, az0)
            w = str(line.get("witness") or "")
            nobody = np.array([w[int(i * len(w) / n)] == "u" for i in range(n)]) if w else np.zeros(n, bool)
            recs = [dict(q, picture=name) for q in (judged(one, two, azimuths(n, az0), at(line["el_deg"], n), terrain_el, nobody), two)]
        recs += ([one_line(line, *_line_stamps(d, p))] if own else []) + rest + [not_checked("outline", unfit) if unfit else outline(line)]
        recs += [other] if own else []
    return {"verdict": verdict(recs), "gates": recs}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m rover_photogrammetry.ibr.gates FOLDER [FOLDER ...]``: a line for each station; 1 when one fails."""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m rover_photogrammetry.ibr.gates", description="The gates of finished stations (reads only).")
    ap.add_argument("folders", nargs="+", help="stations' folders")
    ap.add_argument("--json", default=None, help="write the records to this file as well")
    a = ap.parse_args(argv)
    out = {}
    for f in map(Path, a.folders):
        out[f.name] = r = station(f)
        print(f"{f.name}: {r['verdict']} - " + "; ".join(line(g) for g in r["gates"]), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    n = [sum(r["verdict"] == v for r in out.values()) for v in (PASS, FAIL, NOT_CHECKED)]
    print(f"{len(out)} stations: {n[0]} pass, {n[1]} fail, {n[2]} not checked")
    return 1 if n[1] else 0


if __name__ == "__main__":
    raise SystemExit(main())
