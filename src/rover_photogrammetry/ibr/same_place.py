"""rover_photogrammetry.ibr.same_place - the part of a hill that a station's frames cut off, from the other station of the same place (1.2.1).

A 360 can end below the crest of a hill: at Sol0784 the Navcam frames stop up to 1.8 deg under it over 11 deg of azimuth, and the
station's sky began where the picture ended, so the hill was cut flat (Sol0797 and Sol0422 the same; found by the review of 27 Dec 2026).
The rover stood still, though, and Mastcam-Z took its own 360 from there: Sol0789_Z34 has the whole hill, from the same pivot to the
millimeter, and its skyline lies on the orbital terrain to 0.02 deg.  So nothing has to be made up:

* **which station**: another one in the same folder with the same site and drive, whose pivot and axes are this one's (:func:`others`);
* **where**: the columns whose crest no frame saw (:func:`rover_photogrammetry.ibr.skyline.cut_off`), and those beside them where the picture ends so
  little over it that there is no sky to tell it from; and where the other station saw the land up to its own skyline, by its own frames;
* **the line** is the other station's there;
* **the picture** between the end of this station's frames and that line is the other's, brought to this one's brightness and color
  (:func:`matched`): the two are compared on the land both saw around the gap, and the difference is carried on into it evenly.

Before anything is lent the two pictures are laid over each other on that land: they have to show the same thing (ALIKE) in the same
place (SHIFT_DEG).  What is lent goes into the strip of the frames as it is read (:func:`with_lent`), never into the station's own files,
and the skyline's record names the station it is from.  Without another station the line stays at the end of the picture and the check
"outline" (:mod:`rover_photogrammetry.ibr.gates`) fails.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .sky_labels import strip_rows

log = logging.getLogger(__name__)
PathLike = Union[str, Path]

LENT_FILE = "ods_left_presky_strip_lent.npz"
PIVOT_M, AXES = 0.005, 1e-4      # the same pivot and the same axes: to this
LEAST_DEG = 0.05                 # land is lent where the other station's line is this much over the end of the picture ...
SKY_DEG, BESIDE_DEG = 0.2, 1.5   # ... and up to so far beside such a place, where the picture has less sky than this over that line
JOIN_DEG = 1.0                   # two cuts this near to each other are one
FADE_DEG = 0.3                   # the lent land reaches this far over the station's own, and fades out there
CREST_DEG = 0.07                 # so near to its line the other picture's pixels are part land, part its sky (:func:`_crest`) ...
SKY_LIKE = 0.35                  # ... and what is off its sky by less than this part of the step from sky to land is sky
SKY_EVEN_DEG = 1.0               # (its sky: the median over so much azimuth)
LEAST_SKY_PX = 100               # so many pixels of sky beside a gap say how much brighter the one sky is than the other
AROUND_DEG = (3.0, 1.6)          # the land around a gap on which the two are compared: to the sides, and below it
EVEN_DEG = 0.15                  # ... evened by a Gaussian of this
CELL_DEG = 0.1                   # the grid on which the difference is carried on
MOST_LOG = 1.2                   # a larger one (log) is no brightness: nothing is lent
ALIKE = 0.35                     # the correlation of the two, their own shading taken out, at the best shift ...
SHIFT_DEG = 0.12                 # ... which is no larger than this
TRY_DEG = 0.3                    # looked for within this
MIN_SEEN = 0.98                  # so much of the gap the other station has to have seen


# ------------------------------------------------------------------------------------------- the other station
def _names(folder: Path, prefix: Optional[str] = None) -> Optional[Tuple[Path, Path, str]]:
    """(strip, its frames, prefix) of a station's folder, None without them."""
    if prefix is None:
        f = next(iter(sorted(folder.glob("*ods_left_presky_strip_16.png"))), None)
        if f is None:
            return None
        prefix = f.name[:-len("ods_left_presky_strip_16.png")].rstrip("_")
    p = f"{prefix}_" if prefix else ""
    a, b = folder / f"{p}ods_left_presky_strip_16.png", folder / f"{p}ods_left_presky_strip_frames.png"
    return (a, b, prefix) if a.is_file() and b.is_file() else None


def _place(folder: Path) -> Optional[Dict[str, Any]]:
    try:
        r = json.loads((folder / "station.json").read_text(encoding="utf-8"))
        return {"site": int(r["site"]), "drive": int(r["drive"]), "pivot": np.array(r["pivot_block_m"], float),
                "axes": np.array([r["east_block"], r["north_block"], r["up_block"]], float)}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def others(folder: PathLike) -> List[Tuple[Path, str]]:
    """[(folder, prefix)] of the stations beside ``folder`` that stand on its pivot: the Mastcam-Z version of a Navcam station, or the
    other way round.  By name."""
    d = Path(folder)
    me = _place(d)
    out = []
    for q in sorted(d.parent.iterdir()) if me and d.parent.is_dir() else []:
        if not q.is_dir() or q.name == d.name:
            continue
        it = _place(q)
        if it is None or (it["site"], it["drive"]) != (me["site"], me["drive"]):
            continue
        if np.abs(it["pivot"] - me["pivot"]).max() > PIVOT_M or np.abs(it["axes"] - me["axes"]).max() > AXES:
            log.info("same place: %s stands where %s does, but in another block: not used", q.name, d.name)
            continue
        n = _names(q)
        if n is not None:
            out.append((q, n[2]))
    return out


def stamps(folder: PathLike) -> List[str]:
    """What the land lent to the station of ``folder`` could come from, for the record of what its skyline is made from."""
    out = []
    for d, p in others(folder):
        a, b, _ = _names(d, p)
        out.append(f"same place {d.name}: " + ", ".join(f"{f.stat().st_size}:{int(f.stat().st_mtime)}" for f in (a, b)))
    return out or ["same place: no other station"]


def lent_land(folder: PathLike) -> List[Dict[str, Any]]:
    """The land in the views of the station of ``folder`` that another station lent it, by its skyline's record: [{"from" (that station),
    "from_deg", "to_deg", "deg2"}].  Its public entry carries this, and the page's information says it (the audit of 27 Dec 2026: the
    record itself stays on the disk, so a visitor saw no more than another image credit)."""
    from .skyline import read_line
    names = _names(Path(folder))
    line = read_line(folder, names[2]) if names else None
    return [{k: q[k] for k in ("from", "from_deg", "to_deg", "deg2")} for q in (line or {}).get("lent") or [] if "deg2" in q]


def lenders(folder: PathLike) -> List[str]:
    """The stations whose land is in the views of the station of ``folder``."""
    return [str(q["from"]) for q in lent_land(folder)]


# ------------------------------------------------------------------------------------------- where
def _runs(mark: np.ndarray, join: int) -> List[np.ndarray]:
    """The runs of marked columns around the circle, those up to ``join`` apart as one: their columns, in order."""
    n, i = len(mark), np.flatnonzero(mark)
    if not len(i):
        return []
    gap = np.diff(np.r_[i, i[0] + n])
    if gap.max() <= join:
        return [np.arange(n)]
    k = (int(gap.argmax()) + 1) % len(i)                         # begin after the widest gap
    i = np.r_[i[k:], i[:k] + n]
    return [np.arange(q[0], q[-1] + 1) % n for q in np.split(i, np.flatnonzero(np.diff(i) > join) + 1)]


# ------------------------------------------------------------------------------------------- the picture
def _blur(a: np.ndarray, s: float) -> np.ndarray:
    import cv2
    return cv2.GaussianBlur(a, (0, 0), s) if s > 0.05 else a


def _band(a: np.ndarray, m: np.ndarray, s: float) -> np.ndarray:
    """``a`` where ``m``, less its mean over a Gaussian of ``s`` pixels there."""
    f = m.astype(np.float32)
    return np.where(m, a - _blur(np.where(m, a, 0).astype(np.float32), s) / np.maximum(_blur(f, s), 1e-3), 0.0).astype(np.float32)


def laid_over(a: np.ndarray, b: np.ndarray, ma: np.ndarray, mb: np.ndarray, px_deg: float) -> Tuple[float, float, float]:
    """(correlation, shift in azimuth, shift in elevation; deg) at which the picture ``b`` lies best on ``a`` (log brightness; ``ma``,
    ``mb``: where they have land).  The shift says where ``b`` has to be read for a place of ``a``: columns to the right, rows down."""
    n = max(1, int(np.ceil(TRY_DEG * px_deg)))
    ma, mb = ma.copy(), mb.copy()
    ma[:n], ma[-n:], ma[:, :n], ma[:, -n:] = False, False, False, False
    A, B = _band(a, ma, 0.4 * px_deg), _band(b, mb, 0.4 * px_deg)
    A, B = _blur(A, 0.8), _blur(B, 0.8)
    r = np.full((2 * n + 1, 2 * n + 1), -1.0)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            Bs, ms = np.roll(B, (-i, -j), axis=(0, 1)), np.roll(mb, (-i, -j), axis=(0, 1)) & ma
            if ms.sum() > 0.5 * ma.sum() > 100:
                x, y = A[ms], Bs[ms]
                r[i + n, j + n] = float((x * y).sum() / np.sqrt(max(float((x * x).sum() * (y * y).sum()), 1e-12)))
    i, j = np.unravel_index(int(r.argmax()), r.shape)

    def top(v, k):                                               # between the steps: a parabola
        if not 0 < k < len(v) - 1 or min(v[k - 1], v[k + 1]) <= -1:
            return float(k)
        c = v[k - 1] - 2 * v[k] + v[k + 1]
        return k + (0.5 * (v[k - 1] - v[k + 1]) / c if c < -1e-9 else 0.0)
    return float(r.max()), (top(r[i], j) - n) / px_deg, (top(r[:, j], i) - n) / px_deg


def carried_on(v: np.ndarray, known: np.ndarray, rounds: int = 400) -> np.ndarray:
    """``v`` (h x w x c) where ``known``, and between and beyond it the evenest surface that meets it (each cell the mean of its
    neighbors): first on coarser grids, so that a wide gap needs no more rounds than a narrow one."""
    import cv2
    h, w = known.shape
    k = known.astype(np.float32)
    if known.all() or not known.any():
        return v
    if min(h, w) > 8:
        hh, ww = (h + 1) // 2, (w + 1) // 2
        c = cv2.resize(k, (ww, hh), interpolation=cv2.INTER_AREA)
        s = np.dstack([cv2.resize(v[..., i] * k, (ww, hh), interpolation=cv2.INTER_AREA) for i in range(v.shape[2])])
        s = carried_on(s / np.maximum(c, 1e-6)[..., None], c > 1e-3, rounds)
        x = np.dstack([cv2.resize(s[..., i], (w, h), interpolation=cv2.INTER_LINEAR) for i in range(v.shape[2])])
        rounds = max(20, rounds // 8)
    else:
        x = np.broadcast_to((v * k[..., None]).sum(axis=(0, 1)) / k.sum(), v.shape).copy()
    x = np.where(known[..., None], v, x).astype(np.float32)
    for _ in range(rounds):
        p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
        x = np.where(known[..., None], v, 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])).astype(np.float32)
    return x


def matched(a: np.ndarray, b: np.ndarray, both: np.ndarray, px_deg: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    """The picture ``b`` (h x w x 3, linear) in the brightness and color of ``a``: their ratio on the land ``both`` have, evened, and
    carried on where only one has it."""
    import cv2
    s = EVEN_DEG * px_deg
    f = both.astype(np.float32)
    w = np.maximum(_blur(f, s), 1e-4)[..., None]
    ma, mb = (_blur(np.where(both[..., None], v, 0).astype(np.float32), s) / w for v in (a, b))
    R = np.log(np.maximum(ma, 1.0) / np.maximum(mb, 1.0))
    h, wd = both.shape
    hh, ww = max(4, int(round(h / (CELL_DEG * px_deg)))), max(4, int(round(wd / (CELL_DEG * px_deg))))
    share = cv2.resize(f, (ww, hh), interpolation=cv2.INTER_AREA)
    small = cv2.resize(np.where(both[..., None], R, 0).astype(np.float32), (ww, hh), interpolation=cv2.INTER_AREA) / np.maximum(share, 1e-3)[..., None]
    known = share > 0.5
    field = cv2.resize(carried_on(small, known), (wd, h), interpolation=cv2.INTER_CUBIC)
    v = small[known]
    rec = {"log_bgr": [round(float(x), 3) for x in np.median(v, axis=0)],
           "log_spread": round(float((np.percentile(v, 90, axis=0) - np.percentile(v, 10, axis=0)).max()), 3)}
    return b * np.exp(field), rec


def _softened(a: np.ndarray, b: np.ndarray, both: np.ndarray, px_deg: float) -> Tuple[np.ndarray, float]:
    """``b`` no sharper than ``a`` on the land ``both`` have (Mastcam-Z has twice a Navcam's detail): the Gaussian (pixels) that brings
    its finest contrast down to that."""
    def fine(v):
        x = _band(np.log(np.maximum(v.mean(axis=2), 1.0)).astype(np.float32), both, 1.5)
        inner = _blur(both.astype(np.float32), 2.0) > 0.99
        return float(np.sqrt((x[inner] ** 2).mean())) if inner.any() else 0.0
    want = fine(a)
    s = 0.0
    while s < 1.5 and fine(_blur(b, s)) > 1.05 * want > 0:
        s += 0.1
    return _blur(b, s), round(s, 1)


def _sky_light(a: np.ndarray, b: np.ndarray, sky: np.ndarray, cut: np.ndarray) -> Optional[np.ndarray]:
    """The log ratio (1 x w x 3) of the pictures ``a`` and ``b`` where both have ``sky``: the median on each side of the columns ``cut``,
    and evenly from one to the other between them (over a gap of 10 deg a sky can change by a third).  None without any."""
    c, col = np.flatnonzero(cut), np.arange(sky.shape[1])
    got = []
    for side in (col < c[0], col > c[-1]):
        m = sky & side[None]
        if m.sum() >= LEAST_SKY_PX:
            got.append((np.median(np.nonzero(m)[1]), np.median(np.log(np.maximum(a[m], 1.0) / np.maximum(b[m], 1.0)), axis=0)))
    return np.stack([np.interp(col, [g[0] for g in got], [g[1][i] for g in got]) for i in range(3)], axis=1)[None] if got else None


def _crest(land: np.ndarray, sky: np.ndarray, el: np.ndarray, line: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The pixels along a crest, which are part land and part sky, with each part in its own light: ``land`` and ``sky`` are the picture
    in the two (h x w x 3; rows ``el``, going down), ``line`` the crest of each column.  How much sky a pixel holds is read off the
    picture itself, between the land CREST_DEG under the line and the sky as far over it.  Also how far down (deg) from the line each
    column is sky after all: beside a cliff the line goes up a little too soon."""
    import cv2
    from scipy import ndimage as ndi
    h, w = land.shape[:2]
    x = np.arange(w, dtype=np.float32)[None]

    def at(v: np.ndarray, deg: float) -> np.ndarray:
        rows = np.interp(line + deg, el[::-1], np.arange(h - 1, -1, -1.0)).astype(np.float32)[None]
        return cv2.remap(v.astype(np.float32), x, rows, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lo, hi, top = at(land, -CREST_DEG), at(land, CREST_DEG), at(sky, CREST_DEG)
    way = hi - lo
    m = np.clip(((land - lo) * way).sum(axis=2) / np.maximum((way * way).sum(axis=2), 1.0), 0.0, 1.0)[..., None]
    near = np.abs(el[:, None] - line[None]) < CREST_DEG
    out = np.where(near[..., None], lo * (1.0 - m) + top * m, land)
    over = np.log(np.maximum(ndi.median_filter(hi, size=(1, 2 * int(0.5 * SKY_EVEN_DEG / abs(float(el[1] - el[0]))) + 1, 1), mode="nearest"), 1.0))
    step = np.log(np.maximum(land, 1.0)) - over                  # the sky's own, not that of one column: at a notch it is land there
    full = np.abs(np.median(np.log(np.maximum(lo, 1.0)) - over, axis=(0, 1)))
    under = el[:, None] < line[None]
    like = np.logical_and.accumulate(~under | (np.abs(step) < SKY_LIKE * full).all(axis=2), axis=0) & under
    return np.where(like[..., None], sky, out).astype(np.float32), like.sum(axis=0) * abs(float(el[1] - el[0]))


# ------------------------------------------------------------------------------------------- lending
def _read(names: Tuple[Path, Path, str]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    import cv2
    a, f = cv2.imread(str(names[0]), cv2.IMREAD_UNCHANGED), cv2.imread(str(names[1]), cv2.IMREAD_UNCHANGED)
    return (a[..., :3], f) if a is not None and f is not None and a.ndim == 3 and a.dtype == np.uint16 and a.shape[:2] == f.shape[:2] else None


def _at(line: np.ndarray, az: np.ndarray, n0: float = 0.5) -> np.ndarray:
    n = len(line)
    return np.interp(az, (np.arange(n) + n0) * 360.0 / n, line, period=360.0)


def lend(folder: PathLike, prefix: str, line: Dict[str, Any], find: Callable[[Path, str], Optional[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    """What another station of the same place has of the land whose crest no frame of this one saw.  ``line``: this station's as its own
    frames give it ({"el_deg", "witness" ("u": not seen), "azimuth0_deg"}); ``find``: the same for another station.  None where nothing
    was cut off, else {"el_deg" (the line with what was lent), "taken" (its columns that were), "patches" (for :func:`write`),
    "record" (one for each cut and station asked)}."""
    d = Path(folder)
    names = _names(d, prefix)
    mine = _read(names) if names else None
    el, cut = np.asarray(line["el_deg"], float), np.array([w == "u" for w in line["witness"]])
    if mine is None or not cut.any():
        return None
    out: Dict[str, Any] = {"el_deg": el.copy(), "taken": np.zeros(len(el), bool), "patches": [], "record": []}
    for q, p in others(d):
        if not (cut & ~out["taken"]).any():
            break
        theirs, other = _read(_names(q, p)), find(q, p)
        if theirs is None or other is None:
            continue
        for run in _runs(cut & ~out["taken"], int(round(JOIN_DEG * len(el) / 360.0))):
            rec = dict(_one(mine, line, theirs, other, run, out), **{"from": q.name})
            out["record"].append(rec)
            log.info("same place: %s az %.1f to %.1f - %s", d.name, rec["from_deg"], rec["to_deg"],
                     f"nothing lent by {q.name}: {rec['why']}" if rec.get("why") else f"{rec['deg2']} deg2 of land lent by {q.name}")
    return out


def _end_of_picture(seen: np.ndarray, from_row: np.ndarray) -> np.ndarray:
    """Per column the row under which the picture ends, going up from ``from_row``: the first row it has without a hole."""
    H, W = seen.shape
    hole = np.where(~seen & (np.arange(H)[:, None] <= from_row[None]), np.arange(H)[:, None] + 1, 0)
    return hole.max(axis=0)


def _one(own: Tuple[np.ndarray, np.ndarray], line: Dict[str, Any], theirs: Tuple[np.ndarray, np.ndarray], other: Dict[str, Any],
         run: np.ndarray, out: Dict[str, Any]) -> Dict[str, Any]:
    """One cut (``run``: its columns of the line): lent into ``out`` when the two pictures agree; the record either way."""
    import cv2
    from scipy import ndimage as ndi
    (A, fa), (B, fb) = own, theirs
    (H, W), (Hb, Wb) = fa.shape, fb.shape
    n, px = len(line["el_deg"]), W / 360.0
    step, turn = 360.0 / n, float(line.get("azimuth0_deg") or 0.0) - float(other.get("azimuth0_deg") or 0.0)
    top, topb = strip_rows(W // 2)[0], strip_rows(Wb // 2)[0]
    first, wide = float(run[0]) * step, len(run) * step
    az0 = float(line.get("azimuth0_deg") or 0.0)
    rec: Dict[str, Any] = {"from_deg": round((az0 + first) % 360.0, 1), "to_deg": round((az0 + first + wide) % 360.0, 1)}
    m_el, t_el = np.asarray(line["el_deg"], float), np.asarray(other["el_deg"], float)
    t_own = np.array([w not in "us" for w in other["witness"]], float)            # by its own frames, not lent itself

    # the box: the cut and the land around it, in the strip's own pixels; x in degrees from this strip's column 0
    c0 = int(np.floor((first - BESIDE_DEG - AROUND_DEG[0]) * px))
    c1 = min(int(np.ceil((first + wide + BESIDE_DEG + AROUND_DEG[0]) * px)), c0 + W)
    x = (np.arange(c0, c1) + 0.5) / px
    mine, its, good = _at(m_el, x), _at(t_el, x + turn), _at(t_own, x + turn) > 0.999
    in_run = np.zeros(n, bool)
    in_run[run] = True
    cut = in_run[(x % 360.0 / step).astype(int) % n] & good
    if not (cut & (its > mine + LEAST_DEG)).any():
        return dict(rec, why="its skyline is no higher there, or not seen either")
    row = lambda e: (90.0 - e) / 180.0 * (W // 2) - top                                                      # noqa: E731
    r0 = int(np.clip(np.floor(row(max(its[cut].max(), mine[cut].max()) + 0.6)), 0, H - 8))
    r1 = int(np.clip(np.ceil(row(mine[cut].min() - AROUND_DEG[1] - TRY_DEG)), r0 + 8, H))
    cols = np.arange(c0, c1) % W
    a, sa = A[r0:r1, cols].astype(np.float32), fa[r0:r1, cols] > 0
    el = 90.0 - (top + np.arange(r0, r1) + 0.5) * 180.0 / (W // 2)
    E = el[:, None]
    end = 90.0 - (top + r0 + _end_of_picture(sa, np.clip(row(np.minimum(mine, its) - 0.3).astype(int) - r0, 0, r1 - r0 - 1))) * 180.0 / (W // 2)

    # the other's picture on the same pixels
    pad = 4 + int(np.ceil(TRY_DEG * Wb / 360.0))
    xb, yb = (x + turn) / 360.0 * Wb - 0.5, (90.0 - el) / 180.0 * (Wb // 2) - topb - 0.5
    bx, by = np.arange(int(np.floor(xb[0])) - pad, int(np.ceil(xb[-1])) + pad + 1), np.arange(max(0, int(np.floor(yb[0])) - pad), min(Hb, int(np.ceil(yb[-1])) + pad + 1))
    seen = (fb[np.ix_(by, bx % Wb)] > 0).astype(np.float32)
    box = B[np.ix_(by, bx % Wb)].astype(np.float32) * seen[..., None]
    if Wb > W:                                                   # it has more pixels: each of ours holds the mean of several
        s = 0.35 * Wb / W
        box = _blur(box, s) / np.maximum(_blur(seen, s), 1e-3)[..., None]

    def read(dx: float, dy: float) -> Tuple[np.ndarray, np.ndarray]:
        mx = np.repeat((xb - bx[0] + dx * Wb / 360.0).astype(np.float32)[None], len(yb), 0)
        my = np.repeat((yb - by[0] + dy * Wb / 360.0).astype(np.float32)[:, None], len(xb), 1)
        return (cv2.remap(box, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                cv2.remap(seen, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) > 0.99)

    def light(v: np.ndarray) -> np.ndarray:
        return np.log(np.maximum(v.mean(axis=2), 1.0)).astype(np.float32)
    b, sb = read(0.0, 0.0)
    land_a, land_b = sa & (E < np.minimum(mine, end)[None] - 0.05), sb & (E < its[None] - 0.05)
    alike, dx, dy = laid_over(light(a), light(b), land_a & land_b, land_b, px)
    rec.update(alike=round(float(alike), 2), shift_deg=[round(float(dx), 3), round(float(dy), 3)])
    if alike < ALIKE or np.hypot(dx, dy) > SHIFT_DEG:
        return dict(rec, why="the two pictures do not agree on the land both saw")
    b, sb = read(dx, dy)
    its = _at(t_el, x + turn + dx) + dy                          # (rows run down: what is read dy lower stands dy higher here)
    land_b = sb & (E < its[None] - 0.05)
    both = land_a & land_b
    b, rec["softened_px"] = _softened(a, b, both, px)
    up = lambda v: (E > v[None] + 0.15) & (E < v[None] + 0.6)                                                # noqa: E731
    sky = sa & sb & up(mine) & up(its) & ~cut[None]              # its sky in this station's light: where both have some beside the cut
    K, was = _sky_light(a, b, sky, cut), b
    b, match = matched(a, b, both, px)
    rec.update(match)
    b, down = _crest(b, b if K is None else was * np.exp(K), el, its)
    k_of, line_of = (x % 360.0 / step).astype(int) % n, _at(t_el, (np.arange(n) + 0.5) * step + turn + dx) + dy
    here = np.unique(k_of)
    line_of[here] -= ndi.median(down, labels=k_of, index=here)
    its = _at(line_of, x)
    if max(abs(v) for v in rec["log_bgr"]) > MOST_LOG:
        return dict(rec, why="the two pictures are too different in brightness")

    # the columns: the cut, and beside it as long as the picture has hardly any sky over that line
    take, near = cut.copy(), good & (end < its + SKY_DEG)
    for i in np.flatnonzero(cut)[[0, -1]]:
        for k in range(1, int(BESIDE_DEG * px) + 1):
            j = i - k if i == np.flatnonzero(cut)[0] else i + k
            if not 0 <= j < len(x) or not near[j]:
                break
            take[j] = True
    low = np.where(cut, np.minimum(end, its), np.minimum(end, its) - 0.5 * FADE_DEG)
    want = take[None] & (E > low[None]) & (E < its[None] + 0.02)
    if (want & sb).sum() < MIN_SEEN * want.sum():
        return dict(rec, why="it did not see all of that land either")
    # how much of the lent picture each pixel takes: all of it in the cut, fading out over the station's own land around it
    far = cv2.distanceTransform((~want).astype(np.uint8), cv2.DIST_L2, 5) / max(1.0, FADE_DEG * px)
    t = np.clip(1.0 - far, 0.0, 1.0)
    share = np.where(want, 1.0, t * t * (3.0 - 2.0 * t)) * (sb & (E < np.where(take, its, np.minimum(mine, its))[None] + 0.02))
    share = np.where(sa, share, share > 0.0).astype(np.float32)  # where no own frame looked there is nothing to mix it with
    mix = np.where(sa[..., None], a * (1.0 - share[..., None]) + b * share[..., None], b)
    out["patches"].append({"row0": r0, "col0": int(c0 % W), "bgr16": np.where(share[..., None] > 0, np.clip(np.rint(mix), 1, 65535), 0).astype(np.uint16),
                           "share": np.rint(share * 255.0).astype(np.uint8)})
    # the line there is the other's
    k = np.unique(k_of[take])
    out["el_deg"][k] = line_of[k]
    out["taken"][k] = True
    return dict(rec, deg2=round(float((want & ~sa).sum()) / px ** 2, 1), up_to_deg=round(float((its - end)[cut].max()), 2))


# ------------------------------------------------------------------------------------------- what is kept
def lent_file(folder: PathLike, prefix: str) -> Path:
    return Path(folder) / f"{prefix + '_' if prefix else ''}{LENT_FILE}"


def write(folder: PathLike, prefix: str, patches: Sequence[Dict[str, Any]], record: Sequence[Dict[str, Any]]) -> Optional[Path]:
    """The lent land beside the strip it belongs to; without any, the file goes."""
    f = lent_file(folder, prefix)
    if not patches:
        f.unlink(missing_ok=True)
        return None
    strip = _names(Path(folder), prefix)[0]
    arrays: Dict[str, Any] = {}
    for i, q in enumerate(patches):
        arrays.update({f"bgr16_{i}": q["bgr16"], f"share_{i}": q["share"], f"at_{i}": np.array([q["row0"], q["col0"]])})
    np.savez_compressed(f, n=len(patches), strip=f"{strip.name}:{strip.stat().st_size}:{int(strip.stat().st_mtime)}", record=json.dumps(list(record)), **arrays)
    return f


def lent(folder: PathLike, prefix: Optional[str] = None) -> List[Dict[str, Any]]:
    """The patches of a station's file (:func:`write`), [] without one or when its strip is another now."""
    names = _names(Path(folder), prefix)
    if names is None:
        return []
    f = lent_file(folder, names[2])
    if not f.is_file():
        return []
    try:
        with np.load(f, allow_pickle=False) as z:
            if str(z["strip"]) != f"{names[0].name}:{names[0].stat().st_size}:{int(names[0].stat().st_mtime)}":
                return []
            return [{"bgr16": z[f"bgr16_{i}"], "share": z[f"share_{i}"], "row0": int(z[f"at_{i}"][0]), "col0": int(z[f"at_{i}"][1])} for i in range(int(z["n"]))]
    except (OSError, ValueError, KeyError) as e:
        log.warning("same place: the lent land of %s was not read (%s)", Path(folder).name, e)
        return []


def with_lent(strip: np.ndarray, patches: Sequence[Dict[str, Any]]) -> np.ndarray:
    """The strip of a station's frames (h x w x 3) with the lent land in it: a copy."""
    if not len(patches):
        return strip
    out = strip.copy()
    for q in patches:
        k, rows, cols = _where(q, out.shape[1])
        out[rows[k[0]], cols[k[1]]] = q["bgr16"][k]
    return out


def mark(shape: Tuple[int, int], patches: Sequence[Dict[str, Any]], least: float = 0.02) -> np.ndarray:
    """A mask of the strip's ``shape``: where at least this share of a pixel was lent."""
    out = np.zeros(shape, bool)
    for q in patches:
        k, rows, cols = _where(q, shape[1], least)
        out[rows[k[0]], cols[k[1]]] = True
    return out


def _where(q: Dict[str, Any], width: int, least: float = 0.0) -> Tuple[Tuple[np.ndarray, np.ndarray], np.ndarray, np.ndarray]:
    k = np.nonzero(q["share"] > 255.0 * least)
    return k, q["row0"] + np.arange(q["share"].shape[0]), (q["col0"] + np.arange(q["share"].shape[1])) % width
