"""Label quality of a mask training set: defects of the LABEL, kept apart from frames that are only hard (1.1.0).

Christian, 1 Dec 2026, 15:58: "I do want sharper masks. how can we clean the training set of soft edges?"; 16:03: "as a
part of the training prep, score the images and leave out the 10% most problematic ones for stair steps and other known
issues as opposed to them just being hard images."

Each frame is scored from its image and its mask alone (no model):

* ``stair_frac`` - the share of the label's outline in long straight horizontal or vertical runs that no image edge
  supports (frame 075, ZR0_1882 ZCAM04391: a blocky stair-step mask across the terrain).  A straight deck edge that
  the image shows is supported and does not count.
* ``offset_px`` - the median distance from the outline to the image's strongest step along the label's normal
  (within ``FAR_PX``), over the outline points where that step stands out of the noise: a soft or shifted label.
* ``misplaced_frac`` - the share of those points whose step is more than ``NEAR_PX`` away: a label drawn off the
  edge it means.
* ``speckle_per_mpx`` - islands and holes smaller than ``SPECKLE_FRAC`` of the frame, per megapixel of frame.
* ``size_mismatch`` - mask and image of different sizes (a mask exported for another product): always a defect.

And, kept apart, how HARD the frame is (never a reason to leave it out): ``contrast`` (luminance spread near the
outline), ``edge_density`` (the share of the outline with a clear image step), ``dark_frac``, ``unsupported_frac``
(outline with no clear step within ``FAR_PX``: low-contrast boundaries, haze, shadow - hard, not wrong).

``defect`` is the mean percentile rank of the four defect scores (``size_mismatch`` puts a frame at the top); the
worst ``share`` (default 10 %) by ``defect`` make the exclude list.  The report gives the rank correlation between
``defect`` and the hardness scores: near zero means the list holds bad labels, not hard images.

    python -m rpp_studies.mask_training.label_quality D:\\masks\\masks_training_set_v8 --out OUT [--share 0.10]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

QUALITY_VERSION = 1
NEAR_PX = 3.0            # an outline pixel this close to an image edge is "on" it (at the scoring scale)
FAR_PX = 12.0            # ... an image edge within this distance but not within NEAR_PX: the label is off it
STAIR_MIN_FRAC = 0.012   # a straight axis-aligned outline run at least this share of the long side is a stair candidate
SPECKLE_FRAC = 1e-4      # islands / holes smaller than this share of the frame
SCORE_LONG_SIDE = 1648   # frames are scored at this long side (the network's scale)
DEFECT_KEYS = ("stair_frac", "offset_px", "misplaced_frac", "speckle_per_mpx")
HARD_KEYS = ("contrast", "edge_density", "dark_frac", "unsupported_frac")


def _gray(img: np.ndarray) -> np.ndarray:
    import cv2
    if img.ndim == 2:
        return img.astype(np.float32)
    if img.shape[2] == 4:
        img = img[..., :3]
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def score_pair(image: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
    """The scores of one frame (``image`` as read by OpenCV, ``mask`` 0 / 255).  Unjudged scores are NaN."""
    import cv2
    out: Dict[str, Any] = {"size_mismatch": int(image.shape[:2] != mask.shape[:2])}
    if out["size_mismatch"]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    g = _gray(image)
    valid = g > 0                                            # zero = padding / no data (the regenerated images)
    s = SCORE_LONG_SIDE / max(g.shape)
    if s < 1.0:
        size = (max(1, int(round(g.shape[1] * s))), max(1, int(round(g.shape[0] * s))))
        g = cv2.resize(g, size, interpolation=cv2.INTER_AREA)
        valid = cv2.resize(valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    m = (mask > 127).astype(np.uint8)
    h, w = m.shape
    # the outline: label pixels with a neighbour of the other class, inside valid image and off the frame border
    er = cv2.erode(m, np.ones((3, 3), np.uint8))
    di = cv2.dilate(m, np.ones((3, 3), np.uint8))
    edge_lab = (di != er)
    inner = np.zeros_like(edge_lab)
    inner[2:-2, 2:-2] = True
    vv = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    outline = edge_lab & inner & vv
    n = int(outline.sum())
    out["outline_px"] = n
    band = cv2.dilate(outline.astype(np.uint8), np.ones((int(2 * FAR_PX + 1),) * 2, np.uint8)) > 0
    lum = g[band & vv] if (band & vv).any() else g[vv]
    out["contrast"] = float(np.std(lum)) if lum.size else float("nan")
    out["dark_frac"] = float((g[vv] < 0.1 * 255).mean()) if vv.any() else float("nan")
    # speckle: islands and holes of either class smaller than SPECKLE_FRAC of the frame
    small = SPECKLE_FRAC * h * w
    nsp = 0
    for cls in (m, 1 - m):
        k, lab, st, _ = cv2.connectedComponentsWithStats(cls, connectivity=8)
        nsp += int(((st[1:, cv2.CC_STAT_AREA] < small)).sum()) if k > 1 else 0
    out["speckle_per_mpx"] = nsp / max(1e-6, (h * w / s / s) / 1e6)
    if n < 50:                                                # no outline to judge
        out.update(offset_px=float("nan"), misplaced_frac=float("nan"), unsupported_frac=float("nan"),
                   stair_frac=float("nan"), edge_density=float("nan"))
        return out
    # the image across the outline: at each outline point, the profile along the label's normal (+-FAR_PX); the
    # image's step is where the profile changes most.  "Nearest edge" would not do: textured terrain has edges
    # everywhere.  A step that does not stand out of the noise leaves the point unsupported (hard, not wrong)
    gb = cv2.GaussianBlur(g, (0, 0), 1.5)
    noise = 1.4826 * float(np.median(np.abs((g - cv2.GaussianBlur(g, (0, 0), 2.0))[vv]))) if vv.any() else 1.0
    ms = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.0)
    nx, ny = cv2.Sobel(ms, cv2.CV_32F, 1, 0), cv2.Sobel(ms, cv2.CV_32F, 0, 1)
    cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    pts = np.vstack([c[:, 0, :] for c in cs]) if cs else np.zeros((0, 2), int)
    keep = outline[np.clip(pts[:, 1], 0, h - 1), np.clip(pts[:, 0], 0, w - 1)] if len(pts) else np.zeros(0, bool)
    pts = pts[keep][::2]
    off, sup = _profile_offsets(gb, nx, ny, pts, noise)
    out["edge_density"] = float(sup.mean()) if len(sup) else float("nan")          # supported share (hard: low)
    out["unsupported_frac"] = float(1.0 - sup.mean()) if len(sup) else float("nan")
    out["offset_px"] = float(np.median(off[sup])) if sup.any() else float("nan")
    out["misplaced_frac"] = float((off[sup] > NEAR_PX).mean()) if sup.any() else float("nan")
    # stair steps: long horizontal / vertical runs of the outline polygon that are off the image's step
    cs2, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    lmin = max(6.0, STAIR_MIN_FRAC * max(h, w))
    total = stair = 0.0
    for c in cs2:
        p = c[:, 0, :].astype(np.int32)
        if len(p) < 2:
            continue
        q = np.roll(p, -1, axis=0)
        for (x0, y0), (x1, y1) in zip(p, q):
            L = float(np.hypot(x1 - x0, y1 - y0))
            k = max(2, int(L) + 1)
            seg = np.stack([np.linspace(x0, x1, k), np.linspace(y0, y1, k)], 1).round().astype(int)
            seg[:, 0] = np.clip(seg[:, 0], 0, w - 1)
            seg[:, 1] = np.clip(seg[:, 1], 0, h - 1)
            inside = outline[seg[:, 1], seg[:, 0]]
            if not inside.mean() > 0.5:
                continue                                        # along the frame border or the padding: not a label edge
            total += L
            if (x0 == x1 or y0 == y1) and L >= lmin:
                o, su = _profile_offsets(gb, nx, ny, seg[inside][::2], noise)
                if su.mean() >= 0.35 and np.median(o[su]) > NEAR_PX:      # the image's step is seen, and the run is off it
                    stair += L
    out["stair_frac"] = stair / total if total > 0 else float("nan")
    return out


def _profile_offsets(gb: np.ndarray, nx: np.ndarray, ny: np.ndarray, pts: np.ndarray, noise: float):
    """For outline points ``pts`` (x, y): the distance (px) from the point to the image's strongest step along the
    label's normal within +-FAR_PX, and whether that step stands out of the noise."""
    import cv2
    if len(pts) == 0:
        return np.zeros(0), np.zeros(0, bool)
    x, y = pts[:, 0].astype(np.float32), pts[:, 1].astype(np.float32)
    vx, vy = nx[pts[:, 1], pts[:, 0]], ny[pts[:, 1], pts[:, 0]]
    nn = np.hypot(vx, vy) + 1e-6
    vx, vy = vx / nn, vy / nn
    t = np.arange(-FAR_PX, FAR_PX + 1, 1.0, dtype=np.float32)
    X = (x[:, None] + t[None] * vx[:, None]).astype(np.float32)
    Y = (y[:, None] + t[None] * vy[:, None]).astype(np.float32)
    prof = cv2.remap(gb, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    step = np.abs(prof[:, 4:] - prof[:, :-4])                  # the change over 4 px, centred between the two samples
    tc = (t[4:] + t[:-4]) / 2.0
    j = np.argmax(step, axis=1)
    off = np.abs(tc[j])
    sup = step[np.arange(len(j)), j] > max(6.0, 4.0 * noise)
    return off, sup


def _pct_rank(v: np.ndarray) -> np.ndarray:
    """Percentile rank 0-1 (NaN stays NaN; ties share the mean rank)."""
    out = np.full(v.shape, np.nan)
    ok = np.isfinite(v)
    if ok.sum() == 0:
        return out
    from scipy.stats import rankdata
    out[ok] = (rankdata(v[ok]) - 0.5) / ok.sum()
    return out


def rank(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``defect`` = the mean percentile rank of DEFECT_KEYS over the scores a frame has; a size mismatch is 1.0."""
    P = np.vstack([_pct_rank(np.array([float(r.get(k, np.nan)) for r in rows])) for k in DEFECT_KEYS]).T
    for r, p in zip(rows, P):
        r["defect"] = 1.0 if r.get("size_mismatch") else (float(np.nanmean(p)) if np.isfinite(p).any() else float("nan"))
    return rows


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    from scipy.stats import spearmanr
    x, y = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[ok], y[ok]).correlation) if ok.sum() > 5 else float("nan")


def score_set(data: Path, out: Path, share: float = 0.10, workers: int = 8, limit: Optional[int] = None,
              log=print) -> Dict[str, Any]:
    """Score every ``masks/<name>`` with its ``images/<name>``; write ``label_quality.csv``, ``exclude.txt`` (the
    worst ``share`` by defect) and ``label_quality.json`` (the summary).  Returns the summary."""
    import cv2
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    masks = sorted((data / "masks").glob("*.png"))[: limit or None]
    t0 = time.time()

    def one(mf: Path) -> Dict[str, Any]:
        r: Dict[str, Any] = {"name": mf.name}
        imf = data / "images" / mf.name
        try:
            im = cv2.imread(str(imf), cv2.IMREAD_UNCHANGED)
            mk = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
            if im is None or mk is None:
                r["error"] = "unreadable" if imf.is_file() else "no image"
                return r
            r.update(score_pair(im, mk))
        except Exception as e:                                   # noqa: BLE001 - one frame does not stop the set
            r["error"] = f"{type(e).__name__}: {e}"
        return r

    rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for i, r in enumerate(ex.map(one, masks), 1):
            rows.append(r)
            if i % 250 == 0:
                log(f"label quality: {i} / {len(masks)} ({(time.time() - t0) / i:.2f} s a frame)")
    rank(rows)
    good = [r for r in rows if np.isfinite(r.get("defect", np.nan))]
    good.sort(key=lambda r: -r["defect"])
    n_ex = int(round(share * len(good)))
    excl = good[:n_ex]
    for r in rows:
        r["excluded"] = int(r in excl)
    keys = ["name", "defect", "excluded"] + list(DEFECT_KEYS) + ["size_mismatch"] + list(HARD_KEYS) + ["outline_px", "error"]
    with open(out / "label_quality.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        for r in sorted(rows, key=lambda r: -(r.get("defect") if np.isfinite(r.get("defect", np.nan)) else -1)):
            wr.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    (out / "exclude.txt").write_text(
        f"# label_quality v{QUALITY_VERSION}: the worst {share:.0%} by label defect ({len(excl)} of {len(good)} scored)\n"
        + "\n".join(r["name"] for r in excl) + "\n", encoding="utf-8")
    d = [r["defect"] for r in good]
    summary = {"version": QUALITY_VERSION, "data": str(data), "frames": len(rows), "scored": len(good),
               "errors": sum(1 for r in rows if r.get("error")), "share": share, "excluded": len(excl),
               "defect_cut": excl[-1]["defect"] if excl else None, "seconds": round(time.time() - t0, 1),
               "size_mismatch": sum(int(r.get("size_mismatch") or 0) for r in rows),
               "defect_vs_hardness_spearman": {k: round(spearman(d, [r.get(k, np.nan) for r in good]), 3) for k in HARD_KEYS},
               "excluded_median": {k: float(np.nanmedian([r.get(k, np.nan) for r in excl])) if excl else None
                                   for k in DEFECT_KEYS + HARD_KEYS},
               "kept_median": {k: float(np.nanmedian([r.get(k, np.nan) for r in good[n_ex:]])) if good[n_ex:] else None
                               for k in DEFECT_KEYS + HARD_KEYS}}
    (out / "label_quality.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    try:
        contact_sheet(data, excl[:24], out / "label_quality_worst.png")
    except Exception as e:                                       # noqa: BLE001
        log(f"label quality: no contact sheet ({type(e).__name__}: {e})")
    log(f"label quality: {len(good)} frames scored, {len(excl)} left out (defect >= {summary['defect_cut']}); "
        f"rank correlation with hardness {summary['defect_vs_hardness_spearman']}")
    return summary


def contact_sheet(data: Path, rows: Sequence[Dict[str, Any]], path: Path, tile: int = 480) -> None:
    """The worst frames: the image with its label outline in red, and the frame's scores."""
    import cv2
    tiles = []
    for r in rows:
        im = cv2.imread(str(Path(data) / "images" / r["name"]), cv2.IMREAD_COLOR)
        mk = cv2.imread(str(Path(data) / "masks" / r["name"]), cv2.IMREAD_GRAYSCALE)
        if im is None or mk is None:
            continue
        s = tile / max(im.shape[:2])
        im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        mk = cv2.resize(mk, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        e = cv2.morphologyEx((mk > 127).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        im[e] = (0, 0, 255)
        c = np.zeros((tile, tile, 3), np.uint8)
        c[: im.shape[0], : im.shape[1]] = im
        txt = f"{r['name'][:34]}  defect {r['defect']:.2f}"
        txt2 = f"stair {r.get('stair_frac', np.nan):.2f} off {r.get('offset_px', np.nan):.1f} mis {r.get('misplaced_frac', np.nan):.2f}"
        for k, t in enumerate((txt, txt2)):
            cv2.putText(c, t, (4, 16 + 16 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(c)
    if not tiles:
        return
    cols = 6
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows_img = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows_img))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rpp_studies.mask_training.label_quality", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--share", type=float, default=0.10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    score_set(Path(a.data), Path(a.out), a.share, a.workers, a.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
