"""Measured checks on a station's own images (1.1.3; moved from rpi's measured findings into RPP, 11 Dec 2026).

Christian, 11 Dec 2026: "Move the model check to rover_photogrammetry.ibr functions" - the defects rpi's vision model missed are found by
measurement here, when the station is made, and written into its model check.  Each check returns a record with
``flags`` (a defect a person should see) and ``warnings`` (worth a look); :func:`check_folder` runs them all.

* :func:`sky_blobs` - patches hanging in the sky: blobs darker than a smooth fit of the sky around them, with no
  surface behind them and clear sky between them and the land below (far ridges rise from the land: left alone).  Sol0052 (11 Dec): a terrain-colored
  patch about 40 deg east of north, a few deg above the horizon, kept by the sky step as "land seen against the
  sky" with no geometry behind it.
* :func:`saturation` - the share of the 16-bit panorama at the ceiling, in the sky, near the horizon and on the
  ground (from rpi's saturation.py).

Every check reads only products already on disk; a missing product gives ``{"skipped": reason}``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

PathLike = Union[str, Path]

CHECKS_VERSION = 2              # 2 (1.1.4.dev4): sky_white
WIDTH = 4096                    # the checks run at this panorama width (8192 products are halved)
SKY_ERODE_DEG = 0.4             # sky pixels this close to a surface are left out (the skyline's own edge)
SKY_FIT_SIGMA_DEG = 2.0         # the smooth sky: a normalized Gaussian of the sky's own pixels
SKY_DEV_LOG = 0.06              # a pixel this far off the smooth sky (log, mean over the channels: ~6 %) is "off"
SKY_BLOB_MIN_DEG2 = 0.02        # blobs smaller than this are noise (a star of compression, a single bad pixel run)
SKY_BLOB_FLAG_DEG2 = 0.5        # a darker blob this large is a flag (Sol0052's patch: several deg2)
SKY_BLOB_WARN_DEG2 = 0.1
SAT_CEIL = 65535
SAT_FLAG = 0.002                # 0.2 % of the ground at the ceiling is a flag; the sky's own clipping is a warning
SAT_SKY_WARN = 0.01


def _read(p: Path, flags=None):
    import cv2
    return cv2.imread(str(p), cv2.IMREAD_UNCHANGED if flags is None else flags)


def _panorama_and_sky(folder: Path, prefix: str):
    """(left-eye panorama BGR float32 0-1 at WIDTH, sky mask, deg per px) or a reason string."""
    import cv2
    p = f"{prefix}_" if prefix else ""
    eye = folder / f"{p}ods_left.png"
    dep = folder / f"{p}ods_centre_depth.npz"
    if not eye.is_file():
        return "no left-eye panorama (ods_left.png)"
    if not dep.is_file():
        return "no center depth (ods_centre_depth.npz)"
    img = _read(eye)
    if img is None:
        return f"{eye.name} unreadable"
    with np.load(dep) as z:
        rng = z["range"]
    sky = ~np.isfinite(rng)
    h, w = img.shape[:2]
    if sky.shape != (h, w):
        sky = cv2.resize(sky.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    if w > WIDTH:
        f = WIDTH / w
        img = cv2.resize(img, (WIDTH, int(round(h * f))), interpolation=cv2.INTER_AREA)
        sky = cv2.resize(sky.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    painted = None
    sc = folder / f"{p}ods_sky_clean.npz"
    if sc.is_file():
        try:
            with np.load(sc) as z:
                a8 = z["alpha"]
            painted = cv2.resize(a8, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR) > 230
        except (OSError, KeyError, ValueError):
            painted = None
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    return img[..., :3].astype(np.float32) / scale, sky, 360.0 / img.shape[1], painted


FLOAT_CLEAR_DEG = 2.0           # a floating patch: at least this much clear sky between it and the land below ...
FLOAT_SKY_SHARE = 0.8           # ... sky-colored in this share of the span (a far hill's lower slope is not)


def _smooth_sky(L: np.ndarray, m: np.ndarray, sig: float) -> Tuple[np.ndarray, np.ndarray]:
    """Per-channel normalized Gaussian of ``L`` over the mask ``m`` (wrapped in azimuth) -> (smooth, weight)."""
    import cv2
    pad = int(3 * sig)
    wrap = lambda a: np.concatenate([a[:, -pad:], a, a[:, :pad]], axis=1)          # noqa: E731
    den = cv2.GaussianBlur(wrap(m), (0, 0), sig)[:, pad:-pad]
    sm = np.stack([cv2.GaussianBlur(wrap(L[..., c] * m), (0, 0), sig)[:, pad:-pad] for c in range(L.shape[-1])], -1)
    return sm / np.maximum(den, 1e-6)[..., None], den


def sky_blobs(img: np.ndarray, sky: np.ndarray, deg_per_px: float, azimuth0_deg: float = 0.0,
              painted: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Patches hanging in the sky.  ``img`` float BGR 0-1 on the equirectangular grid (row 0 = zenith), ``sky`` bool
    (no surface behind the pixel).

    A pixel is "darker" when its color (log, mean over the channels) is :data:`SKY_DEV_LOG` under a smooth fit of the
    sky around it, and "sky-colored" when every channel is within that of the fit.  Darker blobs that join a surface
    are land (far ridges the sky step kept).  The rest: a blob with at least :data:`FLOAT_CLEAR_DEG` of mostly
    sky-colored pixels between it and the land below (median over its columns) hangs in the sky - the defect; a far
    hill whose lower slope is hazy but not sky-colored does not.  Sol0052 (11 Dec 2026): the patch at az ~50 deg has
    4.9 deg of clear sky under it, all sky-colored; the hazy hill at ~306 deg 0.8 deg, 57 %."""
    import cv2
    er = max(1, int(round(SKY_ERODE_DEG / deg_per_px)))
    core = cv2.erode(sky.astype(np.uint8), np.ones((2 * er + 1, 2 * er + 1), np.uint8)).astype(bool)
    rec: Dict[str, Any] = {"sky_share": round(float(sky.mean()), 4)}
    if core.sum() < 1000:
        rec["skipped"] = "too little sky"
        return rec
    L = np.log(np.clip(img, 1.0 / 1024, None))
    sig = SKY_FIT_SIGMA_DEG / deg_per_px
    # the reference sky: the sky step's painted sky (its smooth sky; far land beyond the mesh also has no surface, so
    # "no surface" alone is not the sky) - where there is no record, every pixel without a surface
    ref = core & painted if painted is not None and (core & painted).sum() > 1000 else core
    rec["reference"] = "painted sky" if ref is not core else "no surface"
    sm, _ = _smooth_sky(L, ref.astype(np.float32), sig * (3.0 if ref is not core else 1.0))
    d = L - sm
    keep = ref & (np.abs(d).max(-1) < SKY_DEV_LOG)                # a patch shifts its own fit: once more without it
    sm2, den2 = _smooth_sky(L, keep.astype(np.float32), sig * (3.0 if ref is not core else 1.0))
    sm = np.where((den2 > 1e-3)[..., None], sm2, sm)
    d = np.where(core[..., None], L - sm, 0.0)
    dev = d.mean(-1)
    skylike = core & (np.abs(d).max(-1) < SKY_DEV_LOG)
    dark = core & (dev < -SKY_DEV_LOG)
    n, lab, st, cen = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    surf = ~sky
    reach = er + 3
    land = surf.copy()
    area = {}
    for i in range(1, n):
        y0, x0, h, w = st[i, 1], st[i, 0], st[i, 3], st[i, 2]
        ys = np.arange(y0, y0 + h)
        rows_ = (lab[y0:y0 + h, x0:x0 + w] == i)
        el = 90.0 - (ys + 0.5) * deg_per_px
        area[i] = float((rows_.sum(1) * np.cos(np.radians(el))).sum()) * deg_per_px ** 2
        if area[i] < SKY_BLOB_MIN_DEG2:
            continue
        ya, yb, xa, xb = max(0, y0 - reach), min(lab.shape[0], y0 + h + reach), max(0, x0 - reach), min(lab.shape[1], x0 + w + reach)
        near = cv2.dilate((lab[ya:yb, xa:xb] == i).astype(np.uint8), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)).astype(bool)
        if (near & surf[ya:yb, xa:xb]).any():
            land |= lab == i
    skip = int(round(0.3 / deg_per_px))
    H = lab.shape[0]
    darker = []
    for i in range(1, n):
        if area[i] < SKY_BLOB_MIN_DEG2 or land[lab == i].any():
            continue
        ys, xs = np.nonzero(lab == i)
        cols = np.unique(xs)
        clear, share = [], []
        for x in cols[:: max(1, len(cols) // 40)]:
            yb = ys[xs == x].max()
            below = np.nonzero(land[yb + 1:, x])[0]
            top = yb + 1 + (int(below[0]) if len(below) else H - yb - 1)
            span = skylike[yb + 1 + skip:top, x]
            clear.append((top - yb) * deg_per_px)
            share.append(float(span.mean()) if len(span) else 0.0)
        r = {"area_deg2": round(area[i], 3), "azimuth_deg": round((float(cen[i, 0]) * deg_per_px + azimuth0_deg) % 360.0, 1),
             "elevation_deg": round(90.0 - float(cen[i, 1]) * deg_per_px, 1),
             "width_deg": round(st[i, 2] * deg_per_px, 2), "height_deg": round(st[i, 3] * deg_per_px, 2),
             "mean_dev_log": round(float(-dev[lab == i].mean()), 3),
             "clear_below_deg": round(float(np.median(clear)), 2), "sky_share_below": round(float(np.median(share)), 2)}
        r["floating"] = r["clear_below_deg"] >= FLOAT_CLEAR_DEG and r["sky_share_below"] >= FLOAT_SKY_SHARE
        darker.append(r)
    darker.sort(key=lambda r: (not r["floating"], -r["area_deg2"]))
    rec.update({"darker": darker[:12], "dev_log": SKY_DEV_LOG,
                "off_share": round(float((np.abs(dev) > SKY_DEV_LOG).sum() / max(1, core.sum())), 5)})
    flags, warns = [], []
    for r in darker:
        if not r["floating"]:
            continue
        where = f"az {r['azimuth_deg']:.0f} deg, el {r['elevation_deg']:.0f} deg, {r['clear_below_deg']:.1f} deg above the land"
        if r["area_deg2"] >= SKY_BLOB_FLAG_DEG2:
            flags.append(f"a darker patch of {r['area_deg2']:.1f} deg2 hangs in the sky at {where}")
        elif r["area_deg2"] >= SKY_BLOB_WARN_DEG2:
            warns.append(f"a darker patch of {r['area_deg2']:.2f} deg2 hangs in the sky at {where}")
    rec["flags"], rec["warnings"] = flags, warns
    return rec


def saturation(img16: np.ndarray, sky: Optional[np.ndarray], deg_per_px: float, ceil: int = SAT_CEIL) -> Dict[str, Any]:
    """Share of pixels with any channel at the 16-bit ceiling: in the sky, within 3 deg of the horizon, on the ground."""
    at = (np.asarray(img16)[..., :3] >= ceil).any(-1)
    h = at.shape[0]
    el = 90.0 - (np.arange(h) + 0.5) * deg_per_px
    band = np.abs(el) <= 3.0
    rec: Dict[str, Any] = {"all": round(float(at.mean()), 5)}
    zones = {"horizon": np.broadcast_to(band[:, None], at.shape)}
    if sky is not None:
        zones["sky"] = sky & ~zones["horizon"]
        zones["ground"] = ~sky & ~zones["horizon"]
    for k, z in zones.items():
        n = int(z.sum())
        rec[k] = round(float((at & z).sum()) / n, 5) if n else None
    flags, warns = [], []
    if (rec.get("ground") or 0) > SAT_FLAG:
        flags.append(f"{100 * rec['ground']:.2f} % of the ground is at the 16-bit ceiling")
    if (rec.get("sky") or 0) > SAT_SKY_WARN:
        warns.append(f"{100 * rec['sky']:.1f} % of the sky is at the 16-bit ceiling")
    rec["flags"], rec["warnings"] = flags, warns
    return rec


# 1.1.4.dev4 (Sol0369_Z34, 11 Dec 2026): a sky painted brighter than display white is clipped in every product even
# when the 16-bit panorama is not (the saturation check) - the sky model's fill over a thin band of imaged sky
# (rover_photogrammetry.ibr.sky.SKY_THIN_TOP_DEG) made a white dome over a third of the sky.  The 8-bit left eye's sky at or over
# SKY_WHITE_LEVEL in every channel, higher than 3 deg above the horizon.
SKY_WHITE_LEVEL = 0.97
SKY_WHITE_FLAG = 0.05           # 5 % of the sky white is a flag; 1 % a warning
SKY_WHITE_WARN = 0.01


def sky_white(img: np.ndarray, sky: np.ndarray, deg_per_px: float) -> Dict[str, Any]:
    """Share of the sky (over 3 deg of elevation) that is display white, and its share by 30 deg of azimuth."""
    h = img.shape[0]
    el = 90.0 - (np.arange(h) + 0.5) * deg_per_px
    zone = sky & (el > 3.0)[:, None]
    white = (img >= SKY_WHITE_LEVEL).all(axis=2) & zone
    n = int(zone.sum())
    rec: Dict[str, Any] = {"share": round(float(white.sum()) / n, 4) if n else None}
    if n:
        w = img.shape[1]
        rec["by_30deg_of_columns"] = [round(float(white[:, i * w // 12:(i + 1) * w // 12].sum()) /
                                            max(1, int(zone[:, i * w // 12:(i + 1) * w // 12].sum())), 3) for i in range(12)]
    flags, warns = [], []
    if (rec["share"] or 0) > SKY_WHITE_FLAG:
        flags.append(f"{100 * rec['share']:.0f} % of the sky is display white")
    elif (rec["share"] or 0) > SKY_WHITE_WARN:
        warns.append(f"{100 * rec['share']:.1f} % of the sky is display white")
    rec["flags"], rec["warnings"] = flags, warns
    return rec


def check_folder(folder: PathLike, prefix: str) -> Dict[str, Any]:
    """Every image check of a station folder.  -> {"version", "sky_blobs", "saturation", "flags", "warnings"}."""
    import cv2
    d = Path(folder)
    out: Dict[str, Any] = {"version": CHECKS_VERSION}
    az0 = 0.0
    try:
        az0 = float(json.loads((d / "ods.json").read_text(encoding="utf-8")).get("azimuth_of_column_0_deg") or 0.0)
    except (OSError, ValueError):
        pass
    got = _panorama_and_sky(d, prefix)
    flags: List[str] = []
    warns: List[str] = []
    if isinstance(got, str):
        out["sky_blobs"] = out["sky_white"] = {"skipped": got}
        sky, deg = None, None
    else:
        img, sky, deg, painted = got
        out["sky_blobs"] = sky_blobs(img, sky, deg, az0, painted)
        out["sky_white"] = sky_white(img, sky, deg)
    p = f"{prefix}_" if prefix else ""
    f16 = d / f"{p}360_3DTD_16.png"
    if f16.is_file():
        a = _read(f16)
        if a is not None and a.dtype == np.uint16:
            a = a[: a.shape[0] // 2]                       # the left eye (top half)
            if sky is not None and sky.shape != a.shape[:2]:
                sky16 = cv2.resize(sky.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
            else:
                sky16 = sky
            out["saturation"] = saturation(a, sky16, 360.0 / a.shape[1])
        else:
            out["saturation"] = {"skipped": f"{f16.name} is not 16-bit"}
    else:
        out["saturation"] = {"skipped": "no 16-bit panorama"}
    for k in ("sky_blobs", "sky_white", "saturation"):
        flags += (out[k] or {}).get("flags") or []
        warns += (out[k] or {}).get("warnings") or []
    out["flags"], out["warnings"] = flags, warns
    return out


def main(argv=None) -> int:
    """``python -m rover_photogrammetry.ibr.image_checks STATION_DIR [...]``: the checks of finished stations, one JSON line each (read
    only; exit 1 when any station has a flag)."""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m rover_photogrammetry.ibr.image_checks", description=main.__doc__)
    ap.add_argument("stations", nargs="+", help="station folders (the prefix is the folder's name)")
    a = ap.parse_args(argv)
    bad = False
    for s in a.stations:
        d = Path(s)
        r = check_folder(d, d.name)
        bad |= bool(r["flags"])
        print(json.dumps({"station": d.name, **r}))
    return 1 if bad else 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
