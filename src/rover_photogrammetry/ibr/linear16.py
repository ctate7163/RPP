"""
rover_photogrammetry.ibr.linear16 - the station's frames as 16-bit linear images for the panorama (0.96.1, Christian 10 Nov 2026:
"please implement a 16-bit process so that I can color correct it later ... I would like to have more control over
the color space").

A block holds 8-bit images (``images/``, from ``processed/images_png8``): the 16-bit linear product divided by 64 and
clipped at 255, i.e. at a quarter of the 16-bit range - the bright rover deck and the sky toward the sun are flat
white there although the camera measured them.  For the panorama the frames are made again from their PDS products
with the block's own processing settings (``processed/mppp_config_v*.json``), mask inference off, and kept as

    <project>/images16/<image>.png         uint16 RGB, linear:  radiance x white balance x brightness
                                           / zenith scale x ``scale_rad_to_int16`` (2.2e5); 0 = no data
    <project>/images16/<image>.sat.png     255 where the detector was saturated (a plateau at the top of a channel)
    <project>/images16/linear16.json       per frame: the factors above, the share saturated, the share the 8-bit
                                           image clips

The geometry is that of the block's 8-bit image (same padding and size), so poses, cameras and masks apply as they
are.  The PDS product is looked for under ``--pds`` / ``RPP_PDS`` / the archive the block's manifest names, in the
frame's sol folder.

Saturation: a RAD product has no flag for it and its level differs per frame (exposure, flat field), so it is found
as a plateau - a channel with many pixels within ``SAT_BAND`` of its maximum, piled up against the band below.  Such pixels are white in truth but
come out tinted after the white balance (the magenta band toward the sun); the panorama makes them neutral and
prefers another frame there.
"""
from __future__ import annotations

import copy
import json
import os
import logging
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from .. import env as rpp_env

log = logging.getLogger("rover_photogrammetry.ibr.linear16")
PathLike = Union[str, Path]

DIR = "images16"
RECORD = "linear16.json"
UNITS_PER_8BIT = 64.0            # 16-bit value / 64 = the 8-bit value (color.scale_int8_to_int16)
SAT_BAND = 0.015                 # a plateau: pixels within this fraction of the channel's maximum
SAT_MIN_SHARE = 2e-4             # ... at least this share of the frame (and SAT_MIN_PIXELS)
SAT_MIN_PIXELS = 200
SAT_PILE_UP = 3.0                # ... and this many times the pixels of the band just below (a pile-up, not a slope)


MAKE_GLOBAL_ENH = False         # 4 Dec 2026 (Christian: "the local enhance should be the only enhanced version"): no
#                                 <prefix>_enh_360_3DTD.jpg; the enhanced local view is made from the same levels

def saturation_mask(raw: np.ndarray, valid: Optional[np.ndarray] = None) -> np.ndarray:
    """Pixels on a plateau at the top of any channel of ``raw`` (H, W, C; the radiance before the white balance)."""
    raw = np.asarray(raw)
    if raw.ndim == 2:
        raw = raw[..., None]
    v = np.ones(raw.shape[:2], bool) if valid is None else np.asarray(valid, bool)
    out = np.zeros(raw.shape[:2], bool)
    n = int(v.sum())
    if not n:
        return out
    for c in range(raw.shape[2]):
        ch = raw[..., c]
        top = float(ch[v].max())
        if top <= 0:
            continue
        m = v & (ch >= (1.0 - SAT_BAND) * top)
        below = v & (ch >= (1.0 - 2.0 * SAT_BAND) * top) & ~m       # the band of the same width just under it
        if m.sum() >= max(SAT_MIN_PIXELS, SAT_MIN_SHARE * n) and m.sum() >= SAT_PILE_UP * max(1, below.sum()):
            out |= m
    return out


# 1.1.1 (Christian, 4 Dec 2026, the lavender patches on the rover deck: "It likely is saturated in either the original
# images or in the png 16-bit version.  Add a saturation restoration making that white, meaning restore the approximate
# clipping in the red and green"): it is the detector.  A white surface is strongest in the red before the white
# balance, so the red saturates first, then the green, the blue last; from there the red and green stand still while
# the blue still rises, and the white turns lavender, then purple (NRF_0052_0671564560: R / B 0.75, G / B 0.82 on the
# sunlit deck; NLF_0052_0671568487: down to 0.62, 0.60 at the brightest).  The level the red stops at follows the
# flat field (38,700 - 41,300 of 65,535 on most of that deck, to 55,000 in the corners), so neither the plateau test
# above (within 1.5 % of a channel's top: 7,613 pixels of that frame) nor the 16-bit top (36,683) finds them; 550,000
# pixels of it, 11 %, carried the tint.  Found here from the white-balanced 16-bit frame itself:
TINT_BLUE_OVER = (1.15, 1.05)    # clearly tinted: blue over red and over green by at least these factors (the sky's own
#                                  blue is 1.10 over its red on Sol0052)
TINT_BRIGHT = 0.5                # ... and red at least this share of the frame's brightest red (its 99.99th percentile):
#                                  the level the red saturates at is the 5th percentile of the red of those pixels
TINT_MIN_SHARE = 1e-3            # ... when they are at least this share of the frame (and TINT_MIN_PIXELS); 2e-4 and 300
TINT_MIN_PIXELS = 1000           #     before 4 Dec 2026, evening: FLF_0052_0671563995 is not saturated at all, and its
#                                  1,084 candidates (0.06 % of its rover pixels, the blue fringe where the rover mask's
#                                  edge runs into the sky) set a "level" at the sky's red and whitened 12,869 sky pixels.
#                                  Saturated frames hold 18 - 30 % (Sol0052's Navcam frames)
TINT_LEVEL = 0.90                # saturated: red at least this share of that level (0.93 before 4 Dec 2026, evening),
TINT_FINAL = (1.04, 0.85)        # ... blue over red by this factor, and green at least this share of the red
# 4 Dec 2026, evening (the remade Sol0052: a blue-violet strip on the deck behind the bracket by the mast's foot, RGB
# 174, 177, 252, and light blue speckles over the whitened deck): ONE level for the frame missed what saturated at a
# lower red.  The red stops at a level that follows the flat field, and in NRF_0052_0671568487 the saturated deck's
# red is 23,800 near the frame's center and 36,000 - 37,000 toward its edges (the deck's candidates by r^2 below);
# the frame's 5th percentile, 24,041, x 0.93 left the center's 22,100 out - the strip.  The level is now taken by
# the distance from the frame's center:
TINT_RADIAL = True               # the level by r^2 (r over half the frame's diagonal), from the candidates of each bin
TINT_RADIAL_EDGES = (0.0, 0.04, 0.09, 0.16, 0.25, 0.36, 0.49, 0.64, 0.81, 1.01)
TINT_RADIAL_MIN = 200            # ... a bin with fewer candidates has none of its own (interpolated from its neighbors);
#                                  the levels never fall outward (the flat field's correction grows toward the edges)
TINT_SPECKLE = True              # the plateau's noise: a bluish pixel among the found ones (closed over 2 pixels) joins
TINT_SPECKLE_FLOOR = (0.75, 1.02)  # ... with its red at least this share of the level and blue over red by this
TINT_CORE_CANDIDATES = True      # the clearly tinted bright pixels themselves (the candidates) are saturated too: where
#                                  the flat field is not round, the level by r^2 stands over part of the plateau
#                                  (NRF_0052_0671564560: 8,772 visibly blue pixels more than 8 px from the found ones)
TINT_FRINGE_PX = 3               # a saturated white blurred into a dark neighbor keeps the white's blue excess, so the
TINT_FRINGE_BLUE = (1.12, 1.04)  # ... rims of the black targets and holes are blue: a pixel this near the found ones,
#                                  blue over red and green by these, is white at its brightest channel too (right for a
#                                  gray or black neighbor: blend x (1.6, 1.6, 1.6) is what the blue channel holds)
TINT_SKY_BAND_PX = 15            # not within this of a bright blue-dominant pixel outside the rover's pixels: a rover
#                                  mask's edge reaches a few pixels into the sky (FLF_0052_0671563995: 12,869 pixels
#                                  of a sky band whitened by the first rule, the frame not saturated at all)
# The sky is blue-dominant too (1.10 over its red on Sol0052, up to 1.37 toward the Sun) and as bright as the red of a
# saturated arm in a frame of another exposure: over a whole frame the test whitened the sky of two of four frames,
# and no statistic of the frame alone told the two apart (the red's slope against the blue was 0.79 on a saturated
# deck and 0.73 on a sky).  So it is applied within the rover's own pixels (``region``), where a bright blue-dominant
# pixel is a saturated white; the caller gives them (rover_photogrammetry.ibr.ods.SourceImage._tinted_saturation).

def tinted_saturation_mask(rgb16: np.ndarray, valid: Optional[np.ndarray] = None,
                           region: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Pixels of a white-balanced 16-bit frame (H, W, 3; R, G, B) where the detector's red (and green) saturated under
    a brighter blue: the clearly blue-dominant pixels among the frame's brightest give the level the red saturates at;
    every pixel with its red at that level and its blue over its red is saturated.  They are white in truth - the
    caller lifts the red and green to the blue (the brightest channel).  Nothing when there are too few such pixels.
    ``region`` (H, W bool): only there - the rover's pixels (see above: not the sky).
    (mask, {"pixels", "share", "red_level", "red_top"})."""
    a = np.asarray(rgb16)
    R, G, B = (a[..., c].astype(np.float32) for c in range(3))
    v = (a.max(axis=2) > 0) if valid is None else np.asarray(valid, bool)
    if region is not None:
        v = v & np.asarray(region, bool)
    out = np.zeros(a.shape[:2], bool)
    rec: Dict[str, Any] = {"pixels": 0}
    n = int(v.sum())
    if not n:
        return out, rec
    r_top = float(np.percentile(R[v], 99.99))
    cand = v & (B >= TINT_BLUE_OVER[0] * R) & (B >= TINT_BLUE_OVER[1] * G) & (R >= TINT_BRIGHT * r_top)
    rec["red_top"] = round(r_top, 1)
    if cand.sum() < max(TINT_MIN_PIXELS, TINT_MIN_SHARE * n):
        return out, rec
    level = float(np.percentile(R[cand], 5))
    lev = np.float32(level)
    if TINT_RADIAL:
        lev_map, by_r2 = _red_level_by_radius(R, cand)
        if lev_map is not None:
            lev = lev_map
            rec["red_level_by_r2"] = by_r2
    out = v & (R >= TINT_LEVEL * lev) & (B >= TINT_FINAL[0] * R) & (G >= TINT_FINAL[1] * R)
    from scipy import ndimage as ndi
    if region is not None and TINT_SKY_BAND_PX:
        skyish = ~np.asarray(region, bool) & (a.max(axis=2) > 0) & (B >= TINT_FINAL[0] * R) & (R >= 0.5 * TINT_LEVEL * lev)
        if skyish.any():
            band = ndi.binary_dilation(skyish, iterations=int(TINT_SKY_BAND_PX))
            rec["sky_band_pixels"] = int((band & v).sum())
            v = v & ~band
            out &= v
            cand = cand & v
    if TINT_CORE_CANDIDATES:
        add = cand & (G >= TINT_FINAL[1] * R) & ~out
        rec["candidates_added"] = int(add.sum())
        out |= add
    if TINT_SPECKLE and out.any():
        near = ndi.binary_closing(out, structure=np.ones((3, 3), bool), iterations=2)
        add = near & ~out & v & (R >= TINT_SPECKLE_FLOOR[0] * lev) & (B >= TINT_SPECKLE_FLOOR[1] * R) & (G >= TINT_FINAL[1] * R)
        rec["speckles"] = int(add.sum())
        out |= add
    if TINT_FRINGE_PX and out.any():
        near = ndi.binary_dilation(out, iterations=int(TINT_FRINGE_PX))
        add = near & ~out & v & (B >= TINT_FRINGE_BLUE[0] * R) & (B >= TINT_FRINGE_BLUE[1] * G)
        rec["fringe"] = int(add.sum())
        out |= add
    rec.update(pixels=int(out.sum()), share=round(float(out.sum() / n), 4), red_level=round(level, 1))
    return out, rec


def _red_level_by_radius(R: np.ndarray, cand: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
    """4 Dec 2026 (see TINT_RADIAL): the level the red saturates at over the frame, (H, W) float32, from the 5th
    percentile of the candidates' red in bins of r^2 (r: the distance from the frame's center over half its
    diagonal), made never to fall outward and interpolated in r^2; (None, None) with fewer than two bins."""
    Hh, Ww = R.shape
    yy, xx = np.nonzero(cand)
    q = 0.25 * (Ww * Ww + Hh * Hh)
    r2c = ((xx - 0.5 * Ww) ** 2 + (yy - 0.5 * Hh) ** 2) / q
    Rc = R[yy, xx]
    centers, levels, counts = [], [], []
    for a, b in zip(TINT_RADIAL_EDGES[:-1], TINT_RADIAL_EDGES[1:]):
        m = (r2c >= a) & (r2c < b)
        if int(m.sum()) >= TINT_RADIAL_MIN:
            centers.append(float(np.median(r2c[m])))
            levels.append(float(np.percentile(Rc[m], 5)))
            counts.append(int(m.sum()))
    if len(levels) < 2:
        return None, None
    lv = np.maximum.accumulate(np.asarray(levels, float))
    jj, ii = np.mgrid[0:Hh, 0:Ww].astype(np.float32)
    r2 = ((ii - 0.5 * Ww) ** 2 + (jj - 0.5 * Hh) ** 2) / np.float32(q)
    lev = np.interp(r2.ravel(), np.asarray(centers), lv).reshape(Hh, Ww).astype(np.float32)
    return lev, {"r2": [round(c, 3) for c in centers], "level": [round(float(v), 1) for v in lv], "candidates": counts}


def linear16_of_product(path: PathLike, config: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """(uint16 RGB linear, saturated mask, facts) of one PDS product with the block's processing settings."""
    from ..image import RPPImage
    cfg = copy.deepcopy(config)
    cfg.setdefault("masking", {})["infer_mask"] = False            # the block's masks are used as they are
    cfg.setdefault("camera_model", {})["extrinsics_from_waypoints"] = False
    sel = cfg.setdefault("selection", {})
    for k in list(sel):                                            # the frame was selected when the block was made
        if k.startswith("max_") or k == "lmst_window_h":
            sel[k] = None
    im = RPPImage(path, cfg, None)
    wb = np.asarray(im.white_balance, float) * float(im.brightness)
    if im.scale_zenith:
        wb = wb / float(im.scale_zenith)
    valid = im.image_int16.max(axis=2) > 0
    raw = im.image_rad.astype(np.float64) / wb.reshape(1, 1, 3)
    sat = saturation_mask(raw, valid)
    i16 = im.image_int16
    facts = {"product": Path(path).name, "white_balance": [float(v) for v in im.white_balance],
             "brightness": float(im.brightness), "scale_zenith": None if im.scale_zenith is None else float(im.scale_zenith),
             "scale_sun_distance": getattr(im, "scale_sun_distance", None),
             "scale_rad_to_int16": float(cfg["color"]["scale_rad_to_int16"]),
             "to_radiance_divide_by": [float(v) for v in wb * float(cfg["color"]["scale_rad_to_int16"])],
             "saturated_share": float(sat.sum() / max(1, valid.sum())),
             "clipped_in_8bit_share": float(((i16 >= 255 * UNITS_PER_8BIT).any(axis=2) & valid).sum() / max(1, valid.sum())),
             "clipped_in_16bit_share": float(((i16 >= 65535).any(axis=2) & valid).sum() / max(1, valid.sum())),
             "max_16bit": [int(v) for v in i16.reshape(-1, 3).max(axis=0)]}
    # 5 Dec 2026: with the opposition correction on, the stored values are not radiance x one factor - each pixel was
    # also divided by a gain of its phase angle.  The record goes with the frame (its XMP: PhaseCorrection), so nobody
    # takes "to_radiance_divide_by" for the whole story (rover_photogrammetry.phase.gain_from_record rebuilds the map)
    pc = getattr(im, "phase_correction", None)
    if pc:
        facts["phase_correction"] = pc
    return i16, sat, facts


SCALE_GAIN_1P01 = 1.1      # 1.0.1: color.scale_rad_to_int16 2e5 -> 2.2e5, with the Sun-distance term


def block_config(project) -> Dict[str, Any]:
    """The processing settings the block's images were made with (``processed/mppp_config_v*.json``, the newest)."""
    from ..config import load_config
    for d in (Path((getattr(project, "settings", None) or {}).get("processed_dir", "")), Path(project.root).parent / "processed"):
        if d.is_dir():
            c = sorted(d.glob("mppp_config_v*.json"), key=lambda f: f.stat().st_mtime)
            if c:
                import warnings
                # 0.97.15, a bug since 0.96.1: the snapshot holds the settings under "config" (with the version and
                # the run's facts beside them); the whole file was merged over the defaults, so its "config" was an
                # unknown key and the 16-bit frames were made with TODAY'S defaults, not the block's settings
                snap = json.loads(c[-1].read_text(encoding="utf-8"))
                user = snap.get("config") if isinstance(snap.get("config"), dict) else snap
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cfg = load_config(user)
                # a block processed before the Hazcams had their own balance: its 8-bit Hazcam frames have the
                # Navcam balance, and the 16-bit ones must match them
                if "white_balance_hazcam" not in (user.get("color") or {}):
                    cfg["color"]["white_balance_hazcam"] = None
                # 0.99.22: the block's brightness factors as they were, family by family - the defaults now carry
                # factors for the Hazcams and Mastcam-Z, and merging them into a block processed with {"N": 0.9}
                # would make its 16-bit Hazcam frames 19 % brighter than its 8-bit ones
                bf = (user.get("color") or {}).get("brightness_by_family")
                if isinstance(bf, dict):
                    cfg["color"]["brightness_by_family"] = dict(bf)
                # 1.0.1: a block processed before the Sun-distance term (no radiometry.apply_sun_distance in its
                # saved settings) holds the scale of that time, set on perihelion blocks.  Its station frames get
                # the distance term from today's defaults, so they get the x 1.1 that came with it too - the same
                # level as a block processed today (color.scale_rad_to_int16 2e5 -> 2.2e5)
                # 1.1.0 (2 Dec 2026, Sol1965's first heavy remake: its full 3D textures 17.8 levels off its panorama):
                # a block processed before the phase correction (no radiometry.apply_phase_correction in its saved
                # settings) got today's default (on, half strength) here, so its station frames were made again
                # brighter or darker than the frames its panoramas were made from.  It keeps the radiometry it had
                if "apply_phase_correction" not in (user.get("radiometry") or {}):
                    cfg["radiometry"]["apply_phase_correction"] = False
                if "apply_sun_distance" not in (user.get("radiometry") or {}):
                    cfg["color"]["scale_rad_to_int16"] = float(cfg["color"]["scale_rad_to_int16"]) * SCALE_GAIN_1P01
                # 1.0.1: the station frames keep UNITS_PER_8BIT (64) of their counts per 8-bit count whatever the
                # block's own 16-bit scale is (1.76e5 with 51.2 since 1.0.1, 2e5 with 64 before) - the station code
                # reads them in 8-bit units, value / 64
                c = cfg["color"]
                c["scale_rad_to_int16"] = float(c["scale_rad_to_int16"]) * UNITS_PER_8BIT / float(c["scale_int8_to_int16"])
                c["scale_int8_to_int16"] = UNITS_PER_8BIT
                return cfg
    raise FileNotFoundError(f"no processed/mppp_config_v*.json for {project.root}")


def archive_roots(project, pds: Optional[PathLike] = None) -> List[Path]:
    """Where the PDS products may be: ``pds``, RPP_PDS, and the archive the block's manifest names (the parent of
    a five-digit sol folder in one of its file paths)."""
    roots: List[Path] = []
    for r in (pds, rpp_env.get("RPP_PDS")):
        if r:
            roots.append(Path(r))
    try:
        from ..sfm.workdir import load_manifest
        for d in (Path((getattr(project, "settings", None) or {}).get("processed_dir", "")), Path(project.root).parent / "processed"):
            if d.is_dir() and list(d.glob("mppp_manifest_v*.json")):
                man, _ = load_manifest(d)
                for e in (man.get("skipped") or [])[:50] + (man.get("failed") or [])[:50]:
                    parts = Path(str(e.get("file", ""))).parts
                    for i, p in enumerate(parts):
                        if re.fullmatch(r"\d{5}", p) and i:
                            roots.append(Path(*parts[:i]))
                            break
                break
    except Exception:                                              # noqa: BLE001 - a hint only
        pass
    # 0.98.24 (Christian, 16 Nov 2026: "for the z34 ods, why does it say: ods --bits 16: 214 of 214 frames have no
    # 16-bit image ... If there are no 16-bit frames then it should generate them"): it does make them - when it
    # finds the PDS products.  The Mastcam-Z products are not in the Navcam/Hazcam tree (D:\data\m2020\datadrive)
    # but beside it (D:\data\m2020\zcam), and the roots above named only the datadrive: every Mastcam-Z frame was
    # "missing".  Each root's archive siblings and children (datadrive, zcam) are searched too.
    more: List[Path] = []
    for r in roots:
        r = Path(r)
        for c in (r, r / "datadrive", r / "zcam", r.parent / "zcam", r.parent / "datadrive"):
            more.append(c)
    seen, out = set(), []
    for r in more:
        k = str(r).lower()
        if k not in seen and (r in roots or Path(r).is_dir()):
            seen.add(k)
            out.append(r)
    return out


def find_product(stem: str, roots: Sequence[PathLike]) -> Optional[Path]:
    """``<stem>.IMG`` in the sol folder (``<root>/<sol, 5 digits>/**``) of one of ``roots``, or directly in one."""
    sol = stem[4:8]
    for r in roots:
        r = Path(r)
        for ext in (".IMG", ".img"):
            if (r / (stem + ext)).is_file():
                return r / (stem + ext)
        d = r / f"{int(sol):05d}" if sol.isdigit() else None
        if d is not None and d.is_dir():
            for f in d.rglob(stem + ".*"):
                if f.suffix.lower() == ".img":
                    return f
    return None


def radiometry_key(cfg: Dict[str, Any]) -> str:
    """1.0.1: the identity of the settings that turn a product's radiance into its 16-bit values - the radiometry
    section (the tau correction, its table and reference, the Sun's distance) and the color section's balances,
    brightness factors and scale.  A cached 16-bit frame made under another key is made again
    (:func:`ensure_linear16`), and a station's stored tone levels are dropped (:func:`reset_stale_levels`) - so a
    change such as 1.0.1's Sun-distance term reaches every station product, never a mix of old and new frames."""
    import hashlib
    c = cfg.get("color") or {}
    rad = dict(cfg.get("radiometry") or {})
    if not rad.get("apply_phase_correction"):                    # 1.1.0: off, the key of the settings before it
        rad.pop("apply_phase_correction", None)
        rad.pop("phase_strength", None)
    part = {"radiometry": rad,
            "color": {k: c.get(k) for k in ("enhance", "white_balance_ecam", "white_balance_hazcam", "white_balance_zcam",
                                            "white_balance_vce", "brightness_by_family", "brightness_by_eye", "scale_rad_to_int16")}}
    return hashlib.sha1(json.dumps(part, sort_keys=True, default=str).encode()).hexdigest()[:12]


def reset_stale_levels(path: Optional[PathLike], key: Optional[str]) -> bool:
    """1.0.1: a station's shared levels file (``tone_levels.json``: exposure, black point, ground level, color-product
    parameters) holds values measured on panoramas of one radiometry; when its ``radiometry_key`` is not ``key`` the
    values are dropped (found again by the next panorama) and the key is written.  True when values were dropped."""
    if not path or not key:
        return False
    f = Path(path)
    d: Dict[str, Any] = {}
    if f.is_file():
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            d = {}
    if d.get("radiometry_key") == key:
        return False
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"radiometry_key": key}, indent=1), encoding="utf-8")
    return bool([k for k in d if k != "radiometry_key"])


def block_manifest(project) -> Dict[str, Dict[str, Any]]:
    """1.0.1: the block's per-image records by output name (``processed/mppp_manifest_v*.json``, the newest; {} when
    there is none): the source product, the camera, the Mars position, the pose - what the metadata of a frame and of
    a station's products are made from."""
    for d in (Path((getattr(project, "settings", None) or {}).get("processed_dir", "")), Path(project.root).parent / "processed"):
        if d.is_dir():
            c = sorted(d.glob("mppp_manifest_v*.json"), key=lambda f: f.stat().st_mtime)
            if c:
                try:
                    ims = json.loads(c[-1].read_text(encoding="utf-8")).get("images") or []
                except (OSError, ValueError):
                    return {}
                out = {}
                for m in ims if isinstance(ims, list) else ims.values():
                    for k in ("PNG8", "PNG16", "TIFF16"):
                        n = (m.get("outputs") or {}).get(k)
                        if n:
                            out[Path(n).name] = m
                return out
    return {}


def station_position(manifest: Dict[str, Dict[str, Any]], names: Iterable[str]) -> Dict[str, Any]:
    """1.0.1: the Mars position of a station from its frames' records (the median): planetocentric latitude,
    east-positive longitude (deg, IAU 2000 sphere) and elevation above the areoid (m); {} when unknown."""
    g = [(manifest.get(n) or {}).get("geo") or {} for n in names]
    g = [x for x in g if x.get("lat_deg") is not None and x.get("lon_east_deg") is not None]
    if not g:
        return {}
    el = [x["elev_geoid_m"] for x in g if x.get("elev_geoid_m") is not None]
    return {"LatitudePlanetocentricDeg": round(float(np.median([x["lat_deg"] for x in g])), 7),
            "LongitudeEastDeg": round(float(np.median([x["lon_east_deg"] for x in g])), 7),
            "ElevationAreoidM": round(float(np.median(el)), 3) if el else None,
            "Datum": "Mars IAU 2000 sphere, radius 3396190 m; planetocentric latitude, east-positive longitude"}


def frame_metadata(path: PathLike, facts: Dict[str, Any], record: Optional[Dict[str, Any]], key: Optional[str]) -> None:
    """1.0.1: the metadata of one 16-bit frame, written into its PNG without re-encoding - an XMP packet with the
    provenance (the PDS product, the RPP version, the radiometric key) and every factor between the stored values and
    radiance (white balance, brightness, zenith scale with its Sun-distance part, the scale to 16 bits, the divisor
    back to radiance), and, where the block's manifest has the frame, an ``eXIf`` chunk with the camera tags and the
    Mars position in EXIF-GPS form (:func:`rover_photogrammetry.writers.build_exif`), which Metashape reads on import."""
    from .xmp import fields_xmp, inject_png
    from ..writers import _chunk, build_exif, insert_png_chunks
    fields = {"Product": ("linear 16-bit RGB frame (radiance x white balance x brightness / zenith scale x scale)"
                          + (" / phase gain per pixel (PhaseCorrection)" if facts.get("phase_correction") else "")),
              "SourceProduct": facts.get("product"), "RadiometryKey": key,
              "WhiteBalanceRGB": json.dumps(facts.get("white_balance")), "Brightness": facts.get("brightness"),
              "ZenithScale": facts.get("scale_zenith"), "SunDistanceScale": facts.get("scale_sun_distance"),
              "ScaleRadianceTo16bit": facts.get("scale_rad_to_int16"),
              "ToRadianceDivideBy": json.dumps(facts.get("to_radiance_divide_by")),
              "ValuesPer8bitUnit": UNITS_PER_8BIT, "NoData": "0 in the three channels",
              "PhaseCorrection": (None if not facts.get("phase_correction") else json.dumps(
                  {"applied": "each pixel divided by a gain of its phase angle (opposition effect), AFTER the factors "
                              "above: radiance = value x gain / ToRadianceDivideBy; rover_photogrammetry.phase.gain_from_record",
                   **{k: facts["phase_correction"].get(k) for k in ("strength", "direct_share", "sun_camera", "gain_min",
                                                                      "gain_max", "phase_min_deg", "phase_max_deg", "model")}})),
              "Frame": "the block's world frame: east, north, up (m); poses in the block's COLMAP model"}
    if record:
        geo = record.get("geo") or {}
        fields.update({"Sol": record.get("sol"), "Site": record.get("site"), "Drive": record.get("drive"),
                       "LMST": record.get("LMST"), "SolarElevationDeg": record.get("solar_elevation_deg"),
                       "SolarLongitudeDeg": record.get("L_s_deg"), "Tau": record.get("tau_estimated"),
                       "LatitudePlanetocentricDeg": geo.get("lat_deg"), "LongitudeEastDeg": geo.get("lon_east_deg"),
                       "ElevationAreoidM": geo.get("elev_geoid_m")})
    path = Path(path)
    inject_png(path, fields_xmp({k: v for k, v in fields.items() if v is not None}))
    if record:
        exif = build_exif(record)
        if exif:
            path.write_bytes(insert_png_chunks(path.read_bytes(), [_chunk(b"eXIf", exif)]))


def files(project, name: str) -> Tuple[Path, Path]:
    d = Path(project.root) / DIR
    return d / name, d / (Path(name).stem + ".sat.png")


def ensure_linear16(project, names: Iterable[str], pds: Optional[PathLike] = None, force: bool = False,
                    make: Callable = linear16_of_product) -> Dict[str, Any]:
    """The 16-bit linear image and the saturation mask of every frame of ``names`` in ``<project>/images16/``
    (made where missing).  Returns {"dir", "have": [names], "missing": {name: why}, "made": n, "roots": [...]}."""
    import cv2
    out = Path(project.root) / DIR
    out.mkdir(parents=True, exist_ok=True)
    recf = out / RECORD
    record = json.loads(recf.read_text(encoding="utf-8")) if recf.is_file() else {}
    names = list(names)
    cfg, key, cfg_error = None, None, None
    try:
        cfg = block_config(project)
        key = radiometry_key(cfg)
    except FileNotFoundError as e:
        cfg_error = str(e)
    # 1.0.1: a frame cached under other radiometric settings (before 1.0.1: no key - without the Sun's distance) is stale
    stale = {n for n in names if key and (record.get(n) or {}).get("radiometry_key") != key}
    todo = [n for n in names if force or n in stale or not all(f.is_file() for f in files(project, n))]
    have = [n for n in names if n not in todo]
    n_stale = len([n for n in todo if n in stale and all(f.is_file() for f in files(project, n))])
    if n_stale:
        log.info("linear16: %d cached frame(s) were made with other radiometric settings - made again (key %s)", n_stale, key)
    missing: Dict[str, str] = {}
    roots = archive_roots(project, pds) if todo else []
    if todo and cfg is None:
        missing = {n: cfg_error or "no block configuration" for n in todo}
        todo = []
    made = 0
    manifest = None
    for n in todo:
        stem = Path(n).stem
        prod = find_product(stem, roots)
        if prod is None:
            missing[n] = f"no {stem}.IMG under {[str(r) for r in roots] or 'any archive (set RPP_PDS or --pds)'}"
            continue
        try:
            i16, sat, facts = make(prod, cfg)
        except Exception as e:                                     # noqa: BLE001 - reported per frame
            missing[n] = f"{type(e).__name__}: {e}"
            continue
        ref = cv2.imread(str(Path(project.root) / "images" / n), cv2.IMREAD_UNCHANGED)
        if ref is not None and ref.shape[:2] != i16.shape[:2]:
            log.warning("linear16: %s is %dx%d, the block's image %dx%d - fitted to it", n, i16.shape[1], i16.shape[0],
                        ref.shape[1], ref.shape[0])
            h, w = ref.shape[:2]
            ys, xs = np.nonzero(i16.max(axis=2) > 0)
            if len(ys) and ys.max() < h and xs.max() < w:          # the same pixels in a larger padded frame: cut
                i16, sat = i16[:h, :w], sat[:h, :w]
                facts["cropped"] = True
            else:
                i16 = cv2.resize(i16, (w, h), interpolation=cv2.INTER_AREA)
                sat = cv2.resize(sat.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                facts["resized"] = True
        f, s = files(project, n)
        if manifest is None:                                       # 1.0.1: the frames' records, read once
            manifest = block_manifest(project)
        for dst, arr in ((f, np.ascontiguousarray(i16[..., ::-1])), (s, sat.astype(np.uint8) * 255)):
            tmp = dst.with_name(f"{dst.stem}.tmp{os.getpid()}{dst.suffix}")     # 1.0.1: whole files only - another
            cv2.imwrite(str(tmp), arr)                                           # station run may read this frame
            if dst is f:
                try:                                                 # 1.0.1: provenance, scales and the Mars position
                    frame_metadata(tmp, facts, manifest.get(n), key)
                except Exception as e:                               # noqa: BLE001 - the frame is whole without it
                    log.warning("linear16: no metadata in %s (%s: %s)", n, type(e).__name__, e)
            os.replace(tmp, dst)
        facts["source"] = str(prod)
        facts["radiometry_key"] = key
        record[n] = facts
        have.append(n)
        made += 1
        log.info("linear16: %s  saturated %.2f %%, clipped in 8-bit %.2f %%, in 16-bit %.2f %%", n,
                 100 * facts["saturated_share"], 100 * facts["clipped_in_8bit_share"], 100 * facts["clipped_in_16bit_share"])
    if made:
        try:                                                       # 1.0.1: another run's entries since this one read it
            now = json.loads(recf.read_text(encoding="utf-8")) if recf.is_file() else {}
        except ValueError:
            now = {}
        record = {**now, **{n: record[n] for n in todo if n in record}}
        tmp = recf.with_name(f"{recf.name}.tmp{os.getpid()}")
        tmp.write_text(json.dumps(record, indent=1, default=float), encoding="utf-8")
        os.replace(tmp, recf)
    return {"dir": str(out), "have": have, "missing": missing, "made": made, "roots": [str(r) for r in roots],
            "radiometry_key": key, "remade_stale": n_stale,
            "frames": {n: record.get(n) for n in have}}


def tone_soft(x: np.ndarray, knee: float = 190.0, top: float = 255.0) -> np.ndarray:
    """Linear values in 8-bit units (the 16-bit / 64; up to 1024) -> 0..255 for viewing: unchanged up to ``knee``
    on the brightest channel, above it rolled off toward ``top`` (reached at the 16-bit ceiling), every channel
    scaled alike so the color keeps its hue."""
    x = np.asarray(x, np.float32)
    m = x.max(axis=-1)
    hi = 65535.0 / UNITS_PER_8BIT
    t = np.clip((m - knee) / (hi - knee), 0.0, 1.0)
    # a curve with slope 1 at the knee and 0 at the ceiling, from knee to top
    k = (hi - knee) / (top - knee)                                  # input span / output span (> 1)
    y = knee + (top - knee) * (1.0 - (1.0 - t) ** k)
    s = np.where(m > knee, y / np.maximum(m, 1e-6), 1.0)
    return np.clip(x * s[..., None], 0.0, 255.0)


PIPELINE_FADE = 25.0             # 1.0.2: a highlight this far above PIPELINE_FADE_FROM (8-bit units) has lost 63 % of its color
PIPELINE_KNEE = 170.0            # 0.98.0: the standard 8-bit view is the pipeline's own 8-bit scale (16-bit / 64) up to here ...
# 1.1.0 (Christian, 2 Dec 2026, choosing "A: highlight roll-off" of three examples, Sol0090_Z34 and Sol0361): the knee
# from 235 down to 170 and the 255 reached at PIPELINE_CEILING, not at the 16-bit ceiling.  At 235 the sky toward the
# Sun (Sol0090_Z34, 20 deg up: 23,000-34,000 of 65,535 against 13,000 away from it) went flat white over most of the
# panorama and the anti-Sun sky stood out as a darker block; now it shows as the gradient it is.  The fade to white
# starts at PIPELINE_FADE_FROM, above any sky seen (530 at most), so the sky keeps its color and the deck's highlights
# still go white through their own color
PIPELINE_CEILING = 700.0         # 1.1.0: 8-bit units (16-bit / 64) that reach 255
PIPELINE_FADE_FROM = 600.0       # 1.1.0: the color fades to white above this (8-bit units)


def tone_pipeline(x: np.ndarray) -> np.ndarray:
    """0.98.0 (Christian, 14 Nov 2026: "the standard 8-bit version should be made from the 16 bit images and have the
    same range as the standard pipeline 8-bit images"): linear values in 8-bit units (the 16-bit / 64) -> 0..255 on
    the scale of the block's own 8-bit frames - value for value up to PIPELINE_KNEE; the 20 levels above it, where
    those frames go flat white at 255, hold what the 16 bits have beyond.  Each channel is rolled off by itself, so
    a highlight goes to white as it does in the pipeline's frames (rolled off together the channels keep the hue of
    the white balance: the deck and the sky near the sun came out blue - Van Zyl, 14 Nov)."""
    x = np.asarray(x, np.float32)
    hi = 65535.0 / UNITS_PER_8BIT
    # 1.0.2 (Christian, 21 Nov 2026, the brighter images of 1.0.1: "this sky artifact showed up" - a white band over the
    # horizon and purple columns above it.  Van Zyl's sky sits at the knee: 83 % of its blue, 52 % of its red and
    # 39 % of its green above 235, so rolled off channel by channel the sky changed hue from column to column; the
    # 16 bits were never near their ceiling - 448 of 1024 at most).  The brightest channel is rolled off and the others
    # with it (the hue kept), and the color fades to white with the height above the knee (PIPELINE_FADE), so a
    # highlight still goes to white - the deck, the sky near the sun - but through its own color, not another's.
    # Nothing changes where no channel is above the knee
    m = x.max(axis=-1)
    hi = min(hi, PIPELINE_CEILING)                                    # 1.1.0: 255 at PIPELINE_CEILING
    t = np.clip((m - PIPELINE_KNEE) / (hi - PIPELINE_KNEE), 0.0, 1.0)
    k = (hi - PIPELINE_KNEE) / (255.0 - PIPELINE_KNEE)                # slope 1 at the knee, 0 at the ceiling
    y = PIPELINE_KNEE + (255.0 - PIPELINE_KNEE) * (1.0 - (1.0 - t) ** k)
    over = m > PIPELINE_KNEE
    s = np.where(over, y / np.maximum(m, 1e-6), 1.0)
    d = np.where(m > PIPELINE_FADE_FROM, 1.0 - np.exp(-(m - PIPELINE_FADE_FROM) / PIPELINE_FADE), 0.0)
    out = x * s[..., None]
    out = out * (1.0 - d[..., None]) + (y * d)[..., None]
    return np.clip(out, 0.0, 255.0)


TERRAIN_GRAY = 100.0             # the median of the ground lands here (8-bit), as in the 8-bit pipeline's frames
KNEE = 170.0                     # linear up to here; above it the highlights roll off toward 255 ...
DESATURATE = 0.85                # ... and lose this much of their color by 3 shoulder widths above the knee


def auto_levels(x: np.ndarray, seen: Optional[np.ndarray] = None, low_pct: float = 0.5) -> Tuple[float, float]:
    """(black point, the ground's median) of a linear panorama, in its own units: the ``low_pct`` percentile of
    the darkest channel, and the median brightness (mean of the channels) of the lower half - below the horizon,
    mostly terrain - over the pixels a frame colored (``seen``).  The exposure for viewing is set on the ground,
    not on the brightest things (10 Nov, Van Zyl: with the white point on the 99.7 % of the panorama the sunlit
    white deck took the range and the terrain came out at a fifth of it)."""
    x = np.asarray(x)
    step = max(1, int(np.sqrt(x.shape[0] * x.shape[1] / 2e6)))
    sub = x[::step, ::step]
    ok = sub.max(axis=2) > 0 if seen is None else np.asarray(seen)[::step, ::step]
    if not ok.any():
        return 0.0, TERRAIN_GRAY
    lo = float(np.percentile(sub[ok].min(axis=1), low_pct))
    low_half = np.zeros(ok.shape, bool)
    low_half[sub.shape[0] // 2:] = True
    g = ok & low_half
    med = float(np.median(sub[g if g.sum() > 100 else ok].mean(axis=1)))
    lo = min(lo, 0.5 * med)
    return lo, max(med, lo + 1e-3)


def tone_levels(x: np.ndarray, lo: float, mid: float) -> np.ndarray:
    """Linear values -> 0..255 for viewing (Christian, 10 Nov: "an 8bit version that has the high and low points
    rescaled optimally to show detail"): ``lo`` -> 0 and the ground's median ``mid`` -> TERRAIN_GRAY, linear up to
    KNEE; above it the brightest channel rolls off toward 255 (never clipped) and the color fades toward neutral,
    as an overexposed white does."""
    x = np.asarray(x, np.float32)
    k = TERRAIN_GRAY / max(mid - lo, 1e-6)
    z = np.clip((x - lo) * k, 0.0, None)
    m = z.max(axis=-1)
    span = 255.0 - KNEE
    over = np.clip(m - KNEE, 0.0, None)
    y = KNEE + span * (1.0 - np.exp(-over / span))                  # slope 1 at the knee, 255 at infinity
    s_ = np.where(m > KNEE, y / np.maximum(m, 1e-6), 1.0)
    out = z * s_[..., None]
    w = (DESATURATE * np.clip(over / (3.0 * span), 0.0, 1.0))[..., None]
    out = (1.0 - w) * out + w * np.minimum(y, 255.0)[..., None]
    return np.clip(out, 0.0, 255.0)


def shared_levels(path: Optional[PathLike], compute, scale: float = 1.0) -> Tuple[Tuple[float, float], str]:
    """0.97.0 (Christian, 12 Nov 2026: "the scaling from 16 to 8 bits should be identical for the with and without
    rover versions"): the (black point, ground level) of the 8-bit view from ``path`` when that file is there, else
    from ``compute()`` - and then written to ``path``.  The file keeps them in 8-bit linear units (the 16-bit frame
    scale / 64); ``scale``: the caller's units per 8-bit unit (64 x exposure16 for the 16-bit panorama files).
    Returns (levels in the caller's units, "file" | "computed")."""
    import json as _json
    f = Path(path) if path else None
    if f is not None and f.is_file():
        d = _json.loads(f.read_text(encoding="utf-8"))
        if "levels_8bit_linear_units" in d:
            lo, mid = (float(v) for v in d["levels_8bit_linear_units"])
            return (lo * scale, mid * scale), "file"
    lo, mid = compute()
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        try:
            keep = _json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
        except ValueError:
            keep = {}
        f.write_text(_json.dumps({**keep, "levels_8bit_linear_units": [lo / scale, mid / scale],
                                  "meaning": "black point and the ground's median of the linear panorama, in the "
                                             "frames' 16-bit scale / 64; view = tone_levels(linear, black, ground): "
                                             f"ground -> {TERRAIN_GRAY:g} of 255, linear to {KNEE:g}, then rolled off",
                                  "note": "delete this file to have the levels found again on the next panorama"},
                                 indent=1), encoding="utf-8")
    return (float(lo), float(mid)), "computed"


# ------------------------------------------------------------------ 0.97.0 (12 Nov): exposure and enhanced views
# Christian, 12 Nov 2026: "the 16-bit images are little too dark. could we brighten them without saturating on the
# brightest parts? When generating the 8-bit version ... try a gamma stretch and min max re normalization to fit as
# much detail as possible in the 8-bits ... make sure it is roughly the same process from site to site."
EXPOSURE16_TOP = 0.95            # auto exposure: the EXPOSURE16_PCT percentile of the brightest channel lands here
EXPOSURE16_PCT = 99.99           #   (of 65535) - one linear gain per station, nothing clipped but 1 pixel in 10,000
EXPOSURE16_RANGE = (0.5, 4.0)    #   within these factors of the frames' own 16-bit scale (0.5: the value before)
# 12 Nov, third rule (Christian: "too bland ... the sky and rover deck can saturate at the expense of maximizing
# contrast on the terrain"; then "maybe gamma correction is not the right move. Maybe we need to rescale the high and
# low points of the stretch before gamma"; chosen from six treatments of the Van Zyl panorama side by side):
#   1. the display gamma first (ENH_GAMMA), on the linear values over the terrain's ENH_REF_PCT point;
#   2. black and white at ENH_LOW_PCT / ENH_HIGH_PCT of the terrain band in that encoded space - the band of the
#      panorama ENH_BAND_DEG below the horizon (past the deck, short of the sky); what is brighter clips;
#   3. an S-curve of steepness ENH_S about the band's median.
# The local version adds an unsharp mask on the lightness (radius ENH_LOCAL_SIGMA_FRAC of the width, amount
# ENH_LOCAL_AMOUNT): a fixed linear filter, so both eyes get the same processing.
ENH_BAND_DEG = (-30.0, -2.0)
ENH_GAMMA = 2.2
ENH_REF_PCT = 99.9
ENH_LOW_PCT, ENH_HIGH_PCT = 1.0, 97.0      # 99 until 0.97.24: with the rover shown the band's top 3 % is deck, not terrain
ENH_S = 5.5                      # 6.0 until 0.97.24
# 0.98.0 (Christian, 14 Nov 2026: "for the enhanced color, make sure that the bright rover and sky is compressed while
# bringing out detail from the shadows and the terrain. The shadows should not be clipped to black"): nothing clips.
# The terrain band's ENH_LOW_PCT..ENH_HIGH_PCT span takes ENH_OUT_LOW..ENH_OUT_HIGH of the 8 bits through the S-curve;
# what is darker runs down a toe to black at zero radiance only; what is brighter (the deck, the sky) rolls off
# toward white along a shoulder.  Both join the S-curve with its own slope.
ENH_OUT_LOW = 0.16              # 0.99.38 (Christian, 19 Nov 2026: "the enhanced color has too much saturations and black
#                                 clipping"): 0.10 until 0.99.37; 0.06 until 0.98.29 - 0.98.30 (Christian, 16 Nov 2026: "the enh and enhlocal should have a
#                                 little less saturation and black clipping. Otherwise they look really good"): the
#                                 terrain's darkest 1 % starts higher, and the toe below it with it
ENH_OUT_HIGH = 0.88
ENH_SATURATION = 0.68            # 0.99.38: 0.85 until 0.99.37 (Sol 461, terrain band: saturation median 71 -> 48, the
#                                 standard view's 54; pixels below 12 of 255: 3.2 % -> 0.4 %).  0.98.30: the color's distance from its gray (Rec. 601 luma) after the curve - the curve
#                                 acts on each channel alike and steepens the colors with the contrast (1.0 before)
ENH_LOCAL_SIGMA_FRAC = 0.0025
ENH_LOCAL_AMOUNT = 0.6           # 0.99.38: 0.8 until 0.99.37
ENH_LOCAL_KNEE = 60.0            # 0.99.38: 40 until 0.99.37            # 0.98.30: the unsharp mask darkens a pixel at most by its lightness over this (and brightens
#                                 it by its distance to white over it) - near black it fades out instead of clipping


def auto_exposure16(x: np.ndarray, seen: Optional[np.ndarray] = None) -> float:
    """The exposure16 (factor of the frames' 16-bit scale) for a linear panorama ``x`` in 8-bit linear units."""
    x = np.asarray(x)
    step = max(1, int(np.sqrt(x.shape[0] * x.shape[1] / 4e6)))
    sub = x[::step, ::step]
    ok = sub.max(axis=2) > 0 if seen is None else np.asarray(seen)[::step, ::step]
    if not ok.any():
        return EXPOSURE16_RANGE[0]
    top = float(np.percentile(sub[ok].max(axis=1), EXPOSURE16_PCT))
    e = EXPOSURE16_TOP * 65535.0 / max(top * UNITS_PER_8BIT, 1e-6)
    return float(np.clip(e, *EXPOSURE16_RANGE))


def shared_value(path: Optional[PathLike], key: str, compute):
    """``key`` of the station's shared levels file when it is there (the with- and without-rover panoramas use one
    value), else ``compute()`` - then added to the file.  Returns (value, "file" | "computed")."""
    import json as _json
    f = Path(path) if path else None
    d: Dict[str, Any] = {}
    if f is not None and f.is_file():
        try:
            d = _json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            d = {}
        if key in d:
            return d[key], "file"
    v = compute()
    if f is not None:
        d[key] = v
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(_json.dumps(d, indent=1), encoding="utf-8")
    return v, "computed"


def drop_levels(path: Optional[PathLike], keys: Iterable[str]) -> bool:
    """The values ``keys`` taken out of a station's levels file (they are found again by the next product that needs
    them); True when one was there."""
    import json as _json
    f = Path(path) if path else None
    if f is None or not f.is_file():
        return False
    try:
        d = _json.loads(f.read_text(encoding="utf-8"))
    except ValueError:
        return False
    had = [k for k in keys if k in d]
    if had:
        for k in had:
            del d[k]
        f.write_text(_json.dumps(d, indent=1), encoding="utf-8")
    return bool(had)


def _terrain_band(x: np.ndarray, seen: Optional[np.ndarray] = None) -> np.ndarray:
    """The seen pixels (n, 3) of the terrain band of an equirectangular panorama, subsampled."""
    x = np.asarray(x)
    H = x.shape[0]
    el = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    rows = np.flatnonzero((el >= ENH_BAND_DEG[0]) & (el <= ENH_BAND_DEG[1]))
    if not len(rows):
        rows = np.arange(H // 2, H)
    step = max(1, int(np.sqrt(len(rows) * x.shape[1] / 2e6)))
    sub = x[rows[::step]][:, ::step].astype(np.float32)
    ok = sub.max(axis=2) > 0 if seen is None else np.asarray(seen)[rows[::step]][:, ::step]
    return sub[ok]


def enhanced_levels(x: np.ndarray, seen: Optional[np.ndarray] = None) -> List[float]:
    """[reference, black, white, median] of the enhanced view of a linear equirectangular panorama: the reference
    in the panorama's own units (the terrain band's ENH_REF_PCT point of the brightest channel), the others in the
    gamma-encoded space (x / reference) ** (1 / ENH_GAMMA)."""
    t = _terrain_band(x, seen)
    if not len(t):
        return [255.0, 0.0, 1.0, 0.5]
    ref = max(float(np.percentile(t.max(axis=1), ENH_REF_PCT)), 1e-6)
    g = np.clip(t / ref, 0.0, None) ** (1.0 / ENH_GAMMA)
    lo = float(np.percentile(g.min(axis=1), ENH_LOW_PCT))
    hi = max(float(np.percentile(g.max(axis=1), ENH_HIGH_PCT)), lo + 1e-3)
    med = float(np.median(np.clip((g.mean(axis=1) - lo) / (hi - lo), 0.0, 1.0)))
    return [ref, lo, hi, med]


ENH2_KEY = "enhanced_black_white_levels_v1"
ENH2_BLACK_PCT, ENH2_BLACK_UNDER = 0.5, 0.9     # the black level: the terrain band's 0.5 % point (darkest channel); black is 10 % under it
ENH2_WHITE_PCT, ENH2_WHITE_OUT = 99.9, 0.975    # the brightest terrain: the band's 99.9 % point (brightest channel) -> 249 of 255


def enhanced_levels2(x: np.ndarray, seen: Optional[np.ndarray] = None) -> List[float]:
    """1.0.7 (Christian, 24 Nov 2026: "For the enhanced color, let's find the black level, clip just below it, then gamma
    correct so that the brightest parts of the terrain are just barely not saturated.  You can estimate these low and
    light levels from the 16 bit versions on an ods by ods basis"): [black, white] of a linear equirectangular panorama,
    in its own units - black just under the terrain band's black level (ENH2_BLACK_UNDER x its ENH2_BLACK_PCT point of
    the darkest channel), white the band's brightest terrain (its ENH2_WHITE_PCT point of the brightest channel)."""
    t = _terrain_band(x, seen)
    if not len(t):
        return [0.0, 255.0]
    black = ENH2_BLACK_UNDER * float(np.percentile(t.min(axis=1), ENH2_BLACK_PCT))
    white = max(float(np.percentile(t.max(axis=1), ENH2_WHITE_PCT)), black + 1e-3)
    return [black, white]


def tone_enhanced2(x: np.ndarray, black: float, white: float) -> np.ndarray:
    """Linear values -> 0..255: what is under ``black`` clipped, gamma ENH_GAMMA on (x - black) / (white - black), the
    brightest terrain (``white``) at ENH2_WHITE_OUT of the range - just not saturated; what is brighter than the terrain
    (the sky, the deck) runs up a shoulder to white."""
    n = np.clip((np.asarray(x, np.float32) - np.float32(black)) / np.float32(max(white - black, 1e-6)), 0.0, None)
    g = n ** np.float32(1.0 / ENH_GAMMA) * np.float32(ENH2_WHITE_OUT)
    W = np.float32(ENH2_WHITE_OUT)
    g = np.where(g > W, W + (1.0 - W) * (1.0 - np.exp(-(g - W) / (1.0 - W))), g)
    return np.clip(255.0 * g, 0.0, 255.0)


ENH3_KEY = "enhanced_channel_levels_v5"      # v5 (1.1.0): the v4 levels and the brightness curve of enhanced_levels4
ENH3_GAMMA = 1.8                 # on the brightness: the shadows open (Olifants: the terrain's darkest 5 % from level 39 to about 80)
ENH3_BALANCE = 0.35             # how far the channels' levels go toward each channel's own (1: the terrain's mean gray)
ENH3_MID = 0.5                   # the gamma puts the terrain's median here (of the black-to-white span) ...
ENH3_GAMMA_RANGE = (1.0, ENH_GAMMA)   # ... within these bounds
ENH3_SATURATION = 1.45           # the colors' distance from their gray, after the stretch


def enhanced_levels3(x: np.ndarray, seen: Optional[np.ndarray] = None) -> List[float]:
    """1.0.7, 24 Nov 17:20 (Christian: "The enhanced version should stretch and white balance the colors more to make
    the blues and reds pop"): [black B, G, R, white B, G, R, gamma] of a linear equirectangular panorama (in the
    array's channel order) - each channel's OWN black (ENH2_BLACK_UNDER x its ENH2_BLACK_PCT point of the terrain band)
    and white (its ENH2_WHITE_PCT point): the stretch balances the terrain to gray, so what is bluer or redder than the
    terrain's mean stands out; and the gamma that puts the stretched terrain's median at ENH3_MID (a scene already
    bright in linear values gets none: gamma 2.2 on Olifants left it pale)."""
    t = _terrain_band(x, seen)
    if not len(t):
        return [0.0, 0.0, 0.0, 255.0, 255.0, 255.0, 1.0]
    black = ENH2_BLACK_UNDER * np.percentile(t, ENH2_BLACK_PCT, axis=0)
    white = np.maximum(np.percentile(t, ENH2_WHITE_PCT, axis=0), black + 1e-3)
    # 24 Nov 17:47 (Christian, the far plain at Olifants: "The lower right enhanced color is too blue"): the balance in
    # part only (ENH3_BALANCE of the way from one level for the three channels to each channel's own).  In full it
    # makes the terrain's MEAN gray - the near, red ground's - so the grayer far ground toward the Sun came out blue
    # (blue 35 levels over red; at 0.35 they are level, and the near rocks still stand blue-gray against the sand)
    bc, wc = float(black.min()), float(np.exp(np.log(white).mean()))
    black = bc + ENH3_BALANCE * (black - bc)
    own = white
    white = np.exp(np.log(wc) + ENH3_BALANCE * (np.log(white) - np.log(wc)))
    white = black + (white - black) * float(np.max((own - black) / (white - black)))   # no channel's brightest terrain over the white
    # 24 Nov 19:43 (Christian: "The enhanced should see further into the shadows. Isn't that what gamma is supposed to
    # do?"): it is - the gamma is ENH3_GAMMA for every station again (the rule that put the terrain's median at
    # mid-range gave Olifants 1.06: no lift at all).  It acts on the brightness only (tone_enhanced3), so the colors
    # do not fade with it as they did under the first version's gamma 2.2
    # the brightest terrain just not saturated AFTER the gamma and the saturation: the band's ENH2_WHITE_PCT point of
    # the brightest channel as it comes out, brought to the white
    n = np.clip((t - black) / (white - black), 0.0, None)
    lum = np.maximum(n.mean(axis=1, keepdims=True), 1e-6)
    g = n * lum ** (1.0 / ENH3_GAMMA - 1.0)
    g = g.mean(axis=1, keepdims=True) + (g - g.mean(axis=1, keepdims=True)) * ENH3_SATURATION
    q = float(np.percentile(g.max(axis=1), ENH2_WHITE_PCT))
    if q > 1.0:
        white = black + (white - black) * q ** ENH3_GAMMA
    return [float(v) for v in black] + [float(v) for v in white] + [float(ENH3_GAMMA)]


# 1.1.0 (Christian, 1 Dec 2026: "the enhanced color images are a little too dark. brighten them so that they about the
# same total brightness as the standard images. Try a CDF histogram equ for the enhanced versions"): the brightness
# curve of the enhanced views goes ENH4_EQ of the way from the gamma curve to the equalization of the terrain band's
# brightness (its cumulative histogram), the equalization's slope kept within ENH4_SLOPE of the gamma curve's (a
# contrast-limited equalization: no flat ground stretched into noise, no range crushed), and is then lifted (a power
# on the curve, so nothing clips) until the terrain band is as bright on average as in the standard view.  One curve
# a station (the levels file), for both eyes, the with-rover panorama and the model's skins.
ENH4_EQ = 0.5
ENH4_KNOTS = 33                  # the curve's knots, at top x (k / (K - 1)) ** 2 of the brightness (denser in the shadows)
ENH4_SLOPE = (0.4, 2.5)
ENH4_LIFT_MAX = 3.0              # the lift's power at most (1: none; the enhanced view is never made darker)
ENH4_MATCH = 1.0                 # the terrain band's mean brightness as a share of the standard view's


def _enh4_curve(lum: np.ndarray, top: float, c: np.ndarray, gamma: float) -> np.ndarray:
    """The curve's value at brightness ``lum`` (knots ``c`` at top x (k / (K - 1)) ** 2; past the top the gamma goes on)."""
    K = len(c)
    r = np.clip(lum / np.float32(top), 0.0, None)
    sq = np.sqrt(np.minimum(r, 1.0)) * np.float32(K - 1)
    i = np.minimum(sq.astype(np.int32), K - 2)
    f = sq - i
    y = c[i] * (1.0 - f) + c[i + 1] * f
    return np.where(r > 1.0, c[-1] * r ** np.float32(1.0 / gamma), y).astype(np.float32)


def _tone_enhanced3_block(x: np.ndarray, lv: Sequence[float]) -> np.ndarray:
    black, white, gamma = np.asarray(lv[0:3], np.float32), np.asarray(lv[3:6], np.float32), float(lv[6])
    n = np.clip((np.asarray(x, np.float32) - black) / np.maximum(white - black, 1e-6), 0.0, None)
    W = np.float32(ENH2_WHITE_OUT)
    lum = np.maximum(n.mean(axis=-1, keepdims=True), 1e-6)       # the gamma on the brightness; the channels keep their ratios
    if len(lv) > 8:                                              # 1.1.0: the station's brightness curve
        g = n * (_enh4_curve(lum, float(lv[7]), np.asarray(lv[8:], np.float32), gamma) / lum) * W
    else:
        g = n * (lum ** np.float32(1.0 / gamma - 1.0)) * W
    g = np.where(g > W, W + (1.0 - W) * (1.0 - np.exp(-(g - W) / (1.0 - W))), g)
    gray = g.mean(axis=-1, keepdims=True)
    g = gray + (g - gray) * np.float32(ENH3_SATURATION)
    return np.clip(255.0 * g, 0.0, 255.0)


def tone_enhanced3(x: np.ndarray, *lv: float) -> np.ndarray:
    """Linear values -> 0..255 with the levels of :func:`enhanced_levels3` (7 values) or :func:`enhanced_levels4` (the
    7, the curve's top and its knots): each channel (x - black) / (white - black), clipped at black; the gamma - or
    the station's brightness curve - on the brightness; the terrain's brightest at ENH2_WHITE_OUT of the range and a
    shoulder above it; then the colors x ENH3_SATURATION about their gray.  A large picture goes through in row
    blocks (the same values; less memory)."""
    x = np.asarray(x)
    if x.ndim != 3 or x.shape[0] <= 2048:
        return _tone_enhanced3_block(x, lv)
    out = np.empty(x.shape, np.float32)
    for r0 in range(0, x.shape[0], 1024):
        out[r0:r0 + 1024] = _tone_enhanced3_block(x[r0:r0 + 1024], lv)
    return out


def enhanced_levels4(x: np.ndarray, seen: Optional[np.ndarray] = None, gain: float = 1.0) -> List[float]:
    """The levels of :func:`enhanced_levels3` and the station's brightness curve (see ENH4_EQ): [black B, G, R, white
    B, G, R, gamma, top, knot 0 .. knot K-1].  ``x``: a linear equirectangular panorama in 8-bit linear units;
    ``gain``: the station's display gain (the standard view is tone_pipeline(x * gain))."""
    lv = enhanced_levels3(x, seen)
    t = _terrain_band(x, seen)
    if len(t) < 100:
        return lv
    black, white, gamma = np.asarray(lv[0:3], np.float32), np.asarray(lv[3:6], np.float32), float(lv[6])
    lum = np.sort(np.clip((t - black) / np.maximum(white - black, 1e-6), 0.0, None).mean(axis=1))
    top = max(float(np.percentile(lum, ENH2_WHITE_PCT)), 1e-3)
    K = ENH4_KNOTS
    u = top * (np.arange(K, dtype=np.float64) / (K - 1)) ** 2
    gam = u ** (1.0 / gamma)
    eq = np.searchsorted(lum, u, side="right") / float(len(lum)) * gam[-1]
    dg = np.diff(gam)
    for _ in range(8):                                           # the slope limits, the end kept where the gamma's is
        de = np.clip(np.diff(eq), ENH4_SLOPE[0] * dg, ENH4_SLOPE[1] * dg)
        eq = np.concatenate([[0.0], np.cumsum(de)])
        eq *= gam[-1] / max(eq[-1], 1e-9)
    c = (1.0 - ENH4_EQ) * gam + ENH4_EQ * eq
    sub = t[:: max(1, len(t) // 200000)]
    target = ENH4_MATCH * float(tone_pipeline(sub * np.float32(gain)).mean())
    mean = lambda q: float(_tone_enhanced3_block(sub, list(lv) + [top] + list(c[-1] * (c / c[-1]) ** (1.0 / q))).mean())   # noqa: E731
    lo, hi = 1.0, ENH4_LIFT_MAX
    if mean(lo) >= target:
        q = 1.0
    elif mean(hi) <= target:
        q = hi
    else:
        for _ in range(30):
            q = 0.5 * (lo + hi)
            lo, hi = (q, hi) if mean(q) < target else (lo, q)
        q = 0.5 * (lo + hi)
    c = c[-1] * (c / c[-1]) ** (1.0 / q)
    return list(lv) + [float(top)] + [float(v) for v in c]


def tone_enhanced(x: np.ndarray, ref: float, lo: float, hi: float, med: float) -> np.ndarray:
    """Linear values -> 0..255 by the rule above: gamma; the terrain's span ``lo``..``hi`` through the S-curve about
    ``med`` into ENH_OUT_LOW..ENH_OUT_HIGH of the range; a toe below it (black only at zero) and a shoulder above
    it (white only at infinity).  One curve for the three channels; monotonic, nothing clipped (0.98.0; until
    0.97.24 the span took the whole range and what lay outside it was black or white)."""
    g = np.clip(np.asarray(x, np.float32) / ref, 0.0, None) ** (1.0 / ENH_GAMMA)
    span = max(hi - lo, 1e-6)
    n = (g - lo) / span
    f = lambda t: 1.0 / (1.0 + np.exp(-ENH_S * (t - med)))            # noqa: E731
    f0, f1 = float(f(0.0)), float(f(1.0))
    A, B = ENH_OUT_LOW, ENH_OUT_HIGH
    core = A + (B - A) * (f(np.clip(n, 0.0, 1.0)) - f0) / (f1 - f0)
    s0 = (B - A) * ENH_S * f0 * (1.0 - f0) / (f1 - f0)               # the S-curve's slope at its ends
    s1 = (B - A) * ENH_S * f1 * (1.0 - f1) / (f1 - f0)
    n0 = -lo / span                                                   # where zero radiance is (<= 0)
    out = core
    if n0 < -1e-6:
        p = float(np.clip(s0 * (-n0) / A, 0.4, 4.0))                  # the toe: A ((n - n0) / -n0) ** p, slope s0 at n = 0
        toe = A * np.clip((n - n0) / (-n0), 0.0, 1.0) ** p
        out = np.where(n < 0.0, toe, out)
    sh = B + (1.0 - B) * (1.0 - np.exp(-s1 * np.clip(n - 1.0, 0.0, None) / (1.0 - B)))
    out = np.where(n > 1.0, sh, out)
    return np.clip(255.0 * out, 0.0, 255.0)


def local_contrast(bgr8: np.ndarray, sky_weight: Optional[np.ndarray] = None, sigma_px: Optional[float] = None,
                   wrap: bool = True) -> np.ndarray:
    """An unsharp mask on the lightness of an 8-bit BGR equirectangular image (the color kept), continuous across
    the 360-degree seam.  The same filter for any image: both eyes are treated alike.  ``sky_weight`` (0.97.13; (H,
    W) 0-1): no sharpening where it is 1 - in the sky there is no detail to bring out, only the steps between the
    8-bit levels and the frames' seams.  0.99.41: ``sigma_px`` (default ENH_LOCAL_SIGMA_FRAC of the width: the same
    angle as in a panorama) and ``wrap`` False for a picture that is not a 360-degree panorama (a 3D texture)."""
    import cv2
    W = bgr8.shape[1]
    sigma = max(1.0, ENH_LOCAL_SIGMA_FRAC * W if sigma_px is None else float(sigma_px))
    pad = int(4 * sigma) + 1 if wrap else 0
    lab = cv2.cvtColor(np.concatenate([bgr8[:, -pad:], bgr8, bgr8[:, :pad]], axis=1) if pad else bgr8, cv2.COLOR_BGR2LAB).astype(np.float32)
    Lc = lab[..., 0]
    amount = ENH_LOCAL_AMOUNT
    if sky_weight is not None:
        sw = np.asarray(sky_weight, np.float32)
        amount = ENH_LOCAL_AMOUNT * (1.0 - (np.concatenate([sw[:, -pad:], sw, sw[:, :pad]], axis=1) if pad else sw))
    detail = amount * (Lc - cv2.GaussianBlur(Lc, (0, 0), sigma))
    room = np.where(detail < 0, Lc, 255.0 - Lc) / ENH_LOCAL_KNEE           # 0.98.30: no clipping at black (or white)
    lab[..., 0] = np.clip(Lc + detail * np.clip(room, 0.0, 1.0), 0, 255)
    return cv2.cvtColor(np.rint(lab).astype(np.uint8), cv2.COLOR_LAB2BGR)[:, pad:pad + W]


def desaturate(bgr: np.ndarray, factor: float = None) -> np.ndarray:
    """0.98.30: the colors of a BGR image (float, 0-255) drawn toward their gray (Rec. 601 luma) - ``factor`` (default
    ENH_SATURATION) of their distance from it kept."""
    f = ENH_SATURATION if factor is None else float(factor)
    if f == 1.0:
        return bgr
    y = (0.114 * bgr[..., 0] + 0.587 * bgr[..., 1] + 0.299 * bgr[..., 2])[..., None]
    return np.clip(y + f * (bgr - y), 0.0, 255.0)


ENH_SKY_SIGMA_DEG = 3.0          # 0.97.13: the sky of the enhanced views is the sky blurred by this (Gaussian sigma)
ENH_SKY_WIDTH = 2048             # ... computed on a panorama of this width
ENH_SKY_DITHER = 0.5             # ... with this much noise (8-bit levels, uniform +/-) so that 8 bits show no contours


def smooth_sky(x: np.ndarray, sky_weight: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The linear panorama ``x`` (H, W, 3 float32; changed in place) with its sky replaced by the sky blurred over
    ENH_SKY_SIGMA_DEG (0.97.13; Christian, 13 Nov 2026: "the enhanced product should smooth the sky to avoid
    artifacts"): the enhanced views stretch the terrain's contrast, and with it the sky's - the frames' edges and the
    steps of the sky fill, invisible in the plain view, show.  ``sky_weight``: the small map the render wrote (1 =
    sky well above the skyline; it fades to 0 at the skyline, so hills and horizon stay as they are).  The blur
    averages sky pixels only (weighted by the map) and wraps around the panorama.  Returns (x, the weight at full
    size)."""
    import cv2
    H, W = x.shape[:2]
    w = min(ENH_SKY_WIDTH, W)
    h = max(2, int(round(H * w / W)))
    sw = cv2.resize(np.asarray(sky_weight, np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    if float(sw.max()) <= 0:
        return x, np.zeros((H, W), np.float32)
    small = cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
    sg = max(1.0, ENH_SKY_SIGMA_DEG / 360.0 * w)
    pad = int(4 * sg) + 1
    wrap = lambda a: np.concatenate([a[:, -pad:], a, a[:, :pad]], axis=1)                       # noqa: E731
    blur = lambda a: cv2.GaussianBlur(wrap(a), (0, 0), sg, borderType=cv2.BORDER_REPLICATE)[:, pad:pad + w]   # noqa: E731
    den = np.maximum(blur(sw), 1e-4)
    sm = np.dstack([blur(small[..., k] * sw) / den for k in range(3)])
    full_w = np.empty((H, W), np.float32)
    for r0 in range(0, H, 1024):                                           # in strips: no full-size float copies
        r1 = min(H, r0 + 1024)
        f = H / h
        s0, s1 = max(0, int(r0 / f) - 2), min(h, int(np.ceil(r1 / f)) + 2)
        n = max(1, int(round((s1 - s0) * f)))
        off = min(max(0, int(round(r0 - s0 * f))), max(0, n - (r1 - r0)))
        wt = np.clip(cv2.resize(sw[s0:s1], (W, n), interpolation=cv2.INTER_LINEAR)[off:off + (r1 - r0)], 0.0, 1.0)
        full_w[r0:r1] = wt
        if wt.max() <= 0:
            continue
        up = cv2.resize(sm[s0:s1], (W, n), interpolation=cv2.INTER_CUBIC)[off:off + (r1 - r0)]
        x[r0:r1] = x[r0:r1] * (1.0 - wt[..., None]) + up * wt[..., None]
    return x, full_w


def write_enhanced(out_dir: PathLike, prefix: str, top: str = "left", jpeg_quality: int = 95,
                   levels_file: Optional[PathLike] = None) -> Dict[str, Any]:
    """The contrast-enhanced secondary products from the 16-bit eye panoramas of ``out_dir`` (no rendering):
      <prefix>_enh_360_3DTD.jpg        gamma, the terrain's stretch, an S-curve (:func:`tone_enhanced`)
      <prefix>_enhlocal_360_3DTD.jpg   the same, then local contrast (:func:`local_contrast`)
    Levels from the left eye (or the station's levels file), used for both eyes."""
    import cv2
    from .ods import STACK_NAME
    out = Path(out_dir)
    pre = f"{prefix}_" if prefix else ""
    k16 = UNITS_PER_8BIT * _exposure16(out)
    lv, eyes, weights = None, {}, {}
    from .ods import SKY_WEIGHT_NAME
    sky_w = cv2.imread(str(out / f"{pre}{SKY_WEIGHT_NAME}"), cv2.IMREAD_GRAYSCALE)      # None: a folder rendered before 0.97.13
    if sky_w is not None:
        sky_w = sky_w.astype(np.float32) / 255.0
    for eye in ("left", "right"):
        f = out / f"{pre}ods_{eye}_16.png"
        a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if a is None or a.dtype != np.uint16:
            raise FileNotFoundError(f"{f}: no 16-bit panorama")
        from .sky import paint_eye                                   # 1.0.7: the mesh that hung in the sky painted over
        a = paint_eye(out, np.ascontiguousarray(a[..., :3])).astype(np.float32) / k16   # 8-bit linear units, BGR
        if lv is None:
            from .sky import display_gain                            # 1.1.0: ... and the brightness curve (enhanced_levels4)
            lv, _ = shared_value(levels_file, ENH3_KEY, lambda: enhanced_levels4(a, gain=display_gain(out)))   # noqa: F821 (a: set above; pyflakes misreads the lambda)
        if sky_w is not None:                                        # 0.97.13: the sky smoothed, in linear units
            a, weights[eye] = smooth_sky(a, sky_w)
        t = tone_enhanced3(a, *lv)
        if sky_w is not None:                                        # the same noise in both eyes: no depth of its own
            noise = np.random.default_rng(20261113).uniform(-ENH_SKY_DITHER, ENH_SKY_DITHER, t.shape[:2]).astype(np.float32)
            t = np.clip(t + (noise * weights[eye])[..., None], 0.0, 255.0)
        eyes[eye] = np.rint(t).astype(np.uint8)
        del a, t
    other = "right" if top == "left" else "left"
    files = {}
    tags = (("enh", lambda v, e: v),) if MAKE_GLOBAL_ENH else ()
    for tag, fn in tags + (("enhlocal", lambda v, e: local_contrast(v, weights.get(e))),):
        sq = np.vstack([fn(eyes[top], top), fn(eyes[other], other)])
        files[tag] = str(out / f"{pre}{tag}_{STACK_NAME}.jpg")
        cv2.imwrite(files[tag], sq, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
    return {"levels": {"black_bgr_8bit_linear_units": list(lv[0:3]), "white_bgr_8bit_linear_units": list(lv[3:6]), "gamma": lv[6],
                       "brightness_curve": ({"top": lv[7], "knots": list(lv[8:]), "knots_at": "top x (k / (K - 1)) ** 2"} if len(lv) > 8 else None)},
            "files": files,
            "rule_1p1p0": f"the brightness curve {ENH4_EQ} of the way from the gamma to the terrain band's equalization (slope within "
                          f"{ENH4_SLOPE} of the gamma's), lifted until the band's mean brightness is {ENH4_MATCH} x the standard view's",
            "rule_1p0p7": f"black = {ENH2_BLACK_UNDER} x the terrain band's {ENH2_BLACK_PCT} % point (darkest channel), clipped; gamma "
                          f"{ENH3_GAMMA} on the brightness (the channels keep their ratios); the band's {ENH2_WHITE_PCT} % point at {ENH2_WHITE_OUT} "
                          f"of the range - each channel with its own black and white (the terrain balanced to gray); "
                          f"saturation x {ENH3_SATURATION}; enhlocal: the local contrast as before",
            "sky": (f"smoothed: Gaussian sigma {ENH_SKY_SIGMA_DEG} deg over the sky above the skyline, no local contrast "
                    f"there, +/- {ENH_SKY_DITHER} level of noise" if sky_w is not None else "as rendered (no sky weight file)"),
            "rule": f"gamma {ENH_GAMMA} on linear / reference (the terrain band's {ENH_REF_PCT} % point; band: elevation "
                    f"{ENH_BAND_DEG} deg); the band's {ENH_LOW_PCT} to {ENH_HIGH_PCT} % span in that space takes "
                    f"{ENH_OUT_LOW:g} to {ENH_OUT_HIGH:g} of the 8 bits through an S-curve {ENH_S} about its median; darker "
                    f"values run down a toe (black at zero only), brighter ones (the deck, the sky) up a shoulder (white at "
                    f"infinity only): nothing clips; saturation x {ENH_SATURATION} about the luma; enhlocal: unsharp mask on "
                    f"the lightness, sigma {ENH_LOCAL_SIGMA_FRAC} x width, amount {ENH_LOCAL_AMOUNT}, faded within "
                    f"{ENH_LOCAL_KNEE:g} of black and white"}


def _exposure16(out_dir: PathLike) -> float:
    """The exposure16 the 16-bit panoramas of ``out_dir`` were written with (``ods.json``; 0.5 when not recorded)."""
    import json as _json
    try:
        return float((_json.loads((Path(out_dir) / "ods.json").read_text(encoding="utf-8")).get("linear16") or {})
                     .get("exposure16") or 0.5)
    except (OSError, ValueError):
        return 0.5


def retone(out_dir: PathLike, prefix: str, top: str = "left", jpeg_quality: int = 95,
           levels_file: Optional[PathLike] = None) -> Dict[str, Any]:
    """The 8-bit panoramas and the square again from the 16-bit ones in ``out_dir`` (no rendering): the levels from
    the left eye, used for both."""
    import cv2
    out = Path(out_dir)
    pre = f"{prefix}_" if prefix else ""
    levels, imgs = None, {}
    from .sky import display_gain, paint_eye
    gain = display_gain(out)                                         # 1.0.7: the station's display gain (post_display.json; 1 without)
    for eye in ("left", "right"):
        f = out / f"{pre}ods_{eye}_16.png"
        a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if a is None or a.dtype != np.uint16:
            raise FileNotFoundError(f"{f}: no 16-bit panorama")
        a = paint_eye(out, np.ascontiguousarray(a[..., :3])).astype(np.float32)   # 1.0.7: the mesh that hung in the sky painted over
        if levels is None:
            k16 = 64.0 * _exposure16(out) / gain
            levels = (0.0, 0.0)
        v = np.rint(tone_pipeline(a / k16)).astype(np.uint8)        # 0.98.0: the pipeline's 8-bit scale (auto levels before)
        cv2.imwrite(str(out / f"{pre}ods_{eye}.png"), v)
        imgs[eye] = v
        del a
    fc = out / f"{pre}ods_centre_16.png"                             # 1.0.7: and the center panorama (the rover's surface is cut from it)
    if fc.is_file():
        a = cv2.imread(str(fc), cv2.IMREAD_UNCHANGED)
        if a is not None and a.dtype == np.uint16:
            a = paint_eye(out, np.ascontiguousarray(a[..., :3])).astype(np.float32)
            cv2.imwrite(str(out / f"{pre}ods_centre.png"), np.rint(tone_pipeline(a / k16)).astype(np.uint8))
        del a
    other = "right" if top == "left" else "left"
    sq = np.vstack([imgs[top], imgs[other]])
    from .ods import STACK_NAME, drop_old_stacks
    cv2.imwrite(str(out / f"{pre}{STACK_NAME}.png"), sq)
    cv2.imwrite(str(out / f"{pre}{STACK_NAME}.jpg"), sq, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
    drop_old_stacks(out, pre[:-1] if pre.endswith("_") else pre)
    enh = write_enhanced(out, prefix, top=top, jpeg_quality=jpeg_quality, levels_file=levels_file)
    textures = []
    try:                                                                    # 0.99.40: the station mesh's textures, the same way
        from .station_mesh import retone_textures
        textures = retone_textures(out, lambda b: np.rint(tone_pipeline(b / k16)).astype(np.uint8))
    except Exception as e:                                                  # noqa: BLE001 - the panoramas stand
        log.warning("retone: the station mesh textures were not made again (%s)", e)
    try:                                                                    # 0.99.37: raw color, enhanced tone, dcs color
        from .color_products import write_color_products
        more = write_color_products(out, prefix, top=top, jpeg_quality=jpeg_quality, levels_file=levels_file)
    except Exception as e:                                                  # noqa: BLE001 - the others stand
        log.warning("retone: no raw / enhanced tone / dcs views (%s)", e)
        more = {"error": str(e)}
    try:                                                                    # 0.99.41: the full 3D texture's color skins
        from .station_mesh import write_skins
        textures = list(textures) + list(write_skins(out, levels_file).values())
    except Exception as e:                                                  # noqa: BLE001
        log.warning("retone: no color skins of the full 3D texture (%s)", e)
    try:                                                                    # 0.97.4: the new files carry the XMP again
        from .xmp import tag_folder, tag_products
        tag_folder(out)
        tag_products(out)                                                   # 0.99.53: the author and the RPP version
    except Exception:                                                       # noqa: BLE001
        pass
    return {"levels_16bit_units": [float(v) for v in levels], "square": str(out / f"{pre}{STACK_NAME}.jpg"), "top": top,
            "enhanced": enh, "color_products": {k: v for k, v in more.items() if k in ("files", "notes", "error")},
            "station_mesh_textures": textures}
