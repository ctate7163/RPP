"""
Configuration: defaults, loading, validation, and the snapshot written with
every output set.

A config is a plain nested ``dict``.  User files are deep-merged over
``default_config()`` so that a config written for an older version keeps
working; unknown keys raise a warning (not an error) and are preserved.
"""
from __future__ import annotations

import copy
import datetime as _dt
import json
import platform
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Union

PathLike = Union[str, Path]

_DEFAULTS: Dict[str, Any] = {
    "camera_model": {
        # World frame of the pose priors: local East-North-Up, meters, origin
        # at the M2020 landing site frame (site 3, drive 0).
        "extrinsics_from_waypoints": True,
        # The COLMAP prior camera of every image comes from the promoted camera models (rover_photogrammetry.calib: the Navcam /
        # Hazcam eye at the image's temperature and sol, the Mastcam-Z eye at its focus count and backlash state);
        # False writes the label CAHVOR camera instead.  The label pinhole intrinsics (the Metashape reference) are
        # recorded either way.
        "use_promoted_models": True,
    },
    "radiometry": {
        "apply_tau_correction": True,
        "tau_reference": 0.3,
        "tau_table": "M2020_taus_versus_L_s.csv",
        # Floor on mu = sin(solar elevation) in the correction (avoids blow-up
        # near the horizon).
        "zenith_min": 0.2,
        # 1.0.1 (Christian, 21 Nov 2026: "apply the sun distance effect using the inverse square effect with the
        # atmospheric extinction model using tau and zenith scaling ... as a part of the standard processing"): the
        # zenith scale also carries (reference / distance)^2 for the Sun's distance at the image's L_s
        # (rover_photogrammetry.sun.mars_sun_distance_ls: 1.381-1.666 au, sunlight x 1.22 ... 0.84 of that at the reference).  Part
        # of the tau correction (apply_tau_correction False leaves it out too).  A configuration saved before 1.0.1
        # has no such key and gets this default: its panoramas are made with the distance term.
        "apply_sun_distance": True,
        "sun_distance_reference_au": 1.5237,
        # 1.1.0 (Christian, 2 Dec 2026: "estimate the opposition effect well enough to include in standard image
        # processing"): each pixel divided by the brightness of terrain at its phase angle over that at 30 deg
        # (rover_photogrammetry.phase: the opposition surge around the antisolar point, x 1.27 at 10 deg, and the slow fall to x 0.74 at
        # 90 deg; weaker under a dusty sky or a low Sun).  phase_strength scales it in ln (1: the curve fitted on sol
        # 1889).  Christian, 2 Dec 2026, 13:14: "a first order conservative backscatter correction (please estimate one
        # and put it in the standard color correction pipeline-- maybe use a wattered down version of Sol 1889
        # parameters)": on, at half strength - sol 1155 has about half the surge of sol 1889 (x 1.12 against x 1.27 at
        # 10 deg), so half never over-corrects the three sols measured: x 1.13 at 10 deg and x 0.86 at 90 deg are
        # taken out (green, sol 1889's sky).  Images already in a block's manifest are reused as they are; a block is
        # corrected when it is processed again.
        # 1.1.2 (Christian, 5 Dec 2026: "I agree in keeping the opposition out of the source 16 bit images and make it
        # a post correction"): OFF in the images a block is processed into - the terrain's brightness stays traceable
        # to the radiometric products by one factor per channel.  A block whose saved settings say True keeps it (its
        # frames carry the record: rover_photogrammetry.phase.gain_from_record).  The correction belongs to the display step.
        "apply_phase_correction": False,
        "phase_strength": 0.5,
        # 3 Dec 2026 (an experiment): "phase_form": "smooth" (in a processing configuration) uses
        # rover_photogrammetry.phase.PHASE_MODEL_SMOOTH - two terms per color (the surge and a smooth fall in cos g), defined to 180
        # deg, fitted on overlapping frames - in place of the sol 1889 curve.  Not a default key on purpose: a new
        # key here would change every block's configuration and radiometry key (every image and station made again).
    },
    "color": {
        "enhance": True,
        # 0.99.22 (Christian, 17-18 Nov 2026: "bring the ecams in alignment with the zcam 34 color. The red channel
        # should be 1 while any total brightness difference goes into the scale parameters applied to all three
        # channels"; 18 Nov: Mastcam-Z unchanged, the ecams 8 % brighter, the color from the panorama's surface match).
        # Every balance has red = 1; the level is brightness_by_family.  Measured at Three Forks South (sol 670,
        # S032D0672: the Navcam 360 20-40 min after the Z34 360, the sun 8 deg apart) in the processed images, which
        # carry the sun-angle correction:
        #   Navcam / Z34 on the panorama's surface (rpp ods fill_colour_match, the station's 14 frames, 321,000 px):
        #     Z34 = Navcam x (1.065, 1.025, 1.021) -> color (1, 0.962, 0.959)
        #   on the 125,000 points both cameras see (rover_photogrammetry.ibr.nzcolor, the zenith scale included): x (1.099, 1.089, 1.096)
        #   brightness: the mean of the two red factors, 1.08
        #   front Hazcams / Z34 on the surface (2 frames, 28,700 px): x (1.079, 1.030, 0.989) -> (1, 0.955, 0.916)
        # Before (to 0.99.21): Navcam [1.1, 1.4, 1.8] x 0.9 = red 1 form [1, 1.273, 1.636] x 0.990; Hazcam
        # [1.104, 1.4, 2.004] = [1, 1.268, 1.815] x 1.104.
        "white_balance_ecam": [1.0, 1.224, 1.569],
        # 0.97.15 (Christian, 13 Nov 2026: "I believe the Hazcam white balance. multiply those values by the white
        # balance used in the pipeline processing and update as default"): the Hazcams (families F and R) - the
        # Navcam balance x (1.004, 1, 1.113), what makes the front Hazcam pair's terrain the color of the Navcam
        # frames taken within the half hour at Van Zyl (sol 52, S003D2046: FL x (1.008, 1, 1.113), FR x (0.999, 1,
        # 1.113) over 45,000 and 50,000 shared terrain points; rpp ods, fill_colour_match).  Measured on the front
        # pair only; the rear pair has the same cameras and takes the same values.  None: the Navcam balance (as
        # before 0.97.15).
        # 0.99.22: red = 1 and matched to Z34 as above (the rear pair takes the front pair's values).
        "white_balance_hazcam": [1.0, 1.211, 1.663],
        "white_balance_zcam": [1.0, 1.3, 2.0],
        "white_balance_vce": [1.1, 1.0, 0.9],
        # 1.1.0 (Christian, 2 Dec 2026: "estimate an approx white balance and scale for [WATSON] and put in the
        # standard processing"): WATSON (SHERLOC's imager, family S) had no balance and no level of its own.  Its RAD
        # products are bluer than Mastcam-Z's before any balance (sunlit terrain G/R 0.76, B/R 0.52 against 0.63, 0.39),
        # so Mastcam-Z's balance would overshoot.  These factors bring WATSON's sunlit terrain (7 frames of sol 684,
        # SRLC07021, labeled masks) onto Mastcam-Z's balanced terrain (5 Z34 frames of sol 670, ZCAM08667, 130 m away
        # at Three Forks): different sols, Sun heights (76 and 60 deg) and patches, so good to about 10 %.
        "white_balance_watson": [1.0, 1.08, 1.49],
        # a brightness factor per camera family applied with the white balance (N = Navcam, F/R = Hazcam,
        # Z = Mastcam-Z).  0.99.22: the ecams 8 % brighter than before, at Mastcam-Z's level (N 0.990 x 1.08,
        # F/R 1.104 x 1.079); to 0.99.21 it was {"N": 0.9} with the level in the balances
        "brightness_by_family": {"N": 1.069, "F": 1.191, "R": 1.191, "Z": 1.0, "S": 0.75},   # S: WATSON, 1.1.0 (see white_balance_watson)
        # 1.0.2 (Christian, 21 Nov 2026: "are navcam left and right frames generally at the same brightness or is
        # there a bias by 1-5 % ... Other sources indicate that the right/left brightness ratio is about 0.97 ...
        # implement a scale difference to bring them into agreement"): a factor per camera (family + eye) on top of
        # the family's.  Measured on 11 Navcam stereo pairs of sols 72-1601 (RAD products, SIFT matches, 9 x 9 px
        # means at 52-1,638 matched points a pair): right / left = 0.955 (median; pairs 0.90-0.98, sd 0.024; R 0.961,
        # G 0.951, B 0.964); another measurement of the day gave about 0.97.  "use a 0.96 factor now, and park the idea
        # of re-estimating flat fields" (the pairs' spread points at the flat fields).  Split between the eyes so that
        # the Navcam level stays: left x 0.980, right x 1.021 (right / left of the corrected images: 1)
        "brightness_by_eye": {"NL": 0.980, "NR": 1.021},
        # 1.0.1 (Christian, 21 Nov 2026: "I set the brightness scale in order to not make rockytop and bright angel
        # too bright. Now that [we] know about the x0.82 effect, we can increase the scale by about x1.1"; "color.
        # brightness_gain should be the same as scale ... multiply scale for all the cameras by that gain"): the
        # scale of every camera x 1.1, 2e5 -> 2.2e5 (the gain was its own key for some hours).  The level was set
        # on blocks imaged near perihelion, which the Sun-distance term (radiometry.apply_sun_distance) now darkens
        # by 0.82; with the new scale they end at 0.90 of their old level and the aphelion blocks (Belva, Seitah,
        # Chal Rocks) at 1.31.  A block processed before 1.0.1 holds 2e5 in its saved configuration: its station
        # frames get the factor from rover_photogrammetry.ibr.linear16.block_config (SCALE_GAIN_1P01).
        # 1.0.1 (Christian, 21 Nov 2026: "The 16-bit images should be a little dimmer to avoid saturations ... the 16
        # bit values are lower but the 8 bit values are the same"; "lower the 16 bit by 1.25"): 2.2e5 / 1.25 = 1.76e5
        # counts per unit of radiance, and 64 / 1.25 = 51.2 of them per 8-bit count - the 8-bit image is the same
        # (2.2e5 / 64 = 1.76e5 / 51.2), the 16-bit ceiling is 5 x 8-bit white (was 4 x)
        "scale_rad_to_int16": 1.76e5,
        "scale_int8_to_int16": 51.2,
        "offset_int8_to_int16": 0.0,
        "apply_gamma": False,     # applies to the 8-bit product only
        "gamma": 2.0,
    },
    "masking": {
        "mask_invalid": True,
        "infer_mask": True,
        # a registry name (the released model, downloaded once into the user cache),
        # a checkpoint path, or a file name in checkpoints_dir() - see rover_photogrammetry.mask.hub
        # 1.1.5.dev25: rpp_mask_v6 = mask v6.6b, the five-class model (Christian, 17 Dec 2026: "integrate mask_v6.6
        # into RPP"; its keep/mask side matches v5.2 on 797 held-out frames)
        "checkpoint": "rpp_mask_v6",
        # 1.1.5.dev25 (Christian, 17 Dec 2026: "Include rover shadows in the SfM alignments so that it has more terrain
        # to work with"; 16 Dec: the SfM masking excludes the sky): the classes of a multi-class model whose summed
        # probability is the "include" probability every step thresholds (masks/, masks_tight/, masks_prob/);
        # hardware and boom are always masked; null = the model's keep side, terrain + sky.  Binary models ignore it.
        "keep_classes": ["terrain", "rover_shadow"],
        "device": "auto",                             # auto | cpu | cuda
        # null -> values from the checkpoint's model card
        "threshold": None,
        "dilate_kernel": None,
        # 0.99.9: islands smaller than this share of the frame are removed from the mask (connected components; null:
        # the card's - 0 for rpp_mask_v3 and earlier); the steps' thresholds on the stored probability
        # ({"sfm": 0.9, "tight": 0.5}; null: the card's - none for rpp_mask_v3, whose blocks keep the binary mask)
        "min_island_frac": None,
        "step_thresholds": None,
        "static_masks_dir": None,
        # rover stations (site, drive) where the mask model is NOT run, so the rover stays in the
        # images; invalid (black) pixels are still masked.  Items: [site, drive], "S032D1184", "32/1184",
        # or a station label such as "Sol0686-0688 S032D1184".
        "skip_inference_at": [],
    },
    "selection": {
        # Navcam frames whose optical axis points higher than this (sky surveys, cloud movies,
        # atmospheric opacity frames) hold no terrain and are not processed; they are listed in the
        # manifest under "skipped".  None turns the rule off.  Mastcam-Z is not filtered.
        "max_boresight_elevation_deg": 45.0,
        "boresight_filter_families": ["N"],
        # images taken outside this local mean solar time window [h, inclusive] are not processed
        # (None: no window), and neither are images with more than this fraction of their valid pixels
        # saturated (DN at the product's maximum; None: no limit).  Both are listed under "skipped".
        "lmst_window_h": [6.0, 18.0],
        "max_saturated_fraction": 0.2,
        # Navcam frames labeled with an exposure above this [ms] are not processed (None: no limit).  In the
        # NCAM08111 exposure brackets (sols 654-693: ~2, ~18 and ~50-65 ms of the same view) the long member shows a
        # dark blue disk in the center - its radiance is about half the others' there, as if it was exposed much
        # shorter than labeled; ordinary Navcam frames stay below ~30 ms at Three Forks.
        "max_exposure_ms": 40.0,
        # ... and frames whose center is tinted against the edge: (B/R in the center) / (B/R at the edge)
        # of the radiance above this (the blue disk at sol 658: 1.74; the 2 and 18 ms frames 1.01, 1.00).  None: not checked.
        "max_centre_tint": 1.2,
        "exposure_filter_families": ["N"],
    },
    "resize": {
        "apply_padding": True,        # pad sub-frames/tiles to the full detector frame
        "extra_padding": False,
        "extra_fraction": 0.1,
        "undistort": False,
        "recenter_principal_point": False,
    },
    "export": {
        # any of: PNG16, PNG8, TIFF16.  One sub-directory per format.
        "formats": ["PNG16"],
        "embed_metadata": True,
        "embed_gps": True,
        "store_mask_in_alpha": True,
        "write_mask_files": False,
        "write_mask_classes": True,       # 1.1.5.dev25: a multi-class model's class map, masks_multiclass/<stem>.png
        "write_mask_probability": True,   # 0.99.9: with write_mask_files, masks_prob/<stem>.png (P(terrain) x 255) too
        "write_references": True,
        "write_manifest": True,
        "write_colmap": True,
    },
    "verbose": False,
}

VALID_FORMATS = ("PNG16", "PNG8", "TIFF16")


def default_config() -> Dict[str, Any]:
    return copy.deepcopy(_DEFAULTS)


def _deep_merge(base: Dict[str, Any], over: Dict[str, Any], path: str = "") -> Dict[str, Any]:
    open_maps = ("color.brightness_by_family", "color.brightness_by_eye", "masking.skip_inference_at")      # any key is a value here
    if path in open_maps:
        base.update(over)
        return base
    for k, v in over.items():
        here = f"{path}.{k}" if path else k
        if k not in base:
            warnings.warn(f"RPP config: unknown key '{here}' (kept, but unused by this version).")
            base[k] = v
        elif isinstance(base[k], dict) and isinstance(v, dict):
            _deep_merge(base[k], v, here)
        else:
            base[k] = v
    return base


SEQUENCE_ID = r"(?:seq:)?\s*([A-Z]{4}\d{0,5}\*?)"   # 0.93.9: a prefix too (RHAZ0*, RHAZ0)
EXPOSURE_ID = r"\s*(\d{4}_\d{10}_\d{3})\s*"            # 0.94.0: one exposure, every camera (0093_0675176765_000)


def parse_exposures(spec: Any) -> set:
    """``masking.skip_inference_at`` -> {"SSSS_CCCCCCCCCC_FFF"}: the entries that name one exposure by sol and
    spacecraft clock (0.94.0, Christian 23 Oct: one Navcam stereo pair) - matched in the product name."""
    import re
    return {m.group(1) for item in spec or [] if isinstance(item, str) for m in [re.fullmatch(EXPOSURE_ID, item)] if m}


def parse_sequences(spec: Any) -> set:
    """``masking.skip_inference_at`` -> {sequence id}: the entries that name a sequence ("NCAM00699", "ZCAM00034",
    also "seq:NCAM00699"; 0.93.8, Christian 23 Oct) - the mask model is off for every image of it.  An entry shorter
    than a sequence id, or ending in ``*``, is a prefix ("RHAZ0*" or "RHAZ0": every RHAZ0xxxx sequence; 0.93.9)."""
    import re
    return {m.group(1).upper() for item in spec or [] if isinstance(item, str)
            for m in [re.fullmatch(r"\s*" + SEQUENCE_ID + r"\s*", item, re.I)] if m}


def sequence_of(name: Any) -> Optional[str]:
    """The sequence id in a PDS product name (``..._N0320908FHAZ08111_0A0095J01`` -> "FHAZ08111"), else None."""
    import re
    m = re.search(r"N\d{7}([A-Z]{4}\d{5})_", str(name or ""), re.I)
    return m.group(1).upper() if m else None


def mask_inference_skipped(spec: Any, site: Any, drive: Any, sequence: Any = None, name: Any = None) -> bool:
    """Whether ``masking.skip_inference_at`` turns the mask model off for an image: its station (site, drive) or its
    sequence (``sequence``, else read from the product ``name``) is listed."""
    try:
        if (int(site), int(drive)) in parse_stations(spec):
            return True
    except (TypeError, ValueError):
        pass
    seqs = parse_sequences(spec)
    if name and any(x in str(name) for x in parse_exposures(spec)):
        return True
    if not seqs:
        return False
    seq = (str(sequence).upper() if sequence else None) or sequence_of(name)
    if not seq:
        return False
    return any(seq == e or ((e.endswith("*") or len(e) < 9) and seq.startswith(e.rstrip("*"))) for e in seqs)


def parse_stations(spec: Any) -> set:
    """
    ``masking.skip_inference_at`` -> {(site, drive)}.  Accepts [site, drive]
    pairs and strings "S032D1184", "32/1184", "32,1184" or a station label
    such as "Sol0686-0688 S032D1184".  Sequence ids ("NCAM00699", 0.93.8) are not stations: see
    :func:`parse_sequences`.
    """
    import re
    out = set()
    for item in spec or []:
        if isinstance(item, str) and (re.fullmatch(r"\s*" + SEQUENCE_ID + r"\s*", item, re.I)
                                      or re.fullmatch(EXPOSURE_ID, item)):
            continue                                     # a sequence (parse_sequences) or an exposure (parse_exposures)
        if isinstance(item, str):
            m = re.search(r"S0*(\d+)\s*D0*(\d+)", item, re.I) or re.fullmatch(r"\s*(\d+)\s*[/,:]\s*(\d+)\s*", item)
            if not m:
                raise ValueError(f"masking.skip_inference_at: cannot read a site and drive or a sequence from {item!r} "
                                 f"(use [32, 1184], \"S032D1184\", \"32/1184\" or a sequence \"NCAM00699\")")
            out.add((int(m.group(1)), int(m.group(2))))
        else:
            try:
                site, drive = item
                out.add((int(site), int(drive)))
            except (TypeError, ValueError):
                raise ValueError(f"masking.skip_inference_at: {item!r} is not [site, drive]") from None
    return out


def validate_config(cfg: Dict[str, Any]) -> None:
    fmts = cfg["export"]["formats"]
    if not fmts or any(f not in VALID_FORMATS for f in fmts):
        raise ValueError(f"export.formats must be a non-empty subset of {VALID_FORMATS}; got {fmts}")
    for key in ("white_balance_ecam", "white_balance_zcam", "white_balance_vce", "white_balance_hazcam", "white_balance_watson"):
        if key == "white_balance_hazcam" and cfg["color"].get(key) is None:
            continue                                             # None: the Hazcams take the Navcam balance
        if len(cfg["color"][key]) != 3:
            raise ValueError(f"color.{key} must have three gains (R, G, B)")
    if cfg["color"]["scale_rad_to_int16"] <= 0 or cfg["color"]["scale_int8_to_int16"] <= 0:
        raise ValueError("color scales must be positive")
    if not 0 < cfg["radiometry"]["zenith_min"] <= 1:
        raise ValueError("radiometry.zenith_min must be in (0, 1]")
    parse_stations(cfg["masking"].get("skip_inference_at"))
    kc = cfg["masking"].get("keep_classes")
    if kc is not None:
        if isinstance(kc, str) or not all(isinstance(k, str) for k in kc):
            raise ValueError(f"masking.keep_classes = {kc!r}: a list of class names (or null)")
        from .mask.multiclass import CLASSES
        bad = [k for k in kc if k not in CLASSES]
        if bad or not kc or any(k in ("hardware", "boom") for k in kc):
            raise ValueError(f"masking.keep_classes = {kc!r}: names from {CLASSES[2:]}; hardware and boom are always masked")


def load_config(config: Optional[Union[PathLike, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Defaults <- (optional) JSON file or dict.  Returns a validated dict."""
    cfg = default_config()
    if config is not None:
        if isinstance(config, dict):
            user = config
        else:
            p = Path(config)
            if not p.is_file():
                raise FileNotFoundError(f"Config file not found: {p}")
            user = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(user, dict):
                raise ValueError("Config JSON must be a top-level object.")
        _deep_merge(cfg, user)
    validate_config(cfg)
    return cfg


def save_config_snapshot(cfg: Dict[str, Any], out_dir: PathLike,
                         extra: Optional[Dict[str, Any]] = None) -> Path:
    """
    Write ``mppp_config_<version>.json``: the exact configuration (color,
    atmospheric, models) plus code version and run provenance.
    """
    from . import VERSION_TAG, __version__
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap = {
        "mppp_version": __version__,
        "mppp_version_tag": VERSION_TAG,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "config": cfg,
    }
    if extra:
        snap.update(extra)
    path = out_dir / f"mppp_config_{VERSION_TAG}.json"
    path.write_text(json.dumps(snap, indent=2, default=str), encoding="utf-8")
    return path
