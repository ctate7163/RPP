"""
The frozen camera-model forms: which COLMAP model each camera family uses, which parameters are held at zero,
and what varies with what.  :func:`validate` says whether a model file follows its form.

Navcam and Hazcam: ``THIN_PRISM_FISHEYE`` at the full detector frame (5120 x 3840) with sx1 = sy1 = 0 held;
fx, fy and k1 are linear in the camera temperature; fx, fy, cx, cy carry early-mission offsets before a sol; the
stereo rig rotation drifts linearly in sol.  The Navcam's stereo temperature change is carried one of two ways
(:func:`navcam_form`): ``rig_T`` (0.99.11, Christian 17 Nov 2026: "remove the pp temp dependence and instead fit the
roll pitch and yaw change with sol and temperature") - cx, cy constant, the rig rotation linear in temperature too (the
rig file's ``thermal``: pitch, yaw, roll mdeg/degC about T0_degC); or ``pp_T`` (up to 0.99.10) - cx, cy linear in
temperature (px/degC), the rig one rotation for every temperature.  A model folder with both counts the change twice
(:func:`rover_photogrammetry.calib.models.check_form`).  Mastcam-Z: ``FULL_OPENCV`` at 1648 x 1200 with p1 = p2 = k3 = 0
held; fx, fy are lines in focus count per eye and backlash state, cx, cy per the ``pp`` terms, k1, k2 constant; no
temperature term.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

NAVCAM_PARAMS = ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3", "k4", "sx1", "sy1")
FULL_OPENCV_PARAMS = ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")
# parameter names per COLMAP model (the table every module of the pipeline reads)
PARAM_NAMES: Dict[str, Tuple[str, ...]] = {
    "FULL_OPENCV": FULL_OPENCV_PARAMS,
    "OPENCV": ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"),
    "PINHOLE": ("fx", "fy", "cx", "cy"),
    "THIN_PRISM_FISHEYE": NAVCAM_PARAMS,
    "OPENCV_FISHEYE": ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"),
}
INTRINSIC_CORE = ("fx", "fy", "cx", "cy")          # focal length and principal point; everything else is distortion
# full detector frame (width, height) at downsample scale 1, by camera family
FULL_FRAME = {"N": (5120, 3840), "F": (5120, 3840), "R": (5120, 3840), "Z": (1648, 1200)}
# 0.97.0 (Christian, 12 Nov 2026: "Add z026 and z100 to chal rocks and seitah overlook"): 26 and 100 mm join the zooms
# RPP aligns.  Neither has a focus model: their bin cameras start from the label model and refine in the block (as
# 48-110 mm did before their first joint); they carry ties between the other zooms.  A site takes them only when its
# "zcam" list names them.
ZCAM_ZOOMS = (26, 34, 48, 63, 79, 100, 110)
ZCAM_ZOOMS_WITH_JOINT = (34, 48, 63, 79, 110)       # the zooms with a joint and a focus model
# the two Mastcam-Z focus (backlash) states: "backlash" is the high-focal-length state every image is in unless the
# low-backlash list or its own focal fit puts it in the "regular" (low-focal-length, label-like) state
ZCAM_STATES = ("backlash", "regular")
ZCAM_DEFAULT_STATE = "backlash"
# 0.93.5 (Christian, 22 Oct): 110 mm (the end of the zoom's mechanical range) has no backlash state - its images are
# "single": the low-backlash lists never apply, no regular state is derived or checked, its frames anchor the
# per-state corrections of the other zooms (they tie to them through the block's points without a state of their own)
# 0.97.0: 26 mm keeps the default (high) state like any frame off the low list - the zoom can only have come down to
# it, and the low lists cover 27-109 mm; it is not "single", so nothing anchors on it.  100 mm has both states.
ZCAM_SINGLE_STATE_ZOOMS = (110,)
ZCAM_SINGLE_STATE = "single"


def zcam_key_zoom(key: Any) -> Optional[int]:
    """``"ZL034"`` / ``"ZR110_F01234_2_reg@block"`` -> 34 / 110; None for a key that is not a Mastcam-Z camera."""
    k = str(key)
    try:
        return int(k[2:5]) if k.startswith("Z") and k[1:2] in ("L", "R") else None
    except ValueError:
        return None


def is_single_state(key: Any) -> bool:
    """Whether a Mastcam-Z camera key or eye group (``ZL110``) is of a zoom without backlash states."""
    return zcam_key_zoom(key) in ZCAM_SINGLE_STATE_ZOOMS


def zcam_focus_below(key: Any) -> bool:
    """0.94.4 (Christian, 26 Oct): a Mastcam-Z bin camera of frames whose focus came into place from below -
    ``_fb`` in its key (``ZL034_F01254_fb``, ``ZL034_F01254_fb_reg@block``)."""
    return "fb" in str(key).split("@", 1)[0].split("_")[1:]


def zcam_state(key: Any, spec: Optional[Dict[str, Any]] = None) -> str:
    """The focus state of a Mastcam-Z camera (one rule for the block reports, the joints and the checks, 0.93.5):
    ``"single"`` at a single-state zoom (110 mm), else the camera's own ``backlash_state`` when it has one, else
    ``"regular"`` for a key ending in ``_reg`` (``<bin>_reg``, ``<bin>_2_reg``), else ``"backlash"``."""
    if is_single_state((spec or {}).get("group") or key):
        return ZCAM_SINGLE_STATE
    st = (spec or {}).get("backlash_state")
    if st in ZCAM_STATES:
        return st
    return "regular" if str(key).split("@", 1)[0].endswith("_reg") else ZCAM_DEFAULT_STATE
TOL = 1e-12


@dataclass(frozen=True)
class Form:
    """One frozen form.  ``held_zero``: parameters held at 0 in the model and in every adjustment;
    ``temperature``: the parameters that are linear in temperature; ``sol``: what moves with sol."""
    name: str
    families: Tuple[str, ...]
    colmap_model: str
    param_names: Tuple[str, ...]
    frame: Tuple[int, int]
    held_zero: Tuple[str, ...]
    temperature: Tuple[str, ...]
    sol: Tuple[str, ...]
    focus: Tuple[str, ...]
    description: str

NAVCAM = Form(
    name="navcam", families=("N",), colmap_model="THIN_PRISM_FISHEYE", param_names=NAVCAM_PARAMS,
    frame=FULL_FRAME["N"], held_zero=("sx1", "sy1"),
    temperature=("fx", "fy", "k1", "rig_rotation"), sol=("early_mission", "rig_drift"), focus=(),
    description=("THIN_PRISM_FISHEYE at 5120 x 3840, sx1 = sy1 = 0; fx, fy in ppm/degC and k1 per degC about T0; "
                 "fx, fy, cx, cy offsets before early_mission.before_sol; NL is the rig reference (it keeps the label "
                 "CAHVORE pointing and position); the rig rotation drifts linearly in sol and - 0.99.11, the rig_T form "
                 "- in temperature (pitch, yaw, roll mdeg/degC), cx and cy constant.  The pp_T form of 0.99.10 and "
                 "before (cx, cy in px/degC, no rig temperature term) is still read"))

HAZCAM = Form(
    name="hazcam", families=("F", "R"), colmap_model="THIN_PRISM_FISHEYE", param_names=NAVCAM_PARAMS,
    frame=FULL_FRAME["F"], held_zero=("sx1", "sy1"),
    temperature=("fx", "fy", "cx", "cy", "k1"), sol=("early_mission", "rig_drift"), focus=(),
    description="the Navcam form for the front (F) and rear (R) Hazcams; shipped as start models (not calibrated)")

ZCAM = Form(
    name="zcam", families=("Z",), colmap_model="FULL_OPENCV", param_names=FULL_OPENCV_PARAMS,
    frame=FULL_FRAME["Z"], held_zero=("k3", "k4", "k5", "k6"),
    temperature=(), sol=(), focus=("fx", "fy", "cx", "cy"),
    description=("FULL_OPENCV at 1648 x 1200 with k3 = 0 held (zcam-v2, 0.91: p1, p2 refined per eye, constant over "
                 "focus); one calibration per zoom: fx, fy lines in focus count per eye and backlash state (a + b "
                 "(focus - reference_focus)), the principal point per the pp terms, k1, k2, p1, p2 constant; no "
                 "temperature term"))

# the line form of each Mastcam-Z focus parameter in a block: what of p = a + b (focus - ref) is fitted
#   "common"        b shared by every "common" parameter of the eye (fx and fy: one df/dfocus per eye), a fitted each;
#   "constant"      b = 0, a fitted (k1, k2: one value per eye and block);
#   "pinned"        a = the model's pp0 (ZR cx: the level is the rig's), b = 0;
#   "pinned_slope"  a = the model's pp0, b fitted (ZR cy: the right-minus-left boresight moves a little with focus).
# ZL's cx, cy are not on lines (held at the model's pp0: the reference eye).
ZCAM_LINE_FORM = {"ZL": {"fx": "common", "fy": "common", "k1": "constant", "k2": "constant", "p1": "constant", "p2": "constant"},
                  "ZR": {"fx": "common", "fy": "common", "cx": "pinned", "cy": "pinned_slope",
                         "k1": "constant", "k2": "constant", "p1": "constant", "p2": "constant"}}
ZCAM_LINE_PARAMS = {"ZL": ("fx", "fy", "k1", "k2", "p1", "p2"), "ZR": ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2")}
ZCAM_FORM_ID = "zcam-v2"                 # 0.91: p1, p2 refined (zcam-v1 held them at 0; its files still load)
ZCAM_LINE_FORMS = ("free", "common", "constant", "pinned", "pinned_slope")
ZCAM_MAX_P = 5e-3                        # |p1|, |p2| beyond this is not a lens (Rochette 20 Oct: 7.5e-4, 4.2e-4)
# 0.95.0 (Christian, 27 Oct: "the focal length is not curved over focus; different sequences sit at different linear
# offsets with the same slope"): each sequence (block, sol, sequence) of an eye sits at an intercept offset on fx
# (fy x the aspect) on top of the eye's line, in the Mastcam-Z joint (rpp_studies.calibration.ztied) and the blocks' line refit
# (rover_photogrammetry.sfm.zcam); drawn to 0 with an sd of SEQ_OFFSET_SD x f; a sequence with fewer than MIN_SEQ_IMAGES frames or
# MIN_SEQ_OBS observations holds its offset at 0.  Needs sequence bins (zcam_bin_by "sequence")
SEQ_OFFSET_SD = 0.005
MIN_SEQ_IMAGES = 5
MIN_SEQ_OBS = 500

# 0.93 (Christian, 22 Oct): Mastcam-Z distortion terms held at fixed values per zoom and eye, in the blocks, the
# image priors and the Mastcam-Z joint.  34 mm: k2 (ZL +0.5, ZR +0.6 - the 22 Oct joint fitted +0.484 +- 0.010 and
# +0.615 +- 0.009, k1 and k2 correlating 0.98 over the frame); p1, p2 vary at 34 and 48 mm.  63, 79, 110 mm: k2, p1,
# p2 = 0 (the narrow fields cannot separate them from k1, the principal point and the rig).
_NARROW_FIXED = {"k2": 0.0, "p1": 0.0, "p2": 0.0}
ZCAM_FIXED_TERMS: Dict[int, Dict[str, Dict[str, float]]] = {
    # 0.95.1 (Christian, 29 Oct): ZL stays 0.5 (last free fit 0.484: "they are not significant, so the important thing
    # is just that they are held at a reasonable value until there is evidence of another significant value")
    34: {"ZL": {"k2": 0.5}, "ZR": {"k2": 0.6}},
    # 0.95.1 (Christian, 29 Oct: "for all zooms, hold k2 at its last fit value rounded down to the lowest tenth ... We
    # don't want the k1/k2 degeneracy getting into the rig refinement"): 48 mm last fitted 1.474 / 1.430 (28 Oct)
    48: {"ZL": {"k2": 1.4}, "ZR": {"k2": 1.4}},
    63: {"ZL": dict(_NARROW_FIXED), "ZR": dict(_NARROW_FIXED)},
    79: {"ZL": dict(_NARROW_FIXED), "ZR": dict(_NARROW_FIXED)},
    100: {"ZL": dict(_NARROW_FIXED), "ZR": dict(_NARROW_FIXED)},     # 0.97.0: as 79 mm (26 mm: nothing held yet)
    # 1 Nov (Christian: "hold z110 k1 at zero for now and test if k1 is significant"): the 1 Nov joint fitted k1 +0.42 /
    # +0.39 (79 mm: -0.23) with fy / fx 0.993 - at 6 deg the field cannot separate k1 from the far-field geometry;
    # the joint's distortion tests free k1 alone (delta chi2, curve change)
    110: {"ZL": dict(_NARROW_FIXED, k1=0.0), "ZR": dict(_NARROW_FIXED, k1=0.0)},
}


def zcam_fixed_terms(group: str) -> Dict[str, float]:
    """The distortion terms held at fixed values for a Mastcam-Z camera key (``ZL034``, ``ZR110_F02312_reg`` ...):
    {name: value}, {} when none (:data:`ZCAM_FIXED_TERMS`)."""
    g = str(group)
    if not g.startswith("Z") or len(g) < 5:
        return {}
    try:
        zoom = int(g[2:5])
    except ValueError:
        return {}
    return dict((ZCAM_FIXED_TERMS.get(zoom) or {}).get(g[:2]) or {})


_FITTED_CACHE: Dict[Any, Dict[str, Any]] = {}


def zcam_fitted_terms(group: str) -> Tuple[str, ...]:
    """1.1.0 (pf3): the terms of :func:`zcam_fixed_terms` that the zoom's model in use fitted (its eye's
    ``distortion.fitted``, written by a Mastcam-Z joint run with them free) - () when none or no model."""
    g = str(group)
    if not g.startswith("Z") or len(g) < 5 or not g[2:5].isdigit():
        return ()
    try:
        from . import models as _models
        f = _models.zcam_file(int(g[2:5]))
        key = (str(f), f.stat().st_mtime_ns if f.is_file() else None)
        if key not in _FITTED_CACHE:
            _FITTED_CACHE[key] = _models.load_zcam(int(g[2:5])) or {}
        m = _FITTED_CACHE[key]
    except Exception:                                    # noqa: BLE001 - no model: the zoom's fixed values
        return ()
    cams = m.get("cameras") or {}
    e = cams.get(g[:5]) or {}
    return tuple(sorted(set((e.get("distortion") or {}).get("fitted") or ()) & set(zcam_fixed_terms(g))))


def apply_zcam_fixed_terms(cam: Dict[str, Any], group: str, fitted: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Set a Mastcam-Z ``project.cameras`` dict's fixed terms (:func:`zcam_fixed_terms`) to their values and add them
    to its ``fixed_params`` (changed in place and returned).  1.1.0 (pf3): the terms the zoom's model in use fitted
    (``fitted``, default :func:`zcam_fitted_terms`) stay held but at the camera's own value - the model's - not the
    zoom's fixed one."""
    fx = zcam_fixed_terms(group)
    if not fx:
        return cam
    keep = set(zcam_fitted_terms(group) if fitted is None else fitted)
    names = list(PARAM_NAMES.get(str(cam.get("model")), FULL_OPENCV_PARAMS))
    p = list(map(float, cam["params"]))
    for n, v in fx.items():
        if n in keep:
            continue
        if n in names and names.index(n) < len(p):
            p[names.index(n)] = float(v)
    fixed = set(cam.get("fixed_params") or []) | set(fx)
    cam["params"] = p
    cam["fixed_params"] = [n for n in names if n in fixed]
    cam["free_params"] = [n for n in (cam.get("free_params") or []) if n not in fx]
    cam["fixed_terms"] = {n: (p[names.index(n)] if n in keep and n in names and names.index(n) < len(p) else v)
                          for n, v in fx.items()}
    if keep:
        cam["fixed_terms_from_model"] = sorted(keep)
    return cam


FORMS = {"navcam": NAVCAM, "hazcam": HAZCAM, "zcam": ZCAM}


def form_for(family: str) -> Form:
    """The form of a camera family letter (N, F, R, Z)."""
    fam = str(family)[:1].upper()
    for f in FORMS.values():
        if fam in f.families:
            return f
    raise ValueError(f"no camera form for family {family!r} (N, F, R or Z)")


def _param(model: Dict[str, Any], name: str) -> Optional[float]:
    names = list(model.get("param_names") or PARAM_NAMES.get(str(model.get("model")), ()))
    p = model.get("params") or []
    if name in names and names.index(name) < len(p):
        return float(p[names.index(name)])
    return None


# 1.2.1.dev19: every entry a camera or rig file may hold.  The studies fit the models and write these files, the core uses them, and
# a term that the core did not know was dropped without a word: the early-mission offsets (October), the deck's baseline
# (November), the Sun terms (1.1.5).  So a new term gets its name here with the code that applies it; until that is written it
# goes into NOT_APPLIED, and an alignment refuses a file that has it (:func:`rover_photogrammetry.pipeline.check_camera_models`).
_RECORD = ("family", "form", "convention", "source", "note", "previous", "verification", "file")
CAMERA_ENTRIES = _RECORD + ("model", "width", "height", "param_names", "params", "thermal", "early_mission", "eye", "pixel_origin",
                            "distortion", "fixed_params", "free_params", "sd", "sd_params", "sd_source", "covariance", "fit",
                            "rig_thermal")
RIG_ENTRIES = _RECORD + ("R_sensor_from_ref", "t_sensor_from_ref_m", "t_sensor_from_ref", "translation", "drift", "thermal", "sun",
                         "sensor", "ref", "baseline_m", "rotvec_rad", "sd_mdeg", "translation_source", "translation_fit",
                         "translation_joint", "translation_deck", "yaw_constant", "yaw_model", "rig_test", "camera_correction_mdeg",
                         "deck_law", "deck_stereo_scale")
# a Mastcam-Z focus model: the file, its rig, an eye, the parts of an eye that move a camera, and one focus line
ZCAM_ENTRIES = _RECORD + ("cameras", "rig", "state", "zoom_mm", "pixel_mm", "calibration", "start_note", "stereo", "units")
ZCAM_RIG_ENTRIES = _RECORD + ("R_sensor_from_ref", "t_sensor_from_ref", "baseline_m", "rotvec_mdeg", "sd_rotvec_mdeg", "sd_baseline_mm",
                              "baseline_vs_cahv", "blocks", "per_block", "residuals", "translation_source", "translation_change_mm",
                              "translation_sd_mm", "translation_deck")
ZCAM_EYE_ENTRIES = _RECORD + ("f0_px", "slope_px_per_count", "aspect", "reference_focus", "focus_range", "pp0_px", "pp", "lines",
                              "distortion", "thermal", "trend", "regular_ratio", "regular_ratio_note", "regular_ratio_groups",
                              "regular_pp_offset_px", "regular_pp_offset", "focus_below_offset_px", "focus_below", "focus_state",
                              "sequence_offsets", "label_f0_px", "label_slope_px_per_count", "f0_sd_px", "f0_uncertainty", "f0_note",
                              "fit_rms_px", "n_bins")
ZCAM_PART_ENTRIES = {"pp": _RECORD + ("cx_px_per_count", "cy_px_per_count", "early"),
                     "lines": _RECORD + ("backlash", "regular", "reference_focus"),
                     "distortion": _RECORD + ("names", "params", "sd", "fitted"),
                     "thermal": _RECORD + ("T0_degC", "f_px_per_degC", "sensor"),
                     "trend": _RECORD + ("f_px_per_sol", "sol0", "sol_range", "sd_px_per_sol")}
ZCAM_LINE_ENTRIES = ("a", "b", "sd_a", "sd_b", "form", "derived", "c_per_degC", "T0_degC", "note")
# ... and the terms inside the parts that move a camera or turn a rig: a number under a name that is not here is an error, a note may stand there
PART_TERMS = {"thermal": ("ppm_per_degC", "fx_ppm_per_degC", "fy_ppm_per_degC", "cx_px_per_degC", "cy_px_per_degC", "k1_per_degC"),
              "early_mission": tuple(f"d{t}_px" for t in INTRINSIC_CORE)}
RIG_PART_TERMS = {"thermal": tuple(f"{a}_mdeg_per_degC" for a in ("pitch", "yaw", "roll")),
                  "drift": tuple(f"{a}{e}_mdeg_per_sol" for a in ("pitch", "yaw", "roll") for e in ("", "_early"))}
# numbers there that are no term: what the programs of rpp_studies.calibration write beside the terms (fit, tied, deck_rig, hazfit)
PART_RECORDS = {"thermal": ("T0_degC",), "early_mission": ("before_sol", "z", "p_value", "p_value_all", "early_images"),
                "sun": ("height0", "lmst0_h", "dT0_degC"),
                "drift": ("sol0", "knot_sol", "knot_ref", "knot_sol_range", "sol_range", "T_mean_degC", "blocks", "stations", "fitted_mdeg_per_1000sol")
                + tuple(f"{a}_{e}" for a in ("pitch", "yaw", "roll") for e in ("fit_mdeg_per_sol", "se", "early_se", "p", "Q2", "tau_mdeg",
                                                                             "level_mdeg", "at_sol0_mdeg", "T_mdeg_per_degC", "T_se"))}
RIG_TRANSLATIONS = ("cahv", "fitted", "deck")        # what "translation" may say: "cahv", or no word, keeps the labels' baseline
NOT_APPLIED = {"entrance_pupil": "the entrance pupil that moves with the angle off the axis (rover_photogrammetry.calib.pupil): the parameters are those "
                                 "of a camera with it, and the alignment takes the camera as one with a fixed center"}


def unknown_entries(model: Dict[str, Any], entries: Tuple[str, ...]) -> List[str]:
    """The entries of a model file that this version has no name for: it would leave them out without a word."""
    return [f"entry {k!r}: this version does not know it, so it would not be applied (rover_photogrammetry.calib.forms)"
            for k in model if k not in entries and k not in NOT_APPLIED]


def _holds_a_number(v: Any) -> bool:
    if isinstance(v, (dict, list, tuple)):
        return any(_holds_a_number(x) for x in (v.values() if isinstance(v, dict) else v))
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def unknown_terms(part: str, d: Any, known: Tuple[str, ...]) -> List[str]:
    """The same inside one part of a file: numbers, also in a list or a part of the part, under a name that is neither among ``known``
    nor in :data:`PART_RECORDS`; sd_ and se_ are records.  Until this check looked at the unit in the name alone, ``bend`` or
    ``yaw_mdeg_per_sol2`` was left out without a word."""
    known = tuple(known) + PART_RECORDS.get(part, ())
    return [f"{part}.{k}: this version does not know the term, so it would not be applied (rover_photogrammetry.calib.forms)"
            for k, v in (d if isinstance(d, dict) else {}).items() if k not in known and not k.startswith(("sd_", "se_")) and _holds_a_number(v)]


def not_applied(model: Dict[str, Any]) -> List[str]:
    """What a camera file holds that this version knows and its alignment does not apply (:data:`NOT_APPLIED`)."""
    from .pupil import pupil_of
    return [f"{k}: {why}" for k, why in NOT_APPLIED.items() if (pupil_of(model) if k == "entrance_pupil" else model.get(k))]


def validate_camera(model: Dict[str, Any], form: Form = NAVCAM) -> List[str]:
    """Problems of a Navcam / Hazcam camera file against ``form`` (empty: it follows the form)."""
    out: List[str] = unknown_entries(model, CAMERA_ENTRIES)
    out += [x for part, known in PART_TERMS.items() for x in unknown_terms(part, model.get(part), known)]
    out += [f"early_mission.applied_terms: {t!r} is not one of {', '.join(INTRINSIC_CORE)}, so it would not be applied"
            for t in (model.get("early_mission") or {}).get("applied_terms") or () if t not in INTRINSIC_CORE]
    if model.get("model") != form.colmap_model:
        out.append(f"model {model.get('model')!r}, the form is {form.colmap_model}")
    if (int(model.get("width") or 0), int(model.get("height") or 0)) != form.frame:
        out.append(f"frame {model.get('width')}x{model.get('height')}, the form is {form.frame[0]}x{form.frame[1]}")
    names = tuple(model.get("param_names") or ())
    if names and names != form.param_names:
        out.append(f"param_names {names} differ from the form's {form.param_names}")
    if len(model.get("params") or []) != len(form.param_names):
        out.append(f"{len(model.get('params') or [])} params, the form has {len(form.param_names)}")
    for n in form.held_zero:
        v = _param(model, n)
        if v is None:
            out.append(f"no {n} parameter")
        elif abs(v) > TOL:
            out.append(f"{n} = {v:+.3g}, the form holds it at 0")
    if not isinstance(model.get("thermal"), dict):
        out.append("no thermal entry (fx, fy ppm/degC, cx, cy px/degC, k1 per degC about T0_degC)")
    else:
        th = model["thermal"]
        for k in ("T0_degC", "fx_ppm_per_degC", "fy_ppm_per_degC"):
            if k not in th:
                out.append(f"thermal.{k} missing")
    rig_th = model.get("rig_thermal")
    if rig_th:
        out.append("a rig temperature term in a camera file: it belongs in the rig file (thermal, the rig_T form)")
    return out


NAVCAM_FORMS = ("rig_T", "pp_T")


def navcam_form(cameras: Dict[str, Dict[str, Any]], rig: Optional[Dict[str, Any]]) -> str:
    """0.99.11: the way a Navcam model set ({"NL": camera file, "NR": ...} and the rig file) carries the stereo
    temperature change: ``"rig_T"`` (the rig's ``thermal`` rates, no principal-point slopes), ``"pp_T"`` (principal-point
    slopes, no rig rates), ``"none"`` (neither) or ``"both"`` (each - the change counted twice: not a valid set)."""
    pp = any(abs(float(((c or {}).get("thermal") or {}).get(k) or 0.0)) > TOL
             for c in (cameras or {}).values() for k in ("cx_px_per_degC", "cy_px_per_degC"))
    th = (rig or {}).get("thermal") or {}
    rt = isinstance(th, dict) and any(abs(float(th.get(f"{a}_mdeg_per_degC") or 0.0)) > TOL for a in ("pitch", "yaw", "roll"))
    return "both" if (pp and rt) else "rig_T" if rt else "pp_T" if pp else "none"


def validate_rig(rig: Dict[str, Any]) -> List[str]:
    """Problems of a stereo rig file (``R_sensor_from_ref``, translation, ``drift`` rates in sol; 0.99.11: the rig_T
    form's ``thermal`` rates - pitch, yaw, roll mdeg/degC about T0_degC)."""
    out: List[str] = unknown_entries(rig, RIG_ENTRIES)
    out += [x for part, known in RIG_PART_TERMS.items() for x in unknown_terms(part, rig.get(part), known)]
    if rig.get("translation") not in (None,) + RIG_TRANSLATIONS:      # as on 6 Nov 2026: a word that rig_at did not know, 0.76 mm of baseline
        out.append(f"translation {rig['translation']!r} is not one of {', '.join(RIG_TRANSLATIONS)}: the blocks would keep the labels' baseline")
    R = rig.get("R_sensor_from_ref")
    if not (isinstance(R, list) and len(R) == 3 and all(isinstance(r, list) and len(r) == 3 for r in R)):
        out.append("R_sensor_from_ref is not a 3 x 3 matrix")
    if rig.get("t_sensor_from_ref_m") is None and rig.get("t_sensor_from_ref") is None:
        out.append("no translation (t_sensor_from_ref_m)")
    th = rig.get("thermal")
    if th is not None and not isinstance(th, dict):
        out.append("thermal is not a dict of <angle>_mdeg_per_degC rates")
    elif isinstance(th, dict) and any(th.get(f"{a}_mdeg_per_degC") for a in ("pitch", "yaw", "roll")):
        if "T0_degC" not in th:
            out.append("thermal.T0_degC missing (the temperature of the file's rotation)")
        for a in ("pitch", "yaw", "roll"):
            v = th.get(f"{a}_mdeg_per_degC")
            if v is not None and not isinstance(v, (int, float)):
                out.append(f"thermal.{a}_mdeg_per_degC is not a number")
    sun = rig.get("sun")                                # 1.2.1: the Sun terms (<angle>_<term>_mdeg)
    if sun is not None and not isinstance(sun, dict):
        out.append("sun is not a dict of <angle>_<term>_mdeg")
    elif isinstance(sun, dict):
        from .constrain import SUN_DT0_DEGC, SUN_HEIGHT0, SUN_LMST0_H, SUN_TERMS
        keys = [f"{a}_{t}_mdeg" for a in ("pitch", "yaw", "roll") for t in SUN_TERMS]
        if any(sun.get(k) for k in keys) and (sun.get("height0"), sun.get("lmst0_h")) != (SUN_HEIGHT0, SUN_LMST0_H):
            out.append(f"sun.height0, sun.lmst0_h (the Sun of the file's rotation) must be {SUN_HEIGHT0}, {SUN_LMST0_H}")
        if any(sun.get(f"{a}_dT_mdeg") for a in ("pitch", "yaw", "roll")) and sun.get("dT0_degC") != SUN_DT0_DEGC:     # 1.2.1.dev10
            out.append(f"sun.dT0_degC (right less left camera temperature of the file's rotation) must be {SUN_DT0_DEGC}")
        out += [f"sun.{k} is not a number" for k in keys if sun.get(k) is not None and not isinstance(sun[k], (int, float))]
        out += unknown_terms("sun", sun, tuple(keys))                                                        # 1.2.1.dev19
    dr = rig.get("drift")
    if dr is not None and not isinstance(dr, dict):
        out.append("drift is not a dict of <angle>_mdeg_per_sol rates")
    if isinstance(dr, dict) and "sol0" not in dr:
        out.append("drift.sol0 missing")
    return out


def validate_zcam(model: Dict[str, Any]) -> List[str]:
    """Problems of a Mastcam-Z focus-model file (one zoom, ``cameras`` ZL<zoom>, ZR<zoom>)."""
    cams = model.get("cameras")
    if not isinstance(cams, dict) or not cams:
        return ["no cameras"]
    out: List[str] = unknown_entries(model, ZCAM_ENTRIES) + [f"rig: {x}" for x in unknown_entries(model.get("rig") or {}, ZCAM_RIG_ENTRIES)]
    for g, c in cams.items():
        out += [f"{g}: {x}" for x in unknown_entries(c, ZCAM_EYE_ENTRIES)]
        out += [f"{g} {part}: {x}" for part, known in ZCAM_PART_ENTRIES.items() for x in unknown_entries(c.get(part) or {}, known)]
        out += [f"{g} {st} {n}: {x}" for st in ZCAM_STATES for n, e in ((c.get("lines") or {}).get(st) or {}).items()
                if isinstance(e, dict) for x in unknown_entries(e, ZCAM_LINE_ENTRIES)]
        if not str(g).startswith("Z") or len(str(g)) != 5:
            out.append(f"{g}: not a Mastcam-Z eye and zoom (ZL034 ...)")
        dist = c.get("distortion") or {}
        names, params = list(dist.get("names") or []), list(dist.get("params") or [])
        for n in ("k3", "k4", "k5", "k6"):
            if n in names and abs(float(params[names.index(n)])) > TOL:
                out.append(f"{g}: distortion {n} = {params[names.index(n)]:+.3g}, the form holds it at 0")
        for n in ("p1", "p2"):
            if n in names and abs(float(params[names.index(n)])) > ZCAM_MAX_P:
                out.append(f"{g}: distortion {n} = {params[names.index(n)]:+.3g}, beyond {ZCAM_MAX_P:g}")
        lines = c.get("lines") or {}
        for st in ZCAM_STATES:
            ln = lines.get(st) or {}
            for n in ("k3",):
                e = ln.get(n)
                if isinstance(e, dict) and (abs(float(e.get("a") or 0.0)) > TOL or abs(float(e.get("b") or 0.0)) > TOL):
                    out.append(f"{g}: {st} line for {n} is not 0, the form holds it at 0")
            for n in ("p1", "p2", "k1", "k2"):
                e = ln.get(n)
                if isinstance(e, dict) and abs(float(e.get("b") or 0.0)) > TOL:
                    out.append(f"{g}: {st} line for {n} has a focus slope, the form keeps it constant")
            for n in ("fx", "fy"):
                if lines and n not in ln and not (st == "regular" and is_single_state(g)):   # 0.94.0: 110 mm
                    out.append(f"{g}: no {st} line for {n}")
        th = c.get("thermal") or {}
        if float(th.get("f_px_per_degC") or 0.0):
            out.append(f"{g}: thermal.f_px_per_degC = {th['f_px_per_degC']}, the form has no temperature term")
        for st in ZCAM_STATES:
            for n, e in (lines.get(st) or {}).items():
                if isinstance(e, dict) and e.get("c_per_degC"):
                    out.append(f"{g}: {st} {n} has a temperature term, the form has none")
        if c.get("trend"):
            out.append(f"{g}: a sol trend, the form has none")
        if "pp0_px" not in c:
            out.append(f"{g}: no pp0_px (the principal point at the reference focus)")
    return out


def validate(model: Dict[str, Any], kind: Optional[str] = None) -> List[str]:
    """Problems of a model file (``kind``: "camera", "rig" or "zcam"; guessed from the keys when None)."""
    if kind is None:
        kind = "zcam" if "cameras" in model else ("rig" if "R_sensor_from_ref" in model else "camera")
    if kind == "zcam":
        return validate_zcam(model)
    if kind == "rig":
        return validate_rig(model)
    return validate_camera(model, HAZCAM if str(model.get("family", "N")) in ("F", "R") else NAVCAM)


def zcam_line_form(eye: str, params: Optional[Sequence[str]] = None) -> Dict[str, str]:
    """{param: form} of a Mastcam-Z eye (``"ZL"`` / ``"ZR"`` or a group ``"ZR034"``) for ``params`` (default the
    eye's :data:`ZCAM_LINE_PARAMS`)."""
    e = str(eye)[:2]
    base = ZCAM_LINE_FORM.get(e, {})
    ps = tuple(params) if params else ZCAM_LINE_PARAMS.get(e, ("fx", "fy"))
    return {pn: str(base.get(pn, "free")) for pn in ps}
