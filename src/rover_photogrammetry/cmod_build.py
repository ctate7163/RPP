"""
``rpp cmod build``: RPP's camera model for one Mars 2020 product, as a CAHVOR / CAHVORE in ``<product name>.cahvor``:
as a file of JPL's ``cmod`` library, and like the ``GEOMETRIC_CAMERA_MODEL`` group of a PDS label.

For people who want the camera models and nothing else: it reads the product's label only (no image, no mask
model, no COLMAP, no GPU) and needs the base install (numpy, scipy, pdr).

What it does, for a Navcam, Hazcam or Mastcam-Z product:

1. the label gives the instrument and eye, the sol, the camera temperature, the Mastcam-Z zoom and focus motor count,
   the downsampling and the subframe;
2. RPP's model for that camera (``rpp cmods``: the Navcam / Hazcam law at the temperature and sol; the Mastcam-Z
   zoom model at the focus count and backlash state) gives the intrinsics in the product's own pixels;
3. a CAHVOR (Mastcam-Z) or CAHVORE (Navcam: the general type 3; Hazcam: the fish-eye type 2) is fitted to it over the
   frame, and the fit's residual is reported.  A camera file's entrance pupil goes into the CAHVORE's E as it is;
4. the camera is placed with RPP's own pose in the rover navigation frame (``rover_photogrammetry.mast``, the mast file of the
   camera-model folder): a Navcam through the mast's kinematic chain at the label's azimuth and elevation resolver
   angles and the Navcam temperature (the right camera through the Navcam rig at the sol, the temperature and the
   Sun of the label); a Hazcam at its mount on the body; a Mastcam-Z camera at its zoom's mount on the mast head.  Where the mast file has no
   mount (Mastcam-Z until the head mounts are fitted from the aligned blocks) or the label has no resolver angles,
   the pose is the label's: its position, pointed to agree best with the label model's rays - and the file says so.
   Both differences from the label are reported: the lens model's in pixels after the best rotation, and the pose's.

The reference frame is the label's (``REFERENCE_COORD_SYSTEM_NAME`` / ``_INDEX``, normally the rover navigation
frame).  Pixel coordinates are the label's convention: (0, 0) is the center of the product's first pixel.

    rpp cmod build ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.IMG
    -> ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.cahvor

Read it back with JPL's ``cmod_read``, with mrcal (``mrcal.cameramodel(path)``), with any PDS3 / ODL reader, e.g.
``pvl.load(path)["GEOMETRIC_CAMERA_MODEL"]``, or with :func:`read_cahvor`.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

PathLike = Union[str, Path]
FULL_FRAME = {"N": (5120, 3840), "F": (5120, 3840), "R": (5120, 3840), "Z": (1648, 1200)}
INSTRUMENT_NAMES = {"N": "Navcam", "F": "front Hazcam", "R": "rear Hazcam", "Z": "Mastcam-Z"}
COMPONENTS = (("C", "CENTER"), ("A", "AXIS"), ("H", "HORIZONTAL"), ("V", "VERTICAL"), ("O", "OPTICAL"), ("R", "RADIAL"),
              ("E", "ENTRANCE"), ("T", "MTYPE"), ("P", "MPARM"))
EXTENSION = ".cahvor"
RESEARCH_NOTE = "research product of the Rover Photogrammetry Pipeline (RPP); not a mission product"


class NoModel(ValueError):
    """RPP has no model for this product (the message says why)."""


def _first(v: Any) -> Any:
    return v[0] if isinstance(v, (list, tuple)) and v else v


def frame_geometry(label: Dict[str, Any], family: str, scale: float) -> Dict[str, Any]:
    """The product's place in the detector frame: its size (px), and the offset of its first pixel from the
    full frame's corner in product pixels (``left``, ``top``; FIRST_LINE(_SAMPLE) are 1-based detector coordinates)."""
    from .labels import label_get
    w = int(_first(label_get(label, "IMAGE.LINE_SAMPLES")))
    h = int(_first(label_get(label, "IMAGE.LINES")))
    fs = float(_first(label_get(label, "IMAGE.FIRST_LINE_SAMPLE", "MINI_HEADER.FIRST_LINE_SAMPLE", default=1)) or 1)
    fl = float(_first(label_get(label, "IMAGE.FIRST_LINE", "MINI_HEADER.FIRST_LINE", default=1)) or 1)
    W, H = (int(round(v * scale)) for v in FULL_FRAME[family])
    left, top = int(round((fs - 1) * scale)), int(round((fl - 1) * scale))
    if left + w > W or top + h > H:
        raise ValueError(f"the sub-frame ({w} x {h} at {left}, {top}) does not fit the {W} x {H} detector frame at "
                         f"scale {scale:g}: check the product name's downsample code against the label")
    return {"width": w, "height": h, "left": left, "top": top, "scale": float(scale), "full_width": W, "full_height": H}


def last_calibrated_sol() -> int:
    """The last sol of RPP's site table: no block, and so no calibration, reaches past it."""
    from .waypoints.sites import load_site_table
    return max(int(b) for v in load_site_table()["sites"].values() for _, b in v["sols"])


def rpp_camera(label: Dict[str, Any], name: str, cmods: Optional[PathLike] = None) -> Dict[str, Any]:
    """
    RPP's camera for a product, as COLMAP parameters in the product's own pixels (corner origin):
    {"model", "params", "width", "height", "geometry", "family", "eye", "sol", "source": [lines], "inputs": {...},
    "files": {name: sha12}, "extrapolated": [reasons], "pupil": (e0, e1, e2) in meters or None}.  With a pupil the parameters are those of
    a camera whose rays start ahead of its center (:mod:`rover_photogrammetry.calib.pupil`).  ``name``: the product's file name; ``cmods``: a camera-model
    folder (default the models in use, ``rpp cmods status``).  Raises :class:`NoModel` when RPP has none.
    """
    from . import calib
    from .calib import models as M
    from .calib.pupil import KEY, pupil_of
    from .filenames import parse_filename
    from .labels import camera_temperature, label_float
    fn = parse_filename(Path(name).name)
    fam, eye = fn.family, fn.eye or ""
    if fam not in FULL_FRAME:
        raise NoModel(f"{Path(name).name}: RPP has camera models for the Navcams, the Hazcams and Mastcam-Z, not for "
                      f"instrument {fn.instrument!r}")
    geo = frame_geometry(label, fam, fn.downsample_scale)
    out: Dict[str, Any] = {"family": fam, "eye": eye, "sol": int(fn.sol), "geometry": geo, "source": [], "files": {},
                           "extrapolated": [], "inputs": {"sol": int(fn.sol)}, "pupil": None}
    if fam in ("N", "F", "R"):
        if not M.has_camera_file(fam, eye, cmods):
            raise NoModel(f"no RPP model for the {INSTRUMENT_NAMES[fam]} {eye} in {M._folder(cmods)}")
        model = M.load_camera(fam, eye, cmods)
        T = camera_temperature(label, fam, eye)
        mname, params, applied = calib.camera_at(model, T, fn.sol)
        f = Path(model["file"])
        out["files"][f.name] = M.sha12(f)
        out["inputs"]["camera_temperature_degC"] = T
        th = applied.get("thermal") or {}
        out["source"].append(f"{f.name} at {T if T is not None else 'its reference temperature (the label has none)'}"
                             + (" degC" if T is not None else "") + f", sol {fn.sol}"
                             + (f" (focal scale {th['scale']:.6f} from {th.get('T0_degC', -20):g} degC)" if th else ""))
        if applied.get("early_mission"):
            out["source"].append(f"early-mission offsets applied (before sol {applied['early_mission']['before_sol']:g})")
        if T is None:
            out["extrapolated"].append("no camera temperature in the label: the model is at its reference temperature")
        out["pupil"] = pupil_of(model)
        out["extrapolated"] += [f"the model holds a term that this file does not - {p}" for p in calib.forms.not_applied(model)     # 1.2.1.dev19
                                if not p.startswith(KEY)]                  # the pupil goes into E (build)
    else:
        zoom = fn.zoom_mm
        zm = M.load_zcam(int(zoom), cmods) if zoom else None
        focus = label_float(label, "INSTRUMENT_STATE_PARMS.FOCUS_POSITION_COUNT")
        if zm is None:
            have = sorted(M.zcam_files(cmods))
            raise NoModel(f"no RPP model for Mastcam-Z at {zoom} mm in {M._folder(cmods)} (zooms with a model: "
                          f"{', '.join(str(z) for z in have) or 'none'})")
        if focus is None:
            raise NoModel("the label has no INSTRUMENT_STATE_PARMS.FOCUS_POSITION_COUNT: the Mastcam-Z model needs it")
        if fn.camera_group not in (zm.get("cameras") or {}):
            raise NoModel(f"{fn.camera_group} is not in {Path(zm['file']).name} ({sorted(zm.get('cameras') or {})})")
        from .sfm.backlash import default_found_path, is_focus_from_below, is_low_backlash, load_focus_below, load_low_backlash
        gm = zm["cameras"][fn.camera_group]
        row = {"stem": fn.stem, "sequence": fn.sequence, "sol": fn.sol, "camera_group": fn.camera_group}
        listed = is_low_backlash(row, load_low_backlash(found=default_found_path()))
        # the state that the joint fitted this sequence in, before the lists: some of its low sequences are only on the found list, which
        # is where the blocks ran and nowhere else (27 Dec 2026: 24 of 376, 451 images; 0.3 to 0.9 % in focal length)
        own = (calib.constrain.zcam_sequence(gm, int(fn.sol), fn.sequence) or {}).get("states") or []
        state = calib.focus_state(own == ["regular"] if len(own) == 1 else listed, fn.camera_group)
        mname, params, info = calib.zcam_camera_at(zm, fn.camera_group, focus, state)
        below = bool(gm.get("focus_below_offset_px")) and is_focus_from_below(row, load_focus_below())
        d, words = calib.constrain.zcam_image_offsets(gm, int(fn.sol), fn.sequence, below)
        params[:4] = [float(p + v) for p, v in zip(params[:4], d)]
        f = Path(zm["file"])
        out["files"][f.name] = M.sha12(f)
        low = "low" if state == "regular" else ("single" if calib.forms.is_single_state(fn.camera_group) else "high")
        out["inputs"].update(zoom_mm=int(zoom), focus_position_count=float(focus), backlash_state=low)
        out["source"].append(f"{f.name}: {fn.camera_group} at focus count {focus:g}, backlash state {low}"
                             + (" (the joint's, for this sequence)" if len(own) == 1 else " (the sequence is on RPP's low-state list)" if listed else "")
                             + f"; from its {', '.join(info['lines']) or 'f0 and slope'} lines" + "".join(f"; {x}" for x in words))
        fr = gm.get("focus_range") or [None, None]
        if fr[0] is not None and not (float(fr[0]) <= float(focus) <= float(fr[1])):
            out["extrapolated"].append(f"focus count {focus:g} is outside the calibrated range {fr[0]:g} to {fr[1]:g}")
    last = last_calibrated_sol()
    if fn.sol > last:
        out["extrapolated"].append(f"sol {fn.sol} is after the last calibrated sol ({last})")
    # full frame -> the product's pixels: scaled by the downsampling, the principal point moved by the sub-frame
    params = calib.scaled(mname, params, geo["scale"], -geo["left"], -geo["top"])
    out.update(model=mname, params=[float(v) for v in params], width=geo["width"], height=geo["height"])
    return out


def build(label: Dict[str, Any], name: str, kind: Optional[str] = None, cmods: Optional[PathLike] = None,
          step: Optional[float] = None, pose: str = "rpp") -> Dict[str, Any]:
    """
    RPP's CAHVOR(E) for a product from its label (module docstring).  ``kind``: ``"CAHVOR"`` or ``"CAHVORE"``
    (default: the kind of the label's own model).  Returns {"model" (:class:`rover_photogrammetry.cmod.CameraModel`, in the label's
    reference frame), "fit" (the CAHVOR(E)'s residual against RPP's model, px), "label_difference" (against the
    label's model after the best rotation, px; None when the label has none), "camera" (:func:`rpp_camera`),
    "reference": {...}, "text" (the file's contents)}.
    """
    from dataclasses import replace

    from .cmod import CameraModel, PixelCamera, compare_cameras, fit_to_colmap
    from .labels import label_get
    cam = rpp_camera(label, name, cmods)
    w, h = cam["width"], cam["height"]
    gcm = label_get(label, "GEOMETRIC_CAMERA_MODEL", "GEOMETRIC_CAMERA_MODEL_PARMS")
    lab = CameraModel.from_label(gcm, w, h) if gcm and gcm.get("MODEL_COMPONENT_1") is not None else None
    ltype = str((gcm or {}).get("MODEL_TYPE", "")).upper()
    kind = (kind or (ltype if ltype in ("CAHVOR", "CAHVORE") else ("CAHVORE" if cam["family"] != "Z" else "CAHVOR"))).upper()
    # Christian, 27 Dec 2026: the general type for the Navcams.  The labels' type, a pure fish-eye (2), misses them by up to 4.8 px in the
    # far corners, the general one by 1.5.  For the Hazcams it gains nothing (0.002 px rms)
    mtype = 3 if cam["family"] == "N" else 2
    step = float(step or max(8.0, 48.0 * max(w, h) / 5120.0))
    try:
        fit, rep = fit_to_colmap(cam["model"], cam["params"], w, h, kind, mtype, step=step,
                                 start=lab if (lab is not None and lab.O is not None) else None)
    except Exception:                                            # noqa: BLE001 - a start the fit cannot use
        fit, rep = fit_to_colmap(cam["model"], cam["params"], w, h, kind, mtype, step=step)
    ref = {"name": (gcm or {}).get("REFERENCE_COORD_SYSTEM_NAME"), "index": (gcm or {}).get("REFERENCE_COORD_SYSTEM_INDEX"),
           "solution_id": (gcm or {}).get("REFERENCE_COORD_SYSTEM_SOLN_ID")}
    diff = None
    cmp_ = None
    if lab is not None:
        # RPP's camera against the label's: the rotation that makes their rays agree best, and what is left.  Both without their entrance
        # pupils, which do not act on far points.  The Navcam labels of sols 9 to 242 have one, up to 8 px at 1 m; with it in, only the middle
        # sixth of the frame passed as invertible, and sol 9 read 0.8 px rms in place of 2.8
        far = replace(lab, E=np.zeros(3)) if lab.E is not None else lab
        cmp_ = compare_cameras(PixelCamera.colmap(cam["model"], cam["params"], w, h), PixelCamera.cahv(far), step=step)
        diff = {k: float(cmp_[k]) for k in ("rms_px", "p95_px", "max_px", "rotation_deg", "coverage")}
        diff["center_rms_px"], diff["corner_rms_px"] = float(cmp_["centre_rms_px"]), float(cmp_["corner_rms_px"])
    if cam["pupil"] and fit.E is not None:                       # after the fit, which is to the rays of far points
        fit.E = np.array(cam["pupil"])
    elif cam["pupil"]:
        cam["extrapolated"].append("a CAHVOR has no place for this camera's entrance pupil: " + _pupil_text(cam))
    # 1. RPP's own pose: the mast chain at the label's resolver angles, the rigs and the mounts (rover_photogrammetry.mast)
    from . import mast as MM
    from .labels import camera_temperature
    P: Dict[str, Any] = {"why": "pose label was asked for"}
    mast = MM.load_mast(cmods) if pose == "rpp" else None
    if pose == "rpp":
        P = (MM.camera_pose(mast, cam["family"], cam["eye"], label, cam["sol"], camera_temperature(label, cam["family"], cam["eye"]),
                            cam["inputs"].get("zoom_mm"), cmods) if mast else {"why": "the camera-model folder has no mast file"})
    pointing = None
    if "R" in P:
        model = fit.in_frame(np.asarray(P["R"], float).T, np.asarray(P["C"], float))
        ref = {"name": "ROVER_NAV_FRAME", "index": ref.get("index"), "solution_id": ref.get("solution_id")}
        pose_text = "RPP's own: " + "; ".join(P["source"][1:])
        cam["source"].append("pose: " + P["source"][0])
        cam["files"].update({Path(x).name: _sha12(x) for x in [mast["file"], *P["files"]]})
        cam["extrapolated"] += P["extrapolated"]
        if cmp_ is not None:                                     # how far RPP's pose is from the label's
            _, R_lab_from_ref = lab.camera_frame()
            R_fit = cmp_["R_b_from_a"].T @ R_lab_from_ref        # the label's pointing for RPP's intrinsics
            dR = np.asarray(P["R"], float) @ R_fit.T
            ang = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
            pointing = {"rotation_from_label_arcmin": ang * 60, "center_from_label_mm": (1e3 * (np.asarray(P["C"], float) - np.asarray(lab.C, float))).tolist(),
                        "pixels_at_center": float(np.radians(ang) * abs(cam["params"][0]))}
        pose_kind = "rpp"
    elif lab is not None:
        _, R_lab_from_ref = lab.camera_frame()
        model = fit.in_frame((cmp_["R_b_from_a"].T @ R_lab_from_ref).T, np.asarray(lab.C, float))
        pose_text = ("the label's: position (C) from the label, pointed to agree best with the label model's rays (RPP's own pose "
                     f"is not available: {P['why']})")
        pose_kind = "label"
    else:
        model = fit
        ref = {"name": "CAMERA_FRAME", "index": None, "solution_id": None}
        pose_text = f"none: the model is in its own camera frame, C at 0, A along z ({P['why']}; the label has no camera model)"
        pose_kind = "camera"
    pose = pose_text
    model.width, model.height = w, h
    out = {"model": model, "fit": rep, "label_difference": diff, "camera": cam, "reference": ref, "pose": pose,
           "pose_kind": pose_kind, "pointing": pointing,
           "kind": model.kind, "product": Path(name).stem}
    out["text"] = cahvor_text(out)
    return out


def _sha12(f: PathLike) -> str:
    from .calib.models import sha12
    return sha12(f)


def _pupil_text(cam: Dict[str, Any], deg: float = 48.0, m: float = 2.0) -> str:
    """What a camera's entrance pupil does, in words (48 deg: a Navcam's side edge)."""
    from .calib.pupil import pupil_shift
    th = np.radians(deg)
    s = float(pupil_shift(th, cam["pupil"]))
    return (f"a ray {deg:g} deg off the axis starts {1e3 * s:.2f} mm ahead of the center, which moves a point {m:g} m away by "
            f"{abs(cam['params'][0] * s * np.sin(th) / m):.1f} px")


def _vec(v: Sequence[float], precision: int) -> str:
    return "(" + ",".join(f"{float(x):.{precision}g}" for x in v) + ")"


def cahvor_text(res: Dict[str, Any], precision: int = 12) -> str:
    """The ``.cahvor`` file: comment lines with what the model is and where it comes from, the model as a file of JPL's
    ``cmod`` library (inside a comment, so that a PDS reader passes over it), the same model as a PDS3
    ``GEOMETRIC_CAMERA_MODEL`` group, then ``END``.  JPL's reader looks for "C =", "A =" ... from the top of the file on,
    comments included, so no comment line holds an equals sign."""
    from . import __version__
    m, cam, rep, diff, ref = res["model"], res["camera"], res["fit"], res["label_difference"], res["reference"]
    g = cam["geometry"]
    files = ", ".join(f"{n} {s}" for n, s in cam["files"].items())
    C = ["RPP camera model for " + res["product"],
         RESEARCH_NOTE,
         f"made {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} by RPP {__version__} (rpp cmod build)",
         f"instrument: {INSTRUMENT_NAMES[cam['family']]} {cam['eye']}".rstrip() + f"; sol {cam['sol']}",
         *[f"model: {s}" for s in cam["source"]],
         f"model files: {files}",
         f"pixels: this product's own, {g['width']} x {g['height']}, (0, 0) is the center of its first pixel"
         + (f"; downsampled x{1 / g['scale']:g}" if g["scale"] != 1 else "")
         + (f"; sub-frame at ({g['left']}, {g['top']})" if (g["left"] or g["top"]) else ""),
         f"pose: {res['pose']}",
         f"{m.kind}{'' if m.E is None else f' of type {m.mtype}'} fit to RPP's model over the frame: rms {rep['rms_px']:.3f} px, max {rep['max_px']:.3f} px"]
    if m.E is not None and np.any(m.E):
        C.append("entrance pupil: E is RPP's own, " + _pupil_text(cam))
    if diff:
        C.append(f"lens model against the label's own, after the best rotation: rms {diff['rms_px']:.2f} px, 95 % "
                 f"{diff['p95_px']:.2f} px, max {diff['max_px']:.2f} px")
    pt = res.get("pointing")
    if pt:
        C.append(f"pose against the label's: pointing {pt['rotation_from_label_arcmin']:.2f} arcmin ({pt['pixels_at_center']:.1f} px at "
                 f"the frame center), center {_vec(pt['center_from_label_mm'], 3)} mm")
    for e in cam["extrapolated"]:
        C.append("EXTRAPOLATED: " + e)
    ids = [c for c in COMPONENTS[:4 if m.O is None else (6 if m.E is None else 9)]]
    d = m.to_label_dict(precision)
    C.append("the model stands here twice: for JPL's cmod library and mrcal, and as a PDS label group")
    L = [f"/* {c.replace('=', ':')} */" for c in C] + ["", "/*", m.jpl_text(precision), "*/", ""]
    kv: List[Tuple[str, str]] = [
        ("CALIBRATION_SOURCE_ID", '"RPP_' + __version__ + "_" + "_".join(cam["files"].values()) + '"'),
        ("MODEL_DESC", '"' + RESEARCH_NOTE + '"'),
        ("MODEL_TYPE", m.kind),
        ("MODEL_COMPONENT_ID", "(" + ",".join(f'"{i}"' for i, _ in ids) + ")"),
        ("MODEL_COMPONENT_NAME", "(" + ",".join(f'"{n}"' for _, n in ids) + ")")]
    for k in range(1, len(ids) + 1):
        v = d[f"MODEL_COMPONENT_{k}"]
        kv.append((f"MODEL_COMPONENT_{k}", _vec(v, precision) if isinstance(v, list) else f"{float(v):.{precision}g}"))
    if ref.get("index") is not None:
        idx = ref["index"] if isinstance(ref["index"], (list, tuple)) else [ref["index"]]
        kv.append(("REFERENCE_COORD_SYSTEM_INDEX", "(" + ",".join(str(int(i)) for i in idx) + ")"))
    if ref.get("name"):
        kv.append(("REFERENCE_COORD_SYSTEM_NAME", str(ref["name"])))
    if ref.get("solution_id"):
        kv.append(("REFERENCE_COORD_SYSTEM_SOLN_ID", f'"{ref["solution_id"]}"'))
    L.append("GROUP                            = GEOMETRIC_CAMERA_MODEL")
    L += [f"  {k:<31s}= {v}" for k, v in kv]
    L += ["END_GROUP                        = GEOMETRIC_CAMERA_MODEL", "END", ""]
    return "\n".join(L)


def summary(res: Dict[str, Any]) -> Dict[str, Any]:
    """What :func:`build` found, as JSON-ready values (the ``--json`` file)."""
    from . import __version__
    cam = res["camera"]
    return {"product": res["product"], "rpp_version": __version__, "note": RESEARCH_NOTE, "kind": res["kind"],
            "model": res["model"].to_label_dict(15), "reference": res["reference"], "pose": res["pose"], "pose_kind": res["pose_kind"],
            "pointing_against_label": res["pointing"],
            "instrument": f"{INSTRUMENT_NAMES[cam['family']]} {cam['eye']}".strip(), "inputs": cam["inputs"],
            "geometry": cam["geometry"], "source": cam["source"], "model_files": cam["files"],
            "colmap": {"model": cam["model"], "params": cam["params"], "width": cam["width"], "height": cam["height"],
                       "pixel_origin": "corner of the first pixel",
                       # the parameters belong to it: without it near points are off (rover_photogrammetry.calib.pupil.apply_pupil takes it into account)
                       "entrance_pupil_m": list(cam["pupil"]) if cam["pupil"] else None},
            "fit": {k: v for k, v in res["fit"].items() if isinstance(v, (int, float, str, bool)) or v is None},
            "label_difference": res["label_difference"], "extrapolated": cam["extrapolated"]}


def read_cahvor(path: PathLike):
    """A ``.cahvor`` file as a :class:`rover_photogrammetry.cmod.CameraModel`: ``project(X)`` gives pixels (pixel-center origin) for points
    in the file's reference frame.  Takes RPP's files, those of JPL's ``cmod`` library and of mrcal, and any text with a
    PDS3 ``GEOMETRIC_CAMERA_MODEL`` group (RPP's own before 1.2.1)."""
    from .cmod import CameraModel
    cm = CameraModel.from_jpl_text(Path(path).read_text(encoding="utf-8"))
    if cm is None:
        import pvl

        from .labels import _plain
        cm = CameraModel.from_label(_plain(pvl.load(str(path)))["GEOMETRIC_CAMERA_MODEL"])
    return cm


def build_file(product: PathLike, out_dir: Optional[PathLike] = None, kind: Optional[str] = None,
               cmods: Optional[PathLike] = None, write_json: bool = False, pose: str = "rpp") -> Dict[str, Any]:
    """:func:`build` for a product file (``.IMG`` with its attached label, or a detached label that ``pdr`` reads):
    writes ``<stem>.cahvor`` (and ``<stem>.cahvor.json``) beside it or into ``out_dir``; the result has ``"path"``."""
    from .labels import read_pds
    product = Path(product)
    label, _ = read_pds(product, load_image=False)
    res = build(label, product.name, kind, cmods, pose=pose)
    d = Path(out_dir) if out_dir else product.parent
    d.mkdir(parents=True, exist_ok=True)
    f = d / (product.stem + EXTENSION)
    f.write_text(res["text"], encoding="utf-8", newline="\n")
    res["path"] = f
    if write_json:
        (d / (product.stem + EXTENSION + ".json")).write_text(json.dumps(summary(res), indent=1, default=float), encoding="utf-8")
    return res


def add_parser(sub) -> None:
    p = sub.add_parser("cmod", help="RPP's camera model for a product, as a CAHVOR(E) text file (<product>.cahvor); "
                                    "needs only the product's label, no GPU, mask model or COLMAP")
    p.add_argument("what", choices=("build",))
    p.add_argument("products", nargs="+", help="PDS products (.IMG) or labels of Navcam, Hazcam or Mastcam-Z frames")
    p.add_argument("--out", default=None, help="folder for the .cahvor files (default: beside each product)")
    p.add_argument("--kind", choices=("CAHVOR", "CAHVORE", "cahvor", "cahvore"), default=None,
                   help="the model type written (default: the type of the label's own model - CAHVOR for Mastcam-Z, "
                        "CAHVORE for the Navcams and Hazcams)")
    p.add_argument("--cmods", default=None, help="a camera-model folder (default: the models in use, rpp cmods status)")
    p.add_argument("--pose", choices=("rpp", "label"), default="rpp",
                   help="rpp (default): RPP's own pose - the mast chain at the label's resolver angles, the rigs and the "
                        "mounts; label: the label's position and pointing with RPP's lens model")
    p.add_argument("--json", action="store_true", help="also write <product>.cahvor.json: inputs, residuals, provenance")


def cmd(a) -> int:
    import sys
    rc = 0
    for prod in a.products:
        try:
            res = build_file(prod, a.out, a.kind, a.cmods, a.json, a.pose)
        except NoModel as e:
            print(f"{Path(prod).name}: {e}", file=sys.stderr)
            rc = 2
            continue
        except (OSError, KeyError, ValueError, TypeError) as e:
            print(f"{Path(prod).name}: could not build a model ({type(e).__name__}: {e})", file=sys.stderr)
            rc = 2
            continue
        d = res["label_difference"]
        pt = res["pointing"]
        print(f"{res['path']}: {res['kind']}, pose {res['pose_kind']}, fit rms {res['fit']['rms_px']:.3f} px"
              + (f"; lens against the label's rms {d['rms_px']:.2f} px, max {d['max_px']:.2f} px" if d else "")
              + (f"; pointing {pt['rotation_from_label_arcmin']:.2f} arcmin from the label's" if pt else ""))
        for e in res["camera"]["extrapolated"]:
            print(f"  warning: EXTRAPOLATED - {e}", file=sys.stderr)
    return rc
