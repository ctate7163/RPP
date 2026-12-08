"""
pf3, the post-freeze-3 calibration chain (1.1.0; Christian, 1 Dec 2026).

    "the joint should run all the ecam blocks using the latest model form and parameters from the rover deck joint or
    whichever is the best starting point. Constrain the ncam and hazcam camera, temp, rig, mast and rover parameters.
    After that, run all the zooms in order including 79 and 100. Make sure to free enough parameters so that the points
    at the edge of their fovs fit well."  (08:47)
    "The joints should be separate, and that preferred as long as they give the similar solutions when we run them in
    a circular manor where the deck joint results feed the block joints and vice versal. Study how we should string
    these joints together to best contruct a set a solutions tracable to the six ficudal locations with their mm
    uncertainties ... and trace the solutions and their propagated errors all the way to the hazcam and z34/63/110
    parameters with realistic uncertainties."  (09:01)
    Answers (09:20): the survey sigmas are 1-sigma and independent; the survey's thermal state is a reported
    systematic; the loop puts the block joint's Navcam law into the deck joint (no station realignment); converged
    below 0.2 sigma, at most 3 loops.

The write-up is ``claude/pf3-chain-2026-12-01-...`` in the project.  The chain, loop k = 1, 2, 3:

  deck    the deck joint (joint_ba.py of the deck package, its ALL options) on the Navcam law L(k-1) (--nav-law):
          the Navcam baseline at the survey's scale, the station rigs, the mast chain, the Hazcam mounts and rigs
  report  eod_report.py and all_report.py of that joint: the rig law (all_rig.json), the mast and Hazcam numbers
  rig     deck_rig.py: the deck's rig law and baseline as the start rig S(k) (the rest of L(k-1) copied)
  navcam  calib navcam over every ecam block (--blocks-file), from S(k): the Navcam intrinsics, thermal law and rig
          rotation law (the baseline held at the deck's)
  hazcam  calib hazcam over the blocks with Hazcams, the Navcam held at the new law: the Hazcam intrinsics
  merge   L(k) = S(k) + the Navcam candidate + the Hazcam candidate
  compare every carried parameter of L(k) against L(k-1) and of the deck joint against the one before, in units of its
          realistic sd; converged when all are below 0.2 (--tol)

then once:

(the order since 2 Dec 2026: gauge, errors, zooms, tests, nztest, budget, bartest, finaltests, report)

  gauge   after a loop that did not converge: is the unsettled direction (NL / NR cx against p2 and the mast's pointing)
          one the data let slide?  Then the less significant term is held and the loop goes on (:func:`step_gauge`)

  errors  the deck joint on the final law again: five station jackknifes and two datum variants (AFT1 free; the
          front cluster TDF1-3 alone as the datum); the survey datum propagated in closed form (:func:`datum_cov`)
  zooms   the Mastcam-Z joints, 26 34 48 63 79 100 110 mm, the Navcam and Hazcam held at the final law: each zoom
          with its held distortion terms, then - where the joint's own test of freeing them is significant and moves
          the curve by >= --edge-px - again with them free (--zcam-free); nothing is promoted
  budget  every parameter: value, the statistical sd (the larger of the formal and the jackknife), the datum sd, the
          datum-variant spread, the loop residual, the total; the survey's thermal scale beside it
  tests, nztest, bartest     the tests for paper 2 (:mod:`rpp_studies.calibration.pf3_tests`, tests 1 to 7 and the jackknife)
  finaltests                 tests 8 to 13 (2 Dec 2026): the bar through the label models and their half-pixel terms, the
                             Mastcam-Z baseline by zoom, a free Navcam e0 in the deck joint, the rear Hazcam with its
                             label E, the gauge of NL's cx, the Navcam ray-origin table
  report  report.md

Resumable: ``pf3_status.json`` in ``--out`` records every step; a step done is not run again (``--redo STEP``).

    python -m rpp_studies.calibration.pf3 --root D:\\rover_blocks_f3 --out D:\\rover_blocks_f3\\camera_analysis\\pf3
    python -m rpp_studies.calibration.pf3 ... --status
    python -m rpp_studies.calibration.pf3 ... --dry-run          the commands, nothing run
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

STEPS = ("preflight", "wait", "seed", "loop", "gauge", "errors", "zooms", "tests", "nztest", "budget", "bartest", "finaltests", "report")
# 1.1.0 (2 Dec 2026, the review): zooms before tests (it was after) - the zoom joints are the chain's product and take
# about a day, the tests five or six; and test 1's Mastcam-Z refits then start from this run's zoom models (final_zooms),
# not freeze-3's.  A step is found by its name, so a run under way goes on in the new order
# 1.1.0 (Christian, 1 Dec 2026, 11:20: "include these recommendations so that the run produces the values needed for
# the paper"): tests - the jackknife, tests 1, 2, 4 and 3 (rpp_studies.calibration.pf3_tests); nztest - test 5 after
# the zooms; bartest - test 6, the differential bar, on the final models only
# 1.1.0 (Christian, 2 Dec 2026: "for the Final-stage pf3 tests I would add ..."): finaltests - tests 8 to 13 (the bar
# and the half-pixel terms through the label models, the Mastcam-Z baseline by zoom, a free Navcam e0 in the deck joint,
# the rear Hazcam with its label E, the gauge of the direction that does not converge, the Navcam ray-origin table)
LOOP_STEPS = ("deck", "report", "rig", "navcam", "hazcam", "merge", "compare")
ZOOMS = (26, 34, 48, 63, 79, 100, 110)
TOL_SIGMA = 0.2
MAX_LOOPS = 3
EDGE_PX = 0.1                         # a freed distortion part is adopted when it moves the curve by this much or more
SURVEY_SIGMA_MM = (0.15, 0.15, 0.30)  # per target, RNAV x, y, z; 1-sigma, independent (Christian, 1 Dec)
TARGET_SIGMA_SCALE = {"AFT1": 2.0}    # the top back target (Christian: "the top back fiducal has a larger uncertainty")
# 1.1.3 (Christian, 8 Dec 2026: "AFT1 should get a sigma of 1.5 mm"): the deck self-survey on the sub-pixel detections
# puts AFT1 1.5 mm aft of its survey value (3.7 sd) and x2 leaves it 3.2 of its sigmas off.  The deck joint takes a
# factor per target, so 1.5 mm is x10 of the survey's 0.15 / 0.15 / 0.30 mm: 1.5, 1.5 and 3.0 mm.  pf3 itself (paper
# 2) stays x2; a run takes this form with --target-sigma-scale AFT1=10 (freeze 4's form).
FREEZE4_TARGET_SIGMA_SCALE = {"AFT1": 10.0}
SHAPE_SD_MM = 0.05                    # the images' own precision of a target position (the deck joint's deck points)
ALUMINUM_PPM_PER_C = 23.6             # the survey's thermal scale: a room-temperature survey of an aluminum deck
SURVEY_T_C = 20.0                     # ... assumed (not known): reported as a systematic beside the budget
REF_T_C = -20.0                       # the Navcam law's and the deck joint's reference temperature
MD = 180e3 / np.pi                    # mdeg per rad

# the deck joint's ALL options (eod_pc.base_args of 17 Nov), the data in the deck work folder
DECK_ARGS = ["--free-sep", "--navrig", "station", "--rigrot", "full", "--chain", "both", "--tdf4-free", "--fhaz-shared",
             "--rhaz-shared", "--chain-pos-tilt", "--survey-sigma-mm", "0.15,0.15,0.3", "--target-sigma-scale", "AFT1=2",
             "--chain-angle-scale", "el", "--chain-qT", "--chain-angles", "resolver", "--nav-pp-T", "off"]
DECK_VARIANTS = {"noAFT1": ["--free-targets", "AFT1"], "frontdatum": ["--free-targets", "AFT1,RPFA1,RPFA2"]}


# =========================================================================================== the survey datum
def similarity_design(P_mm: np.ndarray, c0: np.ndarray) -> np.ndarray:
    """(3n, 7): d(target positions)/d(scale ppm, rotation mrad x y z, translation mm x y z) of a small similarity
    about ``c0`` - dP = s 1e-6 (P - c0) + w 1e-3 x (P - c0) + t."""
    D = np.asarray(P_mm, float) - c0
    A = np.zeros((3 * len(D), 7))
    for i, d in enumerate(D):
        A[3 * i:3 * i + 3, 0] = d * 1e-6
        A[3 * i:3 * i + 3, 1:4] = -_skew(d) * 1e-3
        A[3 * i:3 * i + 3, 4:7] = np.eye(3)
    return A


def _skew(v) -> np.ndarray:
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], float)


def parse_sigma_scale(specs: Optional[Sequence[str]]) -> Optional[Dict[str, float]]:
    """``["AFT1=10", "TDF1=2"]`` (or one comma-separated string) -> {"AFT1": 10.0, "TDF1": 2.0}; None for none: the
    pf3 form."""
    if not specs:
        return None
    out: Dict[str, float] = {}
    for part in (specs if not isinstance(specs, str) else [specs]):
        for one in str(part).split(","):
            if not one.strip():
                continue
            n, sep, v = one.partition("=")
            try:
                k = float(v)
            except ValueError:
                k = float("nan")
            if not sep or not n.strip() or not np.isfinite(k) or k <= 0:
                raise SystemExit(f"--target-sigma-scale {one!r}: wanted NAME=FACTOR with a factor above 0 (AFT1=10)")
            out[n.strip()] = k
    return out


def deck_args(scale: Optional[Dict[str, float]] = None) -> List[str]:
    """The deck joint's options with its per-target sigma factors (None: pf3's, AFT1 x2)."""
    if scale is None:
        return list(DECK_ARGS)
    args = list(DECK_ARGS)
    i = args.index("--target-sigma-scale")
    args[i + 1] = ",".join(f"{n}={k:g}" for n, k in scale.items()) or "AFT1=1"
    return args


def survey_sigmas(names: Sequence[str], sigma_mm=SURVEY_SIGMA_MM, scale=None) -> np.ndarray:
    """(n, 3) 1-sigma of each target's surveyed position (mm, RNAV axes)."""
    sc = TARGET_SIGMA_SCALE if scale is None else scale
    return np.array([np.asarray(sigma_mm, float) * float(sc.get(n, 1.0)) for n in names])


def datum_cov(P_mm: np.ndarray, sig_mm: np.ndarray, shape_sd_mm: float = SHAPE_SD_MM) -> Dict[str, Any]:
    """The survey datum's covariance, in closed form: the targets' image-determined shape is fitted to the survey by a
    weighted 7-parameter similarity (weights 1 / (survey sd^2 + shape sd^2)), so a survey error dP moves every
    rover-frame quantity by the similarity x = (A' W A)^-1 A' W dP.  Its covariance is G Cov(dP) G' with G that
    estimator - survey errors only (the images' own noise is in the joints' jackknifes).  Returns {"c0_mm", "cov"
    (7 x 7: scale ppm, rotation mrad x y z, translation mm x y z), "sd", "names"}."""
    P = np.asarray(P_mm, float)
    s2 = np.asarray(sig_mm, float) ** 2
    w = 1.0 / (s2 + shape_sd_mm ** 2)
    c0 = (P * w).sum(0) / w.sum(0)
    A = similarity_design(P, c0)
    W = np.diag(w.ravel())
    N = A.T @ W @ A
    G = np.linalg.solve(N, A.T @ W)
    C = G @ np.diag(s2.ravel()) @ G.T
    return {"c0_mm": c0.tolist(), "cov": C.tolist(), "sd": np.sqrt(np.diag(C)).tolist(),
            "names": ["scale_ppm", "rot_x_mrad", "rot_y_mrad", "rot_z_mrad", "t_x_mm", "t_y_mm", "t_z_mm"]}


def datum_monte_carlo(P_mm: np.ndarray, sig_mm: np.ndarray, n: int = 4000, seed: int = 1,
                      shape_sd_mm: float = SHAPE_SD_MM) -> np.ndarray:
    """The same by drawing survey errors (the check of :func:`datum_cov`): (n, 7) similarities."""
    P = np.asarray(P_mm, float)
    s2 = np.asarray(sig_mm, float) ** 2
    w = 1.0 / (s2 + shape_sd_mm ** 2)
    c0 = (P * w).sum(0) / w.sum(0)
    A = similarity_design(P, c0)
    W = np.diag(w.ravel())
    G = np.linalg.solve(A.T @ W @ A, A.T @ W)
    rng = np.random.default_rng(seed)
    dP = rng.standard_normal((n, P.size)) * np.sqrt(s2.ravel())
    return dP @ G.T


def propagate(kind: str, value, dcov: Dict[str, Any]) -> Optional[np.ndarray]:
    """The datum sd of one quantity: ``kind`` "length" (mm; scale only), "position" (RNAV mm, 3), "rotation" (mdeg, 3;
    the rotation part), or "free" (no datum part - intrinsics, rates in the camera frame)."""
    C = np.asarray(dcov["cov"], float)
    v = np.atleast_1d(np.asarray(value, float))
    if kind == "length":
        return np.abs(v) * 1e-6 * np.sqrt(C[0, 0])
    if kind == "position":
        d = v - np.asarray(dcov["c0_mm"], float)
        J = np.hstack([d[:, None] * 1e-6, -_skew(d) * 1e-3, np.eye(3)])
        return np.sqrt(np.diag(J @ C @ J.T))
    if kind == "rotation":
        return np.sqrt(np.diag(C[1:4, 1:4])) * 1e-3 * MD
    return None


def thermal_scale_ppm(T_deck_C: float = REF_T_C, T_survey_C: float = SURVEY_T_C,
                      alpha_ppm_per_C: float = ALUMINUM_PPM_PER_C) -> float:
    """The survey's thermal scale (ppm) at deck temperature ``T_deck_C``: the deck shorter than surveyed when colder.
    A systematic, reported beside the budget (Christian, 1 Dec: "Report it as a systematic"), not in it."""
    return alpha_ppm_per_C * (T_deck_C - T_survey_C)


# =========================================================================================== the parameters
# (name, kind, path into eod_report.json) - the deck joint's carried quantities
DECK_PARAMS = [
    ("mast.W_mdeg", "rotation", ("mast", "W_mdeg")), ("mast.P_xy_mm", "position_xy", ("mast", "P_xy_mm")),
    ("mast.h_x_z_mm", "length_xz", ("mast", "h_mm")), ("mast.c_L_x_z_mm", "length_xz", ("mast", "c_L_mm")),
    ("mast.c_R_x_z_mm", "length_xz", ("mast", "c_R_mm")), ("mast.y_L_mm", "length", ("mast", "y_L_mm")),
    ("mast.y_R_mm", "length", ("mast", "y_R_mm")), ("mast.G_pos_mdeg", "rotation", ("mast", "G_pos_mdeg")),
    ("mast.Q_L_mdeg", "free", ("mast", "Q_L_mdeg (NL in the head frame)")),
    ("mast.Q_R_mdeg", "free", ("mast", "Q_R_mdeg (NR in the head frame)")),
    ("mast.angle_scale_el_ppm", "free", ("mast", "angle_scale_ppm")),
    ("fhaz.C_FL_mm", "position", ("fhaz", "C_FL_mm")), ("fhaz.R_FL_mdeg", "rotation", ("fhaz", "R_FL_rotvec_mdeg")),
    ("fhaz.baseline_mm", "length", ("fhaz", "baseline_mm")), ("fhaz.rig_mdeg", "free", ("fhaz", "rig_rotvec_mdeg")),
    ("rhaz.C_RL_mm", "position", ("rhaz", "C_RL_mm")), ("rhaz.R_RL_mdeg", "rotation", ("rhaz", "R_RL_rotvec_mdeg")),
    ("rhaz.baseline_mm", "length", ("rhaz", "baseline_mm")), ("rhaz.rig_mdeg", "free", ("rhaz", "rig_rotvec_mdeg")),
]


def deck_params(rep: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """{name: {"kind", "value" (list), "sd" (jackknife, list or None)}} of an eod_report.json, plus the Navcam baseline."""
    out: Dict[str, Dict[str, Any]] = {}
    for name, kind, path in DECK_PARAMS:
        v = rep
        for k in path:
            v = (v or {}).get(k) if isinstance(v, dict) else None
        if not isinstance(v, dict) or v.get("value") is None:
            continue
        if name == "mast.angle_scale_el_ppm" and isinstance(v["value"], dict):     # {"az": 0 (held), "el": ...}
            val = np.array([float(v["value"].get("el") or 0.0)])
            jk = np.atleast_1d(np.asarray(v.get("jk_sd") if v.get("jk_sd") is not None else [np.nan, np.nan], float))
            sd = jk[-1:] if np.isfinite(jk[-1]) else None
        else:
            val = np.atleast_1d(np.asarray(v["value"], float))
            jk = v.get("jk_sd") if v.get("jk_sd") is not None else v.get("jk_se")
            sd = None if jk is None else np.atleast_1d(np.asarray(jk, float))
        if kind == "length_xz":                       # h_y, c_y are one quantity with the eyes' y (see y_L, y_R)
            val, sd = val[[0, 2]], (None if sd is None else sd[[0, 2]])
        out[name] = {"kind": kind, "value": val.tolist(), "sd": None if sd is None else sd.tolist()}
    b = rep.get("baseline_minus_20C_mm")
    if isinstance(b, dict) and b.get("value") is not None:              # {"value", "jk_se"}: the deck joint at -20 C
        s_ = b.get("jk_se") if b.get("jk_se") is not None else b.get("jk_sd")
        out["navcam.baseline_mm"] = {"kind": "length", "value": [float(b["value"])],
                                     "sd": None if s_ is None else [float(np.atleast_1d(s_)[0])]}
    elif isinstance(b, (int, float)):
        out["navcam.baseline_mm"] = {"kind": "length", "value": [float(b)], "sd": None}
    return out


def camera_params(f: Path, prefix: str) -> Dict[str, Dict[str, Any]]:
    """{name: {"kind": "free", "value", "sd"}} of a Navcam / Hazcam camera file: the intrinsics at T0 and the thermal
    terms (intrinsics have no datum part: the survey sets lengths and the rover frame, not the cameras)."""
    d = json.loads(Path(f).read_text(encoding="utf-8"))
    names = d.get("param_names") or []
    sd = d.get("sd") or {}
    out = {}
    for n, v in zip(names, d.get("params") or []):
        out[f"{prefix}.{n}"] = {"kind": "free", "value": [float(v)], "sd": [float(sd[n])] if n in sd and sd[n] else None}
    th = d.get("thermal") or {}
    for k, v in th.items():
        if k.endswith("_per_degC") and isinstance(v, (int, float)):
            s = th.get(f"sd_{k}") or th.get("sd_" + k.replace("_per_degC", "_per_degC"))
            out[f"{prefix}.T.{k}"] = {"kind": "free", "value": [float(v)], "sd": [float(s)] if isinstance(s, (int, float)) else None}
    return out


def rig_params(f: Path, prefix: str) -> Dict[str, Dict[str, Any]]:
    """The rig's rotation (mdeg; no datum part: a camera-to-camera rotation), baseline (mm; length) and drift rates."""
    d = json.loads(Path(f).read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, Any]] = {}
    if d.get("rotvec_rad") is not None:
        out[f"{prefix}.rotvec_mdeg"] = {"kind": "free", "value": (np.asarray(d["rotvec_rad"], float) * MD).tolist(),
                                        "sd": d.get("sd_mdeg") if isinstance(d.get("sd_mdeg"), list) else None}
    if d.get("baseline_m") is not None:
        out[f"{prefix}.baseline_mm"] = {"kind": "length", "value": [float(d["baseline_m"]) * 1e3], "sd": None}
    for k, v in (d.get("drift") or {}).items():
        if k.endswith("_per_sol") and isinstance(v, (int, float)):
            out[f"{prefix}.drift.{k}"] = {"kind": "free", "value": [float(v) * 1e3], "sd": None}   # mdeg / 1000 sol
    for k, v in ((d.get("thermal") or {}) if isinstance(d.get("thermal"), dict) else {}).items():
        if isinstance(v, (int, float)) and k not in ("T0_degC",):
            out[f"{prefix}.thermal.{k}"] = {"kind": "free", "value": [float(v)], "sd": None}
    return out


def law_params(folder: Path) -> Dict[str, Dict[str, Any]]:
    """Every carried parameter of a model folder's Navcam and Hazcam files."""
    d = Path(folder)
    out: Dict[str, Dict[str, Any]] = {}
    for e in ("L", "R"):
        f = d / f"M2020_N{e}_fisheye_tangential.json"
        if f.is_file():
            out.update(camera_params(f, f"N{e}"))
    for e in ("FL", "FR", "RL", "RR"):
        f = d / f"M2020_{e}.json"
        if f.is_file():
            out.update(camera_params(f, e))
    for fam in ("N", "F", "R"):
        f = d / f"M2020_{fam}_rig.json"
        if f.is_file():
            out.update(rig_params(f, f"{fam}_rig"))
    return out


def compare(new: Dict[str, Dict[str, Any]], old: Dict[str, Dict[str, Any]],
            sd_of: Optional[Dict[str, Sequence[float]]] = None, tol: float = TOL_SIGMA) -> Dict[str, Any]:
    """Every parameter of ``new`` against ``old`` in units of its realistic sd (``sd_of`` - the budget's, else the
    parameter's own; a parameter without any sd is listed, not judged).  {"rows", "worst", "converged"}."""
    rows, worst = [], 0.0
    for k, n in sorted(new.items()):
        o = old.get(k)
        if o is None:
            continue
        a, b = np.asarray(n["value"], float), np.asarray(o["value"], float)
        if a.shape != b.shape:
            continue
        sd = (sd_of or {}).get(k) or n.get("sd") or o.get("sd")
        z = None
        if sd is not None:
            s = np.asarray(sd, float)
            # 1.1.1 (4 Dec 2026): an sd at round-off (a held term's jackknife, 1.6e-14 mdeg) is no sd - it gave a
            # "worst" of 1.8e14 sd in the loop lines
            ok = np.isfinite(s) & (s > 1e-9 * np.maximum(np.maximum(np.abs(a), np.abs(b)), 1.0))
            if ok.any():
                z = float(np.max(np.abs((a - b)[ok]) / s[ok]))
                worst = max(worst, z)
        rows.append({"name": k, "new": a.tolist(), "old": b.tolist(), "change": (a - b).tolist(), "sd": None if sd is None else list(sd),
                     "z": z, "ok": z is None or z < tol})
    judged = [r for r in rows if r["z"] is not None]
    return {"rows": rows, "worst_z": worst, "judged": len(judged), "unjudged": len(rows) - len(judged),
            "converged": bool(judged) and all(r["ok"] for r in judged), "tol": tol}


def budget(final: Dict[str, Dict[str, Any]], dcov: Dict[str, Any], variants: Dict[str, Dict[str, Dict[str, Any]]],
           previous: Optional[Dict[str, Dict[str, Any]]] = None, T_deck_C: float = REF_T_C) -> List[Dict[str, Any]]:
    """Per parameter: value; stat (the larger of its formal sd and the jackknife - one ``sd``); datum (:func:`propagate`);
    variant (the largest change of a datum variant); loop (the change against the loop before); total =
    sqrt(stat^2 + datum^2 + variant^2 + loop^2); and the survey's thermal shift beside it (lengths and positions)."""
    therm = thermal_scale_ppm(T_deck_C)
    rows = []
    for k, p in sorted(final.items()):
        v = np.asarray(p["value"], float)
        kind = p["kind"]
        stat = np.zeros_like(v) if p.get("sd") is None else np.asarray(p["sd"], float)
        if kind == "position_xy":
            d3 = propagate("position", [v[0], v[1], 0.0], dcov)
            datum = None if d3 is None else d3[:2]
        elif kind == "length_xz":
            datum = propagate("length", v, dcov)
        else:
            datum = propagate(kind, v, dcov)
        datum = np.zeros_like(v) if datum is None else np.asarray(datum, float)
        var = np.zeros_like(v)
        for vr in variants.values():
            q = vr.get(k)
            if q is not None and np.shape(q["value"]) == v.shape:
                var = np.maximum(var, np.abs(np.asarray(q["value"], float) - v))
        loop = np.zeros_like(v)
        if previous and previous.get(k) is not None and np.shape(previous[k]["value"]) == v.shape:
            loop = np.abs(v - np.asarray(previous[k]["value"], float))
        total = np.sqrt(stat ** 2 + datum ** 2 + var ** 2 + loop ** 2)
        thermal = (np.abs(v) * therm * 1e-6) if kind in ("length", "length_xz") else None
        rows.append({"name": k, "kind": kind, "value": v.tolist(), "stat": stat.tolist(), "datum": datum.tolist(),
                     "variant": var.tolist(), "loop": loop.tolist(), "total": total.tolist(),
                     "thermal_systematic": None if thermal is None else thermal.tolist(),
                     "stat_source": "jackknife or formal sd (the larger)" if p.get("sd") is not None else "none"})
    return rows


# =========================================================================================== distortion freedom
def terms_to_free(zres: Dict[str, Any], edge_px: float = EDGE_PX) -> List[str]:
    """The held distortion terms a zoom's joint should fit: the parts of its own "... free (vs the fixed values)" tests
    that are significant AND move the distortion curve by ``edge_px`` or more (a million observations make a tiny
    effect "significant"; the curve change is what the edge of the field sees)."""
    tests = ((zres.get("distortion") or {}).get("tests") or [])
    out: List[str] = []
    parts = [t for t in tests if "free (vs the fixed" in str(t.get("test", ""))]
    singles = [t for t in parts if "," not in str(t["test"]).split(" free")[0] or str(t["test"]).startswith("p1, p2 free")]
    use = singles or parts
    for t in use:
        if t.get("significant") and float(t.get("max_curve_change_px") or 0.0) >= edge_px:
            out += [x.strip() for x in str(t["test"]).split(" free")[0].split(",")]
    return sorted(set(out) & {"k1", "k2", "p1", "p2"})


# =========================================================================================== the run
class Run:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.status_file = self.out / "pf3_status.json"
        self.status = json.loads(self.status_file.read_text(encoding="utf-8")) if self.status_file.is_file() else {
            "created": now(), "steps": {}, "loops": {}, "args": {k: str(v) for k, v in vars(a).items()}}
        self.python = a.python or sys.executable
        if self.status.get("loop_hold"):                 # 1.1.0: the gauge step's held terms, for every later start
            a.loop_hold = list(dict.fromkeys(list(getattr(a, "loop_hold", None) or []) + list(self.status["loop_hold"])))
        # 1.1.0 (1 Dec 15:26, the preflight's first catch): D:\code\MPPP was renamed (0.99: RPP), so the default
        # mppp_env.bat is gone.  The deck package's own tree's, then RPP's environment script (both make "python" the
        # Python with numpy and scipy; the steps set PYTHONPATH to the deck package's src themselves)
        if os.name == "nt" and a.mppp_env and not Path(a.mppp_env).is_file():
            for c in (Path(a.mppp_home) / "scripts" / "windows" / "mppp_env.bat",
                      Path(a.rpp_src or ".").parent / "scripts" / "windows" / "rpp_env.bat",
                      Path(r"D:\code\RPP\scripts\windows\rpp_env.bat")):
                if c.is_file():
                    a.mppp_env = str(c)
                    break

    def save(self) -> None:
        self.status["updated"] = now()
        tmp = self.status_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.status, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, self.status_file)

    def log(self, msg: str) -> None:
        line = f"{now()} {msg}"
        print(line, flush=True)
        with open(self.out / "pf3_log.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def done(self, step: str, k: Optional[int] = None) -> bool:
        st = self.status["loops"].get(str(k), {}).get(step) if k is not None else self.status["steps"].get(step)
        return bool(st and st.get("state") == "done") and step not in (self.a.redo or [])

    def mark(self, step: str, state: str, k: Optional[int] = None, **extra) -> None:
        rec = dict(state=state, at=now(), **extra)
        if k is None:
            self.status["steps"][step] = rec
        else:
            self.status["loops"].setdefault(str(k), {})[step] = rec
        self.save()

    def sh(self, cmd: Sequence[str], log_name: str, env: Optional[Dict[str, str]] = None, timeout_h: float = 48.0) -> int:
        self.log("$ " + " ".join(f'"{c}"' if " " in str(c) else str(c) for c in cmd))
        if self.a.dry_run:
            return 0
        (self.out / "logs").mkdir(exist_ok=True)
        e = dict(os.environ, **(env or {}))
        with open(self.out / "logs" / log_name, "a", encoding="utf-8") as f:
            f.write(f"\n==== {now()} {' '.join(map(str, cmd))}\n")
            f.flush()
            p = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=e, timeout=timeout_h * 3600)
        self.log(f"  exit {p.returncode} ({log_name})")
        return p.returncode

    # ---- the deck package, in its own environment (MPPP_eod, mppp_env.bat)
    def deck_cmd(self, script: str, args: Sequence[str], law: Optional[Path]) -> Tuple[List[str], Dict[str, str]]:
        a = self.a
        env = {"EOD_WORK": str(a.deck_work), "MPPP_HOME": str(a.mppp_home), "A1_SET": str(Path(a.deck_work) / "setEOD.json"),
               "PYTHONPATH": str(Path(a.mppp_home) / "src"), "MPPP_THREADS": "1"}
        if law is not None:
            env["NAVJOINT"] = str(law)
        py = a.deck_python or "python"
        if os.name == "nt" and a.mppp_env:
            # 1.1.0 (1 Dec 15:04, the first run on data): one "cmd /c" string with the quoted paths inside reached cmd
            # as \"D:\...\mppp_env.bat\" (Python's list quoting) - "is not recognized", every deck step exit 1 in
            # under a second.  The lines go into a batch file now, and cmd runs that file
            return ["cmd", "/c", str(self.batch_file(script, [f'call "{a.mppp_env}"'] + [f'set "{k}={v}"' for k, v in env.items()]
                                                     + [subprocess.list2cmdline([py, script] + list(args))]))], {}
        return [py, script] + list(args), env

    def batch_file(self, script: str, lines: Sequence[str]) -> Path:
        (self.out / "logs").mkdir(parents=True, exist_ok=True)
        self._nbat = getattr(self, "_nbat", 0) + 1
        f = self.out / "logs" / f"run_{Path(script).stem}_{os.getpid()}_{self._nbat}.cmd"
        f.write_text("@echo off\r\n" + "\r\n".join(lines) + "\r\nexit /b %errorlevel%\r\n", encoding="utf-8")
        return f

    def deck_joint(self, name: str, folder: Path, law: Path, extra: Sequence[str] = (),
                   script: str = "joint_ba.py") -> Optional[Path]:
        a = self.a
        folder.mkdir(parents=True, exist_ok=True)
        out = folder / f"jr_{name}.json"
        if out.is_file() and "deck" not in (a.redo or []):
            return out
        w = Path(a.deck_work)
        args = deck_args(parse_sigma_scale(getattr(a, "target_sigma_scale", None))) + ["--data", str(w / "joint_dataEOD.pkl"), "--deckfeat", str(w / "deckfeatEOD.pkl"),
                            "--deckfeat-drop", str(w / "deckfeatALL_drop.json"), "--vf", str(Path(a.deck_pkg) / "vf_selected5.json"),
                            "--vf-station", str(w / "vfst.jsonl"), "--label-index", str(a.label_index),
                            "--chain-exclude", a.chain_exclude, "--iters", str(a.deck_iters),
                            "--nav-law", str(law), "--rpp-src", str(a.rpp_src), "--out", str(out)] + list(extra)
        cmd, env = self.deck_cmd(str(Path(a.deck_pkg) / script), args, law)
        rc = self.sh(cmd, f"deck_{name}.log" if script == "joint_ba.py" else f"deck_{folder.name}_{name}.log", env,
                     timeout_h=a.deck_timeout_h)
        return out if (rc == 0 and (out.is_file() or a.dry_run)) else None

    def deck_reports(self, folder: Path, name: str, law: Path) -> bool:
        a = self.a
        cmd, env = self.deck_cmd(str(Path(a.deck_pkg) / "eod_report.py"), [str(folder), name], law)
        rc1 = self.sh(cmd, f"eod_report_{folder.name}.log", env, timeout_h=2)
        cmd, env = self.deck_cmd(str(Path(a.deck_late) / "all_report.py"), [str(folder / f"jr_{name}.json"), str(folder / "all_rig")], law)
        rc2 = self.sh(cmd, f"all_report_{folder.name}.log", env, timeout_h=2)
        return rc1 == 0 and rc2 == 0

    def rpp(self, args: Sequence[str], log_name: str, cmods: Optional[Path], timeout_h: float = 48.0) -> int:
        env = {"RPP_CMODS": str(cmods)} if cmods else {}
        return self.sh([self.python, "-m"] + list(args), log_name, env, timeout_h)


def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _copy_models(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in Path(src).glob("M2020_*.json"):
        shutil.copy2(f, dst / f.name)


def _find_candidate(folder: Path, names: Iterable[str]) -> Dict[str, Path]:
    out = {}
    for n in names:
        hits = sorted(Path(folder).rglob(n))
        if hits:
            out[n] = hits[0]
    return out


NAV_FILES = ("M2020_NL_fisheye_tangential.json", "M2020_NR_fisheye_tangential.json", "M2020_N_rig.json")
HAZ_FILES = ("M2020_FL.json", "M2020_FR.json", "M2020_RL.json", "M2020_RR.json", "M2020_F_rig.json", "M2020_R_rig.json")


class StepFailed(RuntimeError):
    """A step whose failure ends the chain."""


def _need_models(folder: Path, what: str) -> None:
    missing = [n for n in NAV_FILES + HAZ_FILES if not (Path(folder) / n).is_file()]
    if missing:
        raise StepFailed(f"{what}: {Path(folder)} lacks {', '.join(missing)}")


def _block_dirs(r: Run) -> List[Path]:
    """Every block the chain reads: the root's, and those the block lists name (Rockytop is in D:\\rover_blocks)."""
    out = {d.resolve() for d in Path(r.a.root).glob("mars2020_sol_*") if d.is_dir()}
    for lf in (r.a.blocks_file, r.a.hazcam_blocks_file, getattr(r.a, "tests_blocks_file", None)):
        if lf and Path(lf).is_file():
            for line in Path(lf).read_text(encoding="utf-8").splitlines():
                v = line.split("#")[0].strip()
                v = v.split("=", 1)[1].strip() if "=" in v else v
                if v and Path(v).is_dir():
                    out.add(Path(v).resolve())
    return sorted(out)


def step_preflight(r: Run) -> None:
    """1.1.0 (after the 1 Dec run, whose dry run passed and whose every deck step failed in a second): what every step
    needs is there, and each environment runs a line of Python - the deck package's through the same batch file its
    steps use, RPP's with the same Python."""
    a = r.a
    need = {"deck work": [Path(a.deck_work) / n for n in ("joint_dataEOD.pkl", "deckfeatEOD.pkl", "deckfeatALL_drop.json", "vfst.jsonl", "all_rig.json")],
            "deck package": [Path(a.deck_pkg) / "joint_ba.py", Path(a.deck_pkg) / "eod_report.py", Path(a.deck_pkg) / "vf_selected5.json",
                             Path(a.deck_late) / "all_report.py"],
            "Navcam joint": [Path(a.navjoint) / "M2020_N_rig.json"], "labels": [Path(a.label_index)],
            "block lists": [Path(f) for f in (a.blocks_file, a.hazcam_blocks_file, getattr(a, "tests_blocks_file", None)) if f],
            "start models": [Path(a.cmods_from) / n for n in NAV_FILES + HAZ_FILES]}
    if os.name == "nt" and a.mppp_env:
        need["deck environment"] = [Path(a.mppp_env)]
    missing = [f"{k}: {f}" for k, fs in need.items() for f in fs if not f.is_file()]
    blocks = _block_dirs(r)
    for lf in (a.blocks_file, a.hazcam_blocks_file):
        for line in (Path(lf).read_text(encoding="utf-8").splitlines() if lf and Path(lf).is_file() else []):
            v = line.split("#")[0].strip()
            v = v.split("=", 1)[1].strip() if "=" in v else v
            if v and not Path(v).is_dir():
                missing.append(f"block: {v}")
    e0s = Path(a.deck_pkg) / str(getattr(a, "e0_script", "") or "joint_ba_e0.py")
    if a.tests != "none" and "test10" in (getattr(a, "final_tests", None) or ()) and not e0s.is_file():
        r.log(f"preflight: {e0s} is not there - test 10 (the Navcam e0 in the deck joint) will be left out until it is")
    if missing and a.dry_run:                            # the dry run lists them and goes on
        r.log("preflight (dry run) - a real run would stop here, not there: " + "; ".join(missing))
        return
    if missing:
        raise StepFailed("preflight - not there: " + "; ".join(missing))
    if a.dry_run:
        return
    line = f'{a.deck_python or "python"} -c "import numpy, scipy; print(\'deck python ok\')"'
    # ... and the deck joint's own script loads (its imports, through the environment its steps get) as far as its
    # argument parser, with --help.  (15:32: plain --help crashed in argparse on a help text with a bare "%" - the
    # script itself had loaded; the help is printed here without argparse's %-expansion)
    code = ("import sys, runpy, argparse; argparse.HelpFormatter._expand_help = lambda self, act: act.help or ''; "
            f"sys.argv = ['joint_ba.py', '--help']; runpy.run_path(r'{Path(a.deck_pkg) / 'joint_ba.py'}', run_name='__main__')")
    dcmd, denv = r.deck_cmd("-c", [code], None)
    if r.sh(dcmd, "preflight.log", denv, 0.1) != 0:
        raise StepFailed("preflight: the deck joint's script does not start (logs/preflight.log)")
    if os.name == "nt" and a.mppp_env:
        cmd, env = ["cmd", "/c", str(r.batch_file("preflight", [f'call "{a.mppp_env}"', line]))], {}
    else:
        cmd, env = [a.deck_python or "python", "-c", "import numpy, scipy; print('deck python ok')"], {}
    if r.sh(cmd, "preflight.log", env, 0.1) != 0:
        raise StepFailed("preflight: the deck package's Python does not run (logs/preflight.log)")
    if r.rpp(["rpp_studies.calibration", "--help"], "preflight.log", None, 0.1) != 0:
        raise StepFailed("preflight: RPP's calibration does not run (logs/preflight.log)")
    r.log(f"preflight: inputs there, both Pythons run, the deck joint starts ({a.mppp_env}), {len(blocks)} block folders watched by the wait")


def step_wait(r: Run) -> None:
    """Until no block the chain reads is being aligned (its mppp_status.json "alive") - the root's and those the block
    lists name (1.1.0: Rockytop, in D:\\rover_blocks, was not watched)."""
    from rpp.ondisk import STATUS_FILE
    from rpp.runner import read_status
    t0 = time.time()
    dirs = _block_dirs(r)
    while True:
        alive = [d.name for d in dirs if (read_status(d / STATUS_FILE) or {}).get("alive")]
        if not alive or r.a.dry_run or r.a.no_wait:
            break
        if time.time() - t0 > r.a.wait_h * 3600:
            r.log(f"wait: still aligning after {r.a.wait_h} h ({', '.join(alive)}) - going on")
            break
        r.log(f"wait: {len(alive)} block(s) aligning ({', '.join(alive[:4])}) - looking again in 10 min")
        time.sleep(600)


def step_seed(r: Run) -> None:
    """L0: the start models - the freeze-3 models (the newest promoted law and form) with the 16 Nov deck joint's
    rig law and baseline on top (deck_rig.py), the best starting point found (pf3 write-up, section 3)."""
    L0 = r.out / "L0"
    _copy_models(Path(r.a.cmods_from), L0)
    rig = Path(r.a.deck_work) / "all_rig.json"
    if rig.is_file() and not r.a.no_deck_start:
        r.rpp(["rpp_studies.calibration.deck_rig", "--all-rig", str(rig), "--navjoint", str(Path(r.a.navjoint) / "M2020_N_rig.json"),
               "--base", str(L0 / "M2020_N_rig.json"), "--current", str(L0 / "M2020_N_rig.json"), "--label", "ALL (16 Nov)",
               "--out", str(r.out / "L0_deck_rig"), "--promote", "--force"], "seed_deck_rig.log", None, 1)
        f = r.out / "L0_deck_rig" / "M2020_N_rig.json"
        if f.is_file():
            shutil.copy2(f, L0 / "M2020_N_rig.json")
            r.log("seed: L0 = freeze-3 models + the 16 Nov deck joint's rig")
    rep0 = Path(r.a.deck_work) / "eod_report.json"
    if rep0.is_file():
        shutil.copy2(rep0, r.out / "D0_eod_report.json")


def run_loop(r: Run, k: int) -> bool:
    """One pass of the circle; True when converged."""
    a = r.a
    L_prev = r.out / f"L{k - 1}"
    D = r.out / f"D{k}"
    S = r.out / f"S{k}"
    N = r.out / f"N{k}"
    H = r.out / f"H{k}"
    L = r.out / f"L{k}"
    if not r.done("deck", k):
        jr = r.deck_joint("PF3", D, L_prev)
        r.mark("deck", "done" if jr else "failed", k)
        if not jr:                                       # 1.1.0: a failed loop step ends the chain (it went on, 1 Dec)
            raise StepFailed(f"loop {k}: the deck joint failed (logs/deck_PF3.log)")
    if not r.done("report", k):
        r.mark("report", "done" if r.deck_reports(D, "PF3", L_prev) else "failed", k)
    if not r.done("rig", k):
        _copy_models(L_prev, S)
        rc = r.rpp(["rpp_studies.calibration.deck_rig", "--all-rig", str(D / "all_rig.json"),
                    "--navjoint", str(Path(a.navjoint) / "M2020_N_rig.json"), "--base", str(L_prev / "M2020_N_rig.json"),
                    "--current", str(L_prev / "M2020_N_rig.json"), "--label", f"pf3 loop {k}", "--out", str(D / "rig"),
                    "--promote", "--force"],                 # written into the pf3 folder; its check stays in check.json
                   f"rig_{k}.log", None, 1)
        f = D / "rig" / "M2020_N_rig.json"
        if f.is_file():
            shutil.copy2(f, S / "M2020_N_rig.json")
        r.mark("rig", "done" if (rc == 0 or a.dry_run) else "failed", k)
        if rc != 0 and not a.dry_run:
            raise StepFailed(f"loop {k}: the rig step failed (logs/rig_{k}.log)")
    if not r.done("navcam", k):
        rc = r.rpp(["rpp_studies.calibration", "calib", "navcam", "--root", str(a.root), "--blocks-file", str(a.blocks_file),
                    "--drop-duplicates", "--start-dir", str(S), "--form", "rig_T", "--no-promote", "--wait-h", "0",
                    "--out", str(N)] + _hold_args(a), f"navcam_{k}.log", S, a.joint_timeout_h)
        r.mark("navcam", "done" if rc == 0 else "failed", k)
        if rc != 0 and not a.dry_run:
            raise StepFailed(f"loop {k}: the Navcam joint failed (logs/navcam_{k}.log)")
    M = r.out / f"M{k}"                                  # S(k) with the new Navcam: the Hazcam fit's Navcam
    if not r.done("hazcam", k):
        _copy_models(S, M)
        for n, f in _find_candidate(N, NAV_FILES).items():
            shutil.copy2(f, M / n)
        rc = r.rpp(["rpp_studies.calibration", "calib", "hazcam", "--root", str(a.root), "--blocks-file", str(a.hazcam_blocks_file),
                    "--hazcam-method", "joint", "--no-promote", "--wait-h", "0", "--out", str(H)], f"hazcam_{k}.log", M, 12)
        r.mark("hazcam", "done" if rc == 0 else "failed", k)
        if rc != 0 and not a.dry_run:
            raise StepFailed(f"loop {k}: the Hazcam joint failed (logs/hazcam_{k}.log)")
    if not r.done("merge", k):
        _copy_models(M if M.is_dir() else S, L)
        for n, f in _find_candidate(H, HAZ_FILES).items():
            shutil.copy2(f, L / n)
        r.mark("merge", "done", k)
    if a.dry_run:
        return k >= MAX_LOOPS
    c_law = compare(law_params(L), law_params(L_prev), tol=a.tol)
    rep_k = D / "eod_report.json"
    rep_p = (r.out / f"D{k - 1}" / "eod_report.json") if k > 1 else (r.out / "D0_eod_report.json")
    c_deck = {"rows": [], "converged": True, "worst_z": 0.0}
    if rep_k.is_file() and rep_p.is_file():
        new, old = deck_params(_read(rep_k)), deck_params(_read(rep_p))
        sd0 = {n: p["sd"] for n, p in deck_params(_read(r.out / "D0_eod_report.json")).items()} if (r.out / "D0_eod_report.json").is_file() else {}
        c_deck = compare(new, old, sd_of=sd0, tol=a.tol)
    rec_k = {"law": c_law, "deck": c_deck}
    jk = jackknife_sd_of(r)
    extra = ""
    if jk:                                   # 1.1.0 (2 Dec): the same changes in the tests' block-jackknife sd, when a run
        c_jk = compare(law_params(L), law_params(L_prev), sd_of=jk["sd"], tol=a.tol)      # of them is there - reported, not
        rec_k["law_jackknife"] = dict(c_jk, source=jk["file"])                                # what ends the loop
        extra = f"; in jackknife sd the law's worst is {c_jk['worst_z']:.2f} over {c_jk['judged']} terms"
    (r.out / f"compare_{k}.json").write_text(json.dumps(rec_k, indent=1, default=float), encoding="utf-8")
    conv = c_law["converged"] and c_deck["converged"]
    r.mark("compare", "done", k, converged=conv, law_worst_z=c_law["worst_z"], deck_worst_z=c_deck["worst_z"],
           law_judged=c_law["judged"], law_unjudged=c_law["unjudged"])
    r.log(f"loop {k}: law worst {c_law['worst_z']:.2f} sd ({c_law['judged']} terms judged, {c_law['unjudged']} without an sd), "
          f"deck worst {c_deck['worst_z']:.2f} sd -> " + ("converged" if conv else "not converged") + extra)
    return conv


def jackknife_sd_of(r: Run) -> Optional[Dict[str, Any]]:
    """The newest grouped block jackknife of this run (tests/jackknife.json, else a kept tests_L*/jackknife.json):
    {"sd": {name: [sd]}, "file"} or None."""
    hits = [f for f in [r.out / "tests" / "jackknife.json"] + sorted(r.out.glob("tests_L*/jackknife.json")) if f.is_file()]
    if not hits:
        return None
    f = max(hits, key=lambda x: x.stat().st_mtime)
    try:
        sd = json.loads(f.read_text(encoding="utf-8")).get("sd") or {}
    except ValueError:
        return None
    sd = {k: v for k, v in sd.items() if isinstance(v, list) and any(x for x in v)}
    return {"sd": sd, "file": str(f)} if sd else None


AFTER_LOOP = ("gauge", "errors", "tests", "zooms", "nztest", "budget", "bartest", "finaltests", "report")   # made on the final loop's models
NAV_HOLD_DEFAULT = ("Q0_yaw", "G_NL_k4", "G_NR_k4", "G_NL_cy", "E_NL_cy")    # tied.HOLD_DEFAULT (a test keeps them equal)


def _hold_args(a) -> List[str]:
    """``calib navcam --hold`` for the loop's Navcam joint when --loop-hold names more held terms (the joint's default
    held terms and those); nothing otherwise."""
    extra = [t for t in (getattr(a, "loop_hold", None) or []) if t not in NAV_HOLD_DEFAULT]
    return (["--hold"] + list(NAV_HOLD_DEFAULT) + extra) if extra else []


def step_gauge(r: Run) -> None:
    """1.1.0 (Christian, 2 Dec 2026: "if you find gauge effects, then hold the less significant variable so that the
    system is better constrained").  When the loop ended without converging: the gauge test on its last models
    (pf3_tests.gauge_test - three Navcam refits on the test blocks, in ``gauge/``); when it finds a term free to slide,
    the less significant one is held in the loop's Navcam joint (``loop_hold`` in the status, kept for every later
    start) and the loop goes on for --gauge-loops more passes.  Decided once per run (``gauge`` in the status)."""
    a = r.a
    if a.tests == "none" or a.gauge == "off" or a.dry_run:
        return
    k = int(r.status.get("final_loop") or 0)
    if ((r.status.get("loops") or {}).get(str(k)) or {}).get("compare", {}).get("converged"):
        r.log("gauge: the loop converged - no gauge test")
        return
    if r.status.get("gauge"):
        r.log(f"gauge: decided at loop {r.status['gauge'].get('at_loop')} ({r.status['gauge'].get('why')})")
        return
    if a.loop_hold:
        r.log(f"gauge: --loop-hold {' '.join(a.loop_hold)} given - no gauge test")
        return
    t = _tests(r)
    t.out = r.out / "gauge"
    t.out.mkdir(parents=True, exist_ok=True)
    res = t.gauge_test(sub="G", jk=(jackknife_sd_of(r) or {}).get("sd") or {})
    (r.out / "gauge.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    d = res["decision"]
    r.status["gauge"] = {"at_loop": k, "hold": d["hold"], "why": d["why"]}
    if d["hold"]:
        r.status["loop_hold"] = list(d["hold"])
        a.loop_hold = list(d["hold"])
        r.status["extra_loops"] = int(a.gauge_loops)
        r.save()
        r.log(f"gauge: {d['why']} - {' '.join(d['hold'])} held in the loop's Navcam joint from loop {k + 1}; "
              f"{a.gauge_loops} more passes")
        step_loop(r)
    else:
        r.save()
        r.log(f"gauge: {d['why']} - nothing held")


def step_loop(r: Run) -> None:
    if r.status.get("pass2_of"):
        # 1.1.3 (found by pf3c's dry run): the loop step is entered on every start, and in a second pass's folder it
        # went through the first pass's copied loop records, took the first converged loop (3) for the final one (6),
        # and so cleared gauge, errors, zooms and the tests to be made again - the deck joints and all.  A second
        # pass has no loop of its own: the first pass's final law, copied by start_pass2, stands.
        r.log(f"loop: the first pass's final law (loop {r.status.get('final_loop')}) stands; a second pass runs no loop")
        return
    k_final = None
    prev0 = r.status.get("final_loop")
    # 1.1.1 (4 Dec 2026: a restart without the first run's --max-loops 6 took loop 3 as final and began the zooms again
    # on its models): never fewer loops than the run already finished - a lower --max-loops only stops new loops
    n_loops = max(int(r.a.max_loops) + int(r.status.get("extra_loops") or 0), int(prev0 or 0))
    for k in range(1, n_loops + 1):
        if run_loop(r, k):
            k_final = k
            break
        k_final = k
    prev = r.status.get("final_loop")
    if prev is not None and int(prev) != int(k_final):
        # 1.1.0 (2 Dec 2026, a restart with --max-loops 6 after loop 3 had been taken as final): every step after the
        # loop was made on loop 3's models - errors and the first tests were "done" and would have been skipped, and the
        # tests reuse a refit whose folder has its record.  They are made again on the new final loop; the old tests
        # folder is kept beside as tests_L<old>
        for s_ in AFTER_LOOP:
            r.status["steps"].pop(s_, None)
        for key in ("tests", "zooms"):
            r.status.pop(key, None)
        old = r.out / "tests"
        if old.is_dir() and not r.a.dry_run:
            dst = r.out / f"tests_L{int(prev)}"
            n = 1
            while dst.exists():
                n += 1
                dst = r.out / f"tests_L{int(prev)}_{n}"
            old.rename(dst)
        r.log(f"the final loop is now {k_final} (was {prev}): {', '.join(AFTER_LOOP)} are made again on its models")
    r.status["final_loop"] = k_final
    r.save()
    fin = r.out / "final"
    _copy_models(r.out / f"L{k_final}", fin)
    if not r.a.dry_run:
        _need_models(fin, "the loop's final models")
    for f in Path(r.a.cmods_from).glob("M2020_ZCAM*_focus_model.json"):    # the Mastcam-Z models: freeze-3's, refitted below
        if not (fin / f.name).is_file():
            shutil.copy2(f, fin / f.name)


def step_errors(r: Run) -> None:
    """The deck joint's jackknifes and datum variants on the final law, and the survey datum."""
    k = int(r.status.get("final_loop") or 1)
    law = r.out / "final"
    D = r.out / f"D{k}"
    if not r.a.dry_run:
        _need_models(law, "the errors step")
    for g in range(5):
        r.deck_joint(f"PF3_st{g}", D, law, ["--st-group-out", str(g)])
    r.deck_reports(D, "PF3", law)                       # eod_report: the jackknife sd from PF3_st*
    for name, extra in DECK_VARIANTS.items():
        V = r.out / f"D{k}_{name}"
        if r.deck_joint("PF3", V, law, extra):
            cmd, env = r.deck_cmd(str(Path(r.a.deck_pkg) / "eod_report.py"), [str(V), "PF3"], law)
            r.sh(cmd, f"eod_report_{V.name}.log", env, 2)
    from .fiducials import survey_nav_m
    names = ["AFT1", "RPFA1", "RPFA2", "TDF1", "TDF2", "TDF3"]
    sv = survey_nav_m(names)
    P = np.array([sv[n] for n in names], float) * 1e3
    sig = survey_sigmas(names, scale=parse_sigma_scale(getattr(r.a, "target_sigma_scale", None)))
    dc = datum_cov(P, sig)
    mc = datum_monte_carlo(P, sig)
    dc["monte_carlo_sd"] = mc.std(0).tolist()
    dc["targets"] = {n: {"rnav_mm": P[i].tolist(), "sigma_mm": sig[i].tolist()} for i, n in enumerate(names)}
    dc["thermal_scale_ppm_at_-20C"] = thermal_scale_ppm(REF_T_C)
    (r.out / "datum.json").write_text(json.dumps(dc, indent=1), encoding="utf-8")
    r.log(f"datum: scale sd {dc['sd'][0]:.1f} ppm, rotation sd {np.round(dc['sd'][1:4], 4).tolist()} mrad, "
          f"translation sd {np.round(dc['sd'][4:7], 3).tolist()} mm (Monte Carlo scale {dc['monte_carlo_sd'][0]:.1f} ppm)")


def step_zooms(r: Run) -> None:
    """The Mastcam-Z joints in order, the engineering cameras held at the final law."""
    a = r.a
    fin = r.out / "final"
    zst = r.status.setdefault("zooms", {})
    # 1.1.0 (Christian, 1 Dec 2026): the 48, 79 and 100 mm joints hold each eye's high / low ratio at the Seitah sol 121
    # ladder of the block's latest alignment - made here when the block is newer than the newest ladder
    if not zst.get("ladder"):
        blk = Path(a.root) / "mars2020_sol_0113_seitah_overlook_zcam"
        rc = r.rpp(["rpp_studies.calibration.zoom_ladder", str(blk)], "zoom_ladder.log", fin, 1.0) \
            if (blk / "colmap" / "sparse" / "cahv_ba").is_dir() else None
        zst["ladder"] = {"exit": rc, "block": str(blk)}
        r.save()
        r.log(f"zoom ladder: {'made' if rc == 0 else 'not made (the rules of the joint instead)'}")
    for z in a.zooms:
        key = str(z)
        if (zst.get(key) or {}).get("state") == "done" and "zooms" not in (a.redo or []):
            continue
        A = r.out / f"Z{z:03d}_held"
        rc = r.rpp(["rpp_studies.calibration", "calib", "zcam", "--zoom", str(z), "--group", ZOOM_GROUP, "--root", str(a.root), "--no-promote",
                    "--wait-h", "0", "--out", str(A)] + zoom_args(a, z), f"zcam{z}_held.log", fin, a.joint_timeout_h)
        rec = {"held": {"exit": rc, "folder": str(A)}}
        free: List[str] = []
        if rc == 0 and (A / "zcam_joint.json").is_file():
            free = terms_to_free(_read(A / "zcam_joint.json"), a.edge_px)
        if free:
            B = r.out / f"Z{z:03d}_free"
            rc2 = r.rpp(["rpp_studies.calibration", "calib", "zcam", "--zoom", str(z), "--group", ZOOM_GROUP, "--root", str(a.root), "--no-promote",
                         "--wait-h", "0", "--zcam-free"] + free + ["--out", str(B)] + zoom_args(a, z), f"zcam{z}_free.log", fin, a.joint_timeout_h)
            rec["free"] = {"exit": rc2, "folder": str(B), "terms": free}
        rec["chosen"] = "free" if free and rec.get("free", {}).get("exit") == 0 else "held"
        rec["baseline_mm"] = {"start": _zoom_baseline_mm(fin, z), "held": _zoom_baseline_mm(A, z)}
        if rc == 0 and z in (a.scale_test_zooms or ()):
            # 1.1.0 (Christian, 2 Dec 2026: "make sure all cameras are on the same scale"): the same joint from a rig
            # SCALE_TEST_FACTOR shorter.  Ending where the first ended: the terrain sets this zoom's baseline on the
            # Navcam's (deck) scale.  Staying near its start: the baseline is not measured here and is a model value
            # (on 1 Dec the 63 mm rig had not followed the 6 Nov deck rescale that 48, 79 and 110 mm followed)
            St = r.out / f"Z{z:03d}_scale_start"
            _copy_models(fin, St)
            for f in Path(a.cmods_from).glob("M2020_ZCAM*_focus_model.json"):
                if not (St / f.name).is_file():
                    shutil.copy2(f, St / f.name)
            rec["scale_test"] = {"factor": SCALE_TEST_FACTOR, "start_mm": _scale_zoom_rig(St, z, SCALE_TEST_FACTOR)}
            T = r.out / f"Z{z:03d}_scale_test"
            rc3 = r.rpp(["rpp_studies.calibration", "calib", "zcam", "--zoom", str(z), "--group", ZOOM_GROUP, "--root", str(a.root), "--no-promote",
                         "--wait-h", "0", "--out", str(T)] + zoom_args(a, z), f"zcam{z}_scale_test.log", St, a.joint_timeout_h)
            rec["scale_test"].update(exit=rc3, end_mm=_zoom_baseline_mm(T, z), folder=str(T))
            st_, en_, he_ = rec["scale_test"]["start_mm"], rec["scale_test"]["end_mm"], rec["baseline_mm"]["held"]
            if None not in (st_, en_, he_) and abs(he_ - st_) > 1e-6:
                rec["scale_test"]["recovered"] = round((en_ - st_) / (he_ - st_), 3)   # 1: set by the data, 0: by the start
            r.log(f"zoom {z} mm scale test: held joint {he_} mm; from a start {st_} mm it ended at {en_} mm "
                  f"(recovered {rec['scale_test'].get('recovered')})")
        rec["state"] = "done" if rc == 0 else "failed"
        if zoom_args(a, z):
            rec["args"] = zoom_args(a, z)                    # 1.1.3: the gauge and the frames left out, for the record
        zst[key] = rec
        r.save()
        r.log(f"zoom {z} mm: {rec['state']}, {rec['chosen']}" + (f" ({', '.join(free)} free)" if free else ""))
    # 1.1.3 (pf3c): the named variants of a zoom's joint - tests beside the joint, never gathered into final_zooms
    vst = zst.setdefault("variants", {})
    for name in (getattr(a, "zoom_variants", None) or ()):
        z, extra, why = ZOOM_VARIANTS[name]
        if z not in a.zooms or ((vst.get(name) or {}).get("state") == "done" and "zooms" not in (a.redo or [])):
            continue
        V = r.out / f"Z{z:03d}_{name}"
        rc = r.rpp(["rpp_studies.calibration", "calib", "zcam", "--zoom", str(z), "--group", ZOOM_GROUP, "--root", str(a.root), "--no-promote",
                    "--wait-h", "0", "--out", str(V)] + zoom_args(a, z, extra), f"zcam{z}_{name}.log", fin, a.joint_timeout_h)
        vst[name] = {"zoom": z, "exit": rc, "folder": str(V), "args": zoom_args(a, z, extra), "why": why,
                     "state": "done" if rc == 0 else "failed"}
        r.save()
        r.log(f"zoom {z} mm variant {name}: {vst[name]['state']}")
    if not a.dry_run:
        n_ = gather_zooms(r)
        r.log(f"final_zooms: the final law with {n_} zoom model(s) of this run's joints (the others freeze-3's)")
        try:
            zoom_summary(r)
        except Exception as e:                       # noqa: BLE001 - a table beside the results; the run goes on
            r.log(f"zoom summary not written: {type(e).__name__}: {e}")


# 1.1.3 (pf3c; Christian, 8 Dec 2026: "we might need a pf3c or something that helps fix the z48 and z63 issues").
# name: (zoom, the calib zcam arguments on top of the run's, what the variant tells)
ZOOM_VARIANTS: Dict[str, Tuple[int, List[str], str]] = {
    "prior_gauge": (63, ["--zcam-seq-gauge", "prior"],
                    "the pf3 gauge with this run's frames: what the gauge alone changes"),
    "no_rockytop": (63, ["--zcam-leave-out", "rockytop:*"],
                    "Rockytop's Mastcam-Z frames left out: how far its three sequences pull the law and the others' offsets"),
    "slope_free": (63, ["--zcam-no-slope-floor"],
                   "the left eye's focus slope as fitted: is it still negative once the line goes through its data"),
    "rig_rotation": (63, ["--zcam-rig-fit", "rotation"],
                     "the rig translation held at its start: do the offsets move with the camera's place along the boresight"),
}


def zoom_args(a: argparse.Namespace, z: int, extra: Sequence[str] = ()) -> List[str]:
    """The arguments every joint of zoom ``z`` gets on top of the chain's own: ``--zcam-seq-gauge`` and the
    ``--zcam-leave-out ZOOM:SITE:GLOB`` of this zoom, then a variant's ``extra``.  A variant's gauge replaces the run's;
    its frames left out are added to the run's (one option: a repeated nargs option would keep only the last)."""
    extra = list(extra)
    gauge = getattr(a, "zcam_seq_gauge", None)
    out_: List[str] = []
    left = [str(s_).split(":", 1)[1] for s_ in (getattr(a, "zcam_leave_out", None) or ())
            if str(s_).split(":", 1)[0].strip() == str(int(z))]
    rest: List[str] = []
    i = 0
    while i < len(extra):
        if extra[i] == "--zcam-seq-gauge":
            gauge = extra[i + 1]
            i += 2
        elif extra[i] == "--zcam-leave-out":
            i += 1
            while i < len(extra) and not extra[i].startswith("--"):
                left.append(extra[i])
                i += 1
        else:
            rest.append(extra[i])
            i += 1
    if gauge:
        out_ += ["--zcam-seq-gauge", str(gauge)]
    if left:
        out_ += ["--zcam-leave-out"] + left
    return out_ + rest


def _zoom_row(folder: Path, z: int) -> Optional[Dict[str, Any]]:
    """One joint's numbers for the summary: per eye fx at the reference focus (high state), the focus slope, the
    high / low ratio and the gauge check; the residual median; the sequences of Rockytop."""
    f = Path(folder) / "zcam_joint.json"
    if not f.is_file():
        return None
    d = _read(f)
    try:
        from .ztied import gauge_check
        gc = d.get("sequence_gauge_check") or gauge_check(d.get("sequence_offsets") or [])
    except Exception:                                # noqa: BLE001
        gc = {}
    eyes = {}
    for eye, e in sorted((d.get("eyes") or {}).items()):
        t = e.get("terms") or {}
        hi, lo = t.get("a_fx_backlash"), t.get("a_fx_regular")
        eyes[eye] = {"fx_high_px": hi, "slope_px_per_count": t.get("b"),
                     "high_over_low": (float(hi) / float(lo)) if (hi and lo and e.get("regular_bins")) else None,
                     "ratio_hold": e.get("ratio_hold"), "f0_sd_px": (e.get("f0_sd") or {}).get("adopted_px"),
                     "gauge": {k: (gc.get(eye) or {}).get(k, {}).get("weighted_mean_ppm") for k in ("all", "high", "low_only")}}
    res_ = d.get("zcam") or {}
    return {"folder": str(folder), "gauge": d.get("sequence_gauge"), "blocks": list(d.get("blocks") or []),
            "left_out": d.get("leave_out_patterns") or {}, "slope_floor": (d.get("slope_floor") or {}).get("held_at_0") or {},
            "median_px": res_.get("zcam_median_px") if isinstance(res_, dict) else None, "eyes": eyes,
            "sequences": [{k: r_.get(k) for k in ("eye", "block", "sol", "sequence", "states", "images", "observations", "ppm", "sd_ppm", "held")}
                          for r_ in (d.get("sequence_offsets") or [])]}


def zoom_summary(r: Run) -> Dict[str, Any]:
    """1.1.3: ``zoom_summary.json`` and ``.md`` - every zoom joint of this run, its variants and, for a second pass, the
    first pass's joint of the same zoom: fx at the reference focus (high state) with its change in ppm, the focus slope,
    the high / low ratio, and the observation-weighted mean of the fitted sequence offsets (the gauge check: near 0
    when the line goes through its data)."""
    zst = r.status.get("zooms") or {}
    first = Path(r.status["pass2_of"]) if r.status.get("pass2_of") else None
    out: Dict[str, Any] = {"run": str(r.out), "first_pass": str(first) if first else None, "zooms": {}}
    for key, rec in sorted(((k, v) for k, v in zst.items() if str(k).isdigit() and isinstance(v, dict)), key=lambda kv: int(kv[0])):
        z = int(key)
        rows: Dict[str, Any] = {}
        if first is not None:
            for nm in ("free", "held"):
                row = _zoom_row(first / f"Z{z:03d}_{nm}", z)
                if row is not None and (nm == "held" or (_read(first / "pf3_status.json").get("zooms", {}).get(key, {}).get("chosen") == "free")):
                    rows["first pass"] = row
                    break
        row = _zoom_row(Path((rec.get(rec.get("chosen") or "held") or {}).get("folder") or ""), z)
        if row is not None:
            rows["this run"] = row
        for name, v in sorted((zst.get("variants") or {}).items()):
            if int(v.get("zoom") or 0) == z:
                row = _zoom_row(Path(v["folder"]), z)
                if row is not None:
                    row["why"] = v.get("why")
                    rows[name] = row
        if rows:
            out["zooms"][key] = rows
    L = ["# Mastcam-Z zoom joints: summary", "",
         "fx: the high-state line at the reference focus. Change: against the first row of the zoom. Gauge check: the "
         "observation-weighted mean of the fitted sequence offsets (all / with high-state frames / low state only); a "
         "line through its data has the second near 0, and the third is how far the low-state sequences sit from the "
         "low-state line that the high / low ratio places.", ""]
    for key, rows in out["zooms"].items():
        L += [f"## {int(key)} mm", "", "| Joint | Gauge | Eye | fx (px) | Change (ppm) | Slope (px/count) | High / low | "
              "Offsets' mean, all / high / low only (ppm) | Median (px) |", "|---|---|---|---|---|---|---|---|---|"]
        base = next(iter(rows.values()))
        for name, row in rows.items():
            for eye, e in row["eyes"].items():
                b0 = (base["eyes"].get(eye) or {}).get("fx_high_px")
                ch = f"{1e6 * (e['fx_high_px'] / b0 - 1):+.0f}" if (b0 and e.get("fx_high_px") and row is not base) else "-"
                g_ = " / ".join("-" if e["gauge"].get(k) is None else f"{e['gauge'][k]:+.0f}" for k in ("all", "high", "low_only"))
                ratio = "-" if e.get("high_over_low") is None else f"{e['high_over_low']:.5f}" + (" (held)" if e.get("ratio_hold") else "")
                slope = "-" if e.get("slope_px_per_count") is None else f"{e['slope_px_per_count']:+.5f}" + (" (held at 0)" if eye in row["slope_floor"] else "")
                med = "-" if row.get("median_px") is None else f"{row['median_px']:.3f}"
                fx = "-" if e.get("fx_high_px") is None else f"{e['fx_high_px']:.2f}"
                L.append(f"| {name} | {row.get('gauge') or '-'} | {eye} | {fx} | {ch} | {slope} | {ratio} | {g_} | {med} |")
        notes = [f"- {name}: {row['why']}" for name, row in rows.items() if row.get("why")]
        lo = sorted({f"{s_} {', '.join(g_)}" for row in rows.values() for s_, g_ in (row.get("left_out") or {}).items()})
        if lo:
            notes.append("- frames left out: " + "; ".join(lo))
        rk = [(name, q) for name, row in rows.items() for q in row["sequences"] if q.get("block") == "rockytop" and not q.get("held")]
        if rk:
            L += ["", "Rockytop's sequences (fitted offset, ppm of f):", "", "| Joint | Eye | Sol | Sequence | State | Frames | Offset (ppm) |", "|---|---|---|---|---|---|---|"]
            for name, q in rk:
                st_ = "low" if q.get("states") == ["regular"] else "high" if q.get("states") == ["backlash"] else "both"
                L.append(f"| {name} | {q['eye']} | {q.get('sol')} | {q.get('sequence')} | {st_} | {q.get('images')} | "
                         + ("-" if q.get("ppm") is None else f"{q['ppm']:+.0f}") + " |")
        L += [""] + notes + [""]
    (r.out / "zoom_summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (r.out / "zoom_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    r.log(f"zoom summary: {r.out / 'zoom_summary.md'}")
    return out


def gather_zooms(r: Run) -> int:
    """``final_zooms``: the final models with each zoom's chosen joint result on top (1.1.0, 2 Dec 2026: the zoom
    joints' models were in their own folders only, so the steps after them - the Navcam + 34 mm joint above all - still
    started from the freeze-3 Mastcam-Z models, not "the final 34 mm model").  -> the zoom models taken."""
    fin, dst = r.out / "final", r.out / "final_zooms"
    _copy_models(fin, dst)
    n = 0
    for key, rec in (r.status.get("zooms") or {}).items():
        if not str(key).isdigit() or not isinstance(rec, dict) or rec.get("state") != "done":
            continue
        folder = (rec.get(rec.get("chosen") or "held") or {}).get("folder")
        f = _zoom_file(Path(folder), int(key)) if folder else None
        if f is not None and f.is_file():
            shutil.copy2(f, dst / f.name)
            n += 1
    return n


SCALE_TEST_FACTOR = 0.998           # the scale test's start: the zoom's rig 0.2 % shorter (the Navcam's label -> deck change)


def _zoom_file(folder: Path, z: int) -> Optional[Path]:
    hits = sorted(Path(folder).rglob(f"M2020_ZCAM{int(z):03d}_focus_model.json"))
    return hits[0] if hits else None


def _zoom_baseline_mm(folder: Path, z: int) -> Optional[float]:
    """The rig baseline (mm) of the zoom's focus model in ``folder`` (searched below it), or None."""
    f = _zoom_file(folder, z)
    try:
        b = (_read(f).get("rig") or {}).get("baseline_m") if f else None
        return round(1e3 * float(b), 3) if b is not None else None
    except (OSError, ValueError, TypeError):
        return None


def _scale_zoom_rig(folder: Path, z: int, factor: float) -> Optional[float]:
    """The zoom's rig translation (and its baseline) in ``folder`` scaled by ``factor``; the new baseline (mm)."""
    f = Path(folder) / f"M2020_ZCAM{int(z):03d}_focus_model.json"
    if not f.is_file():
        return None
    d = _read(f)
    rig = d.get("rig") or {}
    if "t_sensor_from_ref" not in rig:
        return None
    rig["t_sensor_from_ref"] = [float(x) * factor for x in rig["t_sensor_from_ref"]]
    if rig.get("baseline_m") is not None:
        rig["baseline_m"] = float(rig["baseline_m"]) * factor
    rig["note_scale_test"] = f"pf3 scale test: translation x {factor} of the final model's"
    d["rig"] = rig
    f.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return round(1e3 * float(rig.get("baseline_m") or 0.0), 3) or None


def step_budget(r: Run) -> None:
    k = int(r.status.get("final_loop") or 1)
    dc = _read(r.out / "datum.json")
    D = r.out / f"D{k}"
    final = dict(deck_params(_read(D / "eod_report.json")) if (D / "eod_report.json").is_file() else {})
    final.update(law_params(r.out / "final"))
    # 1.1.0 (2 Dec, the review): "stat" is documented as the larger of the formal and the jackknife sd, but the Navcam
    # and Hazcam terms carried their formal sd alone (99 of the law's 135 terms none at all).  The tests' grouped block
    # jackknife is merged in here - the budget runs after the tests
    jk = jackknife_sd_of(r)
    n_jk = 0
    for name, sdv in ((jk or {}).get("sd") or {}).items():
        p_ = final.get(name)
        if p_ is None or len(sdv) != len(p_["value"]):
            continue
        j_ = np.array([np.nan if x is None else float(x) for x in sdv])
        f_ = np.full(len(j_), np.nan) if p_.get("sd") is None else np.asarray(p_["sd"], float)
        m_ = np.fmax(f_, j_)
        if np.isfinite(m_).any():
            p_["sd"] = np.where(np.isfinite(m_), m_, 0.0).tolist()
            n_jk += 1
    r.log(f"budget: the block jackknife is in the statistical sd of {n_jk} law terms" if jk else
          "budget: no block jackknife yet - the law terms carry their formal sd alone")
    prev = {}
    if (r.out / f"L{k - 1}").is_dir():
        prev.update(law_params(r.out / f"L{k - 1}"))
    pd = (r.out / f"D{k - 1}" / "eod_report.json") if k > 1 else (r.out / "D0_eod_report.json")
    if pd.is_file():
        prev.update(deck_params(_read(pd)))
    variants = {n: deck_params(_read(r.out / f"D{k}_{n}" / "eod_report.json"))
                for n in DECK_VARIANTS if (r.out / f"D{k}_{n}" / "eod_report.json").is_file()}
    rows = budget(final, dc, variants, prev)
    (r.out / "budget.json").write_text(json.dumps(rows, indent=1, default=float), encoding="utf-8")
    with open(r.out / "budget.csv", "w", encoding="utf-8") as f:
        f.write("name,kind,value,stat,datum,variant,loop,total,thermal_systematic\n")
        for row in rows:
            f.write(",".join([row["name"], row["kind"]] + [";".join(f"{x:.6g}" for x in (row[c] or []))
                                                            for c in ("value", "stat", "datum", "variant", "loop", "total")]
                             + [";".join(f"{x:.6g}" for x in row["thermal_systematic"]) if row["thermal_systematic"] else ""]) + "\n")


def _tests(r: Run):
    from .pf3_tests import Tests
    return Tests(r)


def step_tests(r: Run) -> None:
    if r.a.tests == "none":
        return
    if not r.a.dry_run:
        _need_models(r.out / "final", "the tests")
    t = _tests(r)
    for k in ("jk", "test1", "test2", "test4", "test3"):
        t.run(k)


def step_nztest(r: Run) -> None:
    if r.a.tests != "none":
        _tests(r).run("test5")
        _tests(r).run("test7")                      # 1.1.0: the Mastcam-Z thermal test (focal length, principal point, rig)


def step_bartest(r: Run) -> None:
    if r.a.tests != "none":
        _tests(r).run("test6")


def step_finaltests(r: Run) -> None:
    if r.a.tests == "none":
        return
    if not r.a.dry_run:
        _need_models(r.out / "final", "the final tests")
    t = _tests(r)
    for k in ("test8", "test9", "test11", "test12", "test10", "test13"):
        if k in (r.a.final_tests or ()):
            t.run(k)


def step_report(r: Run) -> None:
    L = ["# pf3: the post-freeze-3 calibration chain", "", f"Made {now()} in `{r.out}`.", ""]
    if r.status.get("pass2_of"):
        L[2:2] = [f"Second pass of the Mastcam-Z joints of `{r.status['pass2_of']}`: the engineering-camera law, loops, gauge "
                  f"step, error runs and tests are that run's; this pass ran {', '.join(r.status.get('pass2_steps') or ())} "
                  "on the blocks as they stood when it started.", ""]
    for k, lp in sorted(r.status.get("loops", {}).items()):
        c = lp.get("compare") or {}
        L.append(f"- loop {k}: law worst change {c.get('law_worst_z', float('nan')):.2f} sd, deck worst "
                 f"{c.get('deck_worst_z', float('nan')):.2f} sd, {'converged' if c.get('converged') else 'not converged'}")
    if (r.out / "datum.json").is_file():
        dc = _read(r.out / "datum.json")
        L += ["", "## The survey datum", "",
              f"Scale sd {dc['sd'][0]:.1f} ppm; rotation sd {', '.join(f'{x * MD * 1e-3:.2f}' for x in dc['sd'][1:4])} mdeg; "
              f"translation sd {', '.join(f'{x:.3f}' for x in dc['sd'][4:7])} mm (about the targets' weighted centroid).",
              f"Thermal systematic (aluminum surveyed at {SURVEY_T_C:g} C, deck at {REF_T_C:g} C): {dc.get('thermal_scale_ppm_at_-20C', 0):+.0f} ppm "
              "of every length - not in the totals."]
    if (r.out / "budget.json").is_file():
        L += ["", "## Budget (1-sigma)", "", "| parameter | value | stat | datum | variant | loop | total | thermal |",
              "|---|---|---|---|---|---|---|---|"]
        for row in _read(r.out / "budget.json"):
            fm = lambda x: ", ".join(f"{v:.4g}" for v in x) if x else "-"   # noqa: E731
            L.append(f"| {row['name']} | {fm(row['value'])} | {fm(row['stat'])} | {fm(row['datum'])} | {fm(row['variant'])} | "
                     f"{fm(row['loop'])} | {fm(row['total'])} | {fm(row['thermal_systematic'])} |")
    zs = r.status.get("zooms") or {}
    if zs:
        L += ["", "## Mastcam-Z zooms", ""]
        for z, rec in sorted(((k, v) for k, v in zs.items() if str(k).isdigit()), key=lambda x: int(x[0])):
            L.append(f"- {z} mm: {rec.get('state')}, {rec.get('chosen')}" + (f" ({', '.join(rec['free']['terms'])} free)" if rec.get("free") else ""))
        L += ["", "## One scale for every camera", "",
              "The Navcam baseline is the deck's; every other pair takes its scale from it through its joint (the Navcam held "
              "at the final law). The scale test starts a zoom's joint from a rig 0.2 % shorter: recovered 1 = the terrain "
              "sets that baseline, 0 = it stays a model value.", "",
              "| pair | baseline start (mm) | after the joint (mm) | scale test: start / end (mm) | recovered |", "|---|---|---|---|---|"]
        for nm in ("M2020_N_rig.json", "M2020_F_rig.json"):
            f = r.out / "final" / nm
            if f.is_file():
                b_ = _read(f).get("baseline_m")
                L.append(f"| {nm[6:7]} rig | {1e3 * b_:.3f} | (deck / Hazcam joint) | - | - |" if b_ else f"| {nm} | - | - | - | - |")
        for z, rec in sorted(((k, v) for k, v in zs.items() if str(k).isdigit()), key=lambda x: int(x[0])):
            bm, stt = rec.get("baseline_mm") or {}, rec.get("scale_test") or {}
            L.append(f"| Z{int(z):03d} | {bm.get('start')} | {bm.get('held')} | "
                     + (f"{stt.get('start_mm')} / {stt.get('end_mm')} | {stt.get('recovered')} |" if stt else "- | - |"))
    if r.a.tests != "none" and (r.out / "tests").is_dir():
        try:
            L += _tests(r).report_lines()
        except Exception as e:                                   # noqa: BLE001
            L += ["", f"(tests: {type(e).__name__}: {e})"]
    (r.out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def _read(f: Path) -> Dict[str, Any]:
    return json.loads(Path(f).read_text(encoding="utf-8"))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m rpp_studies.calibration.pf3", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=r"D:\rover_blocks_f3", help="the blocks root")
    ap.add_argument("--out", default=r"D:\rover_blocks_f3\camera_analysis\pf3")
    ap.add_argument("--cmods-from", default=r"D:\rover_blocks_f3\cmods_freeze3", help="the start models (freeze-3)")
    ap.add_argument("--blocks-file", default=r"D:\rover_blocks\_transfer\navcam_giant_joint_blocks.txt",
                    help="the ecam blocks of the Navcam joint (NAME=WORK lines)")
    ap.add_argument("--hazcam-blocks-file", default=r"D:\rover_blocks\_transfer\pf3_hazcam_blocks.txt",
                    help="the blocks with Hazcam frames (the saved Navcam copies of the old blocks have none)")
    ap.add_argument("--navjoint", default=r"D:\rover_blocks\camera_analysis\navcal_tied_20261103\navcam_joint",
                    help="the deck joint's reference rig (the 3 Nov Navcam joint)")
    ap.add_argument("--deck-work", default=r"D:\rover_frame_eod_early", help="the deck joint's work folder (its data)")
    ap.add_argument("--deck-pkg", default=r"D:\code\RPP\Claude outputs\deck_joint_2026-11-08")
    ap.add_argument("--deck-late", default=r"D:\code\RPP\Claude outputs\deck_joint_late_2026-11-13", help="all_report.py's folder")
    ap.add_argument("--mppp-home", default=r"D:\code\MPPP_eod")
    ap.add_argument("--mppp-env", default=r"D:\code\MPPP\scripts\windows\mppp_env.bat")
    ap.add_argument("--deck-python", default=None, help="the deck package's python (default: python after mppp_env.bat)")
    ap.add_argument("--rpp-src", default=None, help="this RPP's src folder (the deck joint evaluates the law with it)")
    ap.add_argument("--label-index", default=r"D:\rover_blocks\camera_analysis\rover_frame_labels.json")
    ap.add_argument("--chain-exclude", default="S067D0000")
    ap.add_argument("--deck-iters", type=int, default=60)
    ap.add_argument("--target-sigma-scale", nargs="+", default=None, metavar="NAME=FACTOR",
                    help="1.1.3: the deck joint's survey sigma factor per target (default pf3's, AFT1=2; freeze 4's form "
                         "is AFT1=10: 1.5 / 1.5 / 3.0 mm, Christian, 8 Dec 2026)")
    ap.add_argument("--deck-timeout-h", type=float, default=12.0)
    ap.add_argument("--joint-timeout-h", type=float, default=48.0)
    ap.add_argument("--zooms", type=int, nargs="+", default=list(ZOOMS))
    ap.add_argument("--edge-px", type=float, default=EDGE_PX)
    ap.add_argument("--tol", type=float, default=TOL_SIGMA)
    ap.add_argument("--max-loops", type=int, default=MAX_LOOPS)
    ap.add_argument("--scale-test-zooms", type=int, nargs="*", default=[34, 63],
                    help="zooms whose joint runs again from a rig 0.2 %% shorter (does the terrain set the baseline?)")
    ap.add_argument("--wait-h", type=float, default=36.0)
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--no-deck-start", action="store_true", help="seed: L0 is freeze-3 alone (not the 16 Nov deck rig on it)")
    ap.add_argument("--python", default=None)
    # 1.1.0: the tests for paper 2 (pf3_tests)
    ap.add_argument("--tests", choices=("all", "none"), default="all", help="the six tests for paper 2 (default all)")
    ap.add_argument("--tests-pick", nargs="+", default=None, metavar="TEST",
                    choices=("jk",) + tuple(f"test{i}" for i in range(1, 14)),
                    help="1.1.1 (Christian, 4 Dec 2026: stop the refits, keep what the paper needs): run only these tests; the "
                         "others are left as they are (not run, not marked); default: every test --tests and --final-tests name")
    ap.add_argument("--tests-blocks-file", default=r"D:\rover_blocks\_transfer\pf3_tests_blocks.txt",
                    help="the blocks of the tests' Navcam refits and the jackknife (12 by default; the giant list when missing)")
    ap.add_argument("--jk-groups", type=int, default=6, help="the jackknife's groups of blocks (one refit each)")
    ap.add_argument("--t3-start", nargs="*", default=[], metavar="NAME=DIR", help="test 3: more start folders (the perturbed L0 is always run)")
    ap.add_argument("--no-t3-perturb", action="store_true", help="test 3: not the perturbed start")
    ap.add_argument("--pds", default=r"D:\data\m2020", help="test 6: the PDS archive (the deck pairs)")
    ap.add_argument("--t6-workers", type=int, default=4)
    # 1.1.0 (2 Dec 2026): the final tests
    ap.add_argument("--final-tests", nargs="*", default=["test8", "test9", "test10", "test11", "test12", "test13"],
                    choices=("test8", "test9", "test10", "test11", "test12", "test13"),
                    help="the final tests run (default all): test8 the bar through the label models and their half-pixel "
                         "terms, test9 the Mastcam-Z baseline by zoom, test10 a free Navcam e0 in the deck joint, test11 the "
                         "rear Hazcam with its label E, test12 the gauge of NL's cx, test13 the Navcam ray-origin table")
    ap.add_argument("--zbase-zooms", type=int, nargs="*", default=[63, 110],
                    help="test9: zooms whose joint runs again with the baseline held at the 34 mm joint's plus the label offset")
    ap.add_argument("--e0-script", default="joint_ba_e0.py", help="test10: the deck package's joint script with --nav-e0")
    ap.add_argument("--gauge", choices=("auto", "off"), default="auto",
                    help="auto (default): a loop that ends without converging is followed by the gauge test, and the less "
                         "significant of a pair of terms the data let slide is held in the loop's Navcam joint; off: no test")
    ap.add_argument("--gauge-loops", type=int, default=2, help="passes of the loop after the gauge step holds a term")
    ap.add_argument("--loop-hold", nargs="*", default=[], metavar="TERM",
                    help="more global terms held in the loop's Navcam joint (e.g. G_NL_cx: the gauge of test12); default none")
    ap.add_argument("--stop-after", default=None, choices=STEPS, help="end after this step (test 3's runs: loop)")
    ap.add_argument("--zcam-seq-gauge", choices=("prior", "weighted", "sum_to_zero"), default=None,
                    help="1.1.3 (pf3c): the sequence offsets' gauge of every zoom joint of this run (default: the joint's own, "
                         "prior - the pf3 form); sum_to_zero puts each line through its observation-weighted data")
    ap.add_argument("--zcam-leave-out", nargs="+", default=None, metavar="ZOOM:SITE:GLOB",
                    help="1.1.3 (pf3c): Mastcam-Z images left out of that zoom's joints, e.g. 63:rose_river_falls:*ZCAM08462*")
    ap.add_argument("--zoom-variants", nargs="*", default=[], choices=sorted(ZOOM_VARIANTS),
                    help="1.1.3 (pf3c): named test joints run beside a zoom's joint (never gathered into final_zooms): "
                         + "; ".join(f"{k} ({v[0]} mm): {v[2]}" for k, v in sorted(ZOOM_VARIANTS.items())))
    ap.add_argument("--pass2-of", default=None, metavar="PF3_OUT",
                    help="a second pass of the Mastcam-Z joints (1.1.0, Christian 2 Dec 2026): start from that pf3 run's final law "
                         "(its loops, gauge, errors and tests are taken as they are) and run --pass2-steps on the blocks as they "
                         "stand now, in --out (a new folder)")
    ap.add_argument("--pass2-steps", nargs="+", default=list(PASS2_STEPS), choices=STEPS,
                    help="the steps a second pass runs (default: %(default)s)")
    ap.add_argument("--redo", nargs="*", default=[], choices=STEPS + LOOP_STEPS + ("jk",) + tuple(f"test{i}" for i in range(1, 14)))
    ap.add_argument("--only", default=None, choices=STEPS)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def start_pass2(r: Run) -> None:
    """1.1.0 (Christian, 2 Dec 2026: "let's make the new blocks a second pass on pf3"): a second pass of the Mastcam-Z
    joints after the first pf3 run, for blocks aligned or realigned after it (Artuby Ridge, Hans Amundsen Workspace;
    Hippo Pools, Airey Hill, Chal Rocks Large with ZCAM08060, Butler Landing) and for fixes to what the first pass's
    joints ran into.  The engineering-camera law is the first pass's final law, copied, not fitted again: its loops,
    gauge step, error runs and tests stand as they are, and only --pass2-steps run here.  Made once, when --out has
    no pf3 status yet."""
    a = r.a
    first = Path(a.pass2_of)
    if first.resolve() == r.out.resolve():
        raise StepFailed("--pass2-of names --out itself: give the second pass a folder of its own")
    if r.status.get("pass2_of"):
        if Path(r.status["pass2_of"]).resolve() != first.resolve():
            raise StepFailed(f"{r.out} is a second pass of {r.status['pass2_of']}, not of {first}")
        return
    sf = first / "pf3_status.json"
    if not sf.is_file():
        raise StepFailed(f"--pass2-of: no pf3 status in {first}")
    st = json.loads(sf.read_text(encoding="utf-8"))
    steps = st.get("steps") or {}
    if (steps.get("loop") or {}).get("state") != "done" and not st.get("final_loop"):
        raise StepFailed(f"--pass2-of: the first pass in {first} has no final law yet (its loop step is not done)")
    if not all((first / "final" / n).is_file() for n in NAV_FILES):
        raise StepFailed(f"--pass2-of: {first / 'final'} lacks the final Navcam law ({', '.join(NAV_FILES)})")
    if not a.dry_run:
        shutil.copytree(first / "final", r.out / "final", dirs_exist_ok=True)
        for n in ("datum.json", "budget.json", "budget.csv", "gauge.json"):
            if (first / n).is_file():
                shutil.copy2(first / n, r.out / n)
    keep = {k: v for k, v in st.items() if k not in ("steps", "zooms", "args", "created", "updated")}
    r.status.update(keep)
    r.status["pass2_of"] = str(first)
    r.status["pass2_steps"] = list(a.pass2_steps)
    lad = (st.get("zooms") or {}).get("ladder")
    if lad:
        # 1.1.3: the first pass's zoom ladder stands.  Made again here it would be a new dated folder under the root,
        # which every later joint (of any run) then reads as the newest ladder
        r.status["zooms"] = {"ladder": dict(lad, note=f"the first pass's ({first}); not made again")}
    for s_ in STEPS:
        if s_ in a.pass2_steps:
            r.status["steps"].pop(s_, None)
        else:
            r.status["steps"][s_] = dict(state="done", at=now(), note=f"the first pass's ({first})",
                                         first_pass=(steps.get(s_) or {}).get("state"))
    r.save()
    r.log(f"second pass of {first}: its final law copied; running {', '.join(a.pass2_steps)} on the blocks as they stand now")


PASS2_STEPS = ("zooms", "finaltests", "report")
# 1.1.0 (2 Dec 2026, found before pf3's first zoom joint): the joints were called without --group, so calib took its
# default, zcam<zoom>_joint where the site table has one (34 mm: 7 sites, 5 of them aligned) and zcam<zoom>_consensus
# elsewhere (none for 26 and 100 mm: "no group").  The freeze-3 joints ran on the freeze's group (freeze.JOINT_GROUP):
# both lists, each site taken at the zooms of its "zcam" list - 18 blocks at 34 mm on 22 Nov
ZOOM_GROUP = "zcam34_joint,zcam_consensus"

FUNCS = {"preflight": step_preflight, "wait": step_wait, "seed": step_seed, "loop": step_loop, "gauge": step_gauge, "errors": step_errors, "tests": step_tests,
         "zooms": step_zooms, "nztest": step_nztest, "budget": step_budget, "bartest": step_bartest,
         "finaltests": step_finaltests, "report": step_report}


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    if a.rpp_src is None:
        a.rpp_src = str(Path(__file__).resolve().parents[2])
    r = Run(a)
    if a.status:
        print(json.dumps(r.status, indent=1, default=str))
        return 0
    if a.pass2_of:
        try:
            start_pass2(r)
        except StepFailed as e:
            r.log(f"pf3 second pass not started: {e}")
            return 1
    for s in STEPS:
        if a.stop_after and STEPS.index(s) > STEPS.index(a.stop_after):      # 1.1.0: --stop-after
            break
        if a.only and s != a.only:
            continue
        if r.done(s) and s != "loop":
            continue
        r.log(f"step {s}")
        r.mark(s, "running")
        try:
            FUNCS[s](r)
            r.mark(s, "done")
        except Exception as e:                       # noqa: BLE001 - logged; the run goes on where it can
            r.mark(s, f"failed: {type(e).__name__}: {e}")
            r.log(f"step {s} failed: {type(e).__name__}: {e}")
            if s in ("preflight", "seed", "loop") or isinstance(e, StepFailed):
                r.log("pf3 stopped - fix what the line above says, then run it again (it goes on where it was)")
                return 1
    r.log("pf3: " + str(r.out / "report.md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
