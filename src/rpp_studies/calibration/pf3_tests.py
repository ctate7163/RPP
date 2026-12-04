"""
pf3's six tests for paper 2 (1.1.0; Christian, 1 Dec 2026, 11:20: "for the postf3 tests, include these
recommendations so that the run produces the values needed for the paper").  The recommendations are in the
project as ``claude/pf3-tests-2026-12-01-...``; each test here writes one table under ``<pf3 out>/tests``:

  jk      the grouped block jackknife of the converged Navcam law on the test blocks (--tests-blocks-file, 12 blocks by
          default: one refit per left-out group of --jk-groups) - the realistic sd every test below is judged in
  test1   model-form tests: each term of the final form removed (or a held term freed) in one refit each; the Navcam,
          the Hazcams and Mastcam-Z 34 / 63 / 110 mm -> tests/model_form.csv
  test2   temperature against season and block: the diagnostic bins of the converged law split into the within-block
          and the between-block temperature, then L_s (sin, cos), sol and local time one at a time -> tests/temperature.csv
          and tests/temperature.png
  test4   the priors: position and attitude prior sigmas x0.25, x4 and (nearly) off, alone and together; the rig
          translation free (each block's own baseline against the deck's) -> tests/priors.csv, tests/baseline_by_block.csv
  test3   the start: the pf3 loop again from a perturbed start (every law term about 3 jackknife sd off) and from any
          --t3-start NAME=DIR -> tests/starts.csv
  test5   the Navcam + 34 mm joint on the final law and the final 34 mm model, and the lawcheck of its Navcam law on the
          Navcam-only blocks -> tests/nz34.csv
  test6   the differential bar (LDIFF-RDIFF, 909.90 mm surveyed, never fitted) measured in every archive deck pair with
          the final models; station jackknife -> tests/diff_bar.json

Every effect is given twice: in jackknife sd ("jk z") and as a size (px at the frame's edge over -50 .. +10 degC,
ppm of focal length, % of range at 10 m).  A term is justified when |jk z| >= 2 and it moves the edge by >= --edge-px.

The final tests (2 Dec 2026, Christian: "for the Final-stage pf3 tests I would add ..."; pf3's step ``finaltests``):

  test8   the differential bar through the label models (both eyes' label CAHVORE in the rover frame, the same
          detections, no fit) beside test 6's, and whether the reduced-resolution label models carry the Camera SIS's
          half-pixel terms -> tests/diff_bar_label.json, tests/diff_bar_label_pairs.csv, tests/label_half_pixel.json
  test9   the Mastcam-Z baseline by zoom: every zoom's joint baseline against the pre-flight label baseline, and for
          --zbase-zooms (63, 110) the joint again with the baseline held at the 34 mm joint's plus the label's
          zoom-to-zoom offset -> tests/zcam_baseline.csv
  test10  a free entrance-pupil term e0 for the Navcam in the deck joint (the deck package's joint_ba_e0.py), against
          the same joint with e0 held at 0 -> tests/navcam_e0.json, tests/navcam_e0.csv
  test11  the rear Hazcams fitted with their label E against E = 0 (and half of it) -> tests/hazcam_pupil.csv
  test12  the gauge of the direction the loop does not converge in (NL and NR cx and p2 against the mast's Q_L: loops 2
          and 3 moved the two eyes' cx by +0.15 / -0.11 px, then back by -0.04 / +0.04): the Navcam joint with NL's cx
          held where it is, held 1 px away, and with both eyes' cx held -> tests/gauge.csv
  test13  how far the Navcam's ray origin moves with the pupil, at each deck target's range and field angle
          -> tests/navcam_pupil.json, tests/navcam_pupil_targets.csv, tests/navcam_pupil_grid.csv; with a significant
          e0 from test10 the bar again from the moved pupil -> tests/diff_bar_e0.json

What the six tests cannot do yet (listed in the report, not run): the roll with a late knee or a step at sol 900
(no such rig term), the Hazcam k1 thermal at 0, the Mastcam-Z sequence offsets at 0, the thermal lag (the joint's
index keeps one temperature per image, no history), other temperature keywords (the index keeps one), the per-block
pull of the Mastcam-Z frames on the Navcam (19 Nov proposal), the Mastcam-Z 34 mm bar.
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

TEST_STEPS = ("jk", "test1", "test2", "test4", "test3", "test5", "test6")
FINAL_TESTS = ("test8", "test9", "test11", "test12", "test10", "test13")
# test 9: |C_R - C_L| of the pre-flight label models, far-focus pair (mm; the PDS calibration collection
# calibration_camera/camera_models, read 2 Dec 2026 - claude/findings-2026-12-02-... section 3).  The baseline changes
# with zoom because the entrance pupil moves about 40 mm along the toed-in axes
ZCAM_LABEL_BASELINE_MM = {26: 242.61, 34: 243.31, 48: 244.09, 63: 244.33, 79: 244.45, 100: 243.95, 110: 243.58}
GAUGE_TERM = "G_NL_cx"                # test 12: the term held (NL's principal point x; NL's cy is held by default)
GAUGE_TERM_2 = "G_NR_cx"              # ... and NR's with it in the third run (loops 2 and 3 moved the two eyes' cx opposite ways)
GAUGE_STEP_PX = 1.0
GAUGE_PARTNERS = ("NL.cx", "NR.cx", "NL.p2", "NR.p2", "NL.p1", "NR.p1")   # the terms that move together along it
E0_MIN_MM, E0_MIN_Z = 0.5, 2.0        # test 13: the bar is measured again from the moved pupil at this e0 and z
JK_GROUPS = 6
KNOTS = (200.0, 250.0, 300.0, 340.0, 380.0, 420.0)
Z_JUSTIFIED = 2.0
EDGE_T_DEGC = (-50.0, -20.0, 10.0)
DIFF_BAR_MM = 909.90

# test 1, the Navcam: (name, calib navcam arguments, degrees of freedom of the comparison, what it tests).  dof > 0:
# the variant has that many fewer free terms than "full" (Δχ² = its cost above full's); dof < 0: the variant has more
# (Δχ² = full's cost above its); None: not nested - only ΔBIC.
NAV_VARIANTS: Tuple[Tuple[str, Tuple[str, ...], Optional[int], str], ...] = (
    ("alpha0", ("--zero", "S_NL_fx", "S_NR_fx"), 2, "focal thermal slope alpha = 0, both eyes"),
    ("alpha_shared", ("--tie-f-slope",), 1, "one alpha for both eyes (ppm/degC)"),
    ("beta0", ("--zero", "S_NL_k1", "S_NR_k1"), 1, "k1 thermal beta = 0 (NR's is tied to NL's)"),
    ("aniso_f", ("--aniso-f",), -2, "fx and fy their own thermal slopes"),
    ("pp_T", ("--form", "pp_T"), None, "pp_T form (principal points move with T) against rig_T"),
    ("K_pitch0", ("--zero", "K_pitch"), 1, "rig thermal pitch rate = 0"),
    ("K_yaw0", ("--zero", "K_yaw"), 1, "rig thermal yaw rate = 0"),
    ("K_roll0", ("--zero", "K_roll"), 1, "rig thermal roll rate = 0"),
    ("knee_linear", ("--zero", "H_pitch", "H_yaw"), 2, "no knee: pitch and yaw linear in sol"),
    ("early_free", ("--early-offsets",), -8, "early-mission offsets free (held at 0 since 3 Nov)"),
) + tuple((f"knot_{int(k)}", ("--knot", f"{k:g}"), 0, f"the knee at sol {k:g} (profile)") for k in KNOTS)
HAZ_VARIANTS = (
    ("haz_full", ("--hazcam-slope", "front"), 0, "the form: FL and FR their own slope, the rear the front mean"),
    ("haz_per_eye", ("--hazcam-slope", "per_eye"), -2, "a thermal slope per eye (the rear their own)"),
    ("haz_all", ("--hazcam-slope", "all"), 1, "one thermal slope for the four eyes"),
)
ZCAM_TEST_ZOOMS = (34, 63, 110)
ZCAM_VARIANTS = (
    ("full", (), 0, "the form"),
    ("ratio_global", ("--zcam-ratio-by", "global"), None, "one high / low ratio per eye (against one per block)"),
    ("aspect1", ("--zcam-aspect", "1.0"), 2, "square pixels (fy / fx = 1)"),
    ("no_early_step", ("--zcam-early-sol", "0"), 2, "no right-eye early step before sol 150"),
    ("eye_slopes", ("--eye-slope-tests",), 0, "one focus slope for both eyes (the joint's own eye-slope tests)"),
    ("seq_gauge_weighted", ("--zcam-seq-gauge", "weighted"), 0, "each state's line through its observation-weighted data (ztied.SEQ_GAUGE)"),
)
PRIOR_VARIANTS = (
    ("pos_x0.25", ("--prior-scale", "0.25", "1")), ("pos_x4", ("--prior-scale", "4", "1")),
    ("pos_off", ("--prior-scale", "100", "1")),                  # x100: off in effect, the blocks' datum still defined
    ("att_x0.25", ("--prior-scale", "1", "0.25")), ("att_x4", ("--prior-scale", "1", "4")),
    ("att_off", ("--prior-scale", "1", "0")),
    ("both_x0.25", ("--prior-scale", "0.25", "0.25")), ("both_x4", ("--prior-scale", "4", "4")),
)
PERTURB = {"f_rel": 5e-4, "alpha_ppm": 10.0, "beta": 3e-6, "rig_mdeg": 10.0, "baseline_mm": 0.3}
NOT_RUN = (
    "Navcam roll with a late knee (about sol 1500) or a step at sol 900: no such rig term in the joint",
    "Hazcam k1 thermal at 0: no option for it in calib hazcam",
    "Mastcam-Z sequence offsets at 0: no option for it in calib zcam",
    "thermal lag (an exponential average of earlier label temperatures): the joint's index keeps one temperature per image",
    "other temperature keywords: the index keeps one (the camera temperature)",
    "the per-block pull of the Mastcam-Z frames on the Navcam (one gradient evaluation): not built",
    "the Mastcam-Z 34 mm bar: the two ends never share a frame; not built",
)


# ------------------------------------------------------------------------------------------------- statistics
def delta_chi2(cost_reduced: float, cost_full: float, vf_full: float) -> float:
    """Δχ² of a reduced model against the fuller one: 2 (cost_reduced - cost_full) / the fuller fit's variance factor
    (the costs are Ceres' 0.5 Σ ρ(r²) of the same observations)."""
    return 2.0 * (float(cost_reduced) - float(cost_full)) / max(float(vf_full), 1e-12)


def delta_bic(dchi2: float, dof: int, n_obs: Optional[int]) -> Optional[float]:
    """BIC(reduced) - BIC(full) = Δχ² - dof ln n: positive when the fuller model is preferred."""
    if n_obs is None or n_obs <= 1:
        return None
    return float(dchi2) - int(dof) * math.log(float(n_obs))


def jackknife_sd(values: Sequence[float]) -> Optional[float]:
    """The delete-group jackknife sd of a parameter from its leave-group-out values: sqrt((g - 1) / g Σ (x_i - x̄)²)."""
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    g = len(x)
    if g < 2:
        return None
    return float(np.sqrt((g - 1) / g * np.sum((x - x.mean()) ** 2)))


def groups_of(names: Sequence[str], n_groups: int = JK_GROUPS) -> List[List[str]]:
    """The blocks in ``n_groups`` groups by a stable hash of the name (crc32): the same groups at every run."""
    out: List[List[str]] = [[] for _ in range(n_groups)]
    for n in names:
        out[zlib.crc32(n.encode()) % n_groups].append(n)
    if any(not g for g in out):                                  # a hash that left a group empty: round-robin
        out = [list(names[i::n_groups]) for i in range(n_groups)]
    return [g for g in out if g]


# ------------------------------------------------------------------------------------------------- Mars season
def mars_ls_deg(sol: float, landing_jd_utc: float = 2459264.3722) -> float:
    """The areocentric longitude of the Sun (deg) at a Mars 2020 sol (sol 0 = the landing sol; Allison & McEwen 2000,
    the main terms).  Landing: 2021-02-18 20:55 UTC."""
    msd0 = (landing_jd_utc + 69.184 / 86400.0 - 2405522.0028779) / 1.0274912517
    jd_tt = (msd0 + float(sol)) * 1.0274912517 + 2405522.0028779
    dt = jd_tt - 2451545.0
    M = math.radians(19.3871 + 0.52402073 * dt)
    a_fms = 270.3871 + 0.524038496 * dt
    eq = (10.691 + 3.0e-7 * dt) * math.sin(M) + 0.623 * math.sin(2 * M) + 0.050 * math.sin(3 * M) + 0.005 * math.sin(4 * M) \
        + 0.0005 * math.sin(5 * M)
    return (a_fms + eq) % 360.0


# ------------------------------------------------------------------------------------------------- test 2
def temperature_rows(res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The diagnostic bins of a Navcam joint's result (tied_joint.json): eye, block, T, sol, local time, images and
    the bin's focal offset in ppm about the law's T0 (the bin's deviation from the law plus the law's own thermal
    term) - the data of test 2."""
    diag = res.get("diagnostics") or {}
    units = diag.get("units") if isinstance(diag.get("units"), dict) else diag
    cams = units.get("cameras") if isinstance(units, dict) else None
    if not cams:
        return []
    T0 = float(res.get("T0_degC", -20.0))
    out = []
    for c in cams:
        eye = c.get("eye")
        if eye not in ("NL", "NR") or c.get("scape") is None or c.get("dfx_ppm") is None:
            continue
        a = float((res.get(eye) or {}).get("fx_ppm_per_degC") or 0.0)
        out.append({"eye": eye, "block": str(c["scape"]), "T": float(c["T"]), "sol": c.get("sol"), "lmst_h": c.get("lmst_h"),
                    "n": int(c.get("images") or 1), "ppm": float(c["dfx_ppm"]) + a * (float(c["T"]) - T0)})
    return out


# 1.1.0 (Christian, 1 Dec 2026 12:19: "Add to the scope of the giant joint a test to clarify if zcam has any
# significant thermal dependence in its residuals. The first thing to look for is efl, principal point, and rig yaw"):
# test 7.  Per zoom a refit from the final law with the rig in lens-temperature bins (calib zcam --zcam-rig-T-test);
# from its diagnostics (a) the sequence pools' focal length (ppm about the law) and principal point (px) against the
# block's optics temperature - between blocks only: a pool has one temperature, its block's - and (b) the rig's yaw,
# pitch and roll against the lens temperature within the blocks and jointly (ztied.rig_T_test).
ZCAM_THERMAL_ZOOMS = (34, 63, 110)
ZCAM_THERMAL_BIN_DEG = 4.0
ZCAM_THERMAL_TERMS = (("dfx_ppm", "focal length (ppm/degC)", "sd_dfx_ppm"), ("dfy_ppm", "focal length y (ppm/degC)", "sd_dfy_ppm"),
                      ("dcx_px", "principal point x (px/degC)", "sd_dcx_px"), ("dcy_px", "principal point y (px/degC)", "sd_dcy_px"))


def zcam_block_temperatures(diag: Dict[str, Any]) -> Dict[str, float]:
    """{block: optics temperature} from whatever table of the Mastcam-Z joint's diagnostics carries it."""
    out: Dict[str, float] = {}
    for v in (diag or {}).values():
        if isinstance(v, list):
            for r in v:
                if isinstance(r, dict) and r.get("block") is not None and r.get("T_optics_degC") is not None:
                    out.setdefault(str(r["block"]), float(r["T_optics_degC"]))
    return out


def zcam_thermal_fit(pools: Sequence[Dict[str, Any]], T_of: Dict[str, float]) -> List[Dict[str, Any]]:
    """Per eye and term: value = c + s (T_block - mean T), weighted by the pools' observations, over the pools that
    are not weak; the slope's sd from a delete-one-block jackknife (None under 4 blocks).  Rows {eye, term, slope,
    jk_sd, z, blocks, pools, T_span_degC, across_span} (across_span: |slope| x the temperature span)."""
    rows = []
    for eye in sorted({str(p_.get("eye")) for p_ in pools}):
        ps = [p_ for p_ in pools if str(p_.get("eye")) == eye and not p_.get("weak") and str(p_.get("block")) in T_of]
        for key, label, _sd in ZCAM_THERMAL_TERMS:
            q = [p_ for p_ in ps if p_.get(key) is not None]
            bl = sorted({str(p_["block"]) for p_ in q})
            if len(bl) < 3:
                rows.append({"eye": eye, "term": label, "slope": None, "jk_sd": None, "z": None, "blocks": len(bl), "pools": len(q),
                             "T_span_degC": None, "across_span": None})
                continue

            def slope(sub):
                T = np.array([T_of[str(p_["block"])] for p_ in sub]); y = np.array([float(p_[key]) for p_ in sub])
                w = np.array([max(float(p_.get("observations") or 1), 1.0) for p_ in sub])
                if np.ptp(T) < 1e-6:
                    return float("nan")
                b, _ = _wls(np.column_stack([np.ones(len(T)), T - np.average(T, weights=w)]), y, w)
                return float(b[1])
            s_ = slope(q)
            jk = [slope([p_ for p_ in q if str(p_["block"]) != b]) for b in bl]
            jk = [v for v in jk if np.isfinite(v)]
            sd = float(np.sqrt((len(jk) - 1) / len(jk) * np.sum((np.array(jk) - np.mean(jk)) ** 2))) if len(jk) >= 4 else None
            span = float(np.ptp([T_of[b] for b in bl]))
            rows.append({"eye": eye, "term": label, "slope": s_, "jk_sd": sd, "z": (abs(s_) / sd if sd else None), "blocks": len(bl),
                         "pools": len(q), "T_span_degC": span, "across_span": abs(s_) * span})
    return rows


def _wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, float]:
    sw = np.sqrt(w)
    b = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    r = y - X @ b
    return b, float(np.sum(w * r * r))


def temperature_test(rows: Sequence[Dict[str, Any]], T0: float = -20.0) -> Dict[str, Any]:
    """Per eye: ppm = c + α_w (T - T̄_block) + α_b (T̄_block - T0) (weights: the bin's images), its block jackknife;
    then L_s (sin, cos), sol / 1000 and local time (h - 12) added one at a time, each with Δχ² (in the base fit's
    reduced χ²), dof and the change it makes to α_w and α_b.  The single-slope law (α_w = α_b) is the reference."""
    out: Dict[str, Any] = {}
    for eye in ("NL", "NR"):
        R = [r for r in rows if r["eye"] == eye]
        if len(R) < 6:
            continue
        y = np.array([r["ppm"] for r in R], float)
        w = np.array([max(1, r["n"]) for r in R], float)
        T = np.array([r["T"] for r in R], float)
        blocks = sorted({r["block"] for r in R})
        tbar = {b: float(np.average([r["T"] for r in R if r["block"] == b], weights=[max(1, r["n"]) for r in R if r["block"] == b]))
                for b in blocks}
        Tb = np.array([tbar[r["block"]] for r in R])

        def design(extra=None):
            cols = [np.ones_like(T), T - Tb, Tb - T0]
            if extra is not None:
                cols += list(extra)
            return np.column_stack(cols)
        X0 = design()
        b0, q0 = _wls(X0, y, w)
        s2 = q0 / max(len(y) - X0.shape[1], 1)
        b1, q1 = _wls(np.column_stack([np.ones_like(T), T - T0]), y, w)       # one slope
        jk = []
        for b in blocks:
            k = np.array([r["block"] != b for r in R])
            if k.sum() > X0.shape[1] + 2 and len({r["block"] for r, kk in zip(R, k) if kk}) >= 2:
                jk.append(_wls(X0[k], y[k], w[k])[0])
        jk = np.array(jk) if jk else None
        sd = None if jk is None or len(jk) < 2 else np.sqrt((len(jk) - 1) / len(jk) * ((jk - jk.mean(0)) ** 2).sum(0))
        e = {"n_bins": len(R), "n_blocks": len(blocks), "alpha_within_ppm": float(b0[1]), "alpha_between_ppm": float(b0[2]),
             "jk_sd_within": None if sd is None else float(sd[1]), "jk_sd_between": None if sd is None else float(sd[2]),
             "alpha_single_ppm": float(b1[1]), "dchi2_split_vs_single": float((q1 - q0) / s2), "dof_split": 1, "terms": {}}
        sol = np.array([np.nan if r.get("sol") is None else float(r["sol"]) for r in R])
        lm = np.array([np.nan if r.get("lmst_h") is None else float(r["lmst_h"]) for r in R])
        cand = {}
        if np.isfinite(sol).all():
            Ls = np.radians([mars_ls_deg(s) for s in sol])
            cand["L_s (sin, cos)"] = (np.sin(Ls), np.cos(Ls))
            cand["sol / 1000"] = (sol / 1000.0,)
        if np.isfinite(lm).sum() >= 0.8 * len(lm) and np.isfinite(lm).any():
            cand["local time (h - 12)"] = (np.where(np.isfinite(lm), lm - 12.0, 0.0),)
        for name, cols in cand.items():
            X = design(cols)
            b, q = _wls(X, y, w)
            e["terms"][name] = {"dchi2": float((q0 - q) / s2), "dof": len(cols), "alpha_within_ppm": float(b[1]),
                                "alpha_between_ppm": float(b[2]), "coef": [float(x) for x in b[3:]]}
        out[eye] = e
    return out


def plot_temperature(rows: Sequence[Dict[str, Any]], out_png: Path, res_t2: Dict[str, Any]) -> Optional[Path]:
    """Test 2's figure: the bins' focal-length offsets against T (left) and against L_s (right), left eye in cool,
    right eye in warm colors, one y range."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:                                            # noqa: BLE001
        return None
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    cmap = {"NL": plt.get_cmap("winter"), "NR": plt.get_cmap("autumn")}
    for eye in ("NL", "NR"):
        R = [r for r in rows if r["eye"] == eye]
        if not R:
            continue
        blocks = sorted({r["block"] for r in R})
        for i, b in enumerate(blocks):
            rr = [r for r in R if r["block"] == b]
            col = cmap[eye](i / max(len(blocks) - 1, 1))
            ax[0].scatter([r["T"] for r in rr], [r["ppm"] for r in rr], s=[6 + 2 * np.sqrt(r["n"]) for r in rr], color=col, alpha=0.7)
            if all(r.get("sol") is not None for r in rr):
                ax[1].scatter([mars_ls_deg(r["sol"]) for r in rr], [r["ppm"] for r in rr], s=8, color=col, alpha=0.7)
        e = res_t2.get(eye) or {}
        if e:
            t = np.linspace(min(r["T"] for r in R), max(r["T"] for r in R), 20)
            ax[0].plot(t, e["alpha_single_ppm"] * (t + 20.0), color=cmap[eye](0.5), lw=2,
                       label=f"{eye}: one slope {e['alpha_single_ppm']:.1f}; within {e['alpha_within_ppm']:.1f}, between {e['alpha_between_ppm']:.1f} ppm/degC")
    ax[0].set_xlabel("camera temperature (degC)")
    ax[0].set_ylabel("bin focal length about the law at -20 degC (ppm)")
    ax[1].set_xlabel("L_s (deg)")
    ax[0].legend(fontsize=8)
    fig.suptitle("Navcam focal length: temperature, block and season (pf3 test 2)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


# ------------------------------------------------------------------------------------------------- effect sizes
def edge_px(model_a: Dict[str, Any], model_b: Dict[str, Any], temps: Sequence[float] = EDGE_T_DEGC, sol: float = 500.0,
            n: int = 9) -> Optional[float]:
    """The largest image change (px) between two camera files of one eye over the frame (an n x n grid, 2 % in from
    the edges) and the temperatures ``temps``: each point's ray under ``model_a`` projected by ``model_b``."""
    try:
        import pycolmap
        from rpp.calib.constrain import camera_at
    except Exception:                                            # noqa: BLE001
        return None
    W, H = int(model_a["width"]), int(model_a["height"])
    u, v = np.meshgrid(np.linspace(0.02 * W, 0.98 * W, n), np.linspace(0.02 * H, 0.98 * H, n))
    uv = np.c_[u.ravel(), v.ravel()]
    worst = 0.0
    for T in temps:
        na, pa, _ = camera_at(model_a, T, sol)
        nb, pb, _ = camera_at(model_b, T, sol)
        ca = pycolmap.Camera(model=na, width=W, height=H, params=pa)
        cb = pycolmap.Camera(model=nb, width=W, height=H, params=pb)
        xy = np.asarray(ca.cam_from_img(uv), float)
        if xy.shape[1] == 2:
            xyz = np.c_[xy, np.ones(len(xy))]
        else:
            xyz = xy
        try:
            uv2 = np.asarray(cb.img_from_cam(xyz), float)
        except Exception:                                        # noqa: BLE001 - older pycolmap
            uv2 = np.asarray(cb.img_from_cam(xyz[:, :2] / xyz[:, 2:3]), float)
        d = np.hypot(*(uv2 - uv).T)
        if np.isfinite(d).any():
            worst = max(worst, float(np.nanmax(d)))
    return worst


def range_pct_10m(folder_a: Path, folder_b: Path, T: float = -20.0) -> Optional[float]:
    """The Navcam range change at 10 m (%) between two model folders, its focal and baseline part: the range goes as
    f B / disparity, so Δr / r = Δf / f (the eyes' mean fx at T) + ΔB / B."""
    try:
        from rpp.calib.constrain import camera_at
        fa, fb = [], []
        for e in ("L", "R"):
            ma = json.loads((Path(folder_a) / f"M2020_N{e}_fisheye_tangential.json").read_text(encoding="utf-8"))
            mb = json.loads((Path(folder_b) / f"M2020_N{e}_fisheye_tangential.json").read_text(encoding="utf-8"))
            fa.append(camera_at(ma, T)[1][0])
            fb.append(camera_at(mb, T)[1][0])
        ra = json.loads((Path(folder_a) / "M2020_N_rig.json").read_text(encoding="utf-8"))
        rb = json.loads((Path(folder_b) / "M2020_N_rig.json").read_text(encoding="utf-8"))
        df = (np.mean(fb) - np.mean(fa)) / np.mean(fa)
        dB = (float(rb.get("baseline_m") or 0) - float(ra.get("baseline_m") or 0)) / max(float(ra.get("baseline_m") or 1), 1e-9)
        return float(100.0 * (df + dB))
    except (OSError, ValueError, KeyError, TypeError):
        return None


# ------------------------------------------------------------------------------------------------- joints' records
def find_json(folder: Path, name: str) -> Optional[Dict[str, Any]]:
    hits = sorted(Path(folder).rglob(name))
    return json.loads(hits[0].read_text(encoding="utf-8")) if hits else None


def _search(o: Any, key: str):
    if isinstance(o, dict):
        if key in o and isinstance(o[key], (int, float)):
            return o[key]
        for v in o.values():
            x = _search(v, key)
            if x is not None:
                return x
    elif isinstance(o, list):
        for v in o[:50]:
            x = _search(v, key)
            if x is not None:
                return x
    return None


def joint_record(folder: Path, kind: str = "navcam") -> Dict[str, Any]:
    """The cost, variance factor and residual count of a joint's run folder (tied_joint.json / zcam_joint.json /
    hazcam_joint.json)."""
    name = {"navcam": "tied_joint.json", "zcam": "zcam_joint.json", "hazcam": "hazcam_joint.json"}.get(kind, "tied_joint.json")
    res = find_json(folder, name) or {}
    return {"final_cost": res.get("final_cost", _search(res, "final_cost")), "variance_factor": _search(res, "variance_factor"),
            "n_obs": _search(res, "residuals") if isinstance(_search(res, "residuals"), int) else _search(res, "observations"),
            "res": res}


def model_folder(run_folder: Path) -> Path:
    """Where a joint's candidate model files are (navcam_joint/, or the folder itself)."""
    for sub in ("navcam_joint", "candidate", "zcam_joint", "hazcam_joint"):
        if (Path(run_folder) / sub).is_dir() and any((Path(run_folder) / sub).glob("M2020_*.json")):
            return Path(run_folder) / sub
    hits = sorted({f.parent for f in Path(run_folder).rglob("M2020_*.json")})
    return hits[0] if hits else Path(run_folder)


# ------------------------------------------------------------------------------------------------- test 3 start
def perturbed_start(src: Path, dst: Path, sign: float = 1.0, p: Dict[str, float] = PERTURB) -> Path:
    """A copy of the model folder ``src`` with every Navcam law term pushed by about 3 jackknife sd: fx, fy x (1 +- f_rel),
    the focal thermal slopes +- alpha_ppm, k1's thermal +- beta, the rig rotation +- rig_mdeg in each angle, the
    baseline +- baseline_mm (NL up, NR down; ``sign`` flips all)."""
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in Path(src).glob("M2020_*.json"):
        shutil.copy2(f, dst / f.name)
    for e, s in (("L", sign), ("R", -sign)):
        f = dst / f"M2020_N{e}_fisheye_tangential.json"
        if not f.is_file():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        names = d.get("param_names") or []
        for k in ("fx", "fy"):
            if k in names:
                d["params"][names.index(k)] *= 1.0 + s * p["f_rel"]
        th = d.get("thermal") or {}
        for k in ("fx_ppm_per_degC", "fy_ppm_per_degC"):
            if isinstance(th.get(k), (int, float)):
                th[k] += s * p["alpha_ppm"]
        if isinstance(th.get("k1_per_degC"), (int, float)):
            th["k1_per_degC"] += s * p["beta"]
        d["source"] = f"pf3 test 3: perturbed from {src} ({p})"
        f.write_text(json.dumps(d, indent=1), encoding="utf-8")
    f = dst / "M2020_N_rig.json"
    if f.is_file():
        from scipy.spatial.transform import Rotation
        d = json.loads(f.read_text(encoding="utf-8"))
        dw = np.radians(np.full(3, sign * p["rig_mdeg"] * 1e-3))
        if d.get("rotvec_rad") is not None:
            R = Rotation.from_rotvec(dw).as_matrix() @ np.asarray(d["R_sensor_from_ref"], float)
            d["R_sensor_from_ref"] = R.tolist()
            d["rotvec_rad"] = Rotation.from_matrix(R).as_rotvec().tolist()
        if d.get("t_sensor_from_ref_m") is not None and d.get("baseline_m"):
            t = np.asarray(d["t_sensor_from_ref_m"], float)
            B = float(np.linalg.norm(t))
            t = t * (B + sign * p["baseline_mm"] * 1e-3) / B
            d["t_sensor_from_ref_m"] = t.tolist()
            d["baseline_m"] = float(np.linalg.norm(t))
        f.write_text(json.dumps(d, indent=1), encoding="utf-8")
    (dst / "PERTURBED.json").write_text(json.dumps({"from": str(src), "sign": sign, **p}, indent=1), encoding="utf-8")
    return dst


# ------------------------------------------------------------------------------------------------- test 6
def bar_summary(rows: Sequence[Dict[str, Any]], max_rms: float = 1.0, clip: float = 3.5,
                bar_mm: float = DIFF_BAR_MM) -> Dict[str, Any]:
    """The differential bar over the archive deck pairs (rows of deck_rig_trend's deck_pairs.csv: bar_mm, station,
    the fit's rms): pairs whose rig-held fit is within ``max_rms`` px, clipped at ``clip`` robust sd about the median;
    the pooled length minus 909.90 mm (mm and ppm) with its station jackknife."""
    def num(x):
        try:
            v = float(x)
            return v if math.isfinite(v) else None
        except (TypeError, ValueError):
            return None
    ok = []
    for r in rows:
        b = num(r.get("bar_mm"))
        rms = num(r.get("rig_rms") if r.get("rig_rms") not in (None, "") else r.get("rot_rms"))
        if b is None or (rms is not None and rms > max_rms):
            continue
        ok.append({"bar_mm": b, "station": str(r.get("station") or r.get("pair")), "sol": num(r.get("sol")),
                   "T": num(r.get("T_L"))})
    if len(ok) < 3:
        return {"pairs": len(ok), "note": "fewer than 3 pairs with both bar targets measured"}
    x = np.array([o["bar_mm"] for o in ok])
    med = float(np.median(x))
    rsd = 1.4826 * float(np.median(np.abs(x - med))) or 1e-6
    keep = np.abs(x - med) <= clip * rsd
    K = [o for o, k in zip(ok, keep) if k]
    xk = np.array([o["bar_mm"] for o in K])
    mean = float(xk.mean())
    st = sorted({o["station"] for o in K})
    jk = [float(np.mean([o["bar_mm"] for o in K if o["station"] != s])) for s in st if any(o["station"] != s for o in K)]
    sd_jk = jackknife_sd(jk)
    return {"pairs": len(ok), "used": int(keep.sum()), "stations": len(st), "mean_mm": mean,
            "minus_survey_mm": mean - bar_mm, "minus_survey_ppm": 1e6 * (mean / bar_mm - 1.0),
            "station_jackknife_sd_mm": sd_jk, "station_jackknife_sd_ppm": None if sd_jk is None else 1e6 * sd_jk / bar_mm,
            "pair_sd_mm": float(xk.std(ddof=1)) if len(xk) > 1 else None, "survey_mm": bar_mm,
            "clip": f"{clip} robust sd about the median ({med:.3f} mm)"}


# ------------------------------------------------------------------------------------------------- the final tests
def label_bar_summary(label_rows: Sequence[Dict[str, Any]], model_pairs: Sequence[Dict[str, Any]],
                      bar_mm: float = DIFF_BAR_MM) -> Dict[str, Any]:
    """Test 8: the bar through the label models (:func:`bar_summary` of ``label_rows``) beside the fitted models'
    (``model_pairs``: test 6's deck_pairs.csv), their paired difference over the pairs both measure (mean, station
    jackknife) and the label bar by product scale."""
    out: Dict[str, Any] = {"label": bar_summary(label_rows, bar_mm=bar_mm), "model": bar_summary(model_pairs, bar_mm=bar_mm)}

    def num(x):
        try:
            v = float(x)
            return v if math.isfinite(v) else None
        except (TypeError, ValueError):
            return None
    mod = {str(r.get("pair")): num(r.get("bar_mm")) for r in model_pairs}
    d = [(num(r.get("bar_mm")) - mod[str(r.get("pair"))], str(r.get("station"))) for r in label_rows
         if num(r.get("bar_mm")) is not None and mod.get(str(r.get("pair"))) is not None]
    if len(d) >= 3:
        x = np.array([v for v, _ in d])
        med = float(np.median(x))
        rsd = 1.4826 * float(np.median(np.abs(x - med))) or 1e-6
        K = [(v, st) for v, st in d if abs(v - med) <= 3.5 * rsd]
        st = sorted({s_ for _, s_ in K})
        jk = [float(np.mean([v for v, s_ in K if s_ != s0])) for s0 in st if any(s_ != s0 for _, s_ in K)]
        m = float(np.mean([v for v, _ in K]))
        out["label_minus_model"] = {"pairs": len(d), "used": len(K), "mean_mm": m, "mean_ppm": 1e6 * m / bar_mm,
                                    "station_jackknife_sd_mm": jackknife_sd(jk)}
    by: Dict[str, List[float]] = {}
    for r in label_rows:
        if num(r.get("bar_mm")) is not None:
            by.setdefault(f"{num(r.get('scale_L')):g}", []).append(num(r.get("bar_mm")))
    out["label_by_scale"] = {k: {"pairs": len(v), "median_mm": float(np.median(v)), "minus_survey_ppm": 1e6 * (float(np.median(v)) / bar_mm - 1.0)}
                             for k, v in sorted(by.items())}
    return out


def zcam_baseline_rows(joint_mm: Dict[int, Optional[float]], start_mm: Optional[Dict[int, Optional[float]]] = None,
                       label_mm: Dict[int, float] = ZCAM_LABEL_BASELINE_MM) -> List[Dict[str, Any]]:
    """Test 9's table: per zoom the label baseline, the joint's, their difference, and the baseline expected from the
    34 mm joint plus the label's zoom-to-zoom offset (the pupil's travel along the toed-in axes) with the joint's
    difference from it."""
    b34 = joint_mm.get(34)
    rows = []
    for z in sorted(label_mm):
        j = joint_mm.get(z)
        off = label_mm[z] - label_mm[34]
        exp = None if b34 is None else b34 + off
        rows.append({"zoom": z, "label_mm": label_mm[z], "start_mm": (start_mm or {}).get(z), "joint_mm": j,
                     "joint_minus_label_mm": None if j is None else j - label_mm[z],
                     "joint_minus_label_ppm": None if j is None else 1e6 * (j / label_mm[z] - 1.0),
                     "label_offset_from_34_mm": off, "expected_mm": exp,
                     "joint_minus_expected_mm": None if (j is None or exp is None) else j - exp})
    return rows


def set_zoom_baseline(folder: Path, z: int, baseline_mm: float) -> bool:
    """The zoom's rig translation in ``folder`` scaled to ``baseline_mm`` (its direction kept)."""
    f = Path(folder) / f"M2020_ZCAM{int(z):03d}_focus_model.json"
    if not f.is_file():
        return False
    d = json.loads(f.read_text(encoding="utf-8"))
    rig = d.get("rig") or {}
    t = rig.get("t_sensor_from_ref")
    if t is None:
        return False
    t = np.asarray(t, float)
    n = float(np.linalg.norm(t))
    if n <= 0:
        return False
    rig["t_sensor_from_ref"] = (t * (1e-3 * float(baseline_mm) / n)).tolist()
    rig["baseline_m"] = 1e-3 * float(baseline_mm)
    rig["note_baseline_test"] = f"pf3 test 9: the baseline set to {baseline_mm:.3f} mm (the 34 mm joint's plus the label offset)"
    d["rig"] = rig
    f.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return True


def e0_summary(free: Dict[str, Any], zero: Dict[str, Any]) -> Dict[str, Any]:
    """Test 10: e0 of the free run with two sd - the joint's covariance (formal) and the profile, |e0| / sqrt(dchi2)
    with dchi2 = 2 (cost at e0 = 0 - cost free), the costs Ceres' 0.5 sum rho - and z from the larger."""
    ne = free.get("nav_e0") or {}
    e0 = ne.get("e0_mm")
    out: Dict[str, Any] = {"e0_mm": e0, "sd_formal_mm": ne.get("sd_mm"), "observations": ne.get("observations"),
                           "near_m": ne.get("near_m"), "pupil_shift_mm": ne.get("pupil_shift_mm")}
    c1, c0 = free.get("final_cost"), zero.get("final_cost")
    if c1 is not None and c0 is not None:
        out["dchi2"] = 2.0 * (float(c0) - float(c1))
        if e0 is not None and out["dchi2"] > 0:
            out["sd_profile_mm"] = abs(float(e0)) / math.sqrt(out["dchi2"])
    sds = [v for v in (out.get("sd_formal_mm"), out.get("sd_profile_mm")) if v]
    out["sd_mm"] = max(sds) if sds else None
    out["z"] = (float(e0) / out["sd_mm"]) if (e0 is not None and out["sd_mm"]) else None
    out["note"] = ("formal sds of a robust joint on about a million observations run small; the station jackknife of e0 "
                   "(five more joints, --st-group-out) is the realistic one - not run")
    return out


def shifted_cx_start(src: Path, dst: Path, step_px: float) -> Path:
    """A copy of the model folder ``src`` with both Navcam eyes' cx moved by ``step_px`` (test 12's second start)."""
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in Path(src).glob("M2020_*.json"):
        shutil.copy2(f, dst / f.name)
    for e in ("L", "R"):
        f = dst / f"M2020_N{e}_fisheye_tangential.json"
        if f.is_file():
            d = json.loads(f.read_text(encoding="utf-8"))
            names = d.get("param_names") or []
            if "cx" in names:
                d["params"][names.index("cx")] += float(step_px)
                d["source"] = f"pf3 test 12: cx + {step_px:g} px from {src}"
                f.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return dst


GAUGE_HOLD = {"cx": ("G_NL_cx", "G_NR_cx"), "p2": ("G_NL_p2", "G_NR_p2")}


def gauge_decision(cx_row: Optional[Dict[str, Any]], p2_row: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """1.1.0 (Christian, 2 Dec 2026: "if you find gauge effects, then hold the less significant variable so that the
    system is better constrained").  The loop's unsettled direction trades the principal points' x against the
    tangential term p2 (and the mast's pointing).  Two refits say how much the data care about each:

    * ``cx_row``: both eyes' cx started 1 px away with NL's held there - dchi2 for that one held term;
    * ``p2_row``: p2 of both eyes at 0 and held - dchi2 for those two terms.

    A term is free to slide (a gauge direction, or a term the data do not need) when the fit with it held is not worse
    by BIC (dbic <= 0).  Then the less significant of the two - the smaller dchi2 per held term - is held in the
    loop's Navcam joint at its current values: ``hold`` (calib navcam --hold names; empty: both are measured)."""
    out: Dict[str, Any] = {"hold": [], "terms": {}}
    for key, row in (("cx", cx_row), ("p2", p2_row)):
        if not row or row.get("dchi2") is None:
            continue
        dof = max(int(row.get("dof") or 1), 1)
        out["terms"][key] = {"dchi2": row["dchi2"], "dof": dof, "dchi2_per_term": row["dchi2"] / dof, "dbic": row.get("dbic"),
                             "free_to_slide": row.get("dbic") is not None and row["dbic"] <= 0}
    slide = {k: v for k, v in out["terms"].items() if v["free_to_slide"]}
    if slide:
        k = min(slide, key=lambda q: slide[q]["dchi2_per_term"])
        out["hold"], out["held"] = list(GAUGE_HOLD[k]), k
        out["why"] = (f"{k} is the less significant ({slide[k]['dchi2_per_term']:.1f} dchi2 per held term"
                      + "".join(f"; {o} {v['dchi2_per_term']:.1f}" + ("" if v["free_to_slide"] else ", measured")
                                for o, v in out["terms"].items() if o != k) + ")")
    else:
        out["why"] = "no gauge: the data measure both (BIC prefers each free)" if out["terms"] else "no record of the refits"
    return out


def gauge_row(name: str, P: Dict[str, Dict[str, Any]], P_full: Dict[str, Dict[str, Any]], sdj: Dict[str, Any],
              jr: Dict[str, Any], jr_full: Dict[str, Any], compare: Callable, dof: int = 1) -> Dict[str, Any]:
    """Test 12, one held run against the free one: dchi2 for the one term held (dof 1), how the partner terms moved
    (px), and the largest change of any other term in jackknife sd.  A gauge direction costs (almost) nothing and
    moves only its partners; ``verdict`` says which this is."""
    row: Dict[str, Any] = {"variant": name, "dof": dof, "dchi2": None, "dbic": None}
    if jr.get("final_cost") is not None and jr_full.get("final_cost") is not None:
        row["dchi2"] = delta_chi2(jr["final_cost"], jr_full["final_cost"], jr_full.get("variance_factor") or 1.0)
        row["dbic"] = delta_bic(row["dchi2"], dof, jr_full.get("n_obs"))
    c = compare(P, P_full, sd_of=sdj, tol=Z_JUSTIFIED)
    part = {x["name"]: x for x in c["rows"] if x["name"] in GAUGE_PARTNERS}
    row["partners"] = "; ".join(f"{k} {part[k]['change'][0]:+.3f}" for k in GAUGE_PARTNERS if k in part)
    others = sorted([x for x in c["rows"] if x["z"] is not None and x["name"] not in GAUGE_PARTNERS], key=lambda x: -x["z"])
    row["worst_other"] = others[0]["name"] if others else ""
    row["worst_other_jk_z"] = others[0]["z"] if others else None
    row["others_over_2"] = sum(x["z"] >= Z_JUSTIFIED for x in others)
    bic_ok = row["dbic"] is not None and row["dbic"] <= 0
    row["verdict"] = ("no record" if row["dchi2"] is None
                      else "gauge: held costs nothing the data can tell and no other term moves" if bic_ok and not row["others_over_2"]
                      else "held is not preferred against (BIC) but other terms move" if bic_ok
                      else "measured: the data prefer it free")
    return row


# ------------------------------------------------------------------------------------------------- the runs
def _blocks(path: Path) -> List[Tuple[str, str]]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            out.append((k.strip(), v.strip()))
    return out


def _write_blocks(path: Path, blocks: Sequence[Tuple[str, str]], note: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# {note}\n" + "".join(f"{k}={v}\n" for k, v in blocks), encoding="utf-8")
    return path


class Tests:
    """The tests of one pf3 run (``r``: pf3's Run - its args, logging, status and the joint runners)."""

    def __init__(self, r):
        self.r = r
        self.a = r.a
        self.out = r.out / "tests"
        self.out.mkdir(parents=True, exist_ok=True)
        self.final = r.out / "final"
        # 1.1.0 (2 Dec 2026): the final law with the zoom joints' own models (pf3.gather_zooms) once the zooms are made
        self.final_z = r.out / "final_zooms"
        if not self.final_z.is_dir() and any(str(k).isdigit() for k in (r.status.get("zooms") or {})) and not r.a.dry_run:
            from .pf3 import gather_zooms
            gather_zooms(r)
        if not self.final_z.is_dir():
            self.final_z = self.final
        st = r.status.setdefault("tests", {})
        self.st = st

    def done(self, key: str) -> bool:
        return (self.st.get(key) or {}).get("state") == "done" and key not in (self.a.redo or [])

    def mark(self, key: str, state: str, **kw) -> None:
        self.st[key] = dict(self.st.get(key) or {}, state=state, **kw)
        self.r.save()

    # ---- one Navcam / Hazcam / Mastcam-Z refit, skipped when its folder has its record
    def navcam(self, name: str, extra: Sequence[str], blocks_file: Path, start: Path, diagnostics: bool = False,
               sub: str = "T1") -> Path:
        out = self.out / sub / f"nav_{name}"
        if (out / "navcam_joint").is_dir() and any(out.rglob("tied_joint.json")):
            return out
        args = ["rpp_studies.calibration", "calib", "navcam", "--root", str(self.a.root), "--blocks-file", str(blocks_file),
                "--drop-duplicates", "--start-dir", str(start), "--no-promote", "--wait-h", "0", "--out", str(out)]
        if "--form" not in extra:
            args += ["--form", "rig_T"]
        if not diagnostics:
            args += ["--no-diagnostics"]
        self.r.rpp(args + list(extra), f"tests_{sub}_nav_{name}.log", start, self.a.joint_timeout_h)
        return out

    def hazcam(self, name: str, extra: Sequence[str]) -> Path:
        out = self.out / "T1" / name
        if any(out.rglob("M2020_FL.json")):
            return out
        self.r.rpp(["rpp_studies.calibration", "calib", "hazcam", "--root", str(self.a.root), "--blocks-file",
                    str(self.a.hazcam_blocks_file), "--hazcam-method", "joint", "--no-promote", "--wait-h", "0",
                    "--out", str(out)] + list(extra), f"tests_T1_{name}.log", self.final, 12)
        return out

    def zcam(self, zoom: int, name: str, extra: Sequence[str]) -> Path:
        out = self.out / "T1" / f"z{zoom:03d}_{name}"
        if any(out.rglob("zcam_joint.json")):
            return out
        from .pf3 import ZOOM_GROUP                      # 1.1.0: the zoom joints' own blocks (see pf3.ZOOM_GROUP)
        self.r.rpp(["rpp_studies.calibration", "calib", "zcam", "--zoom", str(zoom), "--group", ZOOM_GROUP, "--root", str(self.a.root), "--no-promote",
                    "--wait-h", "0", "--out", str(out)] + list(extra), f"tests_T1_z{zoom}_{name}.log", self.final_z,
                   self.a.joint_timeout_h)
        return out

    # ---- the steps
    def blocks_file(self) -> Path:
        f = Path(self.a.tests_blocks_file)
        return f if f.is_file() else Path(self.a.blocks_file)

    def step_jk(self) -> None:
        bf = self.blocks_file()
        blocks = _blocks(bf)
        full = self.navcam("full", (), bf, self.final, diagnostics=True)
        gs = groups_of([k for k, _ in blocks], int(self.a.jk_groups))
        folders = []
        for g, names in enumerate(gs):
            keep = [(k, v) for k, v in blocks if k not in set(names)]
            f = _write_blocks(self.out / "JK" / f"blocks_g{g}.txt", keep, f"pf3 jackknife group {g}: without {', '.join(names)}")
            folders.append(self.navcam(f"jk_g{g}", (), f, self.final, sub="JK"))
        from .pf3 import law_params
        vals: Dict[str, List[List[float]]] = {}
        for f in folders:
            for k, p in law_params(model_folder(f)).items():
                vals.setdefault(k, []).append(p["value"])
        sd = {}
        for k, v in vals.items():
            if len(v) >= 2 and all(len(x) == len(v[0]) for x in v):
                A = np.asarray(v, float)
                sd[k] = [jackknife_sd(A[:, i]) for i in range(A.shape[1])]
        rec = {"groups": gs, "blocks_file": str(bf), "full": str(full), "sd": sd}
        (self.out / "jackknife.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        self.mark("jk", "done", groups=len(gs))

    def jk_sd(self) -> Dict[str, List[Optional[float]]]:
        f = self.out / "jackknife.json"
        return json.loads(f.read_text(encoding="utf-8")).get("sd", {}) if f.is_file() else {}

    def step_test1(self) -> None:
        from .pf3 import compare, law_params
        bf = self.blocks_file()
        full = self.out / "T1" / "nav_full"
        if not full.is_dir():
            full = self.navcam("full", (), bf, self.final, diagnostics=True)
        jr_full = joint_record(full)
        P_full = law_params(model_folder(full))
        sdj = self.jk_sd()
        rows = []
        for name, extra, dof, what in NAV_VARIANTS:
            v = self.navcam(name, extra, bf, self.final)
            jr = joint_record(v)
            row = {"camera": "Navcam", "test": name, "what": what, "dof": dof, "dchi2": None, "dbic": None}
            if jr["final_cost"] is not None and jr_full["final_cost"] is not None:
                if dof is None or dof == 0:
                    row["dchi2"] = delta_chi2(jr["final_cost"], jr_full["final_cost"], jr_full["variance_factor"] or 1.0)
                elif dof > 0:
                    row["dchi2"] = delta_chi2(jr["final_cost"], jr_full["final_cost"], jr_full["variance_factor"] or 1.0)
                else:
                    row["dchi2"] = delta_chi2(jr_full["final_cost"], jr["final_cost"], jr["variance_factor"] or 1.0)
                row["dbic"] = delta_bic(row["dchi2"], abs(dof or 0), jr_full.get("n_obs"))
            c = compare(law_params(model_folder(v)), P_full, sd_of=sdj, tol=Z_JUSTIFIED)
            big = sorted([x for x in c["rows"] if x["z"] is not None], key=lambda x: -x["z"])[:3]
            row["largest_jk_z"] = "; ".join(f"{x['name']} {x['z']:.1f}" for x in big)
            row["edge_px"] = max([edge_px(*[json.loads((model_folder(fo) / f"M2020_N{e}_fisheye_tangential.json").read_text(encoding="utf-8"))
                                             for fo in (full, v)]) or 0.0 for e in ("L", "R")
                                  if (model_folder(v) / f"M2020_N{e}_fisheye_tangential.json").is_file()] or [None])
            row["range_pct_10m"] = range_pct_10m(model_folder(full), model_folder(v))
            rows.append(row)
        # the Hazcams (the Navcam at the final law)
        hz = {}
        for name, extra, dof, what in HAZ_VARIANTS:
            hz[name] = (self.hazcam(name, extra), dof, what)
        if "haz_full" in hz:
            jf = joint_record(hz["haz_full"][0], "hazcam")
            for name, (fo, dof, what) in hz.items():
                if name == "haz_full":
                    continue
                jr = joint_record(fo, "hazcam")
                d = None
                if jr["final_cost"] is not None and jf["final_cost"] is not None:
                    d = (delta_chi2(jr["final_cost"], jf["final_cost"], jf["variance_factor"] or 1.0) if dof > 0
                         else delta_chi2(jf["final_cost"], jr["final_cost"], jr["variance_factor"] or 1.0))
                rows.append({"camera": "Hazcam", "test": name, "what": what, "dof": dof, "dchi2": d,
                             "dbic": None if d is None else delta_bic(d, abs(dof), jf.get("n_obs"))})
        # Mastcam-Z 34, 63, 110 mm
        for z in [z for z in ZCAM_TEST_ZOOMS if z in (self.a.zooms or ZCAM_TEST_ZOOMS)]:
            base = None
            for name, extra, dof, what in ZCAM_VARIANTS:
                fo = self.zcam(z, name, extra)
                jr = joint_record(fo, "zcam")
                if name == "full":
                    base = jr
                    continue
                d = None
                if base and jr["final_cost"] is not None and base["final_cost"] is not None:
                    d = delta_chi2(jr["final_cost"], base["final_cost"], base["variance_factor"] or 1.0)
                rows.append({"camera": f"Mastcam-Z {z} mm", "test": name, "what": what, "dof": dof, "dchi2": d,
                             "dbic": None if (d is None or dof is None) else delta_bic(d, abs(dof), base.get("n_obs") if base else None),
                             "note": "the joint's own record (eye_slope_tests)" if name == "eye_slopes" else ""})
            zs = (self.r.status.get("zooms") or {}).get(str(z)) or {}
            if zs.get("free"):
                rows.append({"camera": f"Mastcam-Z {z} mm", "test": "held_distortion_freed", "what": f"freed: {', '.join(zs['free']['terms'])}",
                             "dof": -len(zs["free"]["terms"]), "dchi2": None, "note": "pf3's zoom step (Z{:03d}_free)".format(z)})
        for nr in NOT_RUN:
            rows.append({"camera": "-", "test": "not run", "what": nr})
        _csv(self.out / "model_form.csv", rows, ["camera", "test", "what", "dof", "dchi2", "dbic", "largest_jk_z", "edge_px",
                                                  "range_pct_10m", "note"])
        self.mark("test1", "done", rows=len(rows))

    def step_test2(self) -> None:
        full = self.out / "T1" / "nav_full"
        if not full.is_dir():
            full = self.navcam("full", (), self.blocks_file(), self.final, diagnostics=True)
        res = joint_record(full)["res"]
        rows = temperature_rows(res)
        t2 = temperature_test(rows, float(res.get("T0_degC", -20.0)))
        out = []
        for eye, e in t2.items():
            out.append({"eye": eye, "model": "within + between", "alpha_within_ppm": e["alpha_within_ppm"], "jk_sd_within": e["jk_sd_within"],
                        "alpha_between_ppm": e["alpha_between_ppm"], "jk_sd_between": e["jk_sd_between"],
                        "alpha_single_ppm": e["alpha_single_ppm"], "dchi2": e["dchi2_split_vs_single"], "dof": 1,
                        "bins": e["n_bins"], "blocks": e["n_blocks"]})
            for name, t in e["terms"].items():
                out.append({"eye": eye, "model": f"+ {name}", "alpha_within_ppm": t["alpha_within_ppm"],
                            "alpha_between_ppm": t["alpha_between_ppm"], "dchi2": t["dchi2"], "dof": t["dof"],
                            "coef": ";".join(f"{c:.4g}" for c in t["coef"])})
        _csv(self.out / "temperature.csv", out, ["eye", "model", "alpha_within_ppm", "jk_sd_within", "alpha_between_ppm",
                                                 "jk_sd_between", "alpha_single_ppm", "dchi2", "dof", "coef", "bins", "blocks"])
        (self.out / "temperature_bins.json").write_text(json.dumps({"rows": rows, "fit": t2}, indent=1), encoding="utf-8")
        plot_temperature(rows, self.out / "temperature.png", t2)
        self.mark("test2", "done", bins=len(rows))

    def step_test7(self) -> None:
        rows, keep = [], {}
        for z in ZCAM_THERMAL_ZOOMS:
            v = self.zcam(z, "rigT", ("--zcam-rig-T-test", f"{ZCAM_THERMAL_BIN_DEG:g}"))
            f = next(iter(sorted(v.rglob("zcam_joint.json"))), None)
            if f is None:
                rows.append({"zoom": z, "eye": "", "term": "no joint (see its log)"})
                continue
            res = json.loads(f.read_text(encoding="utf-8"))
            diag = res.get("diagnostics") or {}
            T_of = zcam_block_temperatures(diag)
            fit = zcam_thermal_fit(diag.get("pools") or [], T_of)
            for r_ in fit:
                rows.append(dict(r_, zoom=z, how="between blocks"))
            rt = diag.get("rig_T_test") or {}
            for ang, e in (rt.get("angles") or {}).items():
                w = e.get("within_mdeg_per_degC") or {}
                if w:
                    sd = w.get("jackknife_se") or w.get("se")
                    rows.append({"zoom": z, "eye": "rig", "term": f"rig {ang} (mdeg/degC)", "slope": w.get("slope"), "jk_sd": sd,
                                 "z": (abs(w["slope"]) / sd if sd else None), "blocks": w.get("blocks"), "pools": w.get("units"),
                                 "how": "within blocks", "ratio_to_navcam": e.get("ratio_to_navcam_within")})
                j = e.get("joint") or {}
                if j:
                    rows.append({"zoom": z, "eye": "rig", "term": f"rig {ang} (mdeg/degC)", "slope": j.get("T_mdeg_per_degC"),
                                 "jk_sd": j.get("se_T"), "z": (abs(j["T_mdeg_per_degC"]) / j["se_T"] if j.get("se_T") else None),
                                 "how": "joint with sol (fit sd, not a jackknife)"})
            keep[str(z)] = {"block_T_degC": T_of, "fit": fit, "rig_T_test": rt}
        _csv(self.out / "zcam_thermal.csv", rows, ["zoom", "eye", "term", "how", "slope", "jk_sd", "z", "blocks", "pools", "T_span_degC",
                                                   "across_span", "ratio_to_navcam"])
        (self.out / "zcam_thermal.json").write_text(json.dumps(keep, indent=1, default=float), encoding="utf-8")
        self.mark("test7", "done", rows=len(rows))

    def step_test4(self) -> None:
        from .pf3 import compare, law_params
        bf = self.blocks_file()
        full = self.out / "T1" / "nav_full"
        if not full.is_dir():
            full = self.navcam("full", (), bf, self.final, diagnostics=True)
        P_full = law_params(model_folder(full))
        sdj = self.jk_sd()
        rows = []
        for name, extra in PRIOR_VARIANTS:
            v = self.navcam(name, extra, bf, self.final, sub="T4")
            c = compare(law_params(model_folder(v)), P_full, sd_of=sdj, tol=0.5)
            judged = [x for x in c["rows"] if x["z"] is not None]
            big = sorted(judged, key=lambda x: -x["z"])[:4]
            rows.append({"variant": name, "args": " ".join(extra), "worst_jk_z": c["worst_z"], "moved_over_0.5": sum(not x["ok"] for x in judged),
                         "largest": "; ".join(f"{x['name']} {x['z']:.2f}" for x in big)})
        _csv(self.out / "priors.csv", rows, ["variant", "args", "worst_jk_z", "moved_over_0.5", "largest"])
        # the rig translation free: each block's baseline against the deck's
        v = self.navcam("rig_translation_free", ("--rig-translation", "free"), bf, self.final, diagnostics=True, sub="T4")
        res = joint_record(v)["res"]
        deck_B = None
        try:
            deck_B = 1e3 * float(json.loads((self.final / "M2020_N_rig.json").read_text(encoding="utf-8"))["baseline_m"])
        except (OSError, KeyError, ValueError):
            pass
        rigs = ((res.get("units") or {}).get("rigs") or [])
        by: Dict[str, List[float]] = {}
        for u in rigs:
            if u.get("baseline_m"):
                by.setdefault(str(u.get("scape") or u.get("block")), []).append(1e3 * float(u["baseline_m"]))
        sites = _rover_sites()
        brow = []
        for b, xs in sorted(by.items()):
            name = Path(b).name.split("_", 3)[-1] if b else b
            ns = sites.get(name.replace("_zcam", ""))
            brow.append({"block": name, "rig_units": len(xs), "baseline_mm": float(np.median(xs)),
                         "minus_deck_mm": None if deck_B is None else float(np.median(xs)) - deck_B,
                         "minus_deck_ppm": None if deck_B is None else 1e6 * (float(np.median(xs)) / deck_B - 1.0),
                         "rover_sites": ns, "waypoints": "one site (visual odometry)" if ns == 1 else "several sites (re-localized)" if ns else ""})
        _csv(self.out / "baseline_by_block.csv", brow, ["block", "rig_units", "baseline_mm", "minus_deck_mm", "minus_deck_ppm",
                                                        "rover_sites", "waypoints"])
        self.mark("test4", "done", variants=len(rows), blocks=len(brow), deck_baseline_mm=deck_B)

    def step_test3(self) -> None:
        from .pf3 import compare, law_params
        starts = {}
        L0 = self.r.out / "L0"
        if not getattr(self.a, "no_t3_perturb", False) and L0.is_dir():
            starts["perturbed"] = perturbed_start(L0, self.out / "T3" / "start_perturbed")
        for s in self.a.t3_start or []:
            if "=" in s:
                k, v = s.split("=", 1)
                if Path(v).is_dir():
                    starts[k] = Path(v)
        sdj = self.jk_sd()
        P_main = law_params(self.final)
        rows = []
        for name, start in starts.items():
            sub = self.out / "T3" / name
            if not (sub / "final").is_dir():
                self.r.sh([self.r.python, "-m", "rpp_studies.calibration.pf3"] + _sub_argv(self.a, sub, start),
                          f"tests_T3_{name}.log", None, 72)
            fin = sub / "final"
            if not fin.is_dir():
                rows.append({"start": name, "note": "the loop did not end"})
                continue
            c = compare(law_params(fin), P_main, sd_of=sdj, tol=0.5)
            loops = (json.loads((sub / "pf3_status.json").read_text(encoding="utf-8")).get("final_loop")
                     if (sub / "pf3_status.json").is_file() else None)
            judged = [x for x in c["rows"] if x["z"] is not None]
            big = sorted(judged, key=lambda x: -x["z"])[:4]
            rows.append({"start": name, "folder": str(start), "loops": loops, "worst_jk_z": c["worst_z"],
                         "over_0.5": sum(not x["ok"] for x in judged), "largest": "; ".join(f"{x['name']} {x['z']:.2f}" for x in big),
                         "pass": c["worst_z"] < 0.5})
        _csv(self.out / "starts.csv", rows, ["start", "folder", "loops", "worst_jk_z", "over_0.5", "largest", "pass", "note"])
        self.mark("test3", "done", starts=len(rows))

    def step_test5(self) -> None:
        from .pf3 import compare, law_params
        out = self.out / "T5" / "nz34"
        extra = []
        z = (self.r.status.get("zooms") or {}).get("34") or {}
        if z.get("chosen") == "free" and z.get("free"):
            extra = ["--zcam-free"] + list(z["free"]["terms"])
        if not any(out.rglob("M2020_NL_fisheye_tangential.json")):
            self.r.rpp(["rpp_studies.calibration", "calib", "nz", "--zoom", "34", "--root", str(self.a.root), "--no-promote",
                        "--wait-h", "0", "--out", str(out)] + extra, "tests_T5_nz34.log", self.final_z, self.a.joint_timeout_h)
        mf = model_folder(out)
        c = compare(law_params(mf), law_params(self.final), sd_of=self.jk_sd(), tol=Z_JUSTIFIED)
        rows = [{"name": x["name"], "final": x["old"], "nz34": x["new"], "change": x["change"], "jk_sd": x["sd"], "jk_z": x["z"]}
                for x in c["rows"]]
        _csv(self.out / "nz34.csv", rows, ["name", "final", "nz34", "change", "jk_sd", "jk_z"])
        lc = self.out / "T5" / "lawcheck"
        if not any(lc.rglob("*.json")):
            self.r.rpp(["rpp_studies.calibration", "calib", "lawcheck", "--root", str(self.a.root), "--blocks-file",
                        str(self.a.blocks_file), "--law", f"pf3={self.final}", "--law", f"nz34={mf}", "--out", str(lc)],
                       "tests_T5_lawcheck.log", self.final, 12)
        self.mark("test5", "done", rows=len(rows))

    def step_test6(self) -> None:
        out = self.out / "T6"
        f = out / "deck_pairs.csv"
        if not f.is_file():
            env = {"RPP_CMODS": str(self.final)}
            self.r.sh([self.r.python, "-m", "rpp_studies.calibration.deck_rig_trend", "--pds", str(self.a.pds), "--joint",
                       str(self.final), "--root", str(Path(self.a.root)), "--out", str(out), "--workers", str(self.a.t6_workers)],
                      "tests_T6_deck_pairs.log", env, 24)
        rows = list(csv.DictReader(open(f, encoding="utf-8"))) if f.is_file() else []
        s = bar_summary(rows)
        dc = json.loads((self.r.out / "datum.json").read_text(encoding="utf-8")) if (self.r.out / "datum.json").is_file() else {}
        s["budget"] = {"datum_scale_ppm": (dc.get("sd") or [None])[0], "thermal_systematic_ppm": dc.get("thermal_scale_ppm_at_-20C"),
                       "statistical_ppm": s.get("station_jackknife_sd_ppm")}
        if s.get("minus_survey_ppm") is not None:
            parts = [x for x in (s["budget"]["datum_scale_ppm"], s["budget"]["statistical_ppm"]) if x]
            tot = math.sqrt(sum(x * x for x in parts)) if parts else None
            s["z"] = None if not tot else s["minus_survey_ppm"] / tot
            s["z_note"] = "the bar's offset over the datum scale and the station jackknife in quadrature; the thermal systematic beside"
        (self.out / "diff_bar.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
        self.mark("test6", "done", pairs=s.get("used"))

    # ---- the final tests (2 Dec 2026)
    def _frames(self) -> List[Dict[str, Any]]:
        """The archive deck frames of test 6's label scan (their label models)."""
        f = Path(self.a.root) / "camera_analysis" / "deck_pds_scan.json"
        if not f.is_file():
            return []
        return [c["frame"] for c in json.loads(f.read_text(encoding="utf-8")).values() if isinstance(c, dict) and c.get("frame")]

    def step_test8(self) -> None:
        from . import fiducials as F
        out = self.out / "T6"
        if not (out / "deck_pairs.csv").is_file():
            self.step_test6()
        if not (out / "deck_pairs.csv").is_file() or not (out / "deck_detections.csv").is_file():
            raise RuntimeError("test 6 left no deck_pairs.csv / deck_detections.csv (tests_T6_deck_pairs.log)")
        pairs = list(csv.DictReader(open(out / "deck_pairs.csv", encoding="utf-8")))
        dets = list(csv.DictReader(open(out / "deck_detections.csv", encoding="utf-8")))
        frames = self._frames()
        rows = F.label_bar_rows(frames, pairs, dets)
        s = label_bar_summary(rows, pairs)
        hp = F.label_half_pixel(frames)
        s["half_pixel"] = {"verdict": hp.get("verdict"), "same_exposure": hp.get("same_exposure"),
                           "by_temperature": hp.get("by_temperature"), "scales": hp.get("scales")}
        _csv(self.out / "diff_bar_label_pairs.csv", rows, ["pair", "station", "sol", "T_L", "scale_L", "scale_R", "tri_n",
                                                           "tri_scale_ppm", "tri_shape_rms_mm", "bar_mm", "bar_ppm", "stem_L", "stem_R"])
        (self.out / "diff_bar_label.json").write_text(json.dumps(s, indent=1, default=float), encoding="utf-8")
        (self.out / "label_half_pixel.json").write_text(json.dumps(hp, indent=1, default=float), encoding="utf-8")
        self.mark("test8", "done", pairs=(s.get("label") or {}).get("used"), half_pixel=hp.get("verdict"))

    def step_test9(self) -> None:
        from .pf3 import _zoom_baseline_mm, _zoom_file
        zs = self.r.status.get("zooms") or {}
        flight: Dict[int, Optional[float]] = {}
        chosen: Dict[int, Dict[str, Any]] = {}
        for z in sorted(ZCAM_LABEL_BASELINE_MM):
            rec = zs.get(str(z)) or {}
            ch = rec.get(rec.get("chosen") or "held") or {}
            chosen[z] = ch
            flight[z] = _zoom_baseline_mm(Path(ch["folder"]), z) if ch.get("folder") else None
        b34 = flight.get(34)
        rows = zcam_baseline_rows(flight, {z: _zoom_baseline_mm(self.final, z) for z in ZCAM_LABEL_BASELINE_MM})
        by = {r_["zoom"]: r_ for r_ in rows}
        for z in [z for z in (self.a.zbase_zooms or []) if z in ZCAM_LABEL_BASELINE_MM and z != 34]:
            row = by[z]
            tgt = row.get("expected_mm")
            ref = chosen[z].get("folder")
            if tgt is None or not ref or flight.get(z) is None:
                row["note"] = "no 34 mm or no joint of this zoom in this run"
                continue
            start = self.out / "T9" / f"start_z{z:03d}"
            if not start.is_dir():
                shutil.copytree(self.final_z, start)
                if not set_zoom_baseline(start, z, tgt):
                    row["note"] = "the zoom's model has no rig translation"
                    continue
            extra = ["--zcam-rig-fit", "rotation"] + (["--zcam-free"] + list(chosen[z]["terms"]) if chosen[z].get("terms") else [])
            out = self.out / "T9" / f"z{z:03d}_label_offset"
            if not any(out.rglob("zcam_joint.json")):
                from .pf3 import ZOOM_GROUP
                self.r.rpp(["rpp_studies.calibration", "calib", "zcam", "--zoom", str(z), "--group", ZOOM_GROUP, "--root", str(self.a.root),
                            "--no-promote", "--wait-h", "0", "--out", str(out)] + extra, f"tests_T9_z{z}.log", start,
                           self.a.joint_timeout_h)
            jr, jf = joint_record(out, "zcam"), joint_record(Path(ref), "zcam")
            row["held_at_mm"] = _zoom_baseline_mm(out, z) or tgt
            if jr["final_cost"] is not None and jf["final_cost"] is not None:
                row["dchi2"] = delta_chi2(jr["final_cost"], jf["final_cost"], jf["variance_factor"] or 1.0)
                row["dof"] = 3
                row["dbic"] = delta_bic(row["dchi2"], 3, jf.get("n_obs"))
                row["note"] = "dchi2 > 0: the free baseline fits better than the 34 mm joint's plus the label offset"
            else:
                row["note"] = "a joint without its record (see the logs)"
        _csv(self.out / "zcam_baseline.csv", rows, ["zoom", "label_mm", "start_mm", "joint_mm", "joint_minus_label_mm",
                                                    "joint_minus_label_ppm", "label_offset_from_34_mm", "expected_mm",
                                                    "joint_minus_expected_mm", "held_at_mm", "dchi2", "dof", "dbic", "note"])
        self.mark("test9", "done", zooms=len(rows), b34_mm=b34)

    def step_test10(self) -> None:
        from .pf3 import compare, deck_params
        r, a = self.r, self.a
        script = Path(a.deck_pkg) / a.e0_script
        if not script.is_file() and not a.dry_run:
            raise RuntimeError(f"{script} is not there (the deck package's joint with --nav-e0)")
        res: Dict[str, Any] = {"script": str(script), "runs": {}}
        reps = {}
        for name, val in (("e0_zero", "0"), ("e0_free", "free")):
            D = self.out / "T10" / name
            jr = r.deck_joint("PF3", D, self.final, ["--nav-e0", val], script=a.e0_script)
            if not jr or a.dry_run:
                res["runs"][name] = {"note": "the joint failed (logs/deck_%s_PF3.log)" % name}
                continue
            j = json.loads(Path(jr).read_text(encoding="utf-8"))
            res["runs"][name] = {"nav_e0": j.get("nav_e0"), "final_cost": (j.get("solver") or {}).get("final_cost"),
                                 "rms_px": j.get("rms_px"), "folder": str(D)}
            cmd, env = r.deck_cmd(str(Path(a.deck_pkg) / "eod_report.py"), [str(D), "PF3"], self.final)
            r.sh(cmd, f"eod_report_T10_{name}.log", env, 2)
            if (D / "eod_report.json").is_file():
                reps[name] = deck_params(json.loads((D / "eod_report.json").read_text(encoding="utf-8")))
        res.update(e0_summary(res["runs"].get("e0_free") or {}, res["runs"].get("e0_zero") or {}))
        rows = []
        if len(reps) == 2:
            d0 = r.out / "D0_eod_report.json"
            sd0 = {n: p_["sd"] for n, p_ in deck_params(json.loads(d0.read_text(encoding="utf-8"))).items()} if d0.is_file() else {}
            c = compare(reps["e0_free"], reps["e0_zero"], sd_of=sd0, tol=Z_JUSTIFIED)
            rows = [{"name": x["name"], "e0_zero": x["old"], "e0_free": x["new"], "change": x["change"], "sd": x["sd"], "z": x["z"]}
                    for x in c["rows"]]
            res["deck_worst_z"] = c["worst_z"]
        _csv(self.out / "navcam_e0.csv", rows, ["name", "e0_zero", "e0_free", "change", "sd", "z"])
        (self.out / "navcam_e0.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        self.mark("test10", "done", e0_mm=res.get("e0_mm"), z=res.get("z"))

    def step_test11(self) -> None:
        out = self.out / "T11"
        f = out / "hazcam_pupil.json"
        if not f.is_file():
            self.r.sh([self.r.python, "-m", "rpp_studies.calibration.hazjoint", "--pupil-test", "--blocks-file",
                       str(self.a.hazcam_blocks_file), "--out", str(out)], "tests_T11_hazcam_pupil.log",
                      {"RPP_CMODS": str(self.final)}, 12)
        if not f.is_file():
            raise RuntimeError("no hazcam_pupil.json (tests_T11_hazcam_pupil.log)")
        res = json.loads(f.read_text(encoding="utf-8"))
        rows = []
        for r_ in res.get("rows") or []:
            for e, v in sorted((r_.get("eyes") or {}).items()):
                rows.append({"E_factor": r_["factor"], "eye": e, "cost": r_["cost"], "dchi2_vs_E0": r_["dchi2_vs_0"],
                             "rms_px": r_["rms_px"], "eye_median_px": v.get("median_px"), "images": v.get("images"),
                             "fx": v.get("fx"), "k1": v.get("k1"), "pupil_shift_mm_45deg": v.get("pupil_shift_mm_45deg"),
                             "pupil_shift_mm_68deg": v.get("pupil_shift_mm_68deg"),
                             "label_E_m": ";".join(f"{x:.4g}" for x in v.get("E_label_m") or [])})
        _csv(self.out / "hazcam_pupil.csv", rows, ["E_factor", "eye", "cost", "dchi2_vs_E0", "rms_px", "eye_median_px", "images",
                                                   "fx", "k1", "pupil_shift_mm_45deg", "pupil_shift_mm_68deg", "label_E_m"])
        self.mark("test11", "done", best_factor=res.get("best_factor"))

    def gauge_test(self, sub: str = "T12", jk: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """The two refits of :func:`gauge_decision` on the test blocks from ``self.final`` (and the free refit they
        are compared with): {"rows", "decision"}.  ``jk``: the jackknife sd of the rows' "other terms" column."""
        from .pf3 import NAV_HOLD_DEFAULT, compare, law_params
        bf = self.blocks_file()
        full = self.out / "T1" / "nav_full"
        if not any(full.rglob("tied_joint.json")):
            full = self.navcam("full", (), bf, self.final, diagnostics=True)
        hold = ("--hold",) + tuple(NAV_HOLD_DEFAULT)
        start1 = shifted_cx_start(self.final, self.out / sub / "start_plus", GAUGE_STEP_PX)
        runs = ((f"NL cx held {GAUGE_STEP_PX:+g} px away (NR's start too)", 1,
                 self.navcam("cx_plus", hold + (GAUGE_TERM,), bf, start1, sub=sub)),
                ("p2 of both eyes at 0", 2, self.navcam("p2_zero", ("--zero",) + GAUGE_HOLD["p2"], bf, self.final, sub=sub)))
        jr_full, P_full = joint_record(full), law_params(model_folder(full))
        rows = [gauge_row(name, law_params(model_folder(fo)), P_full, jk if jk is not None else self.jk_sd(), joint_record(fo),
                          jr_full, compare, dof=dof) for name, dof, fo in runs]
        return {"rows": rows, "decision": gauge_decision(rows[0], rows[1])}

    def step_test12(self) -> None:
        from .pf3 import NAV_HOLD_DEFAULT, compare, law_params
        bf = self.blocks_file()
        full = self.out / "T1" / "nav_full"
        if not any(full.rglob("tied_joint.json")):
            full = self.navcam("full", (), bf, self.final, diagnostics=True)
        hold = ("--hold",) + tuple(NAV_HOLD_DEFAULT) + (GAUGE_TERM,)
        both = hold + (GAUGE_TERM_2,)
        start1 = shifted_cx_start(self.final, self.out / "T12" / "start_plus", GAUGE_STEP_PX)
        runs = (("NL cx held", 1, self.navcam("cx_held", hold, bf, self.final, sub="T12")),
                (f"NL cx held {GAUGE_STEP_PX:+g} px away (NR's start too)", 1, self.navcam("cx_plus", hold, bf, start1, sub="T12")),
                ("NL and NR cx held", 2, self.navcam("cx_both_held", both, bf, self.final, sub="T12")))
        jr_full, P_full, sdj = joint_record(full), law_params(model_folder(full)), self.jk_sd()
        rows = []
        for name, dof, fo in runs:
            jr = joint_record(fo)
            P = law_params(model_folder(fo))
            rows.append(gauge_row(name, P, P_full, sdj, jr, jr_full, compare, dof=dof))
            rows[-1]["edge_px"] = max([edge_px(*[json.loads((model_folder(x) / f"M2020_N{e}_fisheye_tangential.json").read_text(encoding="utf-8"))
                                                 for x in (full, fo)]) or 0.0 for e in ("L", "R")
                                       if (model_folder(fo) / f"M2020_N{e}_fisheye_tangential.json").is_file()] or [None])
            rows[-1]["range_pct_10m"] = range_pct_10m(model_folder(full), model_folder(fo))
        g = self.gauge_test("T12")                       # 2 Dec: p2 at 0 too, and which of the two to hold
        rows.append(g["rows"][1])
        (self.out / "gauge.json").write_text(json.dumps(g["decision"], indent=1, default=float), encoding="utf-8")
        _csv(self.out / "gauge.csv", rows, ["variant", "dchi2", "dof", "dbic", "partners", "worst_other", "worst_other_jk_z",
                                            "others_over_2", "edge_px", "range_pct_10m", "verdict"])
        self.mark("test12", "done", rows=len(rows), hold=g["decision"]["hold"], why=g["decision"]["why"])

    def step_test13(self) -> None:
        from . import fiducials as F
        frames = self._frames()
        if not frames:
            raise RuntimeError("no label scan of the archive deck frames (camera_analysis/deck_pds_scan.json; test 6 makes it)")
        e0 = None
        f10 = self.out / "navcam_e0.json"
        r10 = json.loads(f10.read_text(encoding="utf-8")) if f10.is_file() else {}
        if r10.get("e0_mm") is not None:
            e0 = float(r10["e0_mm"])
        vals = [1.0] + ([e0] if e0 is not None and abs(e0) > 1e-6 else [])
        t = F.navcam_pupil_table(frames, vals)
        t["deck_joint_e0_mm"], t["deck_joint_e0_sd_mm"], t["deck_joint_e0_z"] = e0, r10.get("sd_mm"), r10.get("z")
        if e0 is not None:
            for row in t["targets"]:
                row["image_px_at_deck_e0"] = row["image_px_per_mm_e0"] * e0
                row["sideways_mm_at_deck_e0"] = row["sideways_mm_per_mm_e0"] * e0
        _csv(self.out / "navcam_pupil_targets.csv", t["targets"],
             ["target", "frames", "range_m", "field_angle_deg", "origin_shift_mm_per_mm_e0", "sideways_mm_per_mm_e0",
              "image_px_per_mm_e0", "image_px_per_mm_e0_p90", "image_px_per_mm_e0_max", "sideways_mm_at_deck_e0", "image_px_at_deck_e0"])
        cols = ["e0_mm", "field_angle_deg", "origin_shift_mm", "sideways_mm"] + [k for k in (t["grid"][0] if t["grid"] else {}) if k.startswith("image_px")]
        _csv(self.out / "navcam_pupil_grid.csv", t["grid"], cols)
        # the bar from the moved pupil, when the deck joint's e0 is there and significant
        if e0 is not None and abs(e0) >= E0_MIN_MM and abs(float(r10.get("z") or 0.0)) >= E0_MIN_Z:
            out = self.out / "T13"
            f = out / "deck_pairs.csv"
            if not f.is_file():
                self.r.sh([self.r.python, "-m", "rpp_studies.calibration.deck_rig_trend", "--pds", str(self.a.pds), "--joint",
                           str(self.final), "--root", str(Path(self.a.root)), "--out", str(out), "--workers", str(self.a.t6_workers),
                           "--nav-e0-mm", f"{e0:.4f}"], "tests_T13_deck_pairs_e0.log", {"RPP_CMODS": str(self.final)}, 24)
            if f.is_file():
                s = bar_summary(list(csv.DictReader(open(f, encoding="utf-8"))))
                s["nav_e0_mm"] = e0
                (self.out / "diff_bar_e0.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
                t["bar_at_deck_e0"] = {k: s.get(k) for k in ("mean_mm", "minus_survey_mm", "minus_survey_ppm", "used", "stations")}
        (self.out / "navcam_pupil.json").write_text(json.dumps(t, indent=1, default=float), encoding="utf-8")
        self.mark("test13", "done", targets=len(t["targets"]), e0_mm=e0)

    def run(self, which: str) -> None:
        fn = {"jk": self.step_jk, "test1": self.step_test1, "test2": self.step_test2, "test4": self.step_test4,
              "test3": self.step_test3, "test5": self.step_test5, "test6": self.step_test6, "test7": self.step_test7,
              "test8": self.step_test8, "test9": self.step_test9, "test10": self.step_test10, "test11": self.step_test11,
              "test12": self.step_test12, "test13": self.step_test13}[which]
        if self.done(which):
            return
        pick = getattr(self.a, "tests_pick", None)
        if pick and which not in pick:                           # 1.1.1: --tests-pick - not run, not marked
            return
        self.r.log(f"tests: {which}")
        self.mark(which, "running")
        try:
            fn()
        except Exception as e:                                   # noqa: BLE001 - one test never stops the run
            self.mark(which, f"failed: {type(e).__name__}: {e}")
            self.r.log(f"tests: {which} failed: {type(e).__name__}: {e}")

    def final_report_lines(self) -> List[str]:
        return _final_lines(self.out)

    def report_lines(self) -> List[str]:
        L = ["", "## Tests for paper 2", "",
             f"Realistic sd: the grouped block jackknife ({self.a.jk_groups} groups) on `{self.blocks_file().name}`; a term is justified "
             f"at |jk z| >= {Z_JUSTIFIED:g} and >= {self.a.edge_px:g} px at the frame's edge.", ""]
        for key, f in (("test1", "model_form.csv"), ("test2", "temperature.csv"), ("test4", "priors.csv"),
                       ("test4", "baseline_by_block.csv"), ("test3", "starts.csv"), ("test5", "nz34.csv"),
                       ("test7", "zcam_thermal.csv")):
            p = self.out / f
            L.append(f"- {key}: `tests/{f}`" + ("" if p.is_file() else " (not made yet)"))
        p = self.out / "diff_bar.json"
        if p.is_file():
            s = json.loads(p.read_text(encoding="utf-8"))
            if s.get("mean_mm") is not None:
                L.append(f"- test6, the differential bar: {s['mean_mm']:.3f} mm over {s['used']} pairs at {s['stations']} stations, "
                         f"{s['minus_survey_mm']:+.3f} mm ({s['minus_survey_ppm']:+.0f} ppm) against 909.90 mm; station jackknife "
                         f"{s.get('station_jackknife_sd_ppm') or float('nan'):.0f} ppm; z {s.get('z') if s.get('z') is not None else float('nan'):.2f}")
            else:
                L.append(f"- test6: {s.get('note')}")
        L += self.final_report_lines()
        L += ["", "Not run (no model term or data for them yet):"] + [f"- {x}" for x in NOT_RUN]
        return L


def _final_lines(out: Path) -> List[str]:
    """The final tests' lines of report.md, from their files in ``out`` (tests/)."""
    L = ["", "### Final tests (2 Dec)", ""]

    def js(name):
        f = out / name
        try:
            return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None
        except ValueError:
            return None
    s = js("diff_bar_label.json")
    if s:
        lab, mod, dif, hp = s.get("label") or {}, s.get("model") or {}, s.get("label_minus_model") or {}, s.get("half_pixel") or {}
        if lab.get("mean_mm") is not None:
            L.append(f"- test8, the bar through the label models: {lab['mean_mm']:.3f} mm over {lab['used']} pairs "
                     f"({lab['minus_survey_ppm']:+.0f} ppm against 909.90 mm, station jackknife "
                     f"{lab.get('station_jackknife_sd_ppm') or float('nan'):.0f} ppm)"
                     + (f"; the fitted models {mod['minus_survey_ppm']:+.0f} ppm" if mod.get("minus_survey_ppm") is not None else "")
                     + (f"; label - model {dif['mean_mm']:+.3f} mm on {dif['used']} shared pairs" if dif.get("mean_mm") is not None else ""))
        else:
            L.append(f"- test8, the bar through the label models: {lab.get('note')}")
        L.append(f"- test8, half-pixel terms in the reduced-resolution label models: {hp.get('verdict')} (`tests/label_half_pixel.json`)")
    for key, name in (("test9", "zcam_baseline.csv"), ("test11", "hazcam_pupil.csv"), ("test12", "gauge.csv"),
                      ("test13", "navcam_pupil_targets.csv")):
        L.append(f"- {key}: `tests/{name}`" + ("" if (out / name).is_file() else " (not made yet)"))
    s = js("navcam_e0.json")
    if s:
        fm = lambda v, n=2: "-" if v is None else f"{v:.{n}f}"          # noqa: E731
        L.append(f"- test10, the Navcam e0 in the deck joint: {fm(s.get('e0_mm'))} mm, sd {fm(s.get('sd_mm'))} mm (formal "
                 f"{fm(s.get('sd_formal_mm'))}, profile {fm(s.get('sd_profile_mm'))}), z {fm(s.get('z'), 1)}, on "
                 f"{s.get('observations')} observations within {s.get('near_m')} m; the largest change of a deck quantity "
                 f"{fm(s.get('deck_worst_z'), 1)} sd (`tests/navcam_e0.csv`)")
    else:
        L.append("- test10: `tests/navcam_e0.json` (not made yet)")
    s = js("navcam_pupil.json")
    if s and s.get("targets"):
        w = max(s["targets"], key=lambda t_: t_["image_px_per_mm_e0"])
        L.append(f"- test13, the Navcam ray origin: the largest image shift per mm of e0 is {w['image_px_per_mm_e0']:.3f} px at "
                 f"{w['target']} ({w['range_m']:.2f} m, {w['field_angle_deg']:.0f} deg off axis)"
                 + (f"; with the deck joint's e0 {s['deck_joint_e0_mm']:+.2f} mm that is {w['image_px_per_mm_e0'] * s['deck_joint_e0_mm']:+.3f} px"
                    if s.get("deck_joint_e0_mm") is not None else ""))
    return L


def _csv(path: Path, rows: Sequence[Dict[str, Any]], cols: Sequence[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cols), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    return path


def _rover_sites() -> Dict[str, int]:
    try:
        d = json.loads((Path(__file__).resolve().parents[2] / "rpp" / "data" / "sites.json").read_text(encoding="utf-8"))
        return {k: len(v.get("rover_sites") or []) for k, v in d["sites"].items()}
    except (OSError, KeyError, ValueError):
        return {}


SUB_KEEP = ("root", "blocks_file", "hazcam_blocks_file", "navjoint", "deck_work", "deck_pkg", "deck_late", "mppp_home",
            "mppp_env", "deck_python", "rpp_src", "label_index", "chain_exclude", "deck_iters", "deck_timeout_h",
            "joint_timeout_h", "tol", "max_loops", "python")


def _sub_argv(a, out: Path, start: Path) -> List[str]:
    """pf3's arguments for a test-3 run: the same blocks and deck, ``start`` as L0 (no deck rig on it), the loop only."""
    argv = ["--out", str(out), "--cmods-from", str(start), "--no-deck-start", "--no-wait", "--stop-after", "loop", "--tests", "none"]
    for k in SUB_KEEP:
        v = getattr(a, k, None)
        if v is not None and v != "":
            argv += [f"--{k.replace('_', '-')}", str(v)]
    if getattr(a, "loop_hold", None):                # 1.1.0: the same held terms in the test's loop as in the run's
        argv += ["--loop-hold"] + list(a.loop_hold)
    return argv
