"""
rpp_studies.calibration.cli - the ``calib`` and ``zcam-states`` commands (0.96.0: moved out of ``rpp.cli``, which
forwards them here).

    python -m rpp calib zcam --root D:\\rover_blocks ...          (through the core CLI)
    python -m rpp_studies.calibration calib zcam ...               (the same, the study alone)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional
from rpp import env as rpp_env


log = logging.getLogger("rpp.calib")


def add_parsers(sub) -> None:
    """The ``calib`` and ``zcam-states`` sub-parsers on an argparse subparsers object."""
    p = sub.add_parser("calib", help="the camera calibrations (0.91: the Navcam tied joint, the Mastcam-Z joint)")
    p.add_argument("which", choices=["navcam", "zcam", "nz", "hazcam", "lawcheck"],
                   help="navcam: the one-adjustment joint over the finished Navcam blocks; zcam: the Mastcam-Z joint "
                        "over the finished Navcam + Mastcam-Z blocks, the Navcam held at the models in use; nz: the "
                        "combined joint (both laws free) compared with the Navcam-only law - a check, never promoted; "
                        "hazcam: the Hazcam law (Navcam form) from the finished blocks with Hazcams (0.93); "
                        "lawcheck: how well each Navcam law (--law) predicts the blocks' cameras (rpp_studies.calibration.lawcheck)")
    p.add_argument("--variant", default="", help="the blocks' project colmap_<variant> (default colmap; the Hazcam-only "
                   "alignments: hazcam)")
    p.add_argument("--root", default=None, metavar="DIR", help="the scapes root (default: RPP_SCAPES)")
    p.add_argument("--group", default=None, help="site group(s) of the blocks, comma-separated (default ecam_consensus / "
                   "zcam<zoom>_joint, else zcam<zoom>_consensus); zcam / nz take the sites whose \"zcam\" list has the zoom")
    p.add_argument("--zoom", type=int, default=34, help="zcam: the Mastcam-Z zoom (default 34)")
    p.add_argument("--zcam-blocks", action="store_true",
                   help="hazcam: the sites' Navcam + Mastcam-Z blocks (..._zcam folders, every zoom) - 0.93.6, "
                        "zcam_joints.bat fits the Hazcams of the run_sites_zcam blocks")
    p.add_argument("--navcam-group", default=None,
                   help="nz: also the finished Navcam-only blocks of this group (e.g. ecam_consensus), "
                        "3000 points each, so the combined Navcam law is held by every Navcam block")
    p.add_argument("--blocks", nargs="*", default=None, metavar="NAME=WORK", help="blocks given explicitly instead")
    p.add_argument("--blocks-file", default=None, metavar="FILE",
                   help="1.1.0: blocks given in a file, one NAME=WORK a line (# comments); added to --blocks")
    p.add_argument("--drop-duplicates", action="store_true",
                   help="1.1.0: an image already in an earlier block is left out of the later ones (blocks that overlap)")
    p.add_argument("--start-dir", default=None, metavar="DIR",
                   help="1.1.0: the camera models the Navcam joint starts from (default the models in use)")
    p.add_argument("--sites-file", default=None, metavar="FILE")
    p.add_argument("--out", default=None, metavar="DIR", help="the study folder (default <root>/camera_analysis/navcal_tied_<date>)")
    p.add_argument("--points", type=int, default=None, help="Navcam points per block (default 8000; navcam: "
                   "--points-per-station instead)")
    p.add_argument("--points-per-station", type=float, default=None, metavar="N",
                   help="navcam (2 Nov 2026): a block's Navcam points = N x its stations, at least 2000 (default 750; "
                        "--points N: N per block)")
    p.add_argument("--zpoints", type=int, default=None, help="zcam: Mastcam-Z-only points per block (default 8000; "
                   "every Navcam-Mastcam-Z point with a third look is kept besides)")
    p.add_argument("--hold", nargs="*", default=None, help="global terms held (default Q0_yaw)")
    p.add_argument("--zero", nargs="*", default=None, metavar="TERM",
                   help="navcam (3 Nov 2026): global terms set to 0 and held, besides --hold: D_roll (one roll for the "
                        "mission), S_NL_cx S_NL_cy S_NR_cy (those principal points constant with temperature) ...")
    p.add_argument("--knot", type=float, default=None, help="the pitch hinge sol (default the rig file's)")
    p.add_argument("--form", default=None, choices=("rig_T", "pp_T"),
                   help="navcam (0.99.11, Christian 17 Nov 2026): the Navcam form - rig_T (default): the principal-point "
                        "slopes held at 0 and the rig rotation linear in temperature (pitch, yaw, roll mdeg/degC); pp_T: "
                        "the form up to 0.99.10 (cx, cy linear in temperature, no rig temperature rate)")
    p.add_argument("--tie-f-slope", action="store_true",
                   help="navcam: NR's focal thermal slope tied to NL's ppm/degC (0.95.0; the comparison run before it becomes the form)")
    p.add_argument("--aniso-f", action="store_true",
                   help="separate fx and fy thermal slopes (default: one ppm/degC per eye, fy tied to fx)")
    p.add_argument("--no-diagnostics", action="store_true", help="skip the per-block diagnostic pass (no gate then)")
    # 1.1.0 (pf3's tests for paper 2, Christian 1 Dec 2026)
    p.add_argument("--early-offsets", action="store_true",
                   help="navcam: fit the early-mission offsets again (held at 0 since 3 Nov) - pf3 test 1")
    p.add_argument("--prior-scale", type=float, nargs=2, default=None, metavar=("POSITION", "ATTITUDE"),
                   help="navcam / zcam / hazcam: multiply every position prior's and every attitude prior's sigma (0: that "
                        "prior left out) - pf3 test 4")
    p.add_argument("--rig-translation", choices=("held", "free"), default="held",
                   help="navcam: the rig units' translation held at the start rig (the deck's baseline, default) or free "
                        "in each unit (the scale from the waypoints alone; unit_rows' baseline_m) - pf3 test 4")
    p.add_argument("--iterations", type=int, default=None, metavar="N",
                   help="zcam / nz / navcam (0.95.3, Christian 31 Oct: \"allow more joint iterations for convergence\"): Ceres "
                        "iterations per pass of the adjustment and of its tests (default 100; the Z48 joint of 31 Oct "
                        "stopped at 101 in both passes)")
    p.add_argument("--passes", type=int, default=None, metavar="N",
                   help="zcam / nz: passes of the adjustment (default 2; the covariance on the last)")
    p.add_argument("--hold-zcam", default=None, choices=("none", "rig", "focal"),
                   help="nz (0.99.36): what of the Mastcam-Z the step with the Navcam free keeps where the Navcam-held "
                        "step left it - none (default, or RPP_NZ_HOLD_ZCAM), rig (the rig translation) or focal (the "
                        "law's focal-length terms): either takes out the trade of position along the boresight "
                        "against focal length")
    p.add_argument("--wait-h", type=float, default=36.0, metavar="H",
                   help="wait up to this many hours for sites of the groups whose alignment is running (0.95.0; 0: take "
                        "the finished ones now)")
    p.add_argument("--include-failed", action="store_true", help="also blocks whose alignment health is FAIL "
                   "(left out by default)")
    p.add_argument("--no-k-tests", action="store_true", help="zcam: skip the k1/k2 likelihood-ratio tests (2 more "
                   "adjustments)")
    p.add_argument("--eye-slope-tests", action="store_true",
                   help="zcam: the eye-slope tests (0.95.0: the rig translation free, one focus slope for both eyes, "
                        "both - 3 more adjustments)")
    p.add_argument("--zcam-rig-fit", choices=("full", "rotation"), default=None,
                   help="zcam: the Mastcam-Z rig in the joint - full: rotation and translation refined (0.95.1 default, "
                        "1 cm prior), rotation: the translation held at the start rig (the 0.94 joint)")
    p.add_argument("--zcam-early-sol", type=int, default=None, metavar="SOL",
                   help="zcam: ZR's early-mission principal-point offset for its bins before this sol (default 150; 0: none)")
    p.add_argument("--zcam-aspect", type=float, default=None, metavar="RATIO",
                   help="zcam (6 Nov 2026): hold each eye's fy / fx at RATIO (1.0: square pixels) - the test of the "
                        "Navcam-Mastcam-Z vertical-scale tension; default: the aspect is free")
    p.add_argument("--zcam-ratio-by", choices=("block", "sol", "global"), default=None,
                   help="zcam: the low-state groups with their own high / low ratio (default block; global: one per eye)")
    p.add_argument("--zcam-focus-below", action="store_true",
                   help="zcam (0.96): fit the focus-approach offset again (off since 9 Nov: held at 0)")
    p.add_argument("--zcam-take", nargs="+", default=None, metavar="SITE",
                   help="zcam (0.97.0): sites taken although their zcam_joint_exclude names the zoom (rockytop at 63 mm)")
    p.add_argument("--zcam-rig-T-test", type=float, nargs="?", const=4.0, default=0.0, metavar="DEG",
                   help="zcam (0.99.11, Christian 17 Nov 2026: \"If the bar is rotating then the zcams would have a similar "
                        "trend and temp dependence. Test that\"): the bar test in the diagnostics - one Mastcam-Z rig per "
                        "block, epoch and lens-temperature bin of DEG (default 4 degC), the rotation against the lens "
                        "temperature within and between the blocks, beside the Navcam rig's rates (report.md, "
                        "zcam_joint.json diagnostics.rig_T_test)")
    p.add_argument("--zcam-seq-gauge", choices=("prior", "weighted", "sum_to_zero"), default=None,
                   help="zcam (1.1.0): the sequence offsets' gauge - prior (default: the line is the sequences' unweighted "
                        "mean), weighted (each state's line through its observation-weighted data; ztied.SEQ_GAUGE) or "
                        "sum_to_zero (1.1.3, pf3c: weighted, and a sequence of under 5 frames is on the prior alone, "
                        "not held on the line)")
    p.add_argument("--zcam-leave-out", nargs="+", default=None, metavar="SITE:GLOB",
                   help="zcam (1.1.3, pf3c): Mastcam-Z images left out of this joint though their block has them, e.g. "
                        "rose_river_falls:*ZCAM08462* (added to the site's zcam_joint_exclude_images; the block is not changed)")
    p.add_argument("--zcam-no-slope-floor", action="store_true",
                   help="zcam (1.1.3, pf3c): keep a negative focus slope as fitted at the zooms of ztied.SLOPE_FLOOR_ZOOMS (a test)")
    p.add_argument("--zcam-law-hold", action="store_true",
                   help="zcam (z119): every frame held at its state's law (the start focus model held, the sequence offsets at 0); the poses, points and rig adjust - compare the residuals with a free run (scripts/dev/pf3/zcam_law_hold_compare.py)")
    p.add_argument("--zcam-ratio-free", action="store_true",
                   help="zcam (1.1.3): the high / low ratio fitted at the zooms of ztied.RATIO_AT_34MM too (48 mm holds it at "
                        "the 34 mm model's ratio by default; RPP_ZCAM_LADDER=none alone does not free it)")
    p.add_argument("--zcam-hold-ratio", type=float, default=None, metavar="RATIO",
                   help="zcam (0.97.0, Christian 12 Nov: \"The 79 mm high and low gap might not be separable, so test if "
                        "one state fits both\"): the high / low focal ratio of every eye held at RATIO - 1.0: one state "
                        "for both (the low-state bins on the high line); compare the report's residuals and sequence "
                        "offsets with the run where the ratio is free or held at the 34 mm value")
    p.add_argument("--zcam-free", nargs="+", default=None, metavar="TERM", choices=("k1", "k2", "p1", "p2"),
                   help="zcam (1.1.0, pf3 - Christian, 1 Dec 2026: \"free enough parameters so that the points at the edge of "
                        "their fovs fit well\"): distortion terms the zoom holds (rpp.calib.forms.ZCAM_FIXED_TERMS) fitted "
                        "by the joint; the candidate lists them (distortion.fitted) and blocks hold them at its values")
    p.add_argument("--zcam-pool", choices=("sequence", "block", "none"), default=None,
                   help="zcam (0.96): the diagnostic pass's pooled model, which the per-block aspect gate reads - one pool "
                        "per eye and sequence (default), per eye, block and backlash state, or none (the per-bin pass "
                        "alone, the gate on the per-bin lines as before 0.96)")
    p.add_argument("--one-block-ok", action="store_true",
                   help="lawcheck (1.1.3): take a single block (the held-out check reads each leave-one-out law on its one block)")
    p.add_argument("--law", action="append", default=None, metavar="LABEL=DIR",
                   help="lawcheck: a Navcam law to check, a cameras folder (repeatable; default in_use=the models in use)")
    p.add_argument("--promote-if-ok", action="store_true", help="promote the candidate when every check passes")
    p.add_argument("--no-promote", action="store_true", help="never promote (overrides --promote-if-ok)")
    p.add_argument("--note", default="", help="promotion note")
    p.add_argument("--min-blocks", type=int, default=None,
                   help="zcam / hazcam: the blocks a candidate needs (0.94.1, the tiny joints: 1 or 2)")
    p.add_argument("--hazcam-method", choices=["joint", "blocks"], default="joint",
                   help="hazcam: joint = the law fitted on the image observations of every block, each frame at its "
                        "own temperature (0.94.4, default); blocks = a line through one refined camera per block")
    p.add_argument("--hazcam-slope", choices=["front", "FL", "all", "per_eye"], default="front",
                   help="hazcam joint: front = FL and FR their own ppm/degC, RL and RR the mean of the two (default, "
                        "0.95.1, Christian 29 Oct); FL = every eye takes FL's (24 Oct); all = one slope shared by the "
                        "four eyes; per_eye = a slope per eye")
    p.add_argument("--promote-waive", nargs="*", default=None, metavar="CHECK",
                   help="zcam (0.95.5, Christian 8 Nov: \"update the z63, z79, z110 models that are good enough\"): promote "
                        "with --promote-if-ok when the only checks that failed are these (names as check.json gives "
                        "them, e.g. \"per-block aspect vs the Navcam\"); the waiver is written to promotion_waiver.json "
                        "and into the promotion note")
    p.add_argument("--promote-new-only", action="store_true",
                   help="zcam / hazcam: promote only models of which none is in use (0.94.1: a tiny joint never "
                        "replaces a model of more blocks)")
    p = sub.add_parser("zcam-states", help="the Mastcam-Z backlash state of every image from the blocks' focal "
                       "lengths (the states run: run_pipeline's zcam_states stage) - proposed additions to and removals from the "
                       "found list")
    p.add_argument("--root", default=rpp_env.get("RPP_SCAPES"), help="the scapes root (default RPP_SCAPES)")
    p.add_argument("--variant", default="", help="the blocks' project colmap_<variant> (the states run: states)")
    p.add_argument("--sites", nargs="*", default=None, help="only these sites' _zcam blocks (default: every one with "
                   "a zcam_focus_states.json)")
    p.add_argument("--found", default=None, help="the found list (default <root>/zcam_low_backlash_found.csv)")
    p.add_argument("--out", default=None, help="the folder for report.md, images.csv, sequences.csv, levels.json and "
                   "found_list_proposal.txt (default <root>/camera_analysis/zcam_states_<date>)")
    p.add_argument("--z", type=float, default=3.0, help="z of a state call (default 3)")
    p.add_argument("--apply", action="store_true", help="write the proposal into the found list (a dated backup first)")


def _navcam_blocks(a: argparse.Namespace) -> Dict[str, Path]:
    """{name: WORK} of the finished Navcam-only blocks of the group under the scapes root (run_done.json there)."""
    from rpp.pipeline import run_done
    from rpp.waypoints.sites import load_site_table, work_folder
    if getattr(a, "blocks_file", None):
        lines = [ln.split("#", 1)[0].strip() for ln in Path(a.blocks_file).read_text(encoding="utf-8").splitlines()]
        a.blocks = list(a.blocks or []) + [ln for ln in lines if ln]
    if a.blocks:
        out = {}
        for b in a.blocks:
            name, _, work = b.partition("=")
            if not work:
                raise SystemExit(f"--blocks takes NAME=WORK, got {b!r}")
            out[name] = Path(work)
        # 1.1.0: blocks given by hand are waited for too while their alignment runs (an alignment run on the PC)
        running = _wait_for_running(list(out.items()), float(getattr(a, "wait_h", 0) or 0))
        # 1.1.0 (2 Dec 2026, pf3 loop 5): a block still running was read half-rewritten - Butler Landing, realigned
        # 14:06-16:11, gave the 15:34 Navcam joint 47 images fewer than loop 4.  Left out (its run_done.json is the
        # run before, its model and images are being rewritten)
        for n in running:
            log.warning("calib: %s is still being aligned - left out (not read half-done)", n)
            out.pop(n, None)
        return out
    root = Path(a.root or rpp_env.get("RPP_SCAPES") or "")
    if not str(root):
        raise SystemExit("--root (or RPP_SCAPES) is required")
    table = load_site_table(a.sites_file)
    zcam = getattr(a, "which", "navcam") in ("zcam", "nz")
    zfolders = zcam or bool(getattr(a, "zcam_blocks", False))     # 0.93.6: calib hazcam --zcam-blocks
    a.group = a.group or (f"zcam{int(getattr(a, 'zoom', 34))}_joint" if zcam and f"zcam{int(getattr(a, 'zoom', 34))}_joint"
                          in table.get("groups", {}) else f"zcam{int(getattr(a, 'zoom', 34))}_consensus" if zcam
                          else "hazcam_consensus" if getattr(a, "which", "") == "hazcam" else "ecam_consensus")
    names: List[str] = []
    for grp in str(a.group).split(","):                 # 0.93: several groups, comma-separated
        g_names = table.get("groups", {}).get(grp.strip())
        if not g_names:
            raise SystemExit(f"no group {grp.strip()!r} in the site definitions")
        names += list(g_names)
    out, skipped = {}, []
    zoom = int(getattr(a, "zoom", 34) or 34)
    wanted = []
    left_out = leave_out_table(getattr(a, "zcam_leave_out", None), table["sites"]) if zcam else {}
    for n in dict.fromkeys(names):
        site = table["sites"].get(n)
        if not site:
            skipped.append(f"{n} (not a site)")
            continue
        if zcam and site.get("zcam") and zoom not in [int(z) for z in site["zcam"]]:
            skipped.append(f"{n} (no {zoom} mm in its \"zcam\" list)")
            continue
        if zcam and zoom in [int(z) for z in site.get("zcam_joint_exclude") or []] \
                and n not in (getattr(a, "zcam_take", None) or []):
            skipped.append(f"{n} (zcam_joint_exclude: left out of the {zoom} mm joint in the site definitions; "
                           f"--zcam-take {n} takes it)")      # 0.97.0
            continue
        if zfolders and not zcam and not site.get("zcam"):
            skipped.append(f"{n} (no Mastcam-Z block)")
            continue
        if zcam:                                            # 1.1.1: single Mastcam-Z images left out of this zoom's joint
            globs = list((site.get("zcam_joint_exclude_images") or {}).get(str(zoom)) or []) + left_out.get(n, [])
            if globs:
                from . import joint as _J
                _J.ZCAM_EXCLUDE_IMAGES[n] = list(globs)
                log.info("calib zcam: %s - %d image pattern(s) left out of the %d mm joint: %s", n, len(globs), zoom,
                         ", ".join(globs))
        wanted.append((n, work_folder(root, n, zfolders, site["sols"])))
    # 0.95.0 (Christian, 27 Oct): a site of the group whose alignment is running is waited for, not taken half-done
    running = set(_wait_for_running(wanted, float(getattr(a, "wait_h", 0) or 0)))
    for n, work in wanted:
        if n in running:                                 # 1.1.0: not read half-rewritten (see above)
            skipped.append(f"{n} (its alignment is running)")
            continue
        done = run_done(work, getattr(a, "variant", "") or "")
        if done is None:
            skipped.append(f"{n} (not finished)")
            continue
        if str(done.get("verdict")) == "fail" and not getattr(a, "include_failed", False):
            # 0.93.3: judged again under the current thresholds and rules (a block run before a rule changed)
            v2, changed = _rejudged(work, getattr(a, "variant", "") or "", zoom=zoom if zcam else None)
            if v2 == "fail" or v2 is None:
                skipped.append(f"{n} (alignment health FAIL; --include-failed takes it)")    # 22 Oct
                continue
            log.info("calib: %s was FAIL under the rules of its run, %s under the current ones (%s)", n, v2.upper(),
                     "; ".join(changed) or "-")
        out[n] = work
    if skipped:
        log.info("calib %s: left out: %s", "zcam" if zcam else "navcam", ", ".join(skipped))
    return out


def leave_out_table(specs, sites) -> Dict[str, List[str]]:
    """1.1.3: ``--zcam-leave-out SITE:GLOB ...`` as {site: [globs]}; a site the table does not have, or a spec without
    a pattern, is an error (a typo would otherwise leave the frames in without a word)."""
    out: Dict[str, List[str]] = {}
    for spec in specs or ():
        site, sep, glob = str(spec).partition(":")
        if not sep or not site.strip() or not glob.strip():
            raise SystemExit(f"--zcam-leave-out {spec!r}: SITE:GLOB, e.g. rose_river_falls:*ZCAM08462*")
        if site.strip() not in sites:
            raise SystemExit(f"--zcam-leave-out {spec!r}: no site {site.strip()!r} in the site definitions")
        out.setdefault(site.strip(), []).append(glob.strip())
    return out


def _wait_for_running(wanted, wait_h: float, poll_s: float = 600.0) -> List[str]:
    """Wait (up to ``wait_h`` hours, polling every ``poll_s``) while any of the ``wanted`` [(name, WORK)] blocks has
    an alive run status (``mppp_status.json``: a site being aligned); returns the names still running at the end."""
    import time
    from rpp.runner import STATUS_FILE, read_status
    t0 = time.time()
    while True:
        running = [n for n, w in wanted if (read_status(Path(w) / STATUS_FILE) or {}).get("alive")]
        if not running or wait_h <= 0 or time.time() - t0 > wait_h * 3600:
            if running:
                log.warning("calib: %s still running (%s) - left out",
                            ", ".join(running), "not waited for" if wait_h <= 0 else f"after {wait_h:g} h")
            return running
        log.info("calib: waiting for %d running site(s): %s (checking again in %.0f min)", len(running),
                 ", ".join(running), poll_s / 60)
        time.sleep(poll_s)


def _rejudged(work, variant: str = "", zoom: Optional[int] = None):
    """(verdict, changed checks) of a block's saved health report under the current rules; (None, []) without one.
    ``zoom`` (a Mastcam-Z joint, 0.94.4): the excluded frames and the corners judged on that zoom (and the Navcam,
    Hazcams) only - Chal Rocks' 79 mm frames failed a block the Z34 joint needs."""
    from rpp_studies.calibration.screening import LABEL_POINTING_CHECKS
    from rpp_studies.calibration.screening import rejudge, restation, restrict_to_zoom
    from rpp.sfm.workdir import project_dir
    try:
        h = json.loads((project_dir(work, variant) / "health" / "health.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, []
    fixed = restation(h, project_dir(work, variant))     # 0.94.4: shifts from the label priors (moved Hazcam priors)
    if zoom is not None:
        fixed += restrict_to_zoom(h, project_dir(work, variant), int(zoom))
    v, changed = rejudge(h, warn_only=LABEL_POINTING_CHECKS)     # the labels' heading errors are not the block's
    return v, fixed + changed


def cmd_calib(a: argparse.Namespace) -> int:
    """``calib navcam``: the one-adjustment Navcam joint (:mod:`rpp_studies.calibration.tied`) over the finished blocks, the
    candidate folder, the promotion check and, with ``--promote-if-ok``, the promotion."""
    import datetime
    from . import tied as TJ
    from .fit import check_lines, check_navcam, promote_navcam
    if getattr(a, "prior_scale", None):                          # 1.1.0: pf3 test 4
        from rpp.sfm import reconstruction as _R
        _R.PRIOR_SCALE.update(position=float(a.prior_scale[0]), attitude=float(a.prior_scale[1]))
        log.info("calib: prior sigmas x %g (position), x %g (attitude)", *a.prior_scale)
    if getattr(a, "rig_translation", "held") == "free":
        TJ.RIG_REFINE["navcam"] = True
    if a.which == "zcam":
        return _calib_zcam(a)
    if a.which == "nz":
        return _calib_nz(a)
    if a.which == "hazcam":
        return _calib_hazcam(a)
    if a.which == "lawcheck":
        return _calib_lawcheck(a)
    blocks = _navcam_blocks(a)
    if len(blocks) < 2:
        print(f"ERROR: {len(blocks)} finished block(s); the joint needs several", file=sys.stderr)
        return 1
    root = Path(a.root or rpp_env.get("RPP_SCAPES") or next(iter(blocks.values())).parent)
    out = Path(a.out) if a.out else root / "camera_analysis" / f"navcal_tied_{datetime.date.today():%Y%m%d}"
    out.mkdir(parents=True, exist_ok=True)
    log.info("calib navcam: %d blocks -> %s", len(blocks), out)
    pts = a.points or {"per_station": float(getattr(a, "points_per_station", None) or TJ.POINTS_PER_STATION),
                       "min": TJ.POINTS_MIN_PER_BLOCK}
    res = TJ.fit_tied(blocks, points=pts, hold=tuple(a.hold) if a.hold is not None else TJ.HOLD_DEFAULT,
                      knot_sol=a.knot, diagnostics=not a.no_diagnostics, iso_f=not a.aniso_f,
                      tie_f=bool(getattr(a, "tie_f_slope", False)) or None, zero=tuple(getattr(a, "zero", None) or ()),
                      form=getattr(a, "form", None) or TJ.NAVCAM_FORM,                                   # 0.99.11
                      drop_duplicates=bool(getattr(a, "drop_duplicates", False)),                         # 1.1.0
                      **({"early_offsets": True} if getattr(a, "early_offsets", False) else {}),          # 1.1.0
                      **({"start_dir": a.start_dir} if getattr(a, "start_dir", None) else {}),            # 1.1.0
                      **({"iterations": int(a.iterations)} if getattr(a, "iterations", None) else {}))   # 2 Nov 2026
    cand = TJ.write_tied(res, out / "navcam_joint", note=a.note)
    rep = check_navcam(cand)
    (out / "promotion_check.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print("\n".join(check_lines(rep)))
    if a.promote_if_ok and not a.no_promote and rep["ok"]:
        pr = promote_navcam(cand, a.note or f"tied joint of {len(blocks)} blocks", check=False)
        print(f"promoted into {pr['folder']} ({pr['stamp']})")
    elif a.promote_if_ok:
        print("not promoted: a check failed (the models in use stay)")
    return 0


def _calib_zcam(a: argparse.Namespace) -> int:
    """``calib zcam``: the Mastcam-Z joint (:mod:`rpp_studies.calibration.ztied`) over the finished Navcam + Mastcam-Z blocks, the
    Navcam held at the models in use; the candidate focus model, its check and, with ``--promote-if-ok``, the
    promotion."""
    import datetime
    from rpp.calib import models as M
    from . import ztied as Z
    blocks = _navcam_blocks(a)
    if not blocks:
        print(f"no finished Mastcam-Z {a.zoom} mm block: no joint", file=sys.stderr)
        return 1
    root = Path(a.root or rpp_env.get("RPP_SCAPES") or next(iter(blocks.values())).parent)
    out = Path(a.out) if a.out else root / "camera_analysis" / f"zcam{a.zoom}_joint_{datetime.date.today():%Y%m%d}"
    out.mkdir(parents=True, exist_ok=True)
    log.info("calib zcam: %d blocks -> %s", len(blocks), out)
    Z.LAW_HOLD = bool(getattr(a, "zcam_law_hold", False))          # z119
    if getattr(a, "zcam_ratio_free", False):                       # 1.1.3: no 34 mm ratio hold at 48 mm
        Z.RATIO_AT_34MM = ()
        log.info("calib zcam: --zcam-ratio-free: the high / low ratio is fitted at every zoom (no RATIO_AT_34MM hold)")
    res = Z.fit_zjoint(blocks, zoom=a.zoom, nav_points=a.points or Z.NAV_POINTS_PER_BLOCK,
                       iterations=int(getattr(a, "iterations", None) or 100),
                       passes=int(getattr(a, "passes", None) or 2),
                       z_points=a.zpoints or Z.Z_POINTS_PER_BLOCK, diagnostics=not a.no_diagnostics,
                       k_tests=not a.no_k_tests, ratio_by=getattr(a, "zcam_ratio_by", None),
                       slope_tests=bool(getattr(a, "eye_slope_tests", False)),
                       aspect_hold=getattr(a, "zcam_aspect", None),
                       rig_fit=getattr(a, "zcam_rig_fit", None) or Z.ZJOINT_RIG_FIT,
                       early_sol=(Z.ZCAM_EARLY_SOL if getattr(a, "zcam_early_sol", None) is None
                                  else (a.zcam_early_sol or None)),
                       pool=(Z.DIAG_POOL if getattr(a, "zcam_pool", None) is None
                             else (None if a.zcam_pool == "none" else a.zcam_pool)),
                       focus_below=bool(getattr(a, "zcam_focus_below", False)) or Z.FOCUS_BELOW_FIT,
                       ratio_hold=getattr(a, "zcam_hold_ratio", None),
                       seq_gauge=getattr(a, "zcam_seq_gauge", None),
                       slope_floor_on=not bool(getattr(a, "zcam_no_slope_floor", False)),
                       rig_T_bin_deg=float(getattr(a, "zcam_rig_T_test", 0.0) or 0.0),
                       free_terms=tuple(getattr(a, "zcam_free", None) or ()))
    from rpp.calib import models_fingerprint
    from rpp.pipeline import run_done
    res["models_fingerprint"] = models_fingerprint()
    from . import joint as _J
    res["leave_out_patterns"] = {n: list(g_) for n, g_ in sorted(_J.ZCAM_EXCLUDE_IMAGES.items()) if n in blocks}   # 1.1.3
    res["block_runs"] = {n: run_done(w, "") for n, w in blocks.items()}
    # 0.93: the joint holds the Navcam: a block must have been aligned with the Navcam models in use (a block aligned
    # with an earlier Mastcam-Z model is fine - the joint refits the Mastcam-Z law from its bins)
    from rpp.calib import navcam_fingerprint
    res["navcam_fingerprint"] = navcam_fingerprint(None)
    res["block_navcam_fingerprints"] = {}
    for n, w in blocks.items():
        try:
            pjf = Path(w) / "colmap" / "project.json"
            if not pjf.is_file():                         # 0.94.1: a block given as its project folder (colmap_<variant>)
                pjf = Path(w) / "project.json"
            pj = json.loads(pjf.read_text(encoding="utf-8"))
            res["block_navcam_fingerprints"][n] = ((pj.get("settings") or {}).get("navcam_cameras") or {}).get("fingerprint")
        except (OSError, ValueError):
            res["block_navcam_fingerprints"][n] = None
    lim = {"min_blocks": a.min_blocks, "min_blocks_start": a.min_blocks} if getattr(a, "min_blocks", None) else None
    w = Z.write_zjoint(res, out, limits=lim)
    for c in w["check"]["checks"]:
        print(f"  {Z.check_label(c):4s} {c['check']}: {c['note']}")
    warned = sum(1 for c in w["check"]["checks"] if c["ok"] and c.get("warning"))
    print(f"=> {'every check passes' if w['check']['ok'] else 'a check failed'}"
          + (f" ({warned} warning{'s' if warned != 1 else ''})" if warned else "") + f"; {out / 'report.md'}")
    promote = a.promote_if_ok and not a.no_promote
    if getattr(a, "zcam_hold_ratio", None) is not None:        # 0.97.0: a test run
        (out / "ratio_hold_test.json").write_text(json.dumps(
            {"zoom": int(a.zoom), "ratio_hold": float(a.zcam_hold_ratio), "final_cost": res.get("final_cost"),
             "residuals": res.get("residuals"), "blocks": sorted(blocks)}, indent=1, default=float), encoding="utf-8")
        if promote:
            print("not promoted: --zcam-hold-ratio is a test run")
        promote = False
    if promote and getattr(a, "promote_new_only", False) and (M.zcam_files() or {}).get(int(a.zoom)):
        print(f"not promoted: a {a.zoom} mm model is in use (--promote-new-only)")
        promote = False
    failed = [c["check"] for c in w["check"]["checks"] if not c["ok"]]
    waive = [str(x) for x in (getattr(a, "promote_waive", None) or [])]
    waived = bool(failed) and all(f in waive for f in failed)
    if promote and (w["check"]["ok"] or waived):
        note = a.note or f"Mastcam-Z {a.zoom} mm joint of {len(blocks)} blocks"
        if waived:                                     # 0.95.5: a hand decision, recorded with the model
            rec = {"zoom": int(a.zoom), "waived": failed, "notes": {c["check"]: c["note"] for c in w["check"]["checks"]
                                                                     if not c["ok"]},
                   "reason": "--promote-waive: the only failed checks were waived (good enough for the freeze)"}
            (out / "promotion_waiver.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
            note += "; waived: " + "; ".join(failed)
            print(f"promoting with the waived check(s): {', '.join(failed)}")
        pr = M.promote([Path(w["model"])], note=note)
        print(f"promoted into {pr['folder']} ({pr['stamp']})")
    elif promote:
        print("not promoted: a check failed (the model in use stays)"
              + (f"; not waived: {', '.join(f for f in failed if f not in waive)}" if waive else ""))
    return 0


def _calib_lawcheck(a: argparse.Namespace) -> int:
    """``calib lawcheck`` (0.94.4; the 25 Oct study as a command): each Navcam law (``--law LABEL=DIR``, default the
    models in use) against the finished Navcam blocks - the law held, the units free, the pointing pass - into
    ``law_validation.json`` and ``report.md``; ``rpp_studies.calibration.plot_lawcheck`` draws the figures."""
    import datetime
    from . import lawcheck as L
    blocks = _navcam_blocks(a)
    if len(blocks) < (1 if getattr(a, "one_block_ok", False) else 2):
        print(f"ERROR: {len(blocks)} finished block(s); the law check needs several (--one-block-ok takes one)", file=sys.stderr)
        return 1
    laws: Dict[str, Optional[str]] = {}
    for item in a.law or ["in_use="]:
        label, _, folder = str(item).partition("=")
        if not label.strip():
            print(f"ERROR: --law {item!r}: LABEL=DIR", file=sys.stderr)
            return 2
        laws[label.strip()] = folder.strip() or None
    root = Path(a.root or rpp_env.get("RPP_SCAPES") or next(iter(blocks.values())).parent)
    out = Path(a.out) if a.out else root / "camera_analysis" / f"lawcheck_{datetime.date.today():%Y%m%d}"
    log.info("calib lawcheck: %d blocks, laws %s -> %s", len(blocks), ", ".join(laws), out)
    res = L.validate_laws(blocks, laws, points=a.points or 4000)
    L.write_validation(res, out)
    print(f"law check -> {out / 'report.md'}; figures: python -m rpp_studies.calibration.plot_lawcheck \"{out}\"")
    return 0


def _calib_hazcam(a: argparse.Namespace) -> int:
    """``calib hazcam``: the Hazcam law (:mod:`rpp_studies.calibration.hazfit`) from the finished blocks with Hazcams; the
    candidate files of the eyes and pairs that pass their checks, promoted with ``--promote-if-ok``."""
    import datetime
    from . import hazfit as H
    from rpp.calib import models as M
    from rpp.sfm.workdir import project_dir
    blocks = _navcam_blocks(a)
    if not blocks:
        print("no finished block: no Hazcam fit", file=sys.stderr)
        return 1
    blocks = {n: project_dir(w, a.variant or None) for n, w in blocks.items()}
    root = Path(a.root or rpp_env.get("RPP_SCAPES") or ".")
    out = Path(a.out) if a.out else root / "camera_analysis" / f"hazcam_fit_{datetime.date.today():%Y%m%d}"
    log.info("calib hazcam: %d blocks -> %s", len(blocks), out)
    lim = {"min_blocks": a.min_blocks} if getattr(a, "min_blocks", None) else None
    method = getattr(a, "hazcam_method", None) or "joint"
    res = None
    if method == "joint":                 # 0.94.4 (Christian 24 Oct): the law fitted on the observations of every block
        from . import hazjoint as HJ
        try:
            res = HJ.fit_hazcam_joint(blocks, slope_mode=getattr(a, "hazcam_slope", None) or HJ.SLOPE_MODE, limits=lim)
        except Exception as e:                       # noqa: BLE001 - the block fit stands in
            log.warning("hazcam joint failed (%s: %s); the block fit instead", type(e).__name__, e)
    if res is None:
        res = H.fit_hazcam(blocks, limits=lim)
    w = H.write_hazcam(res, out)
    for line in H.describe(res):
        print("  " + line)
    for c in w["check"]["checks"]:
        print(f"  {'ok  ' if c['ok'] else 'FAIL'} {c['check']}: {c['note']}")
    promote = a.promote_if_ok and not a.no_promote
    if getattr(a, "zcam_hold_ratio", None) is not None:        # 0.97.0: a test run
        (out / "ratio_hold_test.json").write_text(json.dumps(
            {"zoom": int(a.zoom), "ratio_hold": float(a.zcam_hold_ratio), "final_cost": res.get("final_cost"),
             "residuals": res.get("residuals"), "blocks": sorted(blocks)}, indent=1, default=float), encoding="utf-8")
        if promote:
            print("not promoted: --zcam-hold-ratio is a test run")
        promote = False
    if promote and getattr(a, "promote_new_only", False):        # 0.94.1: only models of which none is in use
        from rpp.paths import cmods_dir
        kept = [f for f in w["files"] if not (cmods_dir() / Path(f).name).is_file()]
        if len(kept) < len(w["files"]):
            print("in use, not replaced (--promote-new-only): " + ", ".join(Path(f).name for f in w["files"] if f not in kept))
        w["files"] = kept
    if promote and w["files"]:
        try:
            pr = M.promote([Path(f) for f in w["files"]], note=a.note or f"Hazcam fit of {len(res['blocks'])} blocks "
                           f"({', '.join(res['blocks'])})")
        except OSError as e:                          # 0.93.8: say so instead of a traceback; the candidate stays
            print(f"NOT promoted: {e} - promote later with: rpp cmods promote {w['candidate']}", file=sys.stderr)
            return 1
        print(f"promoted {', '.join(Path(f).name for f in w['files'])} into {pr['folder']} ({pr['stamp']})")
    elif promote:
        print("not promoted: no eye or pair passed its checks")
    print(f"=> {out / 'report.md'}")
    return 0


def _calib_nz(a: argparse.Namespace) -> int:
    """``calib nz``: the combined Navcam + Mastcam-Z joint (:mod:`rpp_studies.calibration.nzjoint`) over the finished Navcam +
    Mastcam-Z blocks - both laws free - and its comparison with the Navcam-only law.  Writes a report; promotes
    nothing.  Exit 0 whether or not they agree (the report says which)."""
    import datetime
    from . import nzjoint as NZ
    from . import ztied as Z
    blocks = _navcam_blocks(a)
    if len(blocks) < 2:
        print(f"ERROR: {len(blocks)} finished Mastcam-Z block(s); the joint needs several", file=sys.stderr)
        return 1
    root = Path(a.root or rpp_env.get("RPP_SCAPES") or next(iter(blocks.values())).parent)
    out = Path(a.out) if a.out else root / "camera_analysis" / f"nz{a.zoom}_joint_{datetime.date.today():%Y%m%d}"
    log.info("calib nz: %d blocks -> %s", len(blocks), out)
    extra = {}
    if getattr(a, "navcam_group", None):
        import copy as _copy
        b = _copy.copy(a)
        b.which, b.group, b.blocks = "navcam", a.navcam_group, None
        extra = _navcam_blocks(b)
    res = NZ.fit_nzjoint(blocks, zoom=a.zoom, nav_points=a.points or Z.NAV_POINTS_PER_BLOCK,
                         iterations=int(getattr(a, "iterations", None) or 100),
                         passes=int(getattr(a, "passes", None) or 2),
                         z_points=a.zpoints or Z.Z_POINTS_PER_BLOCK, navcam_blocks=extra,
                         hold_zcam=getattr(a, "hold_zcam", None))
    w = NZ.write_nzjoint(res, out)
    for line in NZ.describe(res):
        print("  " + line)
    print(f"=> {'agrees with' if w['agree'] else 'DIFFERS from'} the Navcam-only law; {out / 'report.md'} (nothing promoted)")
    return 0


def cmd_zcam_states(a: argparse.Namespace) -> int:
    """``zcam-states``: :mod:`rpp_studies.calibration.zcam_states` over the ``_zcam`` blocks under ``--root``."""
    import datetime
    from . import zcam_states as ZS
    from rpp.sfm.backlash import default_focus_below_path, default_found_path, load_focus_below, load_low_backlash
    if not a.root:
        print("zcam-states: --root (or RPP_SCAPES) is needed", file=sys.stderr)
        return 2
    root = Path(a.root)
    found = Path(a.found) if a.found else default_found_path(root)
    blocks = ZS.find_blocks(root, a.variant, a.sites)
    if not blocks:
        print(f"zcam-states: no _zcam block with zcam_focus_states.json under {root} (variant "
              f"{a.variant or '(default)'})", file=sys.stderr)
        return 1
    lists = load_low_backlash(None, found=found)
    focus_list = load_focus_below(found=default_focus_below_path(root))      # 0.94.4: the focus approach
    res = ZS.survey(blocks, a.variant, lists, z_min=a.z, focus_list=focus_list)
    out = Path(a.out) if a.out else root / "camera_analysis" / f"zcam_states_{datetime.date.today():%Y%m%d}"
    files = ZS.write_survey(res, out)
    p = res["proposal"]
    print(f"zcam-states: {len(blocks)} blocks, {len(res['images'])} images; {len(p['add'])} to add, "
          f"{len(p['remove'])} to take off, {len(p['review'])} to review -> {files['report']}")
    if a.apply:
        if not found:
            print("zcam-states --apply: no found list (give --found)", file=sys.stderr)
            return 2
        r = ZS.apply_proposal(p, found)
        print(f"found list {found}: {r['added']} added, {r['removed']} taken off (backup {r['backup']})")
    return 0


COMMANDS = {"calib": cmd_calib, "zcam-states": cmd_zcam_states}


def main(argv: Optional[List[str]] = None) -> int:
    from rpp.cli import setup_logging
    ap = argparse.ArgumentParser(prog="python -m rpp_studies.calibration", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default=None, help="also log to this file")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    add_parsers(sub)
    a = ap.parse_args(argv)
    if not a.cmd:
        ap.print_help()
        return 2
    setup_logging(a)
    return int(COMMANDS[a.cmd](a))


if __name__ == "__main__":
    sys.exit(main())
