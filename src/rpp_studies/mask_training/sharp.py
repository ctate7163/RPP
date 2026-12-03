"""
Mask run 4, "sharp" (1.1.1; Christian, 3 Dec 2026: "prepare a new mask training routine.  Focus on having a sharper
masking that will be more reliable in the rpv pipeline for determining precisely where rover shadows and hardware are.
If quadrates don't help initially, maybe they will after if turned on later in the training process").

What run 3 measured (D:\\masks\\experiments\\mask_v6_run3, the frozen 479 held-out frames, paired per frame):
  - the Sun's direction as an input (run_sun against run_e1): fewer false calls (-0.015 pp; at phase under 30 deg,
    where the rover's shadow can be in view, -0.15 pp) and a slightly lower boundary error (-0.002 pp); misses up
    +0.005 pp.  It stays on.
  - quadrants at inference only, on models trained on whole frames: worse on every frame the rule splits - at 2000 px
    (140 frames) boundary +0.023 / +0.030 pp, interior +0.085 / +0.068 pp, false calls +0.085 / +0.119 pp (run_e1 /
    v5.2).  The network meets its objects at a scale it never trained on (the FixRes effect), with a quarter of the
    context.
So quadrants are tried here the way that effect calls for: the semantics learned on whole frames first (the deck, the
mast, a shadow that leaves the wheels - context a quadrant cuts), then a short fine-tune with quadrants switched on at
a lower rate, which teaches the network the larger scale while it keeps what it learned; inference then uses the
quadrants the card records.

Arms (one change each; every run on run 3's regenerated images, exclusion list, frozen test list and batch):
  A0   run 3's run_sun: from v5.2, 1 px border band, the Sun as an input, 3 epochs (the reference; trained here only
       when run 3 does not have it)
  A1   A0's recipe + the Lovasz hinge (weight LOVASZ_W): the IoU surrogate pulls on the border pixels the BCE spreads
  B0   A0's checkpoint, then QUAD_EPOCHS epochs with quadrants over QUAD_LIMIT px at QUAD_LR (late quadrants)
  B1   A1's checkpoint, then the same late quadrants: the sharp candidate
sharp_summary.md: each arm against A0 (and B1 against A1) on the shared held-out frames - boundary, interior, missed
and false error - for all frames, the frames the quadrant rule splits and those it leaves, and by phase (under 30 deg:
the rover's shadow can be in view).  Promotion stays Christian's.

    python -m rpp_studies.mask_training.sharp --out D:\\masks\\experiments\\mask_v7_sharp --from-run D:\\masks\\experiments\\mask_v6_run3
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from rpp import env as rpp_env

BASE_CKPT = "convnext_tiny_s4_seg_20261118_v5p2_2.pt"
EDGE_PX = 1                     # run 1: 1 px is the best border band
EPOCHS = 3                      # A arms: as run 3's fine-tunes
LR = 1e-5                       # ... at its rate
LOVASZ_W = 0.5                  # A1: the Lovasz hinge weight
QUAD_LIMIT = 2000               # B arms: quadrants for frames longer than this (the 2560 px Navcam / Hazcam products too)
QUAD_EPOCHS = 1                 # ... for this many epochs at the end
QUAD_LR = 5e-6                  # ... at half the rate
PHASE_SHADOW_DEG = 30.0         # the phase under which the rover's shadow can be in view
ARMS = ("A0", "A1", "B0", "B1")
STAGES = ("link_run", "A0", "A1", "B0", "B1", "sharp_summary")
TRANSFER = Path(r"D:\rover_blocks\_transfer")
MIN_FREE_GB = 40.0


def arm_plan(name: str, done: Dict[str, str]) -> Dict[str, Any]:
    """The training run of arm ``name``: {"tag", "init", "lr", "epochs", "lovasz", "quad"}; ``done`` maps finished arms
    to their checkpoints (a B arm starts from its A arm's)."""
    if name == "A0":
        return {"tag": "v7a0", "init": None, "lr": LR, "epochs": EPOCHS, "lovasz": 0.0, "quad": 0}
    if name == "A1":
        return {"tag": "v7a1", "init": None, "lr": LR, "epochs": EPOCHS, "lovasz": LOVASZ_W, "quad": 0}
    if name in ("B0", "B1"):
        parent = "A0" if name == "B0" else "A1"
        if parent not in done:
            raise RuntimeError(f"{name} starts from {parent}, which is not done")
        return {"tag": f"v7{name.lower()}", "init": done[parent], "lr": QUAD_LR, "epochs": QUAD_EPOCHS,
                "lovasz": 0.0 if name == "B0" else LOVASZ_W, "quad": QUAD_LIMIT}
    raise ValueError(name)


def train_command(plan: Dict[str, Any], data: Path, checkpoints: Path, geometry: Optional[Path], test_list: Optional[str],
                  exclude: Optional[Path], batch_size: Optional[int] = None, accum_steps: Optional[int] = None,
                  loader_workers: Optional[int] = 6) -> List[str]:
    """The train_mask command of one arm (the photometric augmentation and gray share of run 3's runs)."""
    cmd = [sys.executable, "-m", "rpp_studies.mask_training.train_mask", "--data", str(data),
           "--init-from", str(plan["init"] or (checkpoints / BASE_CKPT)), "--lr", str(plan["lr"]),
           "--epochs", str(plan["epochs"]), "--edge-ignore-px", str(EDGE_PX), "--tag", plan["tag"],
           "--photometric", "--photometric-strength", "mild", "--photometric-prob", "0.5", "--gray-prob", "0.1",
           "--quad-split-above", str(plan["quad"]), "--phase-corrected-input"]
    if plan["lovasz"]:
        cmd += ["--lovasz", str(plan["lovasz"])]
    if geometry is not None:
        cmd += ["--sun-geometry", str(geometry)]
    if loader_workers is not None:
        cmd += ["--loader-workers", str(loader_workers)]
    if batch_size:
        cmd += ["--batch-size", str(batch_size)]
    if accum_steps and accum_steps > 1:
        cmd += ["--accum-steps", str(accum_steps)]
    if test_list:
        cmd += ["--test-list", str(test_list)]
    if exclude is not None:
        cmd += ["--exclude-list", str(exclude)]
    return cmd


def audit_of(checkpoint: Path) -> Path:
    """The per-frame audit train_mask writes beside a checkpoint."""
    ck = Path(checkpoint)
    return ck.parent / f"{ck.stem}_debug" / "frame_audit.csv"


def read_phase(geometry_csv: Path) -> Dict[str, float]:
    phase: Dict[str, float] = {}
    if not Path(geometry_csv).is_file():
        return phase
    with open(geometry_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                phase[Path(r["name"]).stem] = float(r["phase_deg"])
            except (KeyError, TypeError, ValueError):
                continue
    return phase


def compare(arm_csv: Path, ref_csv: Path, phase: Dict[str, float], limit: int = QUAD_LIMIT) -> Dict[str, Any]:
    """An arm's audit against a reference's, paired per held-out frame: the quadrant groups (split / not split at
    ``limit``) and the phase groups (rpp_studies.mask_training.quad_tests)."""
    from .quad_tests import arm_rows, compare_arms, compare_groups
    a, r = arm_rows(arm_csv), arm_rows(ref_csv)
    out = compare_arms(a, r, limit)
    out["phase"] = compare_groups(a, r, phase).get("groups", {})
    return out


def summary_lines(res: Dict[str, Dict[str, Any]]) -> List[str]:
    L = ["# Mask run 4 (sharp): late quadrants and the Lovasz hinge", "",
         "Each arm against its reference on their shared held-out frames (v5.2's frozen list).  Error in % of the "
         "frame; paired differences in percentage points with a 95 % interval (negative: the arm is better).  "
         f"Split: frames the quadrant rule cuts at {QUAD_LIMIT} px.  Promotion is Christian's.", ""]
    for lab, cmp_ in res.items():
        L += [f"## {lab}", "", "| frames | n | metric | reference -> arm | paired diff (pp), 95 % interval | better / worse |",
              "|---|---|---|---|---|---|"]
        groups = dict(cmp_.get("groups") or {})
        groups.update({f"phase {k}": v for k, v in (cmp_.get("phase") or {}).items()})
        for g, rec in groups.items():
            for m in ("boundary", "interior", "missed", "false"):
                b = rec.get(m) if isinstance(rec, dict) else None
                if not b or "paired" not in b or "mean" not in b["paired"]:
                    continue
                pr = b["paired"]
                L.append(f"| {g} | {rec.get('frames', pr.get('frames'))} | {m} | {b['reference']:.3f} -> {b['arm']:.3f} | "
                         f"{pr['mean']:+.4f} [{pr['ci'][0]:+.4f}, {pr['ci'][1]:+.4f}] | {pr['better']} / {pr['worse']} |")
        L.append("")
    L += ["Reading it: a sharper mask is a lower boundary error at an equal or lower interior error; for the RPV",
          "pipeline the rows that matter most are the split frames (the full-resolution Navcam and Hazcam products the",
          "stations use) and phase under 30 deg (the rover's own shadow in view: false and missed there)."]
    return L


class Sharp:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.src = Path(a.from_run) if a.from_run else None
        self.checkpoints = Path(a.checkpoints)
        self.data = Path(a.data) if a.data else (self.src / "dataset" if self.src else None)

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(self.out / "experiment_log.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def done(self, stage: str) -> Optional[Dict[str, Any]]:
        f = self.out / f"{stage}.done.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None

    def mark(self, stage: str, **rec) -> None:
        (self.out / f"{stage}.done.json").write_text(json.dumps(dict(rec, at=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=1),
                                                     encoding="utf-8")

    def free_gb(self) -> float:
        try:
            return shutil.disk_usage(self.out).free / 1e9
        except OSError:
            return float("inf")

    def checkpoints_done(self) -> Dict[str, str]:
        return {k: d["checkpoint"] for k in ARMS if (d := self.done(k)) and d.get("checkpoint")}

    # ---- the stages
    def link_run(self) -> None:
        """Run 3's geometry, exclusion list and (when it has it) run_sun as A0: the same data and reference."""
        if self.src is None or not self.src.is_dir():
            raise RuntimeError("--from-run: run 3's folder (its regenerated images, geometry and exclusion list)")
        got = {}
        for name in ("geometry.csv", "base_audit.csv"):
            if (self.src / name).is_file():
                shutil.copy2(self.src / name, self.out / name)
                got[name] = True
        q = self.src / "quality"
        if q.is_dir():
            (self.out / "quality").mkdir(exist_ok=True)
            for name in ("exclude.txt", "exclude_runs.txt", "label_quality.csv"):
                if (q / name).is_file():
                    shutil.copy2(q / name, self.out / "quality" / name)
                    got[f"quality/{name}"] = True
        sun = self.src / "run_sun.done.json"
        if sun.is_file():
            ck = json.loads(sun.read_text(encoding="utf-8")).get("checkpoint")
            if ck and Path(ck).is_file() and audit_of(Path(ck)).is_file():
                self.mark("A0", checkpoint=ck, from_run=str(sun), note="run 3's run_sun (the Sun input, 1 px, 3 epochs from v5.2)")
                got["A0 = run 3's run_sun"] = ck
        self.mark("link_run", source=str(self.src), copied=got)
        self.log(f"link_run: {got}")

    def train(self, name: str) -> None:
        if self.free_gb() < MIN_FREE_GB:
            raise RuntimeError(f"{self.free_gb():.0f} GB free (a run needs {MIN_FREE_GB:.0f})")
        plan = arm_plan(name, self.checkpoints_done())
        geom = self.out / "geometry.csv"
        if not geom.is_file():
            raise RuntimeError("geometry.csv is not there (link_run copies run 3's)")
        excl = self.out / "quality" / ("exclude_runs.txt" if (self.out / "quality" / "exclude_runs.txt").is_file() else "exclude.txt")
        test_list = self.a.test_list if self.a.test_list and Path(self.a.test_list).is_file() else None
        cmd = train_command(plan, self.data, self.checkpoints, geom, test_list, excl if excl.is_file() else None,
                            self.a.batch_size, self.a.accum_steps, self.a.loader_workers)
        self.log(f"{name}: " + " ".join(cmd))
        t0 = time.time()
        with open(self.out / f"{name}_log.txt", "a", encoding="utf-8") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(Path(__file__).resolve().parents[3])).returncode
        cks = sorted(glob.glob(str(self.checkpoints / f"*_{plan['tag']}*.pt")), key=os.path.getmtime)
        if rc != 0 or not cks:
            raise RuntimeError(f"{name}: training exit {rc} ({self.out / (name + '_log.txt')})")
        self.mark(name, checkpoint=cks[-1], hours=round((time.time() - t0) / 3600, 2), **{k: v for k, v in plan.items() if k != "init"},
                  init=str(plan["init"] or self.checkpoints / BASE_CKPT))
        self.log(f"{name}: {cks[-1]} in {(time.time() - t0) / 3600:.1f} h")

    def sharp_summary(self) -> None:
        ck = self.checkpoints_done()
        phase = read_phase(self.out / "geometry.csv")
        pairs = [("A1 (Lovasz) against A0", "A1", "A0"), ("B0 (late quadrants) against A0", "B0", "A0"),
                 ("B1 (Lovasz + late quadrants) against A0", "B1", "A0"), ("B1 against A1 (what the late quadrants add)", "B1", "A1")]
        res = {}
        for lab, arm, ref in pairs:
            if arm in ck and ref in ck and audit_of(Path(ck[arm])).is_file() and audit_of(Path(ck[ref])).is_file():
                res[lab] = compare(audit_of(Path(ck[arm])), audit_of(Path(ck[ref])), phase)
        if (self.out / "base_audit.csv").is_file() and "B1" in ck and audit_of(Path(ck["B1"])).is_file():
            res["B1 against v5.2 (in use)"] = compare(audit_of(Path(ck["B1"])), self.out / "base_audit.csv", phase)
        (self.out / "sharp_summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        (self.out / "sharp_summary.md").write_text("\n".join(summary_lines(res)) + "\n", encoding="utf-8")
        self.mark("sharp_summary", comparisons=list(res))
        self.log(f"sharp summary: {len(res)} comparisons - sharp_summary.md")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rpp_studies.mask_training.sharp", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--from-run", default=None, help="run 3's folder: its regenerated images (dataset), geometry, exclusion list, run_sun")
    ap.add_argument("--data", default=None, help="the training set (default: <from-run>/dataset)")
    ap.add_argument("--checkpoints", default=rpp_env.get("RPP_CHECKPOINTS") or r"D:\code\RPP\checkpoints")
    ap.add_argument("--test-list", default=r"D:\masks\frozen_test_list.txt")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--accum-steps", type=int, default=2, help="4 x 2 = the update of 8 in half the GPU memory (run 3)")
    ap.add_argument("--loader-workers", type=int, default=6)
    ap.add_argument("--only", nargs="*", default=None, help=f"stages to do ({' '.join(STAGES)})")
    a = ap.parse_args(argv)
    x = Sharp(a)
    x.log(f"mask run 4 (sharp): {x.out}, data {x.data}, from {x.src}; {x.free_gb():.0f} GB free")
    nb0 = rpp_env.get("RPP_EXP_BUNDLE")
    for s in STAGES:
        if a.only and s not in a.only:
            continue
        if x.done(s):
            continue
        if nb0 and rpp_env.get("RPP_EXP_AUTORESTART") == "1":
            newest = sorted(TRANSFER.glob("ods_rpp_v1p10*.bundle"), key=os.path.getmtime)
            if newest and newest[-1].name != Path(nb0).name:
                x.log(f"newer code {newest[-1].name} - restarting on it before {s}")
                return 75
        x.log(f"stage {s}")
        try:
            if s in ARMS:
                x.train(s)
            else:
                getattr(x, s)()
        except Exception as e:                                   # noqa: BLE001
            x.log(f"stage {s} failed: {type(e).__name__}: {e} - run it again to go on where it was")
            return 1
    x.log("mask run 4: all stages done - sharp_summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
