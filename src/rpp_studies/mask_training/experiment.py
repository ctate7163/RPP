"""The mask v6 experiment, run 1 (1.1.0, 1 Dec 2026): restartable stages, each skipped when its result is there.

Christian, 1 Dec: "I do want sharper masks" (15:58); "score the images and leave out the 10% most problematic ones for
stair steps and other known issues as opposed to them just being hard images" (16:03); "test and try the 2-5 px ignore
and see if it helps ... The goal is sharper borders and more reliable rover shadow detection" (16:08); the phase angle
at the boresight as a prior, and the opposition surge measured (16:01); "keep an eye on remaining storage on the D
drive" (16:09).

Stages (``OUT`` = D:\\masks\\experiments\\mask_v6_run1):
  quality     label_quality.score_set on the training set -> quality\\exclude.txt (the worst 10 % by label defect)
  geometry    the Sun at the boresight of every training frame from its PDS label -> geometry.csv (the prior's input,
              and the shadow analysis by phase and incidence); frames without a label on disk are skipped
  opposition  photometry.boresight.opposition over the aligned blocks -> opposition\\ (the opposition surge, shadows)
  run_eN      a fine-tune from the model in use (v5.2) on the cleaned set with an N px band at label edges left out of
              the loss, everything else as v5.2 (its card): N = 2 (v5.2's own band: the cleaned-data baseline), 3, 5,
              then 1 - one change between runs, the same frozen test list
  summary     summary.md / .json: each run's held-out IoU, its boundary error (wrong pixels near label edges) and its
              interior error, against v5.2 on the same frames

Every stage writes ``<stage>.done.json`` with its version; a stage of an older version is done again.  D: free space
is written every 10 minutes to ``disk.txt`` here and to D:\\rover_blocks\\_transfer\\disk_D.txt; a training run does
not start with less than MIN_FREE_GB free.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import glob
import json
import os

from rpp import env as rpp_env
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence

STAGE_VERSIONS = {"quality": 1, "geometry": 4, "fetch_missing": 1, "opposition": 2, "base_audit": 2, "run": 1, "summary": 2,
                  "quad_infer": 1, "quad_summary": 1, "rescore": 1, "decoder_summary": 1, "sun_summary": 1, "regen_images": 2, "v6p1_summary": 1}
EDGE_SWEEP = (2, 3, 5, 1)


def link_folder(src: Path, dst: Path) -> None:
    """``dst`` as a link to the folder ``src`` (a junction on Windows - no rights needed -, a symlink elsewhere)."""
    if dst.exists():
        return
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(src), str(dst))
    else:
        os.symlink(str(src), str(dst), target_is_directory=True)


def regen_one(job) -> str:
    """One training image made again (see Exp.regen_images): "made", or "kept: why" with the old image copied."""
    pds, name, old, mask, new = job
    import cv2
    why = "no product"
    try:
        f = product_file(Path(pds), Path(name).stem)
        if f is not None:
            from rpp.image import RPPImage
            im = RPPImage(f, {"masking": {"infer_mask": False}})
            m = cv2.imread(mask, cv2.IMREAD_UNCHANGED)
            if m is not None and im.image_int8.shape[:2] == m.shape[:2]:
                if cv2.imwrite(new, im.image_int8[..., ::-1]):
                    return "made"
                why = "not written"
            else:
                why = f"size {im.image_int8.shape[1]}x{im.image_int8.shape[0]} is not the mask's"
    except Exception as e:                                       # noqa: BLE001 - MSL, WATSON, odd labels
        why = f"error {type(e).__name__}: {e}"
    shutil.copyfile(old, new)
    return f"kept: {why}"


def product_file(pds: Path, stem: str) -> Optional[Path]:
    """The RAD product of a training frame on this machine, or None.  Mastcam-Z is kept by sol here
    (<pds>/zcam/<sol5>/), which rpp.pds.local_folder does not know: version 1 of the geometry stage looked in
    <pds>/zcam alone and found 321 of 3,021 Mastcam-Z frames (2 Dec 2026)."""
    for d in product_folders(pds, stem):
        f = d / (stem + ".IMG")
        if f.is_file():
            return f
        # another version of the same product (the last two digits: the archive replaced ...J01 with ...J02)
        other = sorted(d.glob(stem[:-2] + "[0-9][0-9].IMG")) if d.is_dir() and len(stem) > 2 and stem[-2:].isdigit() else []
        if other:
            return other[-1]
    return None


M2020_NAME = re.compile(r"^[A-Z][A-Z0-9]{2}_(\d{4})_\d{10}_\d{3}[A-Z]{3}_")


def product_folders(pds: Path, stem: str) -> List[Path]:
    """Where a Mars 2020 product of this name can be on this machine; [] for a name of another mission (MSL).
    WATSON (family S, 1.1.0) is in the engineering cameras' layout under ``shrlc``."""
    m = M2020_NAME.match(stem)
    if not m:
        return []
    sol = int(m.group(1))
    if stem[:1].upper() == "S":
        return [Path(pds) / "datadrive" / f"{sol:05d}" / "ids" / "rdr" / "shrlc"]
    from rpp.pds import camera_of, local_folder
    try:
        d = local_folder(pds, camera_of(stem + ".IMG"), sol)
    except ValueError:
        return []
    return [d, d / f"{sol:05d}"] if stem[:1].upper() == "Z" else [d]


def fetch_missing(pds: Path, stems: Sequence[str], log=print) -> Dict[str, Any]:
    """The products of ``stems`` that are not on this machine, from the PDS Imaging Node into the folder this machine
    keeps them in (Mastcam-Z by sol when ``<pds>/zcam`` has sol folders).  WATSON and other missions are not fetched."""
    from rpp import pds as P
    rep: Dict[str, Any] = {"asked": 0, "downloaded": 0, "bytes": 0, "failed": [], "not_fetched": []}
    for stem in stems:
        if product_file(pds, stem) is not None:
            continue
        folders = product_folders(pds, stem)
        if not folders or stem[:1].upper() == "S":
            rep["not_fetched"].append(stem)
            continue
        rep["asked"] += 1
        cam, sol = P.camera_of(stem + ".IMG"), P.sol_of(stem + ".IMG")
        by_sol = cam == "zcam" and any(q.is_dir() for q in (Path(pds) / "zcam").glob("[0-9][0-9][0-9][0-9][0-9]"))
        dst_dir = folders[-1] if by_sol else folders[0]
        dst_dir.mkdir(parents=True, exist_ok=True)
        try:
            rep["bytes"] += P._download(P.folder_url(cam, sol) + stem + ".IMG", dst_dir / (stem + ".IMG"), P._get)
            rep["downloaded"] += 1
        except Exception as e:                                   # noqa: BLE001
            rep["failed"].append((stem, f"{type(e).__name__}: {e}"))
        if rep["asked"] % 25 == 0:
            log(f"fetch_missing: {rep['asked']} asked, {rep['downloaded']} downloaded, {len(rep['failed'])} failed")
    return rep
# 1.1.0, run 2 (Christian, 2 Dec 2026: "Prepare a new set of tests that measures how much Quadrant masking helps").
# Frames with a long side over the limit are run as four overlapping quadrants: a 5120 px Navcam / Hazcam frame then
# reaches the network at 0.64x instead of 0.32x.  Limit 2000 splits the half-resolution (2560 px) frames too;
# Mastcam-Z (1648 px) is never split and is the control.  Four arms against "edge ignore 1 px, no quadrants" (run_e1):
#   quad_infer_e1   run_e1's model, quadrants at inference only (no training)        - what resolution alone gives
#   quad_infer_base v5.2 (in use), quadrants at inference only                        - what the pipeline gets for free
#   run_q4000       trained with quadrants (limit 4000), 1 px border band             - what learning at that scale adds
#   run_q2000       trained with quadrants (limit 2000)                               - the half-resolution frames too
QUAD_LIMITS = (4000, 2000)
QUAD_EDGE_PX = 1
QUAD_REFERENCE = "run_e1"
BASE_CKPT = "convnext_tiny_s4_seg_20261118_v5p2_2.pt"
EPOCHS = 3
# 1.1.0, run 3 (Christian, 2 Dec 2026 13:35: "I confirm that the (sols 93 and 99 labels are correct and should stay"):
# labels checked by eye - never in an exclusion list, whatever their defect score
CONFIRMED_LABELS = ("ZL0_0093_0675176571_519RAD_N0040136ZCAM00034_0630LUA03",
                    "ZL0_0099_0675742326_223RAD_N0040218ZCAM08060_079085A04")
# mask v6.1 (Christian, 2 Dec 2026: "It may be time to train mask_v6.1 with the new methods and cleaner data", "I'd
# rather start fresh"): from the ImageNet backbone, not from v5.2, on run 3's set (today's images, cleaned labels), 1 px
# border band, the Sun's direction as an input.  The recipe's 5e-5 at 4 frames a step, scaled by sqrt(2) for 8; more
# epochs than a fine-tune (3) since nothing is inherited
V61_LR = 7e-5
V61_EPOCHS = 16
MIN_FREE_GB = 40.0
DISK_EVERY_S = 600
TRANSFER = Path(r"D:\rover_blocks\_transfer")


class Exp:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.data = Path(a.data)
        self.labels = Path(a.data)                               # where the masks are edited (and the first images)
        if getattr(a, "regen_images", False):                    # the runs read the set made by regen_images
            self.data = self.out / "dataset"

    # ---- the training images made again by the pipeline of today (Christian, 2 Dec 2026, 13:14)
    def regen_images(self) -> None:
        """<out>/dataset/images: every training frame from its RAD product through rpp.image as it is now (the Sun's
        distance in the zenith scale since 1.0.1, the phase correction since 1.1.0), 8-bit, the size of its mask;
        <out>/dataset/masks: a link to the labels' folder, so an edited mask is seen at once.  A frame without a
        product on this machine (MSL, WATSON), or whose new image is not the size of its mask, keeps its old image."""
        import concurrent.futures as cf
        src_im, dst = self.labels / "images", self.out / "dataset"
        (dst / "images").mkdir(parents=True, exist_ok=True)
        link_folder(self.labels / "masks", dst / "masks")
        names = sorted(p.name for p in (self.labels / "masks").glob("*.png") if (src_im / p.name).is_file())
        jobs = [(str(Path(self.a.pds)), n, str(src_im / n), str(self.labels / "masks" / n), str(dst / "images" / n)) for n in names]
        count: Dict[str, int] = {}
        reasons: Dict[str, int] = {}
        with cf.ProcessPoolExecutor(max_workers=max(1, int(self.a.workers))) as ex:
            for i, how in enumerate(ex.map(regen_one, jobs, chunksize=8), 1):
                count[how.split(":")[0]] = count.get(how.split(":")[0], 0) + 1
                if how.startswith("kept"):                       # run 3: why frames keep their old image
                    why = re.sub(r"\d+x\d+", "WxH", how.split(":", 1)[1].strip())[:60]
                    reasons[why] = reasons.get(why, 0) + 1
                if how.startswith("kept: error") and count.get("kept", 0) <= 10:
                    self.log(f"regen_images: {jobs[i - 1][1]} {how}")
                if i % 500 == 0:
                    self.log(f"regen_images: {i} / {len(jobs)} {count}")
        self.mark("regen_images", frames=len(jobs), kept_why=reasons, **count)
        self.log(f"regen_images: {len(jobs)} frames - {count} (made: from the RAD product; kept: the old image)")
        for why, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
            self.log(f"regen_images:   kept {n}: {why}")

    def log(self, msg: str) -> None:
        line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        print(line, flush=True)
        with open(self.out / "experiment_log.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def done(self, stage: str, kind: Optional[str] = None) -> bool:
        f = self.out / f"{stage}.done.json"
        if not f.is_file() or stage in (self.a.redo or []):
            return False
        try:
            return json.loads(f.read_text(encoding="utf-8")).get("version") == STAGE_VERSIONS[kind or stage]
        except Exception:                                        # noqa: BLE001
            return False

    def mark(self, stage: str, kind: Optional[str] = None, **rec) -> None:
        (self.out / f"{stage}.done.json").write_text(json.dumps({"version": STAGE_VERSIONS[kind or stage],
                                                                 "at": datetime.datetime.now().isoformat(timespec="seconds"),
                                                                 **rec}, indent=1, default=str), encoding="utf-8")

    # ---- D: space
    def free_gb(self) -> float:
        try:
            return shutil.disk_usage(self.out.anchor or str(self.out)).free / 1e9
        except Exception:                                        # noqa: BLE001
            return float("nan")

    def disk_watch(self) -> None:
        def loop():
            while True:
                gb = self.free_gb()
                line = f"{datetime.datetime.now():%Y-%m-%d %H:%M} {self.out.anchor} free {gb:.1f} GB"
                try:
                    with open(self.out / "disk.txt", "a", encoding="utf-8") as f:
                        f.write(line + "\n")
                    if TRANSFER.is_dir():
                        (TRANSFER / "disk_D.txt").write_text(line + "\n", encoding="utf-8")
                except Exception:                                # noqa: BLE001
                    pass
                time.sleep(DISK_EVERY_S)
        threading.Thread(target=loop, daemon=True).start()

    # ---- stages
    def quality(self) -> None:
        from .label_quality import score_set
        s = score_set(self.data, self.out / "quality", share=self.a.exclude_share, workers=self.a.workers, log=self.log)
        self.mark("quality", **s)

    def fetch_missing(self) -> None:
        """Christian, 2 Dec 2026: "let's download the 180 [without a label on disk] and check the 288 unreadable"."""
        names = sorted(p.stem for p in (self.labels / "masks").glob("*.png"))
        rep = fetch_missing(Path(self.a.pds), names, log=self.log)
        (self.out / "fetch_missing.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        fam: Dict[str, int] = {}
        for n in rep["not_fetched"]:
            k = "WATSON (not on disk)" if n[:1].upper() == "S" else "another mission (" + n[:3] + ")"
            fam[k] = fam.get(k, 0) + 1
        self.mark("fetch_missing", asked=rep["asked"], downloaded=rep["downloaded"], failed=len(rep["failed"]), not_fetched=fam)
        self.log(f"fetch_missing: {rep['asked']} products asked of the PDS, {rep['downloaded']} downloaded "
                 f"({rep['bytes'] / 1e9:.2f} GB), {len(rep['failed'])} failed; not fetched: {fam} (fetch_missing.json)")

    def geometry(self) -> None:
        from rpp_studies.photometry.boresight import frame_geometry
        pds = Path(self.a.pds)
        rows: List[Dict[str, Any]] = []
        names = sorted(p.stem for p in (self.data / "masks").glob("*.png"))
        miss = 0
        for i, stem in enumerate(names, 1):
            r: Dict[str, Any] = {"name": stem}
            try:
                f = product_file(pds, stem)
                if f is None and not product_folders(pds, stem):
                    r["error"] = "another mission: no Mars 2020 product of this name"
                    rows.append(r)
                    continue
                if f is None:
                    miss += 1
                    continue
                g = frame_geometry(f)
                r.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in g.items()
                          if k not in ("boresight_enu", "sun_enu", "sun_cam")})
                r.update({f"sun_cam_{c}": round(v, 5) for c, v in zip("xyz", g["sun_cam"])})
                rows.append(r)
            except Exception as e:                               # noqa: BLE001 - MSL, WATSON, odd labels
                r["error"] = f"{type(e).__name__}: {e}"
                rows.append(r)
            if i % 500 == 0:
                self.log(f"geometry: {i} / {len(names)}")
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "name", k))
        with open(self.out / "geometry.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)
        ok = [r for r in rows if "phase_deg" in r]
        low = sum(1 for r in ok if r["phase_deg"] < 15)
        self.log(f"geometry: {len(ok)} frames with the Sun at the boresight, {miss} without a label on disk, "
                 f"{sum(1 for r in rows if 'error' in r)} unreadable; {low} below 15 deg phase")
        errs: Dict[str, int] = {}
        for r in rows:
            if "error" in r:
                k = re.sub(r"[A-Za-z]:\\\S+|/\S+|\d+", "#", str(r["error"]))[:70]
                errs[k] = errs.get(k, 0) + 1
        for k, n in sorted(errs.items(), key=lambda kv: -kv[1])[:8]:
            self.log(f"geometry:   unreadable {n}: {k}")
        self.mark("geometry", frames=len(ok), no_label=miss, below_15deg=low, unreadable_why=errs)

    def opposition(self) -> None:
        from rpp_studies.photometry.boresight import opposition
        s = opposition(Path(self.a.blocks_root), self.out / "opposition", self.a.per_block, log=self.log)
        self.mark("opposition", **s)

    def base_card(self) -> Dict[str, Any]:
        f = Path(self.a.checkpoints) / BASE_CKPT
        return json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))

    def exclude_file(self) -> Optional[Path]:
        """The label-quality exclusion list without the confirmed labels (CONFIRMED_LABELS), for the runs."""
        excl = self.out / "quality" / "exclude.txt"
        if not excl.is_file():
            return None
        lines = excl.read_text(encoding="utf-8").splitlines()
        keep = [ln for ln in lines if not any(c in ln for c in CONFIRMED_LABELS)]
        if len(keep) == len(lines):
            return excl
        out = self.out / "quality" / "exclude_runs.txt"
        out.write_text("\n".join(keep) + "\n", encoding="utf-8")
        self.log(f"exclusion list: {len(lines) - len(keep)} confirmed label(s) kept in training ({out.name})")
        return out

    def run(self, n: int, quad: Optional[int] = None, stride2: bool = False, sun: bool = False, fresh: bool = False) -> None:
        """One training run from v5.2: ``run_e<n>`` (border band n px, v5.2's quadrant rule: off) or, with ``quad``,
        ``run_q<quad>`` (border band QUAD_EDGE_PX, quadrants above ``quad`` px in training and inference)."""
        stage = "run_v6p1" if fresh else "run_sun" if sun else "run_s2" if stride2 else f"run_e{n}" if quad is None else f"run_q{quad}"
        tag = "v6p1" if fresh else "v6sun" if sun else "v6s2" if stride2 else f"v6e{n}" if quad is None else f"v6q{quad}"
        if self.free_gb() < MIN_FREE_GB:
            raise RuntimeError(f"D: has {self.free_gb():.0f} GB free (a run needs {MIN_FREE_GB:.0f}): free space first")
        tr = (self.base_card().get("training") or {})
        test_list = (tr.get("test_list") or {}).get("path")
        excl = self.exclude_file()
        start = [] if fresh else ["--init-from", str(Path(self.a.checkpoints) / BASE_CKPT)]   # fresh: the ImageNet backbone
        lr = getattr(self.a, "v61_lr", V61_LR) if fresh else (tr.get("lr") or 1e-5)
        epochs = getattr(self.a, "v61_epochs", V61_EPOCHS) if fresh else self.a.epochs
        cmd = [sys.executable, "-m", "rpp_studies.mask_training.train_mask", "--data", str(self.data)] + start + [
               "--lr", str(lr), "--epochs", str(epochs), "--edge-ignore-px", str(n), "--tag", tag,
               "--photometric", "--photometric-strength", str(tr.get("photometric_strength") or "mild"),
               "--photometric-prob", str(tr.get("photometric_prob") or 0.5),
               "--gray-prob", str(tr.get("gray_prob") if tr.get("gray_prob") is not None else 0.1)]
        cmd += ["--quad-split-above", str((tr.get("quad_split_above") or 0) if quad is None else quad)]   # v5.2 had it off (None): 0, not the 4000 default
        if getattr(self.a, "regen_images", False):
            cmd += ["--phase-corrected-input"]
        if getattr(self.a, "loader_workers", None) is not None:
            cmd += ["--loader-workers", str(self.a.loader_workers)]
        if getattr(self.a, "batch_size", None):
            cmd += ["--batch-size", str(self.a.batch_size)]
        if (getattr(self.a, "accum_steps", None) or 1) > 1:
            cmd += ["--accum-steps", str(self.a.accum_steps)]
        if stride2:
            cmd += ["--stride2"]
        if sun:
            if not (self.out / "geometry.csv").is_file():
                raise RuntimeError("geometry.csv is not there (the geometry stage makes it)")
            cmd += ["--sun-geometry", str(self.out / "geometry.csv")]
        if test_list and Path(test_list).is_file():
            cmd += ["--test-list", test_list]
        else:
            self.log(f"{stage}: v5.2's test list {test_list} not found - a seeded split instead (seed 42)")
        if excl is not None:
            cmd += ["--exclude-list", str(excl)]
        self.log(f"{stage}: " + " ".join(cmd))
        t0 = time.time()
        with open(self.out / f"{stage}_log.txt", "a", encoding="utf-8") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(Path(__file__).resolve().parents[3])).returncode
        cks = sorted(glob.glob(str(Path(self.a.checkpoints) / f"*_{tag}*.pt")), key=os.path.getmtime)
        if rc != 0 or not cks:
            raise RuntimeError(f"{stage}: training exit {rc} ({self.out / (stage + '_log.txt')})")
        self.mark(stage, kind="run", checkpoint=cks[-1], edge_ignore_px=n, quad_split_above=quad, stride2=stride2,
                  sun=sun, fresh=fresh, lr=lr, epochs=epochs, batch_size=getattr(self.a, "batch_size", None),
                  accum_steps=getattr(self.a, "accum_steps", None) or 1, hours=round((time.time() - t0) / 3600, 2))
        self.log(f"{stage}: {cks[-1]} in {(time.time() - t0) / 3600:.1f} h")

    def base_audit(self) -> None:
        """v5.2 audited again with today's code (its 18 Nov audit came from older code: run 1's first comparison mixed
        the two), on its own recorded split - the held-out frames are the frozen list for every run."""
        from .audit import audit_frames
        from .train import scan_dataset
        items = scan_dataset(self.data, image_dirs=("images",), mask_dir="masks", missing="skip")
        out = self.out / "base_audit.csv"
        audit_frames(items, Path(self.a.checkpoints) / BASE_CKPT, out_csv=out, which="all")
        self.mark("base_audit", csv=str(out))

    # ---- the labels scored again (Christian, 2 Dec 2026: "I am saving new masks. Rescore all the images")
    def rescore(self) -> None:
        """The label defect scores and v5.2's audit made again on the labels as they are now, in ``rescore/`` (the
        first scores and their exclusion list, which the runs trained with, stay as they were), and the labels most
        worth a look: high defect and a confident disagreement of v5.2, at most two of a sequence."""
        from .audit import audit_frames
        from .label_quality import score_set
        from .quad_tests import worst_labels
        from .train import scan_dataset
        out = self.out / "rescore"
        s = score_set(self.data, out, share=self.a.exclude_share, workers=self.a.workers, log=self.log)
        items = scan_dataset(self.data, image_dirs=("images",), mask_dir="masks", missing="skip")
        audit_frames(items, Path(self.a.checkpoints) / BASE_CKPT, out_csv=out / "audit_v5p2.csv", which="all")
        rows = worst_labels(out / "label_quality.csv", out / "audit_v5p2.csv", n=50)
        with open(out / "worst_labels.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["name"])
            wr.writeheader()
            wr.writerows(rows)
        self.mark("rescore", frames=s.get("frames"), scored=s.get("scored"), worst=[r["name"] for r in rows[:10]])
        self.log("rescore: the ten labels most worth a look: " + ", ".join(r["name"] for r in rows[:10]))

    # ---- the Sun's geometry as an input (Christian, 2 Dec 2026)
    def sun_summary(self) -> None:
        from .quad_tests import arm_rows, compare_groups, sun_lines
        ref_ck = Path(json.loads((self.out / f"{QUAD_REFERENCE}.done.json").read_text(encoding="utf-8"))["checkpoint"])
        ck = Path(json.loads((self.out / "run_sun.done.json").read_text(encoding="utf-8"))["checkpoint"])
        phase = {}
        with open(self.out / "geometry.csv", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                try:
                    phase[Path(r["name"]).stem] = float(r["phase_deg"])
                except (KeyError, TypeError, ValueError):
                    continue
        res = compare_groups(arm_rows(ck.parent / f"{ck.stem}_debug" / "frame_audit.csv"),
                             arm_rows(ref_ck.parent / f"{ref_ck.stem}_debug" / "frame_audit.csv"), phase)
        (self.out / "sun_summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        (self.out / "sun_summary.md").write_text("\n".join(sun_lines(res)) + "\n", encoding="utf-8")
        self.mark("sun_summary", groups=len(res.get("groups") or {}))
        self.log("sun summary: sun_summary.md")

    # ---- mask v6.1 (run 3): from ImageNet against the fine-tune of the same set and against v5.2 in use
    def v6p1_summary(self) -> None:
        from .quad_tests import arm_rows, compare_arms
        ck = Path(json.loads((self.out / "run_v6p1.done.json").read_text(encoding="utf-8"))["checkpoint"])
        arm = arm_rows(ck.parent / f"{ck.stem}_debug" / "frame_audit.csv")
        refs = {"v5.2 (in use; audited again on this set)": self.out / "base_audit.csv"}
        f = self.out / f"{QUAD_REFERENCE}.done.json"
        if f.is_file():
            e1 = Path(json.loads(f.read_text(encoding="utf-8"))["checkpoint"])
            refs["run_e1 (v5.2 fine-tuned on this set, 1 px)"] = e1.parent / f"{e1.stem}_debug" / "frame_audit.csv"
        res = {lab: compare_arms(arm, arm_rows(path), QUAD_LIMITS[0]) for lab, path in refs.items() if Path(path).is_file()}
        (self.out / "v6p1_summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        L = [f"# Mask v6.1 ({ck.name}): from the ImageNet backbone", "",
             "Against each reference on their shared held-out frames (v5.2's frozen list). Negative paired differences: "
             "v6.1 better. Promotion is Christian's.", ""]
        for lab, cmp_ in res.items():
            L += [f"## against {lab}", "", "| frames | n | metric | reference -> v6.1 | paired diff (pp), 95 % interval | better / worse |",
                  "|---|---|---|---|---|---|"]
            for g, rec in cmp_["groups"].items():
                for m in ("boundary", "interior", "missed", "false"):
                    b = rec.get(m)
                    if not b:
                        continue
                    pr = b["paired"]
                    L.append(f"| {g} | {rec['frames']} | {m} | {b['reference']:.3f} -> {b['arm']:.3f} | "
                             f"{pr['mean']:+.4f} [{pr['ci'][0]:+.4f}, {pr['ci'][1]:+.4f}] | {pr['better']} / {pr['worse']} |")
            L.append("")
        (self.out / "v6p1_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        self.mark("v6p1_summary", references=list(res))
        self.log("v6.1 summary: v6p1_summary.md")

    # ---- the finer decoder (Christian, 2 Dec 2026: "try using A finer decoder like stride 2 and see if its improvement
    # is significant relative to its extra processing time")
    def decoder_summary(self) -> None:
        from .quad_tests import arm_rows, compare_arms, decoder_lines, time_models
        ref_ck = Path(json.loads((self.out / f"{QUAD_REFERENCE}.done.json").read_text(encoding="utf-8"))["checkpoint"])
        ck = Path(json.loads((self.out / "run_s2.done.json").read_text(encoding="utf-8"))["checkpoint"])
        cmp_ = compare_arms(arm_rows(ck.parent / f"{ck.stem}_debug" / "frame_audit.csv"),
                            arm_rows(ref_ck.parent / f"{ref_ck.stem}_debug" / "frame_audit.csv"), QUAD_LIMITS[0])
        timing = time_models({"stride 4 (1 px model)": ref_ck, "stride 2": ck}, self.data, log=self.log)
        res = {"compare": cmp_, "timing": timing}
        (self.out / "decoder_summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        (self.out / "decoder_summary.md").write_text("\n".join(decoder_lines(cmp_, timing)) + "\n", encoding="utf-8")
        self.mark("decoder_summary", timing=timing)
        self.log("decoder summary: decoder_summary.md")

    # ---- run 2: the quadrant tests
    def quad_infer(self, which: str) -> None:
        """A finished model audited on its held-out frames with quadrants at inference only: ``which`` "e1" (run_e1's
        model) or "base" (v5.2), one csv per limit of QUAD_LIMITS."""
        from .audit import audit_frames
        from .train import scan_dataset
        if which == "base":
            ck = Path(self.a.checkpoints) / BASE_CKPT
        else:
            f = self.out / f"{QUAD_REFERENCE}.done.json"
            if not f.is_file():
                raise RuntimeError(f"{QUAD_REFERENCE} is not done: the quadrant tests compare with it")
            ck = Path(json.loads(f.read_text(encoding="utf-8"))["checkpoint"])
        items = scan_dataset(self.data, image_dirs=("images",), mask_dir="masks", missing="skip")
        made = {}
        for lim in QUAD_LIMITS:
            out = self.out / f"quad_infer_{which}_{lim}.csv"
            audit_frames(items, ck, out_csv=out, which="val", quad_split_above=lim)
            made[str(lim)] = str(out)
        self.mark(f"quad_infer_{which}", kind="quad_infer", checkpoint=str(ck), csv=made)

    def quad_summary(self) -> None:
        import numpy as np
        from .quad_tests import arm_rows, compare_arms, summary_lines
        ref_ck = Path(json.loads((self.out / f"{QUAD_REFERENCE}.done.json").read_text(encoding="utf-8"))["checkpoint"])
        ref = arm_rows(ref_ck.parent / f"{ref_ck.stem}_debug" / "frame_audit.csv")
        arms: Dict[str, Any] = {}
        base = arm_rows(self.out / "base_audit.csv")
        for lim in QUAD_LIMITS:
            for which, lab, against in (("e1", f"1 px model, quadrants over {lim} px at inference only", ref),
                                        ("base", f"v5.2, quadrants over {lim} px at inference only (against v5.2 without)", base)):
                f = self.out / f"quad_infer_{which}_{lim}.csv"
                if f.is_file():
                    arms[lab] = compare_arms(arm_rows(f), against, lim)
            f = self.out / f"run_q{lim}.done.json"
            if f.is_file():
                ck = Path(json.loads(f.read_text(encoding="utf-8"))["checkpoint"])
                arms[f"trained with quadrants over {lim} px"] = compare_arms(arm_rows(ck.parent / f"{ck.stem}_debug" / "frame_audit.csv"), ref, lim)
        (self.out / "quad_summary.json").write_text(json.dumps(arms, indent=1, default=float), encoding="utf-8")
        (self.out / "quad_summary.md").write_text("\n".join(summary_lines(arms)) + "\n", encoding="utf-8")
        self.mark("quad_summary", arms=len(arms))
        self.log(f"quad summary: {len(arms)} arms - quad_summary.md")

    def summary(self) -> None:
        rows = []
        base = Path(self.a.checkpoints) / BASE_CKPT
        for n in EDGE_SWEEP:
            f = self.out / f"run_e{n}.done.json"
            if f.is_file():
                rows.append((f"edge ignore {n} px", Path(json.loads(f.read_text(encoding="utf-8"))["checkpoint"])))
        res = []
        base_csv = self.out / "base_audit.csv"
        per: Dict[str, Dict[str, Dict[str, float]]] = {}
        for lab, ck in [("v5.2 (in use)", base)] + rows:
            card = json.loads(ck.with_suffix(".json").read_text(encoding="utf-8")) if ck.with_suffix(".json").is_file() else {}
            fa = base_csv if (ck == base and base_csv.is_file()) else ck.parent / f"{ck.stem}_debug" / "frame_audit.csv"
            val = []
            if fa.is_file():
                with open(fa, encoding="utf-8") as fh:
                    val = [r for r in csv.DictReader(fh) if r.get("split") == "val"]
            def mean(k):
                v = [float(r[k]) for r in val if r.get(k) not in (None, "")]
                return sum(v) / len(v) if v else float("nan")
            err, inter = mean("error_pct"), mean("interior_error_pct")
            per[lab] = {r["name"]: {"err": float(r["error_pct"]), "bnd": float(r["error_pct"]) - float(r["interior_error_pct"])}
                        for r in val if r.get("error_pct") not in (None, "")}
            res.append({"model": lab, "checkpoint": str(ck), "val_iou": card.get("val_iou"), "held_out_frames": len(val),
                        "error_pct": err, "interior_error_pct": inter, "boundary_error_pct": err - inter})
        L = ["# Mask v6 experiment, run 1", "", f"Made {datetime.datetime.now():%Y-%m-%d %H:%M}.", "",
             "| model | held-out IoU | frames | error % | boundary error % | interior error % |", "|---|---|---|---|---|---|"]
        for r in res:
            L.append(f"| {r['model']} | {r['val_iou'] if r['val_iou'] is None else round(r['val_iou'], 4)} | {r['held_out_frames']} "
                     f"| {r['error_pct']:.3f} | {r['boundary_error_pct']:.3f} | {r['interior_error_pct']:.3f} |")
        import numpy as np
        L += ["", "Paired against v5.2 on the same held-out frames (mean difference, 95 % bootstrap interval; negative = better):", "",
              "| model | boundary error diff (pp) | total error diff (pp) | frames better / worse |", "|---|---|---|---|"]
        b0 = per.get("v5.2 (in use)", {})
        for r in res[1:]:
            pr = per.get(r["model"], {})
            names = sorted(set(pr) & set(b0))
            if not names:
                continue
            db = np.array([pr[n]["bnd"] - b0[n]["bnd"] for n in names])
            de = np.array([pr[n]["err"] - b0[n]["err"] for n in names])
            bs = [float(np.mean(np.random.default_rng(i).choice(db, len(db)))) for i in range(2000)]
            r["paired"] = {"frames": len(names), "boundary_diff": float(db.mean()), "boundary_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                           "total_diff": float(de.mean()), "better": int((db < 0).sum()), "worse": int((db > 0).sum())}
            p = r["paired"]
            L.append(f"| {r['model']} | {p['boundary_diff']:+.4f} [{p['boundary_ci'][0]:+.4f}, {p['boundary_ci'][1]:+.4f}] | {p['total_diff']:+.4f} "
                     f"| {p['better']} / {p['worse']} |")
        L += ["", "Boundary error: wrong pixels within the audit's band of a label edge (sharper borders lower it). v5.2's "
              "row is v5.2 audited again with this code (base_audit.csv) where that stage ran."]
        (self.out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        (self.out / "summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        self.mark("summary", runs=len(rows))
        self.log("summary: " + "; ".join(f"{r['model']} boundary {r['boundary_error_pct']:.3f} %" for r in res))


def _kind(stage: str) -> str:
    return "run" if stage.startswith("run_") else "quad_infer" if stage.startswith("quad_infer_") else stage


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rpp_studies.mask_training.experiment", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pds", default=rpp_env.get("RPP_PDS") or r"D:\data\m2020")
    ap.add_argument("--blocks-root", default=rpp_env.get("RPP_FREEZE_ROOT") or r"D:\rover_blocks_f3")
    ap.add_argument("--checkpoints", default=rpp_env.get("RPP_CHECKPOINTS") or r"D:\code\RPP\checkpoints")
    ap.add_argument("--exclude-share", type=float, default=0.10)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--per-block", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*", default=None, help="stages to do (quality geometry opposition run_e2 ... summary)")
    ap.add_argument("--redo", nargs="*", default=[])
    ap.add_argument("--loader-workers", type=int, default=6,
                    help="processes that read and augment images for each training run (run 1 had 2; the same for "
                         "every run of an experiment, so its arms stay comparable)")
    ap.add_argument("--batch-size", type=int, default=None, help="run 3: frames per step for every run (Christian: 8)")
    ap.add_argument("--accum-steps", type=int, default=None,
                    help="1.1.0 (Christian, 2 Dec 21:00): batches summed per optimizer step - --batch-size 4 --accum-steps 2 "
                         "is the update of batch 8 at about half the GPU memory (the stride-2 run spilled out of it at 8)")
    ap.add_argument("--v61-lr", type=float, default=V61_LR, help="mask v6.1 (from ImageNet): learning rate")
    ap.add_argument("--v61-epochs", type=int, default=V61_EPOCHS, help="mask v6.1 (from ImageNet): epochs")
    ap.add_argument("--v61-sun", choices=("on", "off"), default="on", help="mask v6.1: the Sun's direction as an input")
    ap.add_argument("--download-missing", action="store_true",
                    help="first stage: the training frames' RAD products that are not on this machine, from the PDS")
    ap.add_argument("--regen-images", action="store_true",
                    help="make the training images again with the pipeline of today into <out>/dataset (first stage); "
                         "every run then trains on them and its card says phase_corrected_input")
    a = ap.parse_args(argv)
    x = Exp(a)
    x.disk_watch()
    x.log(f"experiment: {x.out}, data {x.data}; D: {x.free_gb():.0f} GB free")
    stages = (["quality", "geometry", "opposition", "base_audit"] + [f"run_e{n}" for n in EDGE_SWEEP] + ["summary"]
              + ["rescore", "quad_infer_e1", "quad_infer_base", "run_sun", "sun_summary", "run_s2", "decoder_summary"]
              + [f"run_q{q}" for q in QUAD_LIMITS] + ["quad_summary", "run_v6p1", "v6p1_summary"])   # run 2: the cheap stages and the decoder first
    if a.regen_images:
        stages = ["regen_images"] + stages
    if a.download_missing:
        stages = ["fetch_missing"] + stages
    nb0 = rpp_env.get("RPP_EXP_BUNDLE")
    for s in stages:
        if a.only and s not in a.only:
            continue
        if nb0 and rpp_env.get("RPP_EXP_AUTORESTART") == "1":     # mask_experiment_v1p10b.cmd: newer code between stages
            newest = sorted(TRANSFER.glob("ods_rpp_v1p10*.bundle"), key=os.path.getmtime)
            if newest and newest[-1].name != Path(nb0).name and not x.done(s, _kind(s)):
                x.log(f"experiment: {newest[-1].name} is newer than {Path(nb0).name} - restarting on it before {s}")
                return 75
        kind = _kind(s)
        if x.done(s, kind):
            continue
        x.log(f"stage {s}")
        try:
            if s == "run_v6p1":
                x.run(QUAD_EDGE_PX, sun=(a.v61_sun == "on"), fresh=True)
            elif s == "run_sun":
                x.run(QUAD_EDGE_PX, sun=True)
            elif s == "run_s2":
                x.run(QUAD_EDGE_PX, stride2=True)
            elif s.startswith("run_e"):
                x.run(int(s[5:]))
            elif s.startswith("run_q"):
                x.run(QUAD_EDGE_PX, quad=int(s[5:]))
            elif kind == "quad_infer":
                x.quad_infer(s[len("quad_infer_"):])
            else:
                getattr(x, s)()
        except Exception as e:                                   # noqa: BLE001
            x.log(f"stage {s} failed: {type(e).__name__}: {e}")
            if kind == "run" or s in ("quality", "regen_images", "fetch_missing"):
                x.log("experiment stopped - run it again to go on where it was")
                return 1
    x.log("experiment: all stages done - summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
