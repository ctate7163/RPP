"""A mask-model run in stages: images -> geometry -> train -> score -> summary (1.1.3; ``mask_v6p2.py`` of
D:\\code\\RPP_mask, 7 and 8 Dec 2026, which ran v6.2, v6.3 and v6.4).

    python -m rpp_studies.mask_training.mask_run --out D:\\masks\\experiments\\mask_v6p5 --tag v6p5 ...

Stages (each skipped when its ``<stage>.done.json`` is there; ``--redo STAGE`` does it again):
  images    <out>\\dataset\\images: every training frame made again by today's pipeline with the opposition (phase)
            correction OFF - the input the pipeline gives a model whose card has no phase_corrected_input; masks\\ is a
            link to the labels (masks_training_set_v8\\masks).  ``--dataset`` trains on a folder made before;
            ``--images v8`` on masks_training_set_v8\\images (older colors, also uncorrected).
  geometry  <out>\\geometry_v2.csv: rpp.mask.sun_input.geometry_row_from_label for every training frame and every
            frame of validation sets v1 and v2 (PDS labels under --pds and --msl; WATSON: no row, the model sees zeros)
  train     train_mask: ``--init-from`` (a checkpoint, or ``imagenet``), ``--lr``, ``--epochs``, every epoch kept,
            geometry version 3, stride-2 decoder, whole frames, 1 px border, mild photometric 0.5, gray 0.1, batch
            4 x 2, the exclude list.  The frozen 479 are held out and pick the best epoch; with
            ``--train-on-frozen`` they train too and the last epoch is the checkpoint.
  score     compare_mask_models --geometry on the fair set (validation set v2, or v1) and on the 479: v5.2, v6.1, v3,
            ``--compare`` models and the run's checkpoint (``--score-epochs``: every epoch too), whole frames
  summary   summary.md: IoU by camera, recall / precision, and each model against v5.2 paired by frame
"""
from __future__ import annotations

import argparse
import csv
import datetime
import glob
import json
import os
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

VERSION = {"images": 1, "geometry": 2, "train": 1, "score": 1, "summary": 1}
# geometry 2 (1.1.3, 8 Dec 2026): the table also has the frames of validation set v2.  Until then its 179 added frames
# had no row, so every model with a geometry input saw them with the file-name entries only (v6.4's val2 scores and
# the geometry ablation of 8 Dec: 90 of 269 frames had the label's geometry)
CK = Path(r"D:\code\RPP\checkpoints")                # v5.2 and v6.1 live here
# where train_mask writes new checkpoints: <RPP_HOME>\checkpoints - D:\code\RPP_mask\checkpoints when run from RPP_mask
# (7 Dec 2026: v6.2 trained fine but the stage looked only in CK and stopped before scoring)
NEW_CK_DIRS = (Path(r"D:\code\RPP_mask\checkpoints"), CK)   # and rpp.paths.checkpoints_dir() (RPP_CHECKPOINTS), first
LABELS = Path(r"D:\masks\masks_training_set_v8")
VAL90 = Path(r"D:\masks\validation_set_v1")
VAL90_NOW = Path(r"D:\masks\validation_set_v1_now")      # made by val_regen (mask_quad_test.cmd), when it exists
# 7 Dec 2026, Christian: "Use the validation v2 images" - v2 = v1's 90 cleaned frames + the frames added on 7 Dec (their
# masks are the models' guess until cleaned); v2_now = the same frames made by today's pipeline (val_regen)
VAL2 = Path(r"D:\masks\validation_set_v2")
VAL2_NOW = Path(r"D:\masks\validation_set_v2_now")
V1_MANIFEST = Path(r"D:\masks\validation_set_v1\manifest.csv")
FROZEN = Path(r"D:\masks\frozen_test_list.txt")
EXCLUDE = Path(r"D:\masks\experiments\mask_v7_sharp\quality\exclude_runs.txt")
BASE = CK / "convnext_tiny_s4_seg_20261118_v5p2_2.pt"
V61 = CK / "convnext_tiny_s4_seg_20261204_v6p1ce.pt"
V3 = CK / "convnext_tiny_s4_seg_20260925b.pt"   # 8 Dec 2026 (Christian): v3 in the comparison; it trained on ~360 of the 479
V64 = Path(r"D:\code\RPP_mask\checkpoints\convnext_tiny_s4_seg_20261208_v6p4.pt")   # rpp_mask_v6 (promoted 8 Dec 2026)
TAG = "v6p2"
MIN_FREE_GB = 45.0


def regen_uncorrected(job) -> str:
    """One training image from its RAD product, today's pipeline, the phase correction off; else the old image."""
    pds, name, old, mask, new = job
    import cv2

    from rpp_studies.mask_training.experiment import product_file
    why = "no product"
    try:
        f = product_file(Path(pds), Path(name).stem)
        if f is not None:
            from rpp.image import RPPImage
            im = RPPImage(f, {"masking": {"infer_mask": False}, "radiometry": {"apply_phase_correction": False}})
            if im.phase_correction is not None:
                raise RuntimeError("phase correction was applied")
            m = cv2.imread(mask, cv2.IMREAD_UNCHANGED)
            if m is not None and im.image_int8.shape[:2] == m.shape[:2]:
                if cv2.imwrite(new, im.image_int8[..., ::-1]):
                    return "made"
                why = "not written"
            else:
                why = "size is not the mask's"
    except Exception as e:                                       # noqa: BLE001 - MSL, WATSON, odd labels
        why = f"error {type(e).__name__}: {e}"
    shutil.copyfile(old, new)
    return f"kept: {why}"


_MSL_INDEX: Dict[str, Path] = {}


def msl_product(msl_root: str, stem: str) -> Optional[Path]:
    """A Curiosity RAD product (<msl>\\navcam|hazcam\\SOLnnnnn\\<stem>.IMG), from an index made once per process."""
    if not _MSL_INDEX and msl_root and Path(msl_root).is_dir():
        for cam in ("navcam", "hazcam"):
            for f in Path(msl_root, cam).glob("SOL*/*.IMG"):
                _MSL_INDEX[f.stem.upper()] = f
        _MSL_INDEX.setdefault("", Path())                      # indexed (even if empty)
    return _MSL_INDEX.get(stem.upper())


def geometry_one(job) -> Dict[str, Any]:
    pds, msl_root, stem = job
    from rpp_studies.mask_training.experiment import product_file
    try:
        f = product_file(Path(pds), stem) or msl_product(msl_root, stem)
        if f is None:
            return {"name": stem, "error": "no Mars 2020 or Curiosity product on this machine"}
        from rpp.labels import read_pds
        from rpp.mask.sun_input import geometry_row_from_label
        label, _ = read_pds(f, load_image=False)
        return {"name": stem, **{k: round(v, 6) for k, v in geometry_row_from_label(label).items()}}
    except Exception as e:                                       # noqa: BLE001
        return {"name": stem, "error": f"{type(e).__name__}: {e}"}


def frozen_names() -> List[str]:
    out = []
    for line in FROZEN.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            n = Path(s.split(",")[0]).name
            out.append(n if n.lower().endswith(".png") else n + ".png")
    return out


def iou(r) -> Optional[float]:
    tp, fp, fn = int(r["tp"]), int(r["fp"]), int(r["fn"])
    return tp / (tp + fp + fn) if tp + fp + fn else None


class Run:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.data = Path(a.dataset) if a.dataset else (LABELS if a.images == "v8" else self.out / "dataset")

    def log(self, msg: str) -> None:
        line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        print(line, flush=True)
        with open(self.out / "run_log.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def done(self, s: str) -> bool:
        f = self.out / f"{s}.done.json"
        if s in (self.a.redo or []) or not f.is_file():
            return False
        return json.loads(f.read_text(encoding="utf-8")).get("version") == VERSION[s]

    def mark(self, s: str, **rec) -> None:
        (self.out / f"{s}.done.json").write_text(json.dumps({"version": VERSION[s], "at": datetime.datetime.now()
                                                            .isoformat(timespec="seconds"), **rec}, indent=1, default=str),
                                                 encoding="utf-8")

    def free_gb(self) -> float:
        return shutil.disk_usage(self.out.anchor or str(self.out)).free / 1e9

    # ---- stages
    def images(self) -> None:
        if self.a.dataset or self.a.images == "v8":
            self.mark("images", source=str(self.data / "images"))
            return
        import concurrent.futures as cf

        from rpp_studies.mask_training.experiment import link_folder
        if self.free_gb() < MIN_FREE_GB:
            raise RuntimeError(f"D: has {self.free_gb():.0f} GB free; the images need about 40 GB")
        dst = self.out / "dataset"
        (dst / "images").mkdir(parents=True, exist_ok=True)
        link_folder(LABELS / "masks", dst / "masks")
        names = sorted(p.name for p in (LABELS / "masks").glob("*.png") if (LABELS / "images" / p.name).is_file())
        jobs = [(self.a.pds, n, str(LABELS / "images" / n), str(LABELS / "masks" / n), str(dst / "images" / n))
                for n in names if not (dst / "images" / n).is_file()]
        self.log(f"images: {len(names)} frames, {len(jobs)} to make (the rest are there)")
        count: Dict[str, int] = {}
        with cf.ProcessPoolExecutor(max_workers=self.a.workers) as ex:
            for i, how in enumerate(ex.map(regen_uncorrected, jobs, chunksize=8), 1):
                k = how if how == "made" else how[:60]
                count[k] = count.get(k, 0) + 1
                if i % 500 == 0:
                    self.log(f"images: {i} / {len(jobs)}")
        self.mark("images", frames=len(names), made=count)
        self.log(f"images: {count}")

    def geometry(self) -> None:
        import concurrent.futures as cf
        stems = sorted({p.stem for d in (LABELS, VAL90, VAL2) for p in (d / "masks").glob("*.png")})
        rows = []
        with cf.ProcessPoolExecutor(max_workers=self.a.workers) as ex:
            for i, r in enumerate(ex.map(geometry_one, [(self.a.pds, self.a.msl, s) for s in stems], chunksize=64), 1):
                rows.append(r)
                if i % 1000 == 0:
                    self.log(f"geometry: {i} / {len(stems)}")
        from rpp.mask.sun_input import GEOM_V2_NAMES
        keys = ["name", *GEOM_V2_NAMES, "error"]
        with open(self.out / "geometry_v2.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        ok = [r for r in rows if "error" not in r]
        n = {k: sum(1 for r in ok if r.get(k)) for k in ("has_geometry", "has_rover", "has_arm", "has_chassis")}
        errs: Dict[str, int] = {}
        for r in rows:
            if "error" in r:
                errs[r["error"][:50]] = errs.get(r["error"][:50], 0) + 1
        self.mark("geometry", frames=len(rows), with_label=len(ok), **n, errors=errs)
        self.log(f"geometry: {len(ok)} of {len(rows)} frames from their labels; {n}; errors {errs}")
        if not n["has_rover"]:
            raise RuntimeError("no frame got the rover frame: check the labels (geometry_v2.csv)")

    def checkpoint(self) -> Optional[Path]:
        """The run's best checkpoint: the "saved <path>" line train_mask ends its log with, else the newest
        ``*_<tag>.pt`` in :data:`NEW_CK_DIRS`."""
        log = self.out / "train_log.txt"
        if log.is_file():
            for line in reversed(log.read_text(encoding="utf-8", errors="replace").splitlines()):
                if line.startswith("saved ") and line.strip().endswith(f"_{self.a.tag}.pt"):
                    p = Path(line[6:].strip())
                    if p.is_file():
                        return p
        from rpp.paths import checkpoints_dir
        cks = [Path(p) for d in (checkpoints_dir(), *NEW_CK_DIRS) for p in glob.glob(str(d / f"*_{self.a.tag}.pt"))]
        return max(cks, key=os.path.getmtime) if cks else None

    def train(self) -> None:
        if self.free_gb() < 5:
            raise RuntimeError("D: is nearly full (11 checkpoints of 125 MB each)")
        cmd = [sys.executable, "-m", "rpp_studies.mask_training.train_mask", "--data", str(self.data),
               "--lr", str(self.a.lr), "--epochs", str(self.a.epochs), "--tag", self.a.tag,
               "--edge-ignore-px", "1", "--photometric", "--photometric-strength", "mild", "--photometric-prob", "0.5",
               "--gray-prob", "0.1", "--quad-split-above", "0", "--stride2",
               "--sun-geometry", str(self.out / "geometry_v2.csv"), "--geometry-version", str(self.a.geometry_version), "--save-every-epoch",
               "--batch-size", "4", "--accum-steps", "2", "--loader-workers", str(self.a.loader_workers),
               "--test-list", str(FROZEN)]
        if self.a.train_on_frozen:                              # 8 Dec 2026 (Christian): the 479 back in training
            cmd += ["--train-on-held-out"]
        if self.a.unfreeze:
            cmd += ["--unfreeze", self.a.unfreeze]
        if EXCLUDE.is_file():
            cmd += ["--exclude-list", str(EXCLUDE)]
        if str(self.a.init_from).lower() not in ("imagenet", "none", ""):
            cmd += ["--init-from", str(self.a.init_from)]       # else the pretrained ConvNeXt-tiny (ImageNet-22k)
        self.log("train: " + " ".join(cmd))
        with open(self.out / "train_log.txt", "a", encoding="utf-8") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        ck = self.checkpoint()
        if rc != 0 or ck is None:
            raise RuntimeError(f"train: exit {rc} ({self.out / 'train_log.txt'})")
        self.mark("train", checkpoint=str(ck), lr=self.a.lr, epochs=self.a.epochs, train_on_frozen=bool(self.a.train_on_frozen))
        self.log(f"train: {ck}")

    def models(self) -> Dict[str, Path]:
        ck = Path(json.loads((self.out / "train.done.json").read_text(encoding="utf-8"))["checkpoint"])
        m = {"v5.2": BASE, "v6.1": V61}
        if V3.is_file():
            m["v3"] = V3
        lab = self.a.tag.replace("v6p", "v6.")
        for spec in (self.a.compare or []):                      # NAME=checkpoint, e.g. v6.4=...v6p4.pt
            n, _, f = str(spec).partition("=")
            if f and Path(f).is_file() and Path(f) != ck:
                m[n] = Path(f)
        if self.a.score_epochs:                                  # 8 Dec 2026 (Christian): the best checkpoint only, by default
            for p in sorted(ck.parent.glob(f"{ck.stem}_ep[0-9][0-9].pt")):
                m[f"{lab} ep{p.stem[-2:]}"] = p
        m[f"{lab} last" if self.a.train_on_frozen else f"{lab} best"] = ck
        return m

    def eval479(self) -> Path:
        root = self.out / "eval479"
        if root.exists():
            shutil.rmtree(root)                                  # links made again: masks re-exported since are read
        (root / "images").mkdir(parents=True)
        (root / "masks").mkdir()
        for n in frozen_names():
            im, mk = self.data / "images" / n, LABELS / "masks" / n
            if im.is_file() and mk.is_file():
                for s, d in ((im, root / "images" / n), (mk, root / "masks" / n)):
                    try:
                        os.link(s, d)
                    except OSError:
                        shutil.copy2(s, d)
        return root

    def score(self) -> None:
        models = self.models()
        (self.out / "models.json").write_text(json.dumps({k: str(v) for k, v in models.items()}, indent=1), encoding="utf-8")
        if self.a.val == "v2":
            sets = [("val2", VAL2)] + ([("val2_now", VAL2_NOW)] if (VAL2_NOW / "masks").is_dir() else [])
        else:
            sets = [("val90", VAL90)] + ([("val90_now", VAL90_NOW)] if (VAL90_NOW / "masks").is_dir() else [])
        sets.append(("frozen479", self.eval479()))
        for tag, data in sets:
            # --no-quad: the quadrant rule is gone (7 Dec 2026); v6.1's card still asks for it
            cmd = [sys.executable, "-m", "rpp_studies.mask_training.compare_mask_models", "--data", str(data),
                   "--all-frames", "--no-quad", "--geometry", str(self.out / "geometry_v2.csv"),
                   "--models", *[str(p) for p in models.values()], "--out", str(self.out / "score" / tag)]
            self.log("score: " + " ".join(cmd))
            subprocess.run(cmd, check=True)
        self.mark("score", models=list(models))

    def summary(self) -> None:
        models = {k: Path(v) for k, v in json.loads((self.out / "models.json").read_text(encoding="utf-8")).items()}
        stem = {p.stem: k for k, p in models.items()}
        lab = self.a.tag.replace("v6p", "v6.")
        md = [f"# Mask {lab}: start {Path(str(self.a.init_from)).stem}, {self.a.epochs} epochs, lr {self.a.lr:g}, geometry "
              f"v{self.a.geometry_version}, uncorrected images", "",
              f"Images: {self.data}\\images; masks {LABELS}\\masks; geometry {self.out}\\geometry_v2.csv (every model "
              "with a geometry input got its vector). v6.1 trained on phase-corrected images and sees uncorrected ones "
              "here. The validation sets (val2 / val90, and their _now copies made by today's pipeline) are the fair test. "
              + ("The 479 trained this run (its last epoch is the checkpoint), so frozen479 below is a fit to seen frames "
                 "for it and a held-out score for v6.1 and v6.4 only; v3 and v5.2 trained on part of the 479. "
                 if self.a.train_on_frozen else
                 "The 479 picked the best epoch; v3 and v5.2 trained on part of them. ")
              + "Every model is scored on whole frames.", ""]
        v1_frames = set()
        if V1_MANIFEST.is_file():
            v1_frames = {r["stem"] for r in csv.DictReader(open(V1_MANIFEST, newline="", encoding="utf-8"))}
        for tag in [s for s in ("val2", "val2_now", "val90", "val90_now", "frozen479")
                    if (self.out / "score" / s / "mask_ab_frames.csv").is_file()]:
            by: Dict[str, Dict[str, Any]] = defaultdict(dict)
            pooled: Dict[Any, List[int]] = defaultdict(lambda: [0, 0, 0, 0])
            for r in csv.DictReader(open(self.out / "score" / tag / "mask_ab_frames.csv", newline="")):
                m = stem.get(r["model"], r["model"])
                by[r["frame"]][m] = r
                for cam in (r["camera"], "all"):
                    p = pooled[(cam, m)]
                    p[0] += 1
                    p[1] += int(r["tp"]); p[2] += int(r["fp"]); p[3] += int(r["fn"])
            cams = sorted({c for c, _ in pooled if c != "all"}) + ["all"]
            md += [f"## {tag} ({len(by)} frames)", "", "| model | " + " | ".join(cams) + " | recall | precision | "
                   "paired vs v5.2: mean [95 %] | better / worse |", "|---|" + "---:|" * (len(cams) + 4)]
            rng = random.Random(0)
            for m in models:
                cells = []
                for cam in cams:
                    n, tp, fp, fn = pooled.get((cam, m), [0, 0, 0, 0])
                    cells.append(f"{tp / max(1, tp + fp + fn):.4f}" if n else "-")
                _, tp, fp, fn = pooled[("all", m)]
                d = [iou(mm[m]) - iou(mm["v5.2"]) for mm in by.values()
                     if m in mm and "v5.2" in mm and iou(mm[m]) is not None and iou(mm["v5.2"]) is not None]
                if m != "v5.2" and d:
                    bs = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(4000))
                    pair = f"{sum(d) / len(d):+.4f} [{bs[100]:+.4f}, {bs[3899]:+.4f}] | {sum(x > 0 for x in d)} / {sum(x < 0 for x in d)}"
                else:
                    pair = "- | -"
                md.append(f"| {m} | " + " | ".join(cells) + f" | {tp / max(1, tp + fn):.4f} | {tp / max(1, tp + fp):.4f} | {pair} |")
            md.append("")
            if tag.startswith("val2") and v1_frames:
                # the 90 cleaned frames apart from the 7 Dec additions, whose masks are a guess of v5.2 / v6.2 / v4.2
                # until cleaned (a guess favors those models)
                md += ["Cleaned (v1's 90) and added (7 Dec, guessed until cleaned) frames apart:", "",
                       "| model | cleaned | n | added | n |", "|---|---:|---:|---:|---:|"]
                for m in models:
                    acc = {True: [0, 0, 0, 0], False: [0, 0, 0, 0]}
                    for f, mm in by.items():
                        if m in mm:
                            r = mm[m]
                            a_ = acc[Path(f).stem in v1_frames]
                            a_[0] += 1; a_[1] += int(r["tp"]); a_[2] += int(r["fp"]); a_[3] += int(r["fn"])
                    c_, d_ = acc[True], acc[False]
                    iou_ = lambda q: f"{q[1] / max(1, q[1] + q[2] + q[3]):.4f}" if q[0] else "-"
                    md.append(f"| {m} | {iou_(c_)} | {c_[0]} | {iou_(d_)} | {d_[0]} |")
                md.append("")
        (self.out / "summary.md").write_text("\n".join(md), encoding="utf-8")
        self.mark("summary")
        self.log("summary: " + str(self.out / "summary.md"))
        print("\n".join(md))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rpp_studies.mask_training.mask_run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=r"D:\masks\experiments\mask_v6p2")
    from rpp import env as rpp_env
    ap.add_argument("--pds", default=rpp_env.get("RPP_PDS") or r"D:\data\m2020")
    ap.add_argument("--msl", default=r"D:\data\msl", help="Curiosity products (navcam\\SOLnnnnn, hazcam\\SOLnnnnn)")
    ap.add_argument("--images", choices=("regen", "v8"), default="regen",
                    help="regen: today's pipeline, uncorrected (about 40 GB, a few hours); v8: masks_training_set_v8\\images")
    ap.add_argument("--geometry-version", type=int, choices=(2, 3), default=3,
                    help="3 (default): rover frame, arm, suspension and the file name's rover, camera class and zoom; "
                         "2: without the file-name entries")
    ap.add_argument("--val", choices=("v1", "v2"), default="v2", help="the fair set scored (default v2, 7 Dec 2026)")
    ap.add_argument("--unfreeze", default="", help="gradual unfreezing of the backbone (train_mask --unfreeze)")
    ap.add_argument("--tag", default=TAG, help="checkpoint tag (default v6p2; a later run, e.g. v6p3, needs its own)")
    ap.add_argument("--init-from", default=str(BASE), help="start weights (default v5.2)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--dataset", default=None,
                    help="train on this existing dataset folder (images\\ + masks\\), e.g. mask_v6p2\\dataset - the "
                         "images stage is skipped")
    ap.add_argument("--workers", type=int, default=4, help="processes for the images and geometry stages")
    ap.add_argument("--loader-workers", type=int, default=4, help="training data-loader processes (Christian, 7 Dec: 4)")
    ap.add_argument("--score-epochs", action="store_true",
                    help="score every saved epoch too (default: v5.2, v6.1 and the run's best checkpoint only)")
    ap.add_argument("--train-on-frozen", action="store_true",
                    help="the frozen 479 train too (train_mask --train-on-held-out): the last epoch is the checkpoint and "
                         "the fair set is the only test")
    ap.add_argument("--compare", nargs="*", default=[], metavar="NAME=CHECKPOINT",
                    help="more models in the scores, e.g. v6.4=D:\\code\\RPP_mask\\checkpoints\\..._v6p4.pt")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--redo", nargs="*", default=[])
    a = ap.parse_args(argv)
    r = Run(a)
    r.log(f"mask {a.tag}: {r.out}; images {a.images}; geometry v{a.geometry_version}; lr {a.lr}; {a.epochs} epochs; D: {r.free_gb():.0f} GB free")
    for s in ("images", "geometry", "train", "score", "summary"):
        if (a.only and s not in a.only) or r.done(s):
            continue
        r.log(f"stage {s}")
        try:
            getattr(r, s)()
        except Exception as e:                                   # noqa: BLE001
            r.log(f"stage {s} failed: {type(e).__name__}: {e} - run again to go on from here")
            return 1
    r.log(f"mask {a.tag}: done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
