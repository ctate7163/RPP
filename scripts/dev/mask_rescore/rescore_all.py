"""
Rescore every mask model on the frozen 479 and on validation set v1 (90 cleaned frames), with the current masks.
7 Dec 2026, Christian: the 479 masks were improved and put in with the training masks (masks_training_set_v8\\masks).

    python scripts\\dev\\mask_rescore\\rescore_all.py            (mask_rescore_all.cmd calls this)

Steps
1. Builds the 479 test folders fresh each run, as hard links (no copies; rebuilt so a mask re-exported since is read):
     D:\\masks\\eval\\frozen479_v8img     images from masks_training_set_v8\\images   (the older, uncorrected input)
     D:\\masks\\eval\\frozen479_run3img   images from mask_v6_run3\\dataset\\images   (phase-corrected: v6.1's input)
   masks from masks_training_set_v8\\masks for both; prints how many of the 479 masks changed since 4 Dec.
2. compare_mask_models --all-frames on the three test sets with all models.
3. summary.md: IoU / recall / precision per set and camera, and each model minus v5.2 paired by frame
   (mean of per-frame IoU differences, 95 % bootstrap interval, frames won/lost) - the pooled IoU of compare can
   hide that one model is worse on most frames.
"""
from __future__ import annotations

import csv
import os
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

CK = Path(r"D:\code\RPP\checkpoints")
MODELS = {
    "v3": CK / "convnext_tiny_s4_seg_20260925b.pt",
    "v4": CK / "convnext_tiny_s4_seg_20261030_v8.pt",
    "v4.1": CK / "convnext_tiny_s4_seg_20261102_v8_v4.1.pt",
    "v4.2": CK / "convnext_tiny_s4_seg_20261102_v8_v4.2.pt",
    "v5.2": CK / "convnext_tiny_s4_seg_20261118_v5p2_2.pt",
    "v6.1": CK / "convnext_tiny_s4_seg_20261204_v6p1ce.pt",
}
BASELINE = "v5.2"
MASKS = Path(r"D:\masks\masks_training_set_v8\masks")
FROZEN = Path(r"D:\masks\frozen_test_list.txt")
VAL90 = Path(r"D:\masks\validation_set_v1")
IMAGE_SOURCES = {
    "frozen479_v8img": Path(r"D:\masks\masks_training_set_v8\images"),
    "frozen479_run3img": Path(r"D:\masks\experiments\mask_v6_run3\dataset\images"),
}
EVAL_ROOT = Path(r"D:\masks\eval")
OUT = Path(r"D:\code\RPP_mask\Claude outputs\mask_rescore_20261207")
CHANGED_SINCE = time.mktime((2026, 12, 4, 0, 0, 0, 0, 0, -1))


def frozen_names() -> list:
    names = []
    for line in FROZEN.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        n = Path(s.split(",")[0]).name
        names.append(n if n.lower().endswith(".png") else n + ".png")
    return names


def link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_479(tag: str, images: Path, names: list) -> Path:
    root = EVAL_ROOT / tag
    if root.exists():
        shutil.rmtree(root)
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    missing = []
    for n in names:
        im, mk = images / n, MASKS / n
        if not (im.exists() and mk.exists()):
            missing.append(n)
            continue
        link(im, root / "images" / n)
        link(mk, root / "masks" / n)
    print(f"{tag}: {len(names) - len(missing)} of {len(names)} frames"
          + (f"; missing {len(missing)}, e.g. {missing[0]}" if missing else ""))
    return root


def run_compare(data: Path, out: Path) -> Path:
    cmd = [sys.executable, "-m", "rpp_studies.mask_training.compare_mask_models", "--data", str(data),
           "--all-frames", "--models", *[str(p) for p in MODELS.values()], "--out", str(out)]
    print("\n>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return out / "mask_ab_frames.csv"


def iou(r) -> float | None:
    tp, fp, fn = int(r["tp"]), int(r["fp"]), int(r["fn"])
    return tp / (tp + fp + fn) if tp + fp + fn else None


def summarize(tag: str, frames_csv: Path) -> list:
    stem = {p.stem: k for k, p in MODELS.items()}
    rows = list(csv.DictReader(open(frames_csv, newline="")))
    by = defaultdict(dict)
    pooled = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        m = stem.get(r["model"], r["model"])
        by[r["frame"]][m] = r
        for cam in (r["camera"], "all"):
            p = pooled[(cam, m)]
            p[0] += 1
            p[1] += int(r["tp"]); p[2] += int(r["fp"]); p[3] += int(r["fn"])
    md = [f"## {tag} ({len(by)} frames)", "", "| camera | frames | " + " | ".join(MODELS) + " |",
          "|---|---:|" + "---:|" * len(MODELS)]
    cams = sorted({c for c, _ in pooled if c != "all"}) + ["all"]
    for cam in cams:
        cells = []
        for m in MODELS:
            n, tp, fp, fn = pooled.get((cam, m), [0, 0, 0, 0])
            cells.append(f"{tp / max(1, tp + fp + fn):.4f}" if n else "-")
        md.append(f"| {cam} | {pooled[(cam, BASELINE)][0]} | " + " | ".join(cells) + " |")
    md += ["", "Recall / precision of the exclusion (all frames):", ""]
    md.append("| model | recall | precision |\n|---|---:|---:|")
    for m in MODELS:
        n, tp, fp, fn = pooled[("all", m)]
        md.append(f"| {m} | {tp / max(1, tp + fn):.4f} | {tp / max(1, tp + fp):.4f} |")
    md += ["", f"Paired by frame against {BASELINE} (per-frame IoU difference; 4,000 bootstrap draws):", "",
           "| model | mean diff | 95 % interval | median diff | better | worse |", "|---|---:|---|---:|---:|---:|"]
    rng = random.Random(0)
    for m in MODELS:
        if m == BASELINE:
            continue
        d = []
        for f, mm in by.items():
            if m in mm and BASELINE in mm:
                a, b = iou(mm[BASELINE]), iou(mm[m])
                if a is not None and b is not None:
                    d.append(b - a)
        if not d:
            continue
        means = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(4000))
        med = sorted(d)[len(d) // 2]
        md.append(f"| {m} | {sum(d) / len(d):+.4f} | [{means[100]:+.4f}, {means[3899]:+.4f}] | {med:+.4f} | "
                  f"{sum(x > 0 for x in d)} | {sum(x < 0 for x in d)} |")
    return md + [""]


def main() -> int:
    for k, p in MODELS.items():
        if not p.exists():
            raise SystemExit(f"model {k} not found: {p}")
    names = frozen_names()
    changed = [n for n in names if (MASKS / n).exists() and (MASKS / n).stat().st_mtime >= CHANGED_SINCE]
    print(f"frozen list: {len(names)} names; {len(changed)} of their masks changed since 4 Dec 2026")
    if not changed:
        print("  WARNING: no edited mask found in masks_training_set_v8\\masks - were the new masks exported there?")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "masks_changed_since_20261204.txt").write_text("\n".join(changed) + "\n", encoding="utf-8")

    sets = {tag: build_479(tag, img, names) for tag, img in IMAGE_SOURCES.items()}
    sets["val90"] = VAL90
    md = ["# Mask models rescored, 7 Dec 2026", "",
          f"Masks: {MASKS} (479; {len(changed)} changed since 4 Dec) and {VAL90}\\masks (the cleaned validation set).",
          "Exclusion IoU pooled over valid pixels. frozen479_v8img uses the older uncorrected images; frozen479_run3img "
          "the phase-corrected images v6.1 trained on (v3-v5.2 never saw that input). v3 trained on ~360 of the 479 "
          "and v4.x-v6.1 picked epochs on them: val90 is the only fair set.", ""]
    for tag, data in sets.items():
        fcsv = run_compare(data, OUT / tag)
        md += summarize(tag, fcsv)
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nwritten: {OUT / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
