"""Add frames to a validation set without touching what is already there (7 Dec 2026, validation set v2).

Christian, 7 Dec 2026 16:14: "I added 30 images to D:\\masks\\validation_set_v2\\images. find 80 more from the
rover_blocks_f3 data that are not in the training set. the zcam images do not need to be at different zooms like the
last selection."

    python -m rpp_studies.mask_training.validation_add --set D:\\masks\\validation_set_v2
        --selection D:\\masks\\validation_set_v2\\selection_add80.csv --pds D:\\data\\m2020 --models <ckpt> <ckpt> ...

1. The frames of ``--selection`` (made in the cloud session from the freeze-3 blocks' project.json files; columns as
   validation_set.write_selection) are made from the archive like every validation frame (validation_set.build).
2. Every image already in ``<set>\\images`` with no mask in ``<set>\\masks`` (the 30 added by hand) gets the models'
   guess too, from its own image file.
3. All of it is written to ``<set>\\_add`` first, then copied into the set: images\\, masks\\ and masks_auto\\ files
   that are already there are never replaced (cleaned masks and hand-placed images stay); review panels stay in
   ``_add\\review``; ``_add\\manifest.csv`` lists the new frames (most disagreement first).
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from rpp_studies.mask_training import validation_set as vs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, help="the validation set folder (images\\, masks\\)")
    ap.add_argument("--selection", required=True, help="selection CSV of the frames to add")
    ap.add_argument("--pds", default=r"D:\data\m2020")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--stage", default="_add", help="working folder inside the set (one per batch: review panels and "
                                                     "manifest of that batch)")
    ap.add_argument("--training", nargs="*", default=[r"D:\masks\masks_training_set_v8"],
                    help="training set(s): a frame whose mask is in one of them is skipped (gets no mask, so it is "
                         "never scored); 7 Dec 2026: four hand-added frames were training frames")
    a = ap.parse_args(argv)
    in_training = {s.upper() for t in a.training for s in vs.training_names(Path(t))}
    vset = Path(a.set)
    stage = vset / a.stage
    frames = []
    for r in csv.DictReader(open(a.selection, newline="", encoding="utf-8")):
        k = vs.frame_key(r["stem"])
        if r["stem"].upper() in in_training:
            print(f"  skipped (a training frame): {r['stem']}")
            continue
        if k is None:
            print(f"  skipped (name not understood): {r['stem']}")
            continue
        c = dict(k)
        for key in ("lmst_h", "sun_el_deg", "look_el_deg"):
            c[key] = float(r[key]) if r.get(key) not in (None, "") else None
        c.update(block=r.get("block"), near_training=False, source=None)
        frames.append(c)
    have_mask = {p.stem for p in (vset / "masks").glob("*.png")}
    hand = []
    for p in sorted((vset / "images").glob("*.png")):
        if p.stem in have_mask:
            continue
        if p.stem.upper() in in_training:
            print(f"  skipped (a training frame - delete it from the set): {p.name}")
            continue
        k = vs.frame_key(p.stem) or {"stem": p.stem, "stratum": "?", "eye": None, "sol": None, "station": "",
                                     "group": "", "pair": "", "base": p.stem.upper()}
        hand.append(dict(k, mission="FILE", source=str(p), lmst_h=None, sun_el_deg=None, look_el_deg=None,
                         block="added by hand", near_training=False))
    print(f"{len(frames)} selected frames to make; {len(hand)} hand-added images without a mask")
    index = None
    if any(c["mission"] == "M2020" for c in frames):
        from rpp_studies.mask_training.dataset import index_pds
        print(f"indexing {a.pds} ...", flush=True)
        index = index_pds(a.pds)
    res = vs.build(frames + hand, stage, a.models, index, a.device, force=False)
    copied = {"images": 0, "masks": 0, "masks_auto": 0}
    for d in copied:
        (vset / d).mkdir(exist_ok=True)
        for f in (stage / d).glob("*.png"):
            dst = vset / d / f.name
            if not dst.exists():
                shutil.copy2(f, dst)
                copied[d] += 1
    print(f"made {len(res['rows'])}, failed {len(res['failed'])}; copied into {vset}: {copied}")
    for s, why in res["failed"].items():
        print(f"  failed: {s}: {why}")
    print(f"review panels: {stage / 'review'} (most disagreement first); list: {stage / 'manifest.csv'}")
    return 0 if res["rows"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
