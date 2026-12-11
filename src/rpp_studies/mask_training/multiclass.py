"""Training the six-class rover-image model (rpp.mask.multiclass); from rpi's ``mc_convnext.py`` (11 Dec 2026).

  python -m rpp_studies.mask_training.multiclass convert --export ZIP [ZIP ...] --sets SET [SET ...] --train D:/masks/masks_training_set_v8 --out DIR
  python -m rpp_studies.mask_training.multiclass baseline --model mc_init.pt --set D:/masks/masks_training_set_v8
  python -m rpp_studies.mask_training.multiclass train --init mc_init.pt --hand LABELS --set D:/masks/masks_training_set_v8 --out DIR
  python -m rpp_studies.mask_training.multiclass disagree --model DIR/best.pt --labels OTHER_LABELS --set ... --out disagree.csv

Training (unchanged from rpi's all80 run of 11 Dec 2026):
  * class-balanced cross-entropy on hand-labeled pixels (codes 1-5; 0 and 255 ignored);
  * a side loss on every frame of the binary set (BCE of log P(keep) - log P(mask) against the binary label), which
    holds the keep/mask boundary at the starting model's quality while the hand labels teach the split inside each side;
  * optional weak labels (only classes whose precision was measured high, e.g. rule sky), weighted;
  * held-out frames are whole observation sequences; each epoch reports per-class recall / precision on them and the
    side IoU on binary frames; an epoch whose side IoU drops more than ``--max-side-drop`` below the start is never
    kept as best.
Nothing is written into a training set.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from rpp.mask import multiclass as mc


def _read_rgb(p: Path) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB"))


def _read_gray(p: Path, shape=None) -> np.ndarray:
    from PIL import Image
    im = Image.open(p)
    a = np.asarray(im.convert("L") if im.mode not in ("L", "P") else im)
    if shape is not None and a.shape != tuple(shape):
        a = np.asarray(Image.fromarray(a).resize((shape[1], shape[0]), Image.NEAREST))
    return a


def side_iou(model, card: Dict[str, Any], set_dir: Path, stems: Sequence[str]) -> Optional[float]:
    """Exclusion IoU of the model's keep/mask side against the binary labels (as RPP scores masks), no-data left out."""
    inter = union = 0
    thr = mc.threshold_of(card)
    for s in stems:
        rgb = _read_rgb(set_dir / "images" / f"{s}.png")
        b = _read_gray(set_dir / "masks" / f"{s}.png", rgb.shape[:2]) > 127
        k = 1 / (1 + np.exp(-mc.side_logit(mc.logits(model, card, rgb)))) > thr
        nod = mc.nodata_mask(rgb)
        inter += int((~b & ~k & ~nod).sum())
        union += int(((~b | ~k) & ~nod).sum())
    return round(inter / max(1, union), 4) if stems else None


def side_frames(set_dir: Path, n: int, seed: int) -> List[str]:
    all_m = sorted(p.stem for p in (set_dir / "masks").glob("*.png"))
    return random.Random(seed + 1).sample(all_m, min(n, len(all_m)))


def evaluate_held(model, card, stems, hand: Path, set_dir: Path, n_side: int, seed: int) -> Dict[str, Any]:
    from PIL import Image
    model.eval()
    pairs = [(_read_rgb(set_dir / "images" / f"{s}.png"), np.asarray(Image.open(hand / f"{s}.png"))) for s in stems]
    res = mc.evaluate(model, card, pairs, list(stems))
    if n_side:
        pick = side_frames(set_dir, n_side, seed)
        res["side_iou"] = side_iou(model, card, set_dir, pick)
        res["side_frames"] = len(pick)
        base = (card.get("side_iou_at_init") or {}).get(str(len(pick)))
        res["side_iou_drop"] = round(base - res["side_iou"], 4) if base is not None else None
    return res


# ------------------------------------------------------------------------------------------------- CVAT exports
# 11 Dec 2026 (Christian: "For some reason the mast boom class is not training"): in the CVAT exports every boom mask
# lies inside a hardware mask (98-100 % of its pixels; task 3: 18 frames), all at z_order 0, and rpi's converter drew
# the shapes in file order, the last one winning - so the arm was boom in some frames and hardware in others (task 3:
# hardware drawn after boom in 8 of 18).  Here the classes are drawn in a fixed order, the more specific on top.
DRAW_ORDER = ("terrain", "sky", "rover_shadow", "hardware", "boom")
NAMES = {"no_data": 0, "hardware": 1, "boom": 2, "rover_shadow": 3, "terrain": 4, "sky": 5}


def _rle_mask(el, W: int, H: int) -> np.ndarray:
    """A CVAT 1.1 ``<mask>`` (rle over its box, row-major, starting with 0s) on a W x H canvas."""
    rle = [int(x) for x in el.get("rle").split(",")]
    left, top, w, h = (int(float(el.get(k))) for k in ("left", "top", "width", "height"))
    flat = np.zeros(w * h, bool)
    p, v = 0, False
    for n in rle:
        flat[p:p + n] = v
        p += n
        v = not v
    m = np.zeros((H, W), bool)
    m[top:top + h, left:left + w] = flat.reshape(h, w)[: max(0, H - top), : max(0, W - left)]
    return m


def _shape_mask(el, W: int, H: int) -> Optional[np.ndarray]:
    import cv2
    if el.tag == "mask":
        return _rle_mask(el, W, H)
    if el.tag == "polygon":
        pts = np.array([[float(v) for v in xy.split(",")] for xy in el.get("points").split(";")], np.float32)
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
        return m.astype(bool)
    return None                                   # boxes, lines and points are not labels here (reported)


def rasterize_cvat(image_el, include: np.ndarray, nodata: np.ndarray, out_hw) -> tuple:
    """One CVAT ``<image>`` -> (labels uint8 at ``out_hw``, record).  Classes drawn in :data:`DRAW_ORDER`; a class lands
    only on its own side of the binary label ``include`` (keep = terrain + sky); no-data pixels 0; the rest 255."""
    import cv2
    W, H = int(image_el.get("width")), int(image_el.get("height"))
    masks: Dict[str, np.ndarray] = {}
    skipped = 0
    for el in image_el:
        name = el.get("label")
        if name not in NAMES or name == "no_data":
            continue
        m = _shape_mask(el, W, H)
        if m is None:
            skipped += 1
            continue
        masks[name] = masks.get(name, np.zeros((H, W), bool)) | m
    oh, ow = out_hw
    lab = np.full((oh, ow), mc.UNK, np.uint8)
    rec: Dict[str, Any] = {"shapes_skipped": skipped, "side_conflict_px": 0}
    if "boom" in masks and "hardware" in masks:
        rec["boom_inside_hardware"] = round(float((masks["boom"] & masks["hardware"]).sum()) / max(1, int(masks["boom"].sum())), 3)
    for name in DRAW_ORDER:
        if name not in masks:
            continue
        m = cv2.resize(masks[name].astype(np.uint8), (ow, oh), interpolation=cv2.INTER_NEAREST).astype(bool)
        code = NAMES[name]
        side = ~include if code in (1, 2, 3) else include
        rec["side_conflict_px"] += int((m & ~side & ~nodata).sum())
        lab[m & side] = code
    lab[nodata] = 0
    for name, code in NAMES.items():
        if code:
            rec[f"{name}_px"] = int((lab == code).sum())
    return lab, rec


def cmd_convert(a) -> Dict[str, Any]:
    """CVAT exports (zip or xml) -> one label map per frame (codes 0-5, 255 unlabeled) at the training image's size.
    Each export's frames are found in the given sets' manifest.csv by file name; images and binary masks come from
    ``--train`` (masks_training_set_v8).  Writes ``<out>/labels``, ``<out>/preview`` and ``<out>/report.csv``."""
    import csv
    import io
    import zipfile
    import xml.etree.ElementTree as ET
    from PIL import Image
    man = {}
    for sd in a.sets:
        f = Path(sd) / "manifest.csv"
        if f.is_file():
            for r in csv.DictReader(open(f, encoding="utf-8")):
                man[r["file"]] = r
    out = Path(a.out)
    for d in ("labels", "preview"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rows = []
    unmatched = 0
    for ex in a.export:
        p = Path(ex)
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                name = next(n for n in z.namelist() if n.lower().endswith(".xml"))
                root = ET.parse(io.BytesIO(z.read(name))).getroot()
        else:
            root = ET.parse(p).getroot()
        for im in root.iter("image"):
            fname = Path(im.get("name")).name
            r = man.get(fname)
            if r is None:
                unmatched += 1
                continue
            if not len(list(im)):
                continue
            stem = r["stem"]
            rgb = _read_rgb(Path(a.train) / "images" / f"{stem}.png")
            inc = _read_gray(Path(a.train) / "masks" / f"{stem}.png", rgb.shape[:2]) > 127
            nod = mc.nodata_mask(rgb)
            lab, rec = rasterize_cvat(im, inc, nod, rgb.shape[:2])
            Image.fromarray(lab).save(out / "labels" / f"{stem}.png")
            pv = Image.fromarray(mc.colorize(rgb, lab))
            pv.thumbnail((1200, 1200))
            pv.save(out / "preview" / f"{stem}.jpg", quality=85)
            rows.append({"stem": stem, "export": p.name, "camera": mc.camera_of(stem), **rec})
    if not rows:
        raise SystemExit("no labeled frame of the exports matched a manifest")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("stem", "export", "camera"), k))
    with open(out / "report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    by_cam: Dict[str, Dict[str, int]] = {}
    for r in rows:
        c = by_cam.setdefault(r["camera"], {})
        for n, code in NAMES.items():
            if code and r.get(f"{n}_px"):
                c[n] = c.get(n, 0) + 1
    return {"frames": len(rows), "unmatched_images": unmatched, "frames_with_class_by_camera": by_cam,
            "boom_px": sum(r.get("boom_px", 0) for r in rows), "out": str(out),
            "boom_inside_hardware_median": float(np.median([r["boom_inside_hardware"] for r in rows if "boom_inside_hardware" in r]))
            if any("boom_inside_hardware" in r for r in rows) else None}



def cmd_baseline(a) -> Dict[str, Any]:
    """The starting model's side IoU, stored in its card so epochs can be compared."""
    model, card = mc.load(a.model, mc._device(a.device))
    pick = side_frames(Path(a.set), a.side_frames, a.seed)
    v = side_iou(model, card, Path(a.set), pick)
    card.setdefault("side_iou_at_init", {})[str(len(pick))] = v
    Path(a.model).with_suffix(".json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    return {"model": a.model, "side_iou": v, "side_frames": len(pick)}


def cmd_train(a) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from PIL import Image
    dev = mc._device(a.device)
    model, card = mc.load(a.init, dev)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    set_dir, hand_dir = Path(a.set), Path(a.hand)
    stems = [p.stem for p in sorted(hand_dir.glob("*.png")) if (set_dir / "images" / p.name).is_file()]
    if not stems:
        raise SystemExit(f"no hand label maps in {hand_dir} with an image in {set_dir / 'images'}")
    fit_s, held_s = mc.grouped_holdout(stems, a.holdout, a.seed)
    weak: Dict[str, Any] = {}
    if a.weak:
        codes = [mc.CLASSES.index(c) + 1 for c in a.weak_classes.split(",")]
        for p in Path(a.weak).glob("*.png"):
            if p.stem not in held_s and (set_dir / "images" / p.name).is_file():
                weak[p.stem] = (p, codes)
    all_bin = sorted(p.stem for p in (set_dir / "masks").glob("*.png") if p.stem not in held_s)
    counts = np.zeros(5, np.int64)
    cache = {}
    for s in fit_s:
        lab = np.asarray(Image.open(hand_dir / f"{s}.png"))
        cache[s] = lab
        for i in range(5):
            counts[i] += int((lab == i + 1).sum())
    w_np = mc.class_weights(counts)
    for item in a.boost or []:                               # e.g. boom=3: that class's weight times 3
        k, v = item.split("=")
        w_np[mc.CLASSES.index(k)] *= float(v)
    cw = torch.from_numpy(w_np).to(dev)
    UNK = mc.UNK

    def sample(stem: str, src: str):
        wt = None
        rgb = _read_rgb(set_dir / "images" / f"{stem}.png")
        x, nhw = mc.prep(rgb, card)
        binm = _read_gray(set_dir / "masks" / f"{stem}.png", rgb.shape[:2])
        nod = mc.nodata_mask(rgb)
        side = np.where(nod, UNK, (binm > 127).astype(np.uint8)).astype(np.uint8)
        if src == "hand":
            lab = cache.get(stem)
            if lab is None:
                lab = np.asarray(Image.open(hand_dir / f"{stem}.png"))
            lab = np.where((lab >= 1) & (lab <= 5), lab, UNK).astype(np.uint8)
        elif src == "weak":
            p, codes = weak[stem]
            w = np.asarray(Image.open(p))
            lab = np.where(np.isin(w, codes), w, UNK).astype(np.uint8)
            cp = p.parent.parent / "confidence" / p.name
            if cp.is_file():
                conf = _read_gray(cp)
                lab = np.where(conf >= a.weak_min_conf * 255, lab, UNK).astype(np.uint8)
                wt = mc.prep_label(conf, card, nhw, fill=0).astype(np.float32) / 255.0
        else:
            lab = np.full(rgb.shape[:2], UNK, np.uint8)
        y = mc.prep_label(lab, card, nhw)
        sd = mc.prep_label(side, card, nhw)
        if wt is None:
            wt = np.where(y != UNK, 1.0 if src == "hand" else a.weak_weight, 0.0).astype(np.float32)
        else:
            wt = wt * a.weak_weight
        if random.random() < 0.5:                              # horizontal flip
            x, y, sd, wt = x[:, :, ::-1].copy(), y[:, ::-1].copy(), sd[:, ::-1].copy(), wt[:, ::-1].copy()
        return x, y, sd, wt

    p_bb = [p for n, p in model.named_parameters() if n.startswith("bb.")]
    p_hd = [p for n, p in model.named_parameters() if not n.startswith("bb.")]
    opt = torch.optim.AdamW([{"params": p_bb, "lr": a.lr * a.bb_lr_mult}, {"params": p_hd, "lr": a.lr}], weight_decay=0.01)
    total = a.epochs * a.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr * a.bb_lr_mult, a.lr], total_steps=total,
                                                pct_start=min(0.3, max(0.1, 3.0 / max(total, 1))))
    hist: List[Dict[str, Any]] = []
    best = None
    t0 = time.time()
    rng = random.Random(a.seed)
    for ep in range(1, a.epochs + 1):
        frozen = ep <= a.freeze_epochs
        for p in p_bb:
            p.requires_grad_(not frozen)
        model.train()
        tot = {"ce": 0.0, "side": 0.0, "n": 0}
        for _ in range(a.steps):
            batch = []
            for _k in range(a.batch):
                r = rng.random()
                if r < a.hand_share:
                    batch.append(sample(rng.choice(fit_s), "hand"))
                elif weak and r < a.hand_share + a.weak_share:
                    batch.append(sample(rng.choice(list(weak)), "weak"))
                else:
                    batch.append(sample(rng.choice(all_bin), "binary"))
            x = torch.from_numpy(np.stack([b[0] for b in batch])).to(dev)
            y = torch.from_numpy(np.stack([b[1] for b in batch]).astype(np.int64)).to(dev)
            sd = torch.from_numpy(np.stack([b[2] for b in batch]).astype(np.int64)).to(dev)
            pw = torch.from_numpy(np.stack([b[3] for b in batch])).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                z = model(x)
            z = z.float()
            yy = torch.where(y == UNK, torch.full_like(y, -100), y - 1)
            if (yy >= 0).any():
                pix = F.cross_entropy(z, yy, weight=cw, ignore_index=-100, reduction="none")
                ce = (pix * pw).sum() / (pw * (yy >= 0)).sum().clamp_min(1e-6)
            else:
                ce = z.sum() * 0
            sl = mc.side_logit_torch(z)[:, 0]
            ok = sd != UNK
            side = F.binary_cross_entropy_with_logits(sl[ok], sd[ok].float()) if ok.any() else z.sum() * 0
            loss = ce + a.side_weight * side
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot["ce"] += float(ce.detach())
            tot["side"] += float(side.detach())
            tot["n"] += 1
        ev = evaluate_held(model, card, held_s, hand_dir, set_dir, a.side_frames, a.seed)
        rec = {"epoch": ep, "backbone_frozen": frozen, "ce": round(tot["ce"] / max(1, tot["n"]), 4),
               "side_loss": round(tot["side"] / max(1, tot["n"]), 4), "held_out": ev,
               "minutes": round((time.time() - t0) / 60, 1)}
        hist.append(rec)
        print(json.dumps({"epoch": ep, "ce": rec["ce"], "side": rec["side_loss"], "mean_recall": ev.get("mean_recall"),
                          "side_iou": ev.get("side_iou")}), flush=True)
        c = dict(card, trained_epochs=ep, held_out_frames=held_s, fit_frames=fit_s, history=hist)
        mc.save(model, c, out / "last.pt")
        score = ev.get("mean_recall") or 0.0
        if ev.get("side_iou_drop") is not None and ev["side_iou_drop"] > a.max_side_drop:
            score -= 1.0
        if best is None or score > best[0]:
            best = (score, ep)
            mc.save(model, c, out / "best.pt")
    res = {"out": str(out), "device": dev, "fit_frames": len(fit_s), "held_out_frames": held_s,
           "binary_frames": len(all_bin), "weak_frames": len(weak),
           "class_weights": dict(zip(mc.CLASSES, [round(float(v), 3) for v in cw.cpu()])),
           "best_epoch": best[1] if best else None, "history": hist,
           "note": "held-out scores come from sequences the model never trained on; few frames per class: read the counts"}
    (out / "train.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def disagreement(model_lab: np.ndarray, other: np.ndarray, conf: np.ndarray, min_conf: float = 0.8) -> Dict[str, Any]:
    """Where the model is confident and another labelling says another class (0 / 255 in either skipped)."""
    ok = (model_lab >= 1) & (model_lab <= 5) & (other >= 1) & (other <= 5)
    sure = ok & (conf >= min_conf)
    dis = sure & (model_lab != other)
    pairs = {}
    if dis.any():
        t = other[dis].astype(np.int64) * 10 + model_lab[dis].astype(np.int64)
        v, c = np.unique(t, return_counts=True)
        pairs = {f"{mc.CLASSES[k // 10 - 1]}->{mc.CLASSES[k % 10 - 1]}": int(n)
                 for k, n in sorted(zip(v, c), key=lambda x: -x[1])[:5]}
    return {"labeled_frac": round(float(ok.mean()), 4), "confident_frac": round(float(sure.mean()), 4),
            "disagree_frac": round(float(dis.sum()) / max(1, int(sure.sum())), 4), "top_pairs": pairs}


def cmd_disagree(a) -> Dict[str, Any]:
    """Frames where the model confidently disagrees with another labelling: candidates for the next CVAT batch."""
    import csv
    from PIL import Image
    model, card = mc.load(a.model, mc._device(a.device))
    rows = []
    for p in sorted(Path(a.labels).glob("*.png")):
        img = Path(a.set) / "images" / p.name
        if not img.is_file():
            continue
        rgb = _read_rgb(img)
        lab, conf = mc.predict_labels(rgb, model, card)
        rows.append({"stem": p.stem, "sequence": mc.sequence_of(p.stem),
                     **disagreement(lab, np.asarray(Image.open(p)), conf, a.min_conf)})
    rows.sort(key=lambda r: -r["disagree_frac"])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["stem", "sequence", "disagree_frac", "confident_frac", "labeled_frac", "top_pairs"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "top_pairs": json.dumps(r["top_pairs"])})
    return {"frames": len(rows), "file": str(out), "top": rows[:8]}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rpp_studies.mask_training.multiclass", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baseline")
    b.add_argument("--model", required=True)
    b.add_argument("--set", default="D:/masks/masks_training_set_v8")
    b.add_argument("--side-frames", type=int, default=60)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--device", default="auto")
    t = sub.add_parser("train")
    t.add_argument("--init", required=True)
    t.add_argument("--hand", required=True)
    t.add_argument("--set", default="D:/masks/masks_training_set_v8")
    t.add_argument("--weak")
    t.add_argument("--weak-classes", default="sky")
    t.add_argument("--weak-weight", type=float, default=0.3)
    t.add_argument("--weak-min-conf", type=float, default=0.5)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--steps", type=int, default=150)
    t.add_argument("--batch", type=int, default=2)
    t.add_argument("--hand-share", type=float, default=0.5)
    t.add_argument("--weak-share", type=float, default=0.0)
    t.add_argument("--side-weight", type=float, default=1.0)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--bb-lr-mult", type=float, default=0.1)
    t.add_argument("--freeze-epochs", type=int, default=2)
    t.add_argument("--holdout", type=float, default=0.25)
    t.add_argument("--side-frames", type=int, default=60)
    t.add_argument("--max-side-drop", type=float, default=0.01)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--boost", nargs="*", default=[], metavar="CLASS=FACTOR",
                   help="multiply a class's loss weight (e.g. boom=3)")
    t.add_argument("--device", default="auto")
    c = sub.add_parser("convert", help="CVAT exports to label maps, classes in a fixed order (boom over hardware)")
    c.add_argument("--export", nargs="+", required=True, help="CVAT for images 1.1 exports (.zip or .xml)")
    c.add_argument("--sets", nargs="+", required=True, help="the label sets whose manifest.csv names the frames")
    c.add_argument("--train", default="D:/masks/masks_training_set_v8")
    c.add_argument("--out", required=True)
    d = sub.add_parser("disagree")
    d.add_argument("--model", required=True)
    d.add_argument("--labels", required=True)
    d.add_argument("--set", default="D:/masks/masks_training_set_v8")
    d.add_argument("--min-conf", type=float, default=0.8)
    d.add_argument("--out", required=True)
    d.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    res = {"baseline": cmd_baseline, "train": cmd_train, "disagree": cmd_disagree, "convert": cmd_convert}[a.cmd](a)
    print(json.dumps({"ok": True, "result": res}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
