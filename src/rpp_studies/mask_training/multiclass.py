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


def geometry_reader(folder, table=None) -> Any:
    """1.1.4: stem -> the frame's geometry (``<folder>/<stem>.npz``, made by the ``geometry`` command) or None; with a
    :class:`rpp.mask.geometry_maps.PriorTable` its lookup prior too - without the frame's own sequence when that
    sequence is in the table (a training frame), from the whole table otherwise (a held-out frame)."""
    if not folder:
        return None
    from rpp.mask import geometry_maps as gm
    d = Path(folder)

    def read(stem: str):
        g = gm.load(d / f"{stem}.npz")
        if g is not None and table is not None:
            g["prior"] = table.lookup(g, mc.sequence_of(stem))
        return g
    return read


def splits(set_dir: Path, hand_dir: Path, holdout: float, seed: int, holdout_from: Optional[str],
           held_binary: float) -> Dict[str, List[str]]:
    """The frames of a run: the hand-labeled ones fitted and held out (``holdout_from``: the ``held_out_frames`` of
    another run's card, to compare on the same frames), and the binary frames held out for the side IoU -
    ``held_binary`` of the Navcam and Mastcam-Z sequences (as rpi's geometry probe: whole sequences, seed 0), without
    the sequences that have fitted hand labels.  ``binary_fit``: the binary frames training may use - none of a
    held-out sequence, hand or binary."""
    stems = [p.stem for p in sorted(hand_dir.glob("*.png")) if (set_dir / "images" / p.name).is_file()]
    if holdout_from:
        hs = set(json.loads(Path(holdout_from).read_text(encoding="utf-8")).get("held_out_frames") or [])
        if not hs:
            raise SystemExit(f"{holdout_from} names no held_out_frames")
        fit_s, held_s = [s for s in stems if s not in hs], [s for s in stems if s in hs]
    else:
        fit_s, held_s = mc.grouped_holdout(stems, holdout, seed)
    all_m = sorted(p.stem for p in (set_dir / "masks").glob("*.png"))
    fit_seq, held_seq = {mc.sequence_of(s) for s in fit_s}, {mc.sequence_of(s) for s in held_s}
    held_bin: List[str] = []
    if held_binary > 0:
        _, hb = mc.grouped_holdout([s for s in all_m if s[:1].upper() in "NZ"], held_binary, 0)
        held_bin = [s for s in hb if mc.sequence_of(s) not in fit_seq]
    out_seq = held_seq | {mc.sequence_of(s) for s in held_bin}
    return {"stems": stems, "fit": fit_s, "held": held_s, "held_binary": held_bin,
            "binary_fit": [s for s in all_m if s not in set(held_s) and mc.sequence_of(s) not in out_seq]}


def side_iou(model, card: Dict[str, Any], set_dir: Path, stems: Sequence[str], geo: Any = None,
             by_group: bool = False) -> Any:
    """Exclusion IoU of the model's keep/mask side against the binary labels (as RPP scores masks), no-data left out.
    ``by_group``: {"all": IoU, "frames": n, camera group: {"iou", "frames"}}."""
    if by_group:
        groups: Dict[str, List[str]] = {}
        for s in stems:
            groups.setdefault(s[:2].upper(), []).append(s)
        acc = {g: _side_counts(model, card, set_dir, ss, geo) for g, ss in sorted(groups.items())}
        ti, tu = sum(v[0] for v in acc.values()), sum(v[1] for v in acc.values())
        return {"all": round(ti / max(1, tu), 4), "frames": len(stems),
                **{g: {"iou": round(i / max(1, u), 4), "frames": len(groups[g])} for g, (i, u) in acc.items()}}
    i, u = _side_counts(model, card, set_dir, stems, geo)
    return round(i / max(1, u), 4) if stems else None


def _side_counts(model, card, set_dir: Path, stems: Sequence[str], geo: Any = None) -> tuple:
    inter = union = 0
    thr = mc.threshold_of(card)
    for s in stems:
        rgb = _read_rgb(set_dir / "images" / f"{s}.png")
        b = _read_gray(set_dir / "masks" / f"{s}.png", rgb.shape[:2]) > 127
        k = 1 / (1 + np.exp(-mc.side_logit(mc.logits(model, card, rgb, geo=geo(s) if geo else None)))) > thr
        nod = mc.nodata_mask(rgb)
        inter += int((~b & ~k & ~nod).sum())
        union += int(((~b | ~k) & ~nod).sum())
    return inter, union


def side_frames(set_dir: Path, n: int, seed: int) -> List[str]:
    all_m = sorted(p.stem for p in (set_dir / "masks").glob("*.png"))
    return random.Random(seed + 1).sample(all_m, min(n, len(all_m)))


def evaluate_held(model, card, stems, hand: Path, set_dir: Path, n_side: int, seed: int, geo: Any = None) -> Dict[str, Any]:
    from PIL import Image
    model.eval()
    pairs = [(_read_rgb(set_dir / "images" / f"{s}.png"), np.asarray(Image.open(hand / f"{s}.png"))) for s in stems]
    res = mc.evaluate(model, card, pairs, list(stems), geo)
    if n_side:
        pick = side_frames(set_dir, n_side, seed)
        res["side_iou"] = side_iou(model, card, set_dir, pick, geo)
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
    sp = splits(set_dir, hand_dir, a.holdout, a.seed, a.holdout_from, a.held_binary)
    stems, fit_s, held_s = sp["stems"], sp["fit"], sp["held"]
    if not stems or not fit_s:
        raise SystemExit(f"no hand label maps in {hand_dir} with an image in {set_dir / 'images'}")
    # 1.1.4: the geometry input (Christian, 11 Dec 2026, 15:00) - per-pixel maps, the camera embedding, the lookup prior
    geo_of = None
    groups = list(a.geometry_groups or [])
    if a.geometry:
        from rpp.mask import geometry_maps as gm
        table = None
        if "prior" in groups:
            if not a.prior_table:
                raise SystemExit("the prior group needs --prior-table (the prior command makes it)")
            table = gm.PriorTable.load(a.prior_table)
            leak = {mc.sequence_of(s) for s in held_s + sp["held_binary"]} & set(table.sequences)
            if leak:
                raise SystemExit(f"the prior table holds {len(leak)} held-out sequences (e.g. {sorted(leak)[:3]}): "
                                 "make it again with this run's split")
        geo_of = geometry_reader(a.geometry, table)
        if a.init_imagenet and a.pretrained_file == "auto":   # 1.1.4: find the ImageNet weights (and say where it looked)
            from rpp.mask.model import find_pretrained_file
            a.pretrained_file, tried = find_pretrained_file(card.get("backbone") or "convnext_tiny")
            print(json.dumps({"imagenet_weights": a.pretrained_file, "tried": tried}), flush=True)
            if not a.pretrained_file:
                raise SystemExit("no ImageNet weights found (see 'tried'); put timm's model.safetensors of "
                                 "convnext_tiny.fb_in22k at D:\\code\\RPP_mask\\checkpoints\\convnext_tiny.fb_in22k.safetensors "
                                 "or set RPP_IMAGENET_WEIGHTS")
        if a.init_imagenet:                                    # mask v6.5: a fresh ConvNeXt; v5.2's card only for the input
            model, card = mc.fresh(card, groups, not a.no_camera_embedding, a.prior_start, a.pretrained_file, dev,
                                   stride2=a.stride2, spare=a.spare_classes)
        else:
            if a.prior_start or a.stride2 or a.spare_classes:
                raise SystemExit("--prior-start, --stride2 and --spare-classes go with --init-imagenet (a new head)")
            model, card = mc.add_geometry(model, card, groups, not a.no_camera_embedding, dev)
        missing = [s for s in fit_s + held_s if gm.load(Path(a.geometry) / f"{s}.npz") is None]
        if missing:
            print(json.dumps({"warning": f"{len(missing)} hand-labeled frames have no geometry file", "first": missing[:5]}), flush=True)
    elif a.init_imagenet:
        raise SystemExit("--init-imagenet needs --geometry (mask v6.5 is the geometry model)")
    weak: Dict[str, Any] = {}
    if a.weak:
        codes = [mc.CLASSES.index(c) + 1 for c in a.weak_classes.split(",")]
        for p in Path(a.weak).glob("*.png"):
            if p.stem not in held_s and (set_dir / "images" / p.name).is_file():
                weak[p.stem] = (p, codes)
    all_bin = sp["binary_fit"]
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
    n_out = len(card.get("classes") or mc.CLASSES)
    if n_out > len(w_np):                                     # spare outputs (codes 6, 7): no label yet; weight 1
        w_np = np.concatenate([w_np, np.ones(n_out - len(w_np), w_np.dtype)])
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
            lab = np.where((lab >= 1) & (lab <= n_out), lab, UNK).astype(np.uint8)   # codes 6, 7: spare outputs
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
        fl = random.random() < 0.5                             # horizontal flip
        if fl:
            x, y, sd, wt = x[:, :, ::-1].copy(), y[:, ::-1].copy(), sd[:, ::-1].copy(), wt[:, ::-1].copy()
        g, grp, hf = None, 0, 0.0
        if geo_of is not None:                                 # the maps go the image's way: resized onto the canvas, and
            names = card.get("geometry_maps") or []            # flipped with it (ray_y negated, left and right swapped)
            fr = geo_of(stem)
            g = np.zeros((len(names), -(-x.shape[1] // 4), -(-x.shape[2] // 4)), np.float32)
            if fr is not None:
                grp, hf = int(fr["group"]), float(fr["log_hfov"])
                if names:
                    g = gm.view(gm.select(fr, names), rgb.shape[:2], nhw, None, x.shape[1:])
                    if card.get("geometry_nodata_blank"):        # no data: no geometry (1.1.4.dev1)
                        g = gm.blank_nodata(g, mc.prep_label(nod.astype(np.uint8), card, nhw, fill=1))
                    if fl:
                        g = gm.flip(g, names)
                if fl:
                    grp = gm.flip_group(grp)
        return x, y, sd, wt, g, grp, hf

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
            gg = cc = None
            if geo_of is not None:
                if card.get("geometry_maps"):
                    gg = torch.from_numpy(np.stack([b[4] for b in batch])).to(dev)
                if card.get("camera_groups"):
                    cc = (torch.tensor([b[5] for b in batch], device=dev), torch.tensor([b[6] for b in batch], device=dev))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                z = model(x, None, gg, cc)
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
        ev = evaluate_held(model, card, held_s, hand_dir, set_dir, a.side_frames, a.seed, geo_of)
        rec = {"epoch": ep, "backbone_frozen": frozen, "ce": round(tot["ce"] / max(1, tot["n"]), 4),
               "side_loss": round(tot["side"] / max(1, tot["n"]), 4), "held_out": ev,
               "minutes": round((time.time() - t0) / 60, 1)}
        hist.append(rec)
        print(json.dumps({"epoch": ep, "ce": rec["ce"], "side": rec["side_loss"], "mean_recall": ev.get("mean_recall"),
                          "side_iou": ev.get("side_iou")}), flush=True)
        c = dict(card, trained_epochs=ep, held_out_frames=held_s, fit_frames=fit_s, history=hist)
        mc.save(model, c, out / "last.pt")
        score = ev.get("mean_recall") or 0.0
        if a.init_imagenet:                                    # a fresh model: the side counts as much as the classes
            score = 0.5 * score + 0.5 * (ev.get("side_iou") or 0.0)
        elif ev.get("side_iou_drop") is not None and ev["side_iou_drop"] > a.max_side_drop:
            score -= 1.0
        if best is None or score > best[0]:
            best = (score, ep)
            mc.save(model, c, out / "best.pt")
    res = {"out": str(out), "device": dev, "fit_frames": len(fit_s), "held_out_frames": held_s,
           "binary_frames": len(all_bin), "weak_frames": len(weak),
           "class_weights": dict(zip(card.get("classes") or mc.CLASSES, [round(float(v), 3) for v in cw.cpu()])),
           "best_epoch": best[1] if best else None, "history": hist,
           "note": "held-out scores come from sequences the model never trained on; few frames per class: read the counts"}
    res["geometry"] = {"maps": card.get("geometry_maps"), "camera_embedding": bool(card.get("camera_groups")),
                       "stride2": bool(card.get("stride2")), "spare_classes": card.get("spare_classes") or [],
                       "prior_start": bool(card.get("prior_start")), "init": card.get("init_from")}
    if getattr(model, "prior_start", None):
        res["prior_scale"] = round(float(model.prior_scale.detach().cpu()), 4)
    (out / "train.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if best:                                                   # the report of the best epoch: per class and camera on the
        bm, bc = mc.load(out / "best.pt", dev)                 # held-out hand frames; the side on the held-out binary frames
        bm.eval()
        ev = next(h["held_out"] for h in hist if h["epoch"] == best[1])
        rep = {"variant": a.name or out.name, "best_epoch": best[1], "epochs": a.epochs, "geometry": res["geometry"],
               "held_out_hand_frames": len(held_s), "per_class": ev["per_class"],
               "per_camera": {c: v["per_class"] for c, v in (ev.get("per_camera") or {}).items()},
               "side_iou_60": ev.get("side_iou")}
        if sp["held_binary"]:
            rep["side_iou_held_binary"] = side_iou(bm, bc, set_dir, sp["held_binary"], geo_of, by_group=True)
        (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        res["report"] = {k: rep[k] for k in ("best_epoch", "side_iou_60") if k in rep}
        res["report"]["side_iou_held_binary"] = (rep.get("side_iou_held_binary") or {}).get("all")
    return res


# ------------------------------------------------------------------------------------------------- geometry (1.1.4)
def geometry_one(job) -> Dict[str, Any]:
    """One frame's geometry (rpp.mask.geometry_maps.frame_geometry) for its image in the training set, which is padded
    to the full detector frame: the label's camera model is of the product's own pixels, so the padding is taken off."""
    pds, msl_root, set_dir, out, stem = job
    try:
        from PIL import Image
        from rpp.labels import read_pds
        from rpp.mask import geometry_maps as gm
        from rpp_studies.mask_training.experiment import product_file
        from rpp_studies.mask_training.mask_run import msl_product
        with Image.open(Path(set_dir) / "images" / f"{stem}.png") as im:
            W, H = im.size
        f = product_file(Path(pds), stem) or msl_product(msl_root, stem)
        if f is None:
            gm.save(Path(out) / f"{stem}.npz", gm.empty_geometry(gm.grid_size(H, W), stem))
            return {"name": stem, "valid_share": 0.0, "error": "no Mars 2020 or Curiosity product on this machine"}
        label, _ = read_pds(f, load_image=False)
        left = top = 0
        try:                                                   # Mars 2020 engineering cameras and Mastcam-Z
            from rpp.cmod_build import FULL_FRAME, frame_geometry
            from rpp.filenames import parse_filename
            fn = parse_filename(stem)
            fg = None
            if fn.family in FULL_FRAME:
                try:
                    fg = frame_geometry(label, fn.family, fn.downsample_scale)
                except (TypeError, KeyError, ValueError):          # a label without its subframe keywords (FRF_0802 ... 0M0195J02)
                    fg = None
            if fg is not None:
                if (fg["full_width"], fg["full_height"]) == (W, H):
                    left, top = fg["left"], fg["top"]
                elif (fg["width"], fg["height"]) != (W, H):
                    gm.save(Path(out) / f"{stem}.npz", gm.empty_geometry(gm.grid_size(H, W), stem))
                    return {"name": stem, "valid_share": 0.0,
                            "error": f"image size {W} x {H} is neither the product's nor its detector frame's"}
            elif fn.family in FULL_FRAME:                      # the subframe is unknown: only an image of the product's own size
                from rpp.labels import label_get
                first = lambda v: v[0] if isinstance(v, (list, tuple)) and v else v          # noqa: E731
                lw, lh = label_get(label, "IMAGE.LINE_SAMPLES"), label_get(label, "IMAGE.LINES")
                if lw is None or lh is None or (int(first(lw)), int(first(lh))) != (W, H):
                    gm.save(Path(out) / f"{stem}.npz", gm.empty_geometry(gm.grid_size(H, W), stem))
                    return {"name": stem, "valid_share": 0.0, "error": "the label gives no subframe and the image is padded"}
        except ValueError:                                     # not a Mars 2020 name (Curiosity): no padding
            pass
        g = gm.frame_geometry(label, H, W, stem, left, top)
        gm.save(Path(out) / f"{stem}.npz", g)
        return {"name": stem, "valid_share": round(g["valid_share"], 4), "group": gm.CAMERA_GROUPS[g["group"]],
                "pad_left": left, "pad_top": top}
    except Exception as e:                                       # noqa: BLE001
        return {"name": stem, "valid_share": 0.0, "error": f"{type(e).__name__}: {e}"}


def cmd_geometry(a) -> Dict[str, Any]:
    import concurrent.futures as cf
    from rpp.mask import geometry_maps as gm
    set_dir, out = Path(a.set), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stems = list(a.stems) if a.stems else sorted(p.stem for p in (set_dir / "images").glob("*.png"))
    jobs = [(a.pds, a.msl, str(set_dir), str(out), s) for s in stems]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(geometry_one, jobs, chunksize=32))
    errs: Dict[str, int] = {}
    by: Dict[str, List[int]] = {}
    for r in rows:
        r.setdefault("group", gm.CAMERA_GROUPS[gm.camera_group(r["name"])])
        if "error" in r:
            errs[r["error"][:60]] = errs.get(r["error"][:60], 0) + 1
        c = by.setdefault(gm.CAMERA_GROUPS[gm.camera_group(r["name"])], [0, 0])
        c[0] += 1
        c[1] += int(r.get("valid_share", 0) > 0.5)
    (out / "geometry.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")
    return {"frames": len(rows), "with_geometry": sum(1 for r in rows if r.get("valid_share", 0) > 0.5), "errors": errs,
            "frames_and_with_geometry_by_camera_group": by, "out": str(out)}


def prior_one(job):
    """One binary frame on its geometry grid: (stem, share of masked pixels, share of pixels that count) per node."""
    set_dir, stem, gh, gw = job
    import cv2
    rgb = _read_rgb(Path(set_dir) / "images" / f"{stem}.png")
    keep = _read_gray(Path(set_dir) / "masks" / f"{stem}.png", rgb.shape[:2]) > 127
    w = (~mc.nodata_mask(rgb)).astype(np.float32)
    ws = cv2.resize(w, (gw, gh), interpolation=cv2.INTER_AREA)
    ms = cv2.resize((~keep).astype(np.float32) * w, (gw, gh), interpolation=cv2.INTER_AREA)
    return stem, (ms / np.maximum(ws, 1e-6)).astype(np.float16), ws.astype(np.float16)


def cmd_prior(a) -> Dict[str, Any]:
    """The lookup table from the binary frames training may use (:func:`splits`: no held-out sequence, hand or binary)."""
    import concurrent.futures as cf
    from rpp.mask import geometry_maps as gm
    set_dir = Path(a.set)
    sp = splits(set_dir, Path(a.hand), a.holdout, a.seed, a.holdout_from, a.held_binary)
    table = gm.PriorTable(a.bin_deg, a.folds)
    geos, jobs = {}, []
    for s in sp["binary_fit"]:
        g = gm.load(Path(a.geometry) / f"{s}.npz")
        if g is not None and g["valid_share"] > 0:
            geos[s] = g
            jobs.append((str(set_dir), s, g["maps"].shape[1], g["maps"].shape[2]))
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for stem, ms, ws in ex.map(prior_one, jobs, chunksize=16):
            table.add(geos[stem], ms.astype(np.float32), ws.astype(np.float32), mc.sequence_of(stem))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.save(out)
    held_seq = {mc.sequence_of(s) for s in sp["held"] + sp["held_binary"]}
    return {"out": str(out), "frames": len(jobs), "sequences": len(table.sequences), "folds": a.folds, "bin_deg": a.bin_deg,
            "held_out_sequences_in_the_table": len(held_seq & set(table.sequences)),
            "held_binary_frames": len(sp["held_binary"]), "held_hand_frames": len(sp["held"]),
            "label_nodes_by_camera_group": {gm.CAMERA_GROUPS[i]: int(table.n[i].sum()) for i in range(len(gm.CAMERA_GROUPS)) if table.n[i].sum() > 0}}


def keep_map(model, card: Dict[str, Any], rgb: np.ndarray, geo: Any = None) -> np.ndarray:
    """1.1.4: the keep side (bool, image size) of a multi-class or a binary ConvNeXtSeg, as RPP thresholds it."""
    import torch
    import torch.nn.functional as F
    thr = mc.threshold_of(card)
    if card.get("classes"):
        z = mc.side_logit(mc.logits(model, card, rgb, geo=geo))
        return 1 / (1 + np.exp(-z)) > thr
    dev = str(next(model.parameters()).device)
    x, (nh, nw) = mc.prep(rgb, card)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
        z = model(torch.from_numpy(x)[None].to(dev))
    z = F.interpolate(z[:, :, :nh, :nw].float(), size=rgb.shape[:2], mode="bilinear", align_corners=False)[0, 0]
    return torch.sigmoid(z).cpu().numpy() > thr


def prior_keep(geo: Optional[Dict[str, Any]], shape) -> Optional[np.ndarray]:
    """1.1.4: the lookup prior alone as a mask: keep where P(masked) < 0.5 (and where there is no geometry)."""
    import cv2
    if geo is None or geo.get("prior") is None:
        return None
    from rpp.mask import geometry_maps as gm
    m = gm.view(np.stack([np.asarray(geo["prior"], np.float32), geo["maps"][0].astype(np.float32)]), shape, shape,
                None, shape)
    p = cv2.resize(m[0], (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    v = cv2.resize(m[1], (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR) > 0.5
    return ~(v & (p >= 0.5))


def _paired(a: Dict[str, tuple], b: Dict[str, tuple], n_boot: int = 2000, seed: int = 0) -> Dict[str, Any]:
    """Model a against b on the same frames: pooled IoU difference with a 95 % interval from resampling whole
    sequences, and the frames each wins (per-frame IoU, frames with a union of at least 1 % of the frame)."""
    stems = sorted(set(a) & set(b))
    seqs: Dict[str, List[str]] = {}
    for st in stems:
        seqs.setdefault(mc.sequence_of(st), []).append(st)
    keys = sorted(seqs)
    ia = np.array([[sum(a[x][0] for x in seqs[k]), sum(a[x][1] for x in seqs[k])] for k in keys], float)
    ib = np.array([[sum(b[x][0] for x in seqs[k]), sum(b[x][1] for x in seqs[k])] for k in keys], float)
    d0 = ia[:, 0].sum() / max(ia[:, 1].sum(), 1) - ib[:, 0].sum() / max(ib[:, 1].sum(), 1)
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(n_boot):
        k = rng.integers(0, len(keys), len(keys))
        ds.append(ia[k, 0].sum() / max(ia[k, 1].sum(), 1) - ib[k, 0].sum() / max(ib[k, 1].sum(), 1))
    big = [st for st in stems if max(a[st][1], b[st][1]) >= 0.01 * a[st][2]]
    fa = np.array([a[st][0] / max(a[st][1], 1) for st in big])
    fb = np.array([b[st][0] / max(b[st][1], 1) for st in big])
    return {"frames": len(stems), "sequences": len(keys), "pooled_iou_difference": round(float(d0), 4),
            "ci95": [round(float(np.percentile(ds, 2.5)), 4), round(float(np.percentile(ds, 97.5)), 4)],
            "frames_compared": len(big), "wins": int((fa > fb + 1e-4).sum()), "losses": int((fa < fb - 1e-4).sum()),
            "median_frame_difference": round(float(np.median(fa - fb)), 4) if len(big) else None}


def cmd_score(a) -> Dict[str, Any]:
    """1.1.4 (Christian, 11 Dec 2026, 19:19): binary and multi-class models, and the lookup prior alone, on the SAME
    frames - the held-out binary frames of a run's split and the held-out hand frames' binary masks - as the side
    (keep / mask) IoU RPP scores, pooled, by camera group and paired against ``--reference``."""
    import torch
    set_dir = Path(a.set)
    sp = splits(set_dir, Path(a.hand), 0.25, 0, a.holdout_from, a.held_binary)
    sets = {"held_binary": sp["held_binary"], "held_hand": sp["held"]}
    table = None
    from rpp.mask import geometry_maps as gm
    if a.prior_table:
        table = gm.PriorTable.load(a.prior_table)
    geo_of = geometry_reader(a.geometry, table) if a.geometry else None
    dev = mc._device(a.device)
    models: Dict[str, Any] = {}
    for item in a.models:
        name, _, path = item.partition("=")
        if name == "prior" and not path:
            if geo_of is None or table is None:
                raise SystemExit("the prior needs --geometry and --prior-table")
            models[name] = None
            continue
        from rpp.mask.hub import resolve_checkpoint
        from rpp.mask.model import load_model
        src = Path(path) if Path(path).is_file() else Path(resolve_checkpoint(path))
        m, c = load_model(src, dev)
        models[name] = (m.eval(), c, str(src))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, Dict[str, Dict[str, tuple]]] = {k: {n: {} for n in models} for k in sets}
    for k, stems in sets.items():
        for st in stems:
            rgb = _read_rgb(set_dir / "images" / f"{st}.png")
            b = _read_gray(set_dir / "masks" / f"{st}.png", rgb.shape[:2]) > 127
            nod = mc.nodata_mask(rgb)
            g = geo_of(st) if geo_of else None
            for n, mm in models.items():
                if mm is None:
                    keep = prior_keep(g, rgb.shape[:2])
                    if keep is None:
                        keep = np.ones(rgb.shape[:2], bool)
                else:
                    m, c, _ = mm
                    keep = keep_map(m, c, rgb, g if (c.get("geometry_maps") or c.get("camera_groups")) else None)
                inter = int((~b & ~keep & ~nod).sum())
                union = int(((~b | ~keep) & ~nod).sum())
                counts[k][n][st] = (inter, union, int((~nod).sum()))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    out: Dict[str, Any] = {"models": {n: (mm[2] if mm else "lookup prior P(masked) >= 0.5") for n, mm in models.items()},
                           "reference": a.reference, "sets": {}}
    for k, per in counts.items():
        rec: Dict[str, Any] = {"frames": len(sets[k]), "pooled": {}, "by_group": {}, "paired": {}}
        for n, fr in per.items():
            ti, tu = sum(v[0] for v in fr.values()), sum(v[1] for v in fr.values())
            rec["pooled"][n] = round(ti / max(tu, 1), 4)
            grp: Dict[str, List[int]] = {}
            for st, v in fr.items():
                gg = grp.setdefault(st[:2].upper(), [0, 0, 0])
                gg[0] += v[0]
                gg[1] += v[1]
                gg[2] += 1
            rec["by_group"][n] = {gk: {"iou": round(v[0] / max(v[1], 1), 4), "frames": v[2]} for gk, v in sorted(grp.items())}
        for ref in a.reference:
            if ref in per:
                for n in per:
                    if n != ref and f"{ref} - {n}" not in rec["paired"]:
                        rec["paired"][f"{n} - {ref}"] = _paired(per[n], per[ref])
        out["sets"][k] = rec
        with open(Path(a.out).with_name(Path(a.out).stem + f"_{k}_frames.csv"), "w", encoding="utf-8") as f:
            names = list(per)
            f.write("stem," + ",".join(f"{n}_iou" for n in names) + "\n")
            for st in sets[k]:
                f.write(st + "," + ",".join(str(round(per[n][st][0] / max(per[n][st][1], 1), 4)) for n in names) + "\n")
    lines = ["# Side IoU (keep / mask) on the same frames", ""]
    for k, rec in out["sets"].items():
        lines += [f"## {k} ({rec['frames']} frames)", "", "| model | pooled | " + " | ".join(
            sorted({g for v in rec["by_group"].values() for g in v})) + " |"]
        gs = sorted({g for v in rec["by_group"].values() for g in v})
        lines.append("|---|---|" + "---|" * len(gs))
        for n in rec["pooled"]:
            lines.append(f"| {n} | {rec['pooled'][n]} | " + " | ".join(
                str(rec["by_group"][n].get(g, {}).get("iou", "")) for g in gs) + " |")
        if rec["paired"]:
            lines += ["", "| against the reference | pooled difference | 95 % (by sequence) | frames won / lost | median frame |",
                      "|---|---|---|---|---|"]
            for n, v in rec["paired"].items():
                lines.append(f"| {n} | {v['pooled_iou_difference']:+.4f} | {v['ci95'][0]:+.4f} to {v['ci95'][1]:+.4f} | "
                             f"{v['wins']} / {v['losses']} of {v['frames_compared']} | {v['median_frame_difference']} |")
        lines.append("")
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    Path(a.out).with_suffix(".json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return {"out": a.out, **{k: v["pooled"] for k, v in out["sets"].items()}}


def cmd_compare(a) -> Dict[str, Any]:
    """The runs' report.json files side by side: recall / precision per class and camera on the held-out hand frames,
    and the side IoU on the held-out binary frames (the number to read: the hand frames are few)."""
    reps = []
    for d in a.runs:
        f = Path(d) / "report.json"
        if f.is_file():
            reps.append(json.loads(f.read_text(encoding="utf-8")))
    if not reps:
        raise SystemExit("no report.json in the runs")

    def cell(v):
        return "-" if not v or v.get("recall") is None else f"{v['recall']:.3f} / {v['precision']:.3f}" if v.get("precision") is not None else f"{v['recall']:.3f} / -"
    lines = ["# Multi-class mask: geometry comparison", "",
             f"Held-out hand frames: {reps[0].get('held_out_hand_frames')}. Recall / precision. Few frames per class and camera: "
             "read the side IoU on the held-out binary frames first.", "",
             "## Side IoU (keep / mask) on the held-out binary frames", "",
             "| variant | best epoch | all | frames | " + " | ".join(g for g in ("NL", "NR", "ZL", "ZR")) + " | 60 frames |", "|---|---|---|---|---|---|---|---|---|"]
    for r in reps:
        s = r.get("side_iou_held_binary") or {}
        lines.append(f"| {r['variant']} | {r['best_epoch']} of {r['epochs']} | {s.get('all', '-')} | {s.get('frames', '-')} | "
                     + " | ".join(str((s.get(g) or {}).get("iou", "-")) for g in ("NL", "NR", "ZL", "ZR")) + f" | {r.get('side_iou_60', '-')} |")
    cams = sorted({c for r in reps for c in (r.get("per_camera") or {})})
    for title, pick in [("all cameras", lambda r: r["per_class"])] + [(c, (lambda r, c=c: (r.get("per_camera") or {}).get(c) or {})) for c in cams]:
        lines += ["", f"## Held-out hand frames, {title}", "", "| variant | " + " | ".join(mc.CLASSES) + " |", "|---|" + "---|" * len(mc.CLASSES)]
        for r in reps:
            lines.append(f"| {r['variant']} | " + " | ".join(cell(pick(r).get(k)) for k in mc.CLASSES) + " |")
        fr = pick(reps[0])
        lines.append("| frames with the class | " + " | ".join(str((fr.get(k) or {}).get("frames", 0)) for k in mc.CLASSES) + " |")
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"out": str(a.out), "variants": [r["variant"] for r in reps],
            "side_iou_held_binary": {r["variant"]: (r.get("side_iou_held_binary") or {}).get("all") for r in reps}}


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
    t.add_argument("--holdout-from", metavar="CARD", help="1.1.4: hold out the held_out_frames of this model card "
                   "(best.json of another run), to compare on the same frames")
    t.add_argument("--held-binary", type=float, default=0.0, help="1.1.4: this share of the Navcam and Mastcam-Z binary "
                   "sequences is kept out of training and scored at the end (side IoU of the best epoch); 0.25 as the geometry probe")
    t.add_argument("--geometry", metavar="DIR", help="1.1.4: the frames' geometry files (the geometry command): the model "
                   "gets the geometry input, every new weight zero")
    t.add_argument("--geometry-groups", nargs="*", default=["rays"], help="per-pixel channel groups: rays moment sun ground prior "
                   "(none: the camera embedding alone)")
    t.add_argument("--prior-table", metavar="NPZ", help="the lookup table of the prior group (the prior command)")
    t.add_argument("--no-camera-embedding", action="store_true")
    t.add_argument("--init-imagenet", action="store_true", help="1.1.4 mask v6.5: a fresh ImageNet-22k ConvNeXt and a new "
                   "decoder (--init gives only the card: input size, canvas, normalisation, threshold)")
    t.add_argument("--stride2", action="store_true", help="1.1.4: with --init-imagenet, the stride-2 refinement (one "
                   "correction per output, zero at the start)")
    t.add_argument("--spare-classes", type=int, default=0, choices=(0, 1, 2), help="1.1.4: with --init-imagenet, spare "
                   "outputs for codes 6 and 7 (classes to be defined; in neither side until then)")
    t.add_argument("--pretrained-file", default=None, help="the ImageNet weights as a file (else the hub or its cache); "
                   "'auto': look in the usual places, then download (rpp.mask.model.find_pretrained_file)")
    t.add_argument("--prior-start", action="store_true", help="1.1.4 mask v6.5: the lookup prior added to the output as "
                   "a log-odds, so the model starts out as the prior (needs the prior group and --init-imagenet)")
    t.add_argument("--name", default=None, help="the variant's name in report.json")
    t.add_argument("--device", default="auto")
    for q, hlp in (("geometry", "1.1.4: each frame's geometry from its PDS label, as <stem>.npz"),
                   ("prior", "1.1.4: the lookup table P(masked | camera group, azimuth, elevation) of the binary labels, by sequence fold")):
        g = sub.add_parser(q, help=hlp)
        g.add_argument("--set", default="D:/masks/masks_training_set_v8")
        g.add_argument("--out", required=True)
        g.add_argument("--workers", type=int, default=4)
        if q == "geometry":
            g.add_argument("--pds", required=True, help="the PDS root (as rpp_studies.mask_training.mask_run --pds)")
            g.add_argument("--msl", default=None, help="the Curiosity products' root")
            g.add_argument("--stems", nargs="*", help="only these frames (default: every image of the set)")
        else:
            g.add_argument("--geometry", required=True, help="the folder of the geometry command")
            g.add_argument("--hand", required=True)
            g.add_argument("--holdout", type=float, default=0.25)
            g.add_argument("--seed", type=int, default=0)
            g.add_argument("--holdout-from", default=None)
            g.add_argument("--held-binary", type=float, default=0.0)
            g.add_argument("--bin", type=float, default=2.0, dest="bin_deg")
            g.add_argument("--folds", type=int, default=5)
    sc = sub.add_parser("score", help="1.1.4: binary and multi-class models and the lookup prior on the same held-out frames")
    sc.add_argument("--models", nargs="+", required=True, metavar="NAME=CHECKPOINT",
                    help="checkpoints or registry names (rpp_mask_v5); 'prior' alone: the lookup prior")
    sc.add_argument("--reference", nargs="+", default=["v5.2"], help="each model is paired against each of these")
    sc.add_argument("--set", default="D:/masks/masks_training_set_v8")
    sc.add_argument("--hand", required=True)
    sc.add_argument("--holdout-from", required=True, metavar="CARD")
    sc.add_argument("--held-binary", type=float, default=0.25)
    sc.add_argument("--geometry")
    sc.add_argument("--prior-table")
    sc.add_argument("--out", required=True, help="summary .md (with .json and per-frame .csv beside it)")
    sc.add_argument("--device", default="auto")
    k = sub.add_parser("compare", help="1.1.4: the report.json of several runs as one table")
    k.add_argument("--runs", nargs="+", required=True)
    k.add_argument("--out", required=True)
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
    res = {"baseline": cmd_baseline, "train": cmd_train, "disagree": cmd_disagree, "convert": cmd_convert,
           "geometry": cmd_geometry, "prior": cmd_prior, "compare": cmd_compare, "score": cmd_score}[a.cmd](a)
    print(json.dumps({"ok": True, "result": res}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
