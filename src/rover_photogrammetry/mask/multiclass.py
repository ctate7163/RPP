"""Six-class rover-image labels from RPP's mask network (1.1.3; from rpi's ``mc_convnext.py``, 11 Dec 2026).

Codes: 0 no_data (measured: exact-zero pixels joined to the frame edge, never learned), 1 hardware, 2 boom,
3 rover_shadow, 4 terrain, 5 sky.  The network is :class:`rover_photogrammetry.mask.model.ConvNeXtSeg` with a five-logit head (one per
code 1-5); the card's ``classes`` makes :func:`rover_photogrammetry.mask.model.load_model` build it.

Why start from the binary model v5.2 (Christian, 10 Dec 2026): its one output is KEEP (terrain + sky) against MASK
(hardware + boom + rover shadow).  :func:`from_binary` copies every weight and splits the last layer so that

    softmax over the five, summed over terrain + sky  ==  sigmoid(binary logit)      (exactly without noise)

so on day 0 the keep/mask side is v5.2's and each side is undecided between its classes.  Training
(:mod:`rpp_studies.mask_training.multiclass`) teaches the split inside each side from hand labels while a side loss on
the binary training set holds the keep/mask boundary.  Because the side is kept, a multi-class checkpoint also serves
the binary pipeline: :func:`rover_photogrammetry.mask.infer.predict_probability` gives sigmoid(:func:`side_logit`) for it.

  python -m rover_photogrammetry.mask.multiclass init    [--from rpp_mask_v5] --out mc_init.pt [--check IMG] [--exact]
  python -m rover_photogrammetry.mask.multiclass predict --model best.pt IMG_OR_DIR ... [--station DIR] --out DIR
  python -m rover_photogrammetry.mask.multiclass eval    --model best.pt --hand LABEL_DIR --images IMAGE_DIR [--split held|fit|all]

First trained model (rpi run all80, 11 Dec 2026; 62 fit / 18 held-out frames by sequence, epoch 8): held-out recall /
precision hardware 0.996 / 0.918, terrain 0.993 / 0.999, sky 0.996 / 0.952, rover_shadow 0.67 / 0.87, boom 0.00 (never
predicted: 82 % of boom pixels go to hardware); side IoU against the v8 binary labels 0.975 (v5.2 0.980).

torch is imported only by the functions that need it.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

PathLike = Union[str, Path]

CLASSES = ["hardware", "boom", "rover_shadow", "terrain", "sky"]     # output channel i -> code i + 1
CODES = {0: "no_data", 1: "hardware", 2: "boom", 3: "rover_shadow", 4: "terrain", 5: "sky"}
KEEP = (3, 4)          # channels: terrain, sky
MASK = (0, 1, 2)       # channels: hardware, boom, rover_shadow
UNK = 255
# 1.1.4 (Christian, 11 Dec 2026, 19:48: "Add seventh and eighth unspecified classes that we will define in the future"):
# a model may carry spare outputs after the five - codes 6 and 7, named SPARE_NAMES until they are defined.  They are in
# neither side (the side logit, the prior and the labels use KEEP and MASK only), start at SPARE_BIAS (a probability
# of about 1e-4 of the five's) and no label trains them up until a label set has those codes; the card lists them.
SPARE_NAMES = ("unassigned_6", "unassigned_7")
SPARE_BIAS = -9.0
COLORS = {0: (0, 0, 0), 1: (230, 60, 60), 2: (240, 160, 30), 3: (150, 60, 200), 4: (90, 170, 90), 5: (80, 150, 230),
          255: (128, 128, 128)}


# ------------------------------------------------------------------------------------------------- pure helpers
def split_head_weights(w: np.ndarray, b: np.ndarray, noise: float = 0.0, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Binary last-layer weights (1 x C x 1 x 1, 1) -> five-class (5 x C x 1 x 1, 5) whose softmax mass on KEEP equals
    sigmoid(binary logit): keep rows +w/2, bias +b/2 - log(n_keep); mask rows -w/2, bias -b/2 - log(n_mask).
    ``noise`` (about 1e-3) breaks the symmetry inside each side with zero-sum rows; exact only at 0."""
    w = np.asarray(w, np.float32).reshape(1, -1)
    b = float(np.asarray(b, np.float32).reshape(-1)[0])
    W = np.zeros((5, w.shape[1]), np.float32)
    B = np.zeros(5, np.float32)
    for i in KEEP:
        W[i], B[i] = 0.5 * w[0], 0.5 * b - math.log(len(KEEP))
    for i in MASK:
        W[i], B[i] = -0.5 * w[0], -0.5 * b - math.log(len(MASK))
    if noise:
        r = np.random.default_rng(seed)
        for side in (KEEP, MASK):
            n = r.normal(0, noise, (len(side), w.shape[1])).astype(np.float32)
            n -= n.mean(0, keepdims=True)
            for k, i in enumerate(side):
                W[i] += n[k]
    return W.reshape(5, -1, 1, 1), B


def _lse(a: np.ndarray) -> np.ndarray:
    m = a.max(-1, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(-1, keepdims=True)))[..., 0]


def side_logit(z: np.ndarray) -> np.ndarray:
    """(..., 5) logits -> log P(keep) - log P(mask)."""
    return _lse(z[..., list(KEEP)]) - _lse(z[..., list(MASK)])


def side_logit_torch(z):
    """(N, 5, H, W) logits -> (N, 1, H, W) side logit (torch)."""
    import torch
    return (torch.logsumexp(z[:, list(KEEP)], 1, keepdim=True) - torch.logsumexp(z[:, list(MASK)], 1, keepdim=True))


def labels_from_logits(z: np.ndarray, threshold: float, nodata: Optional[np.ndarray] = None) -> np.ndarray:
    """(H, W, 5) logits -> codes 1-5: the side by sigmoid(side logit) > threshold (the binary card's rule), the class by
    argmax inside the side; ``nodata`` pixels 0."""
    s = 1.0 / (1.0 + np.exp(-side_logit(z)))
    keep = s > threshold
    kc = np.array(KEEP)[z[..., list(KEEP)].argmax(-1)]
    mc = np.array(MASK)[z[..., list(MASK)].argmax(-1)]
    lab = (np.where(keep, kc, mc) + 1).astype(np.uint8)
    if nodata is not None:
        lab[nodata] = 0
    return lab


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def nodata_mask(rgb: np.ndarray) -> np.ndarray:
    """Exact-zero pixels joined to the frame edge (no data; never learned)."""
    from scipy import ndimage as nd
    z = np.asarray(rgb)[..., :3].max(-1) == 0
    if not z.any():
        return z
    lab, _ = nd.label(z)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    edge = edge[edge > 0]
    return np.isin(lab, edge)


def class_weights(counts: Sequence[int], power: float = 0.5, cap: float = 10.0) -> np.ndarray:
    """Inverse frequency to ``power``, mean 1 over the present classes, capped."""
    c = np.asarray(counts, np.float64)
    w = np.zeros_like(c)
    present = c > 0
    w[present] = (c[present].sum() / c[present]) ** power
    w[present] /= w[present].mean()
    return np.minimum(w, cap).astype(np.float32)


def sequence_of(stem: str) -> str:
    """The observation sequence of a frame name (camera prefix + NCAM/ZCAM/... id): held-out sets are whole sequences."""
    m = re.search(r"(NCAM\d{5}|ZCAM\d{5}|FHAZ\d{5}|RHAZ\d{5}|SRLC\d{5})", stem)
    return (stem[:3] + "_" + m.group(1)) if m else stem


def grouped_holdout(stems: Sequence[str], frac: float, seed: int = 0) -> Tuple[List[str], List[str]]:
    """(fit, held-out): whole sequences held out, at least one when there are two or more."""
    seqs = sorted({sequence_of(s) for s in stems})
    random.Random(seed).shuffle(seqs)
    n = max(1, round(frac * len(seqs))) if len(seqs) > 1 else 0
    out = set(seqs[:n])
    return [s for s in stems if sequence_of(s) not in out], [s for s in stems if sequence_of(s) in out]


def confusion(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """5 x 5 pixel counts where truth and prediction are 1-5 (rows truth, columns predicted)."""
    t = np.asarray(truth).reshape(-1).astype(np.int64)
    p = np.asarray(pred).reshape(-1).astype(np.int64)
    ok = (t >= 1) & (t <= 5) & (p >= 1) & (p <= 5)
    return np.bincount((t[ok] - 1) * 5 + (p[ok] - 1), minlength=25).reshape(5, 5)


def per_class(cm: np.ndarray, frames_with: Dict[str, int]) -> Dict[str, Dict[str, Any]]:
    out = {}
    for i, n in enumerate(CLASSES):
        tp, row, col = int(cm[i, i]), int(cm[i].sum()), int(cm[:, i].sum())
        out[n] = {"truth_pixels": row, "frames": frames_with.get(n, 0), "recall": round(tp / row, 4) if row else None,
                  "precision": round(tp / col, 4) if col else None}
    return out


def colorize(rgb: np.ndarray, lab: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """A preview: the labels' colors over the image (uint8)."""
    col = np.zeros(lab.shape + (3,), np.uint8)
    for k, c in COLORS.items():
        col[lab == k] = c
    return ((1 - alpha) * np.asarray(rgb)[..., :3] + alpha * col).astype(np.uint8)


# ------------------------------------------------------------------------------------------------- torch parts
def card_for(card: Dict[str, Any], **extra: Any) -> Dict[str, Any]:
    """A multi-class card from a binary one: same preprocessing and threshold, plus the classes."""
    c = dict(card)
    c.update({"architecture": "ConvNeXtSeg-multiclass", "classes": list(CLASSES),
              "codes": {str(k): v for k, v in CODES.items()},
              "output": "5 logits (codes 1-5); side = log P(terrain+sky) - log P(hardware+boom+shadow); "
                        "sigmoid(side) > threshold = keep (the binary card's rule); class = argmax inside the side; "
                        "0 no_data is measured"})
    if c.get("sun_input"):
        c["geometry_vector_used"] = False
    c.update(extra)
    return c


def from_binary(checkpoint: PathLike, noise: float = 1e-3, device: str = "cpu"):
    """A binary ConvNeXtSeg checkpoint (path or registry name such as ``rpp_mask_v5``) -> (five-class model, card)."""
    import torch
    from .hub import resolve_checkpoint
    from .model import load_model
    src = Path(checkpoint) if Path(str(checkpoint)).is_file() else Path(resolve_checkpoint(checkpoint))
    model, card = load_model(src, "cpu")
    if card.get("classes"):
        raise ValueError(f"{src.name} is already multi-class")
    if card.get("stride2"):
        raise ValueError(f"{src.name}: stride-2 checkpoints are not supported (v5.2 and v6.4 are stride 4)")
    last = model.head[-1]
    W, B = split_head_weights(last.weight.detach().numpy(), last.bias.detach().numpy(), noise)
    new = torch.nn.Conv2d(last.in_channels, 5, 1)
    with torch.no_grad():
        new.weight.copy_(torch.from_numpy(W))
        new.bias.copy_(torch.from_numpy(B))
    model.head[-1] = new
    model.num_outputs = 5
    return model.to(device), card_for(card, init_from=str(src), trained_epochs=0)


def add_geometry(model, card: Dict[str, Any], groups: Sequence[str] = ("rays",), camera: bool = True,
                 device: Optional[str] = None):
    """1.1.4: (model, card) with the per-pixel geometry input (:mod:`rover_photogrammetry.mask.geometry_maps`: the channel ``groups``)
    and, with ``camera``, the camera group's embedding added to a model without them.  Every weight is kept and every
    new weight that joins them starts at zero, so the output is unchanged until training."""
    from .geometry_maps import CAMERA_GROUPS, GEOMETRY_MAPS_VERSION, names_for
    from .model import ConvNeXtSeg, _geometry_dim
    if card.get("geometry_maps") or card.get("camera_groups"):
        raise ValueError("the model already has a geometry input")
    names = names_for(groups) if groups else []
    device = device or str(next(model.parameters()).device)
    new = ConvNeXtSeg(backbone=card["backbone"], pretrained=False, fpn_width=int(card["fpn_width"]),
                      stride4=bool(card.get("stride4", False)), stride2=bool(card.get("stride2", False)),
                      sun_input=bool(card.get("sun_input", False)), sun_dim=_geometry_dim(card),
                      num_outputs=len(card.get("classes") or []) or 1, geo_channels=len(names),
                      camera_groups=len(CAMERA_GROUPS) if camera else 0)
    new.load_without_geometry(model.state_dict())
    extra: Dict[str, Any] = {"geometry_maps_version": GEOMETRY_MAPS_VERSION, "geometry_nodata_blank": True}
    if names:
        extra["geometry_maps"] = names
    if camera:
        extra["camera_groups"] = list(CAMERA_GROUPS)
    return new.to(device), dict(card, **extra)


def fresh(template: Dict[str, Any], groups: Sequence[str] = ("rays", "prior"), camera: bool = True,
          prior_start: bool = True, pretrained_file: Optional[str] = None, device: str = "cpu",
          pretrained: bool = True, stride2: bool = False, spare: int = 0):
    """1.1.4 mask v6.5 (Christian, 11 Dec 2026, 19:19: "run this on a fresh install of convnext"): a new five-class
    model on the ImageNet-22k ConvNeXt (rover_photogrammetry.mask.model.create_backbone: ``pretrained_file``, the hub or its cache),
    a new decoder, the geometry maps of ``groups``, the camera embedding and - with ``prior_start`` - the lookup prior
    added to the output (rover_photogrammetry.mask.model.ConvNeXtSeg ``prior_start``).  The head's last layer starts at zero, with
    biases that make the masked and kept classes equally likely: the model starts out as the prior (side log-odds
    -logit(prior)) and as "keep" where there is no prior.  ``template``: a card whose preprocessing (input size,
    canvas, normalization, threshold) the model uses - a multi-class card such as the v5.2-started init's.
    ``stride2``: the stride-2 refinement (its correction starts at zero); ``spare``: 0-2 spare outputs (SPARE_NAMES)."""
    import math
    import torch
    from .geometry_maps import CAMERA_GROUPS, GEOMETRY_MAPS_VERSION, names_for
    from .model import ConvNeXtSeg, prior_start_of
    names = names_for(groups) if groups else []
    if prior_start and "prior_masked" not in names:
        raise ValueError("prior_start needs the prior group")
    card = card_for({k: v for k, v in template.items() if k not in (
        "init_from", "trained_epochs", "history", "held_out_frames", "fit_frames", "side_iou_at_init", "geometry_maps",
        "camera_groups", "prior_start", "classes", "codes", "architecture", "output")})
    card.update({"geometry_maps_version": GEOMETRY_MAPS_VERSION, "geometry_nodata_blank": True,
                 "init_from": f"imagenet-22k ({card['backbone']}), new decoder", "trained_epochs": 0,
                 "sun_input": False})
    card.pop("geometry_names", None)
    if names:
        card["geometry_maps"] = names
    if camera:
        card["camera_groups"] = list(CAMERA_GROUPS)
    if prior_start:
        card["prior_start"] = True
    if not 0 <= int(spare) <= len(SPARE_NAMES):
        raise ValueError(f"spare outputs: 0 to {len(SPARE_NAMES)}")
    classes = list(CLASSES) + list(SPARE_NAMES[:int(spare)])
    card["classes"] = classes
    if spare:
        card["spare_classes"] = list(SPARE_NAMES[:int(spare)])
        card["codes"] = dict(card["codes"], **{str(6 + i): n for i, n in enumerate(SPARE_NAMES[:int(spare)])})
    model = ConvNeXtSeg(backbone=card["backbone"], pretrained=pretrained, pretrained_file=pretrained_file,
                        fpn_width=int(card["fpn_width"]), stride4=True, stride2=bool(stride2), sun_input=False,
                        num_outputs=len(classes), geo_channels=len(names),
                        camera_groups=len(CAMERA_GROUPS) if camera else 0, prior_start=prior_start_of(card))
    card["stride4"], card["stride2"] = True, bool(stride2)
    last = model.head[-1]
    with torch.no_grad():
        last.weight.zero_()
        b = torch.zeros(len(classes))
        b[3:5] = math.log(3 / 2)                 # terrain, sky: log-sum-exp equal to hardware + boom + shadow's
        b[5:] = SPARE_BIAS
        last.bias.copy_(b)
    return model.to(device), card


def save(model, card: Dict[str, Any], path: PathLike) -> None:
    """``<name>.pt`` (plain tensors under ``model``) and its card ``<name>.json``, as rover_photogrammetry.mask.model reads them."""
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict()}, str(path))
    path.with_suffix(".json").write_text(json.dumps(card, indent=1), encoding="utf-8")


def load(path: PathLike, device: str = "cpu"):
    """(model, card) of a multi-class checkpoint (rpi's ``mc_convnext.py`` files load as they are)."""
    from .model import load_model
    model, card = load_model(path, device)
    if not card.get("classes"):
        raise ValueError(f"{Path(path).name}: not a multi-class card (no 'classes')")
    return model, card


def threshold_of(card: Dict[str, Any]) -> float:
    return float(card.get("init_from_card_threshold") or card.get("threshold") or 0.4)


def prep(img: np.ndarray, card: Dict[str, Any]) -> Tuple[np.ndarray, Tuple[int, int]]:
    """RPP's preprocessing (rover_photogrammetry.mask.infer): long side to input_size inside the canvas, pad bottom/right, 0-1,
    normalization.  -> (3 x CH x CW float32, (nh, nw))."""
    import cv2
    from .model import canvas_of, fit_to_canvas
    cw, ch = canvas_of(card)
    H0, W0 = img.shape[:2]
    nh, nw = fit_to_canvas(H0, W0, int(card["input_size"]), (cw, ch))
    x = cv2.resize(np.clip(img[..., :3], 0, 255).astype(np.float32), (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = np.pad(x, ((0, ch - nh), (0, cw - nw), (0, 0))) / 255.0
    m = np.array(card["normalisation"]["mean"], np.float32)
    s = np.array(card["normalisation"]["std"], np.float32)
    return ((x - m) / s).transpose(2, 0, 1).astype(np.float32), (nh, nw)


def prep_label(lab: np.ndarray, card: Dict[str, Any], nhw: Tuple[int, int], fill: int = UNK) -> np.ndarray:
    """A label map brought onto the network's canvas (nearest), padding ``fill``."""
    import cv2
    from .model import canvas_of
    cw, ch = canvas_of(card)
    nh, nw = nhw
    r = cv2.resize(np.asarray(lab), (nw, nh), interpolation=cv2.INTER_NEAREST)
    out = np.full((ch, cw), fill, np.asarray(lab).dtype)
    out[:nh, :nw] = r
    return out


def logits(model, card: Dict[str, Any], img: np.ndarray, device: Optional[str] = None,
           geo: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """(H, W, 5) float32 logits at the image's own size (bf16 on CUDA, as trained).  ``geo`` (1.1.4): the frame's
    geometry (:func:`rover_photogrammetry.mask.geometry_maps.frame_geometry`, with "prior" for a model that takes the lookup prior)."""
    import torch
    import torch.nn.functional as F
    device = device or str(next(model.parameters()).device)
    x, (nh, nw) = prep(img, card)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        from .infer import geometry_inputs
        if geo is not None and getattr(model, "geo_channels", 0):            # 1.1.4: no geometry where there is no data
            geo = dict(geo, nodata_view=prep_label(nodata_mask(img).astype(np.uint8), card, (nh, nw), fill=1))
        g, c = geometry_inputs(model, card, geo, img.shape[:2], (nh, nw), x.shape[1:], device)
        z = model(torch.from_numpy(x)[None].to(device), None, g, c)
    z = z[:, :, :nh, :nw].float()
    z = F.interpolate(z, size=img.shape[:2], mode="bilinear", align_corners=False)[0]
    return z.permute(1, 2, 0).cpu().numpy()


def predict_labels(img: np.ndarray, model, card: Dict[str, Any],
                   geo: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """-> (labels uint8 codes 0-5, confidence float32: the top class's probability)."""
    z = logits(model, card, img, geo=geo)
    lab = labels_from_logits(z, threshold_of(card), nodata_mask(img))
    return lab, softmax(z).max(-1).astype(np.float32)


def camera_of(stem: str) -> str:
    """navcam / mastcam-z / hazcam / other, from the PDS frame name's prefix."""
    p = stem[:2].upper()
    return {"NL": "navcam", "NR": "navcam", "ZL": "mastcam-z", "ZR": "mastcam-z", "FL": "hazcam", "FR": "hazcam",
            "RL": "hazcam", "RR": "hazcam"}.get(p, "other")


def _summary(cm: np.ndarray, frames_with: Dict[str, int]) -> Dict[str, Any]:
    pc = per_class(cm, frames_with)
    rec = [v["recall"] for v in pc.values() if v["recall"] is not None]
    return {"per_class": pc, "mean_recall": round(float(np.mean(rec)), 4) if rec else None,
            "confusion_rows_truth_cols_pred": cm.tolist()}


def evaluate(model, card: Dict[str, Any], frames: Sequence[Tuple[np.ndarray, np.ndarray]],
             names: Optional[Sequence[str]] = None, geo: Any = None) -> Dict[str, Any]:
    """Per-class recall and precision over (image, hand label map) pairs, with pixel and frame counts.
    ``geo`` (1.1.4): a function name -> the frame's geometry or None, for a model that takes it (with ``names``).

    With ``names`` (11 Dec 2026, Christian: "report per-frame and per-camera boom recall, so Navcam and Mastcam-Z aren't
    mixed"): ``per_camera`` (the same summary for Navcam, Mastcam-Z and Hazcam frames apart) and ``per_frame`` (each
    frame's truth pixels, recall and where the missed pixels went, for every class it has) - a few huge defocused
    Mastcam-Z arms otherwise decide the pooled boom number."""
    cm = np.zeros((5, 5), np.int64)
    frames_with: Dict[str, int] = {}
    cams: Dict[str, Any] = {}
    rows = []
    for k, (rgb, truth) in enumerate(frames):
        truth = np.asarray(truth)
        lab, _ = predict_labels(rgb, model, card, geo(names[k]) if (geo is not None and names is not None) else None)
        c = confusion(truth, lab)
        cm += c
        present = [n for i, n in enumerate(CLASSES) if (truth == i + 1).any()]
        for n in present:
            frames_with[n] = frames_with.get(n, 0) + 1
        if names is not None:
            cam = camera_of(names[k])
            e = cams.setdefault(cam, {"cm": np.zeros((5, 5), np.int64), "frames_with": {}, "frames": 0})
            e["cm"] += c
            e["frames"] += 1
            for n in present:
                e["frames_with"][n] = e["frames_with"].get(n, 0) + 1
            row: Dict[str, Any] = {"stem": names[k], "camera": cam}
            for i, n in enumerate(CLASSES):
                t = int(c[i].sum())
                if t:
                    miss = {CLASSES[j]: int(c[i, j]) for j in range(5) if j != i and c[i, j]}
                    row[n] = {"truth_pixels": t, "recall": round(int(c[i, i]) / t, 4),
                              "missed_to": dict(sorted(miss.items(), key=lambda x: -x[1])[:2])}
            rows.append(row)
    out = {"frames": len(frames), **_summary(cm, frames_with)}
    if names is not None:
        out["per_camera"] = {cam: {"frames": e["frames"], **_summary(e["cm"], e["frames_with"])}
                             for cam, e in sorted(cams.items())}
        out["per_frame"] = rows
    return out


# ------------------------------------------------------------------------------------------------- command line
def _read_rgb(p: PathLike) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB"))


def _inputs(paths: Sequence[str], station: Optional[str]) -> List[Tuple[str, Path]]:
    out = []
    if station:
        for p in sorted((Path(station) / "photometry_jpg").glob("*_image.jpg")):
            out.append((p.name[: -len("_image.jpg")], p))
    for s in paths:
        p = Path(s)
        if p.is_dir():
            out += [(q.stem, q) for q in sorted(p.iterdir()) if q.suffix.lower() in (".png", ".jpg", ".jpeg")]
        elif p.is_file():
            out.append((p.stem, p))
    return out


def _device(d: str) -> str:
    import torch
    return ("cuda" if torch.cuda.is_available() else "cpu") if d == "auto" else d


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rover_photogrammetry.mask.multiclass", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init", help="a five-class model from a binary checkpoint (side = the binary model's)")
    i.add_argument("--from", dest="src", default="rpp_mask_v5")
    i.add_argument("--out", required=True)
    i.add_argument("--check", help="an image: confirm P(keep) equals the binary model's probability")
    i.add_argument("--exact", action="store_true", help="no symmetry-breaking noise")
    p = sub.add_parser("predict", help="label maps (codes 0-5) and previews")
    p.add_argument("--model", required=True)
    p.add_argument("images", nargs="*")
    p.add_argument("--station", help="a station folder: its photometry_jpg frames")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto")
    e = sub.add_parser("eval", help="per-class recall / precision against hand labels")
    e.add_argument("--model", required=True)
    e.add_argument("--hand", required=True, help="hand label maps (<stem>.png, codes 1-5)")
    e.add_argument("--images", required=True, help="the images (<stem>.png)")
    e.add_argument("--split", choices=["held", "fit", "all"], default="held",
                   help="the card's held-out frames (default), the frames it trained on, or every label")
    e.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    from PIL import Image
    if a.cmd == "init":
        import torch
        model, card = from_binary(a.src, noise=0.0 if a.exact else 1e-3)
        res: Dict[str, Any] = {"from": card["init_from"], "out": a.out, "classes": CLASSES}
        if a.check:
            from .model import load_model
            binm, bcard = load_model(card["init_from"], "cpu")
            img = _read_rgb(a.check)
            x, (nh, nw) = prep(img, bcard)
            with torch.no_grad():
                lb = binm(torch.from_numpy(x)[None])[0, 0, :nh, :nw].numpy()
                z = model.eval()(torch.from_numpy(x)[None])[0, :, :nh, :nw].permute(1, 2, 0).numpy()
            d = np.abs(1 / (1 + np.exp(-side_logit(z))) - 1 / (1 + np.exp(-lb)))
            res["check"] = {"max_abs_prob_diff": float(d.max()), "ok": bool(d.max() < (1e-4 if a.exact else 2e-2))}
        save(model, card, a.out)
    elif a.cmd == "predict":
        model, card = load(a.model, _device(a.device))
        out = Path(a.out)
        for d in ("labels", "preview"):
            (out / d).mkdir(parents=True, exist_ok=True)
        rows, errors = [], []
        for stem, src in _inputs(a.images, a.station):
            try:
                rgb = _read_rgb(src)
                lab, _ = predict_labels(rgb, model, card)
                Image.fromarray(lab).save(out / "labels" / f"{stem}.png")
                im = Image.fromarray(colorize(rgb, lab))
                im.thumbnail((1200, 1200))
                im.save(out / "preview" / f"{stem}.jpg", quality=85)
                rows.append({"stem": stem, **{n: round(float((lab == k + 1).mean()), 4) for k, n in enumerate(CLASSES)}})
            except Exception as ex:  # noqa: BLE001 - one bad frame does not stop the rest
                errors.append(f"{stem}: {type(ex).__name__}: {ex}")
        (out / "predict.json").write_text(json.dumps({"model": a.model, "frames": rows, "errors": errors}, indent=1),
                                          encoding="utf-8")
        res = {"out": str(out), "frames": len(rows), "n_errors": len(errors), "errors": errors[:20]}
    else:
        model, card = load(a.model, _device(a.device))
        hand = Path(a.hand)
        if a.split == "fit":
            stems = card.get("fit_frames") or []
        elif a.split == "held":
            stems = card.get("held_out_frames") or []
        else:
            stems = [p.stem for p in sorted(hand.glob("*.png"))]
        stems = [s for s in stems if (Path(a.images) / f"{s}.png").is_file() and (hand / f"{s}.png").is_file()]
        pairs = [(_read_rgb(Path(a.images) / f"{s}.png"), np.asarray(Image.open(hand / f"{s}.png"))) for s in stems]
        res = {"model": a.model, "split": a.split, **evaluate(model, card, pairs, stems)}
        if a.split == "fit":
            res["note"] = "in-sample: the frames the model trained on; only the held-out split measures it"
    print(json.dumps({"ok": True, "result": res}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
