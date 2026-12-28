"""Mask inference with a cached model (loaded once per checkpoint and device)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .model import canvas_of, fit_to_canvas, load_model, needs_quad_split, quad_boxes
from ..mask_levels import island_px, probability_to_mask, remove_small_islands  # noqa: F401 (0.99.9: torch-free)

PathLike = Union[str, Path]


def pick_device(device: str = "auto") -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


@lru_cache(maxsize=4)
def _cached(checkpoint: str, device: str):
    return load_model(checkpoint, device)


def get_model(checkpoint: Optional[PathLike] = None, device: str = "auto"):
    """(model, card) for a checkpoint path, a registry name (default: the released model) or a file
    name in ``checkpoints_dir()`` - see :func:`rover_photogrammetry.mask.hub.resolve_checkpoint`.  Cached."""
    from .hub import resolve_checkpoint
    path = resolve_checkpoint(checkpoint)
    return _cached(str(path), pick_device(device))


_CARD = object()          # sentinel: "take the value from the model card"


@torch.no_grad()
def predict_probability(model, card: Dict[str, Any], image_0_255: np.ndarray,
                        quad_split_above: Any = _CARD, sun: Optional[Any] = None,
                        geo: Optional[Dict[str, Any]] = None, keep: Optional[Sequence[str]] = None,
                        classes_out: Optional[list] = None) -> np.ndarray:
    """
    ``image_0_255``: H x W x 3 float/uint8 RGB on a 0-255 scale.
    Returns the H x W float32 probability of 'include' (terrain).

    Frames whose long side exceeds ``quad_split_above`` (default: the card's
    value; None in pre-v0p6 cards = never) are run as four overlapping
    quadrants, exactly as the model was trained, and stitched from the
    quadrant cores.  A quadrant whose core is all zero (padding) is not run:
    probability 0 there.

    ``geo`` (1.1.4): the frame's geometry (rover_photogrammetry.mask.geometry_maps.frame_geometry) for a model whose card has
    ``geometry_maps`` or ``camera_groups``; a quadrant takes its own part of the maps.

    1.1.5.dev25 (Christian, 17 Dec 2026: the SfM keeps the rover shadows and leaves out the sky): for a multi-class
    model (the card has ``classes``), ``keep`` names the classes whose summed softmax probability is returned
    (:func:`keep_probability`); None = the card's keep side, terrain + sky, the binary model's rule.  A binary model
    ignores ``keep``.  ``classes_out``: a list that gets the H x W uint8 class map (codes 1-5, rover_photogrammetry.mask.multiclass;
    the most probable class) of a multi-class model appended (nothing for a binary one).
    """
    if image_0_255.ndim != 3 or image_0_255.shape[2] != 3:
        raise ValueError("image must be H x W x 3")
    if getattr(sun, "geo", None) is not None or type(sun).__name__ == "FrameGeometry":   # rover_photogrammetry.mask.sun_input.FrameGeometry
        geo = geo if geo is not None else sun.geo
        sun = list(sun) or None
    thr = card.get("quad_split_above") if quad_split_above is _CARD else quad_split_above
    H0, W0 = image_0_255.shape[:2]
    multi = classes_out is not None and bool(card.get("classes"))
    kw = {}                         # only when asked: the call is the same as before for the binary path
    if keep is not None:
        kw["keep"] = keep
    if multi:
        kw["want_classes"] = True
    if not needs_quad_split(H0, W0, thr):
        r = (_predict_frame(model, card, image_0_255, sun, geo, **kw) if geo is not None
             else _predict_frame(model, card, image_0_255, sun, **kw))
        if multi:
            r, cl = r
            classes_out.append(cl)
        return r
    out = np.zeros((H0, W0), np.float32)
    cls = np.zeros((H0, W0), np.uint8) if multi else None
    for (y0, y1, x0, x1), (cy0, cy1, cx0, cx1) in quad_boxes(H0, W0, int(card.get("quad_overlap", 64))):
        if not np.any(image_0_255[cy0:cy1, cx0:cx1]):      # quadrant is pure padding
            continue
        crop = image_0_255[y0:y1, x0:x1]
        p = (_predict_frame(model, card, crop, sun, geo, (y0, y1, x0, x1), (H0, W0), **kw)
             if geo is not None else _predict_frame(model, card, crop, sun, **kw))
        if multi:
            p, c = p
            cls[cy0:cy1, cx0:cx1] = c[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        out[cy0:cy1, cx0:cx1] = p[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    if multi:
        classes_out.append(cls)
    return out


@torch.no_grad()
def geometry_inputs(model, card: Dict[str, Any], geo: Optional[Dict[str, Any]], image_hw, out_hw, canvas_hw, device,
                    box=None):
    """1.1.4: (maps tensor or None, camera tuple or None) for a model that takes them, from a frame's geometry."""
    g = c = None
    if geo is None:
        return g, c
    if getattr(model, "geo_channels", 0):
        from .geometry_maps import blank_nodata, select, view
        m = view(select(geo, card["geometry_maps"]), image_hw, out_hw, box, canvas_hw)
        nd = geo.get("nodata_view") if card.get("geometry_nodata_blank") else None   # models trained so (1.1.4.dev1 on)
        g = torch.from_numpy(blank_nodata(m, nd))[None].to(device)
    if getattr(model, "camera_groups", 0):
        c = (torch.tensor([int(geo["group"])], device=device), torch.tensor([float(geo["log_hfov"])], device=device))
    return g, c


def keep_indices(card: Dict[str, Any], keep: Optional[Sequence[str]]) -> Optional[list]:
    """1.1.5.dev25: the output channels of a multi-class card's ``keep`` classes, or None for the card's own keep
    side (``keep`` None, or exactly terrain + sky).  An unknown name is an error, and so is a set that keeps
    hardware or boom: the mask exists to keep the rover out."""
    if keep is None:
        return None
    names = list(card.get("classes") or [])
    keep = list(dict.fromkeys(keep))
    bad = [k for k in keep if k not in names]
    if bad:
        raise ValueError(f"masking.keep_classes {bad}: not classes of this model ({names})")
    if any(k in ("hardware", "boom") for k in keep):
        raise ValueError(f"masking.keep_classes {keep}: the rover hardware and the boom are always masked")
    if not keep:
        raise ValueError("masking.keep_classes is empty: nothing would be kept")
    if sorted(keep) == ["sky", "terrain"]:
        return None
    return [names.index(k) for k in keep]


def keep_probability(logit, idx):
    """(N, C, H, W) logits -> (N, 1, H, W) probability of the classes ``idx`` (summed softmax)."""
    return torch.softmax(logit.float(), 1)[:, idx].sum(1, keepdim=True)


def _predict_frame(model, card: Dict[str, Any], image_0_255: np.ndarray, sun: Optional[Any] = None,
                   geo: Optional[Dict[str, Any]] = None, box: Optional[Tuple[int, int, int, int]] = None,
                   full_hw: Optional[Tuple[int, int]] = None, keep: Optional[Sequence[str]] = None,
                   want_classes: bool = False):
    device = next(model.parameters()).device
    cw, ch = canvas_of(card)
    H0, W0 = image_0_255.shape[:2]
    nh, nw = fit_to_canvas(H0, W0, int(card["input_size"]), (cw, ch))
    img = cv2.resize(np.clip(image_0_255, 0, 255).astype(np.float32), (nw, nh), interpolation=cv2.INTER_LINEAR)
    img = np.pad(img, ((0, ch - nh), (0, cw - nw), (0, 0)))
    x = torch.from_numpy(img).permute(2, 0, 1)[None].to(device) / 255.0
    mean = torch.tensor(card["normalisation"]["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(card["normalisation"]["std"], device=device).view(1, 3, 1, 1)
    s = None
    if getattr(model, "sun_input", False) and sun is not None:   # 1.1.0: the frame's Sun vector (rover_photogrammetry.mask.sun_input)
        s = torch.as_tensor(np.asarray(sun, np.float32)[None], device=device)
    if geo is not None and getattr(model, "geo_channels", 0):  # 1.1.4: no geometry where the image has no data
        from .multiclass import nodata_mask
        nd = np.zeros((ch, cw), np.uint8)
        nd[:nh, :nw] = cv2.resize(nodata_mask(image_0_255).astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
        nd[nh:, :], nd[:, nw:] = 1, 1
        geo = dict(geo, nodata_view=nd)
    g, c = geometry_inputs(model, card, geo, full_hw or (H0, W0), (nh, nw), (ch, cw), device, box)
    logit = model((x - mean) / std, s, g, c)
    cl = None
    if logit.shape[1] > 1:          # 1.1.3: a multi-class model (rover_photogrammetry.mask.multiclass): P(terrain + sky) = sigmoid(side logit)
        if want_classes:            # 1.1.5.dev25: the class map (codes 1..), from the logits at the frame's size
            z = F.interpolate(logit[:, :, :nh, :nw].float(), size=(H0, W0), mode="bilinear", align_corners=False)
            cl = (z.argmax(1)[0] + 1).to(torch.uint8).cpu().numpy()
        idx = keep_indices(card, keep)
        if idx is None:
            from .multiclass import side_logit_torch
            p = torch.sigmoid(side_logit_torch(logit))
        else:                       # 1.1.5.dev25: the probability of the classes the steps keep (masking.keep_classes)
            p = keep_probability(logit, idx)
    else:
        p = torch.sigmoid(logit)
    p = p[:, :, :nh, :nw]
    p = F.interpolate(p, size=(H0, W0), mode="bilinear", align_corners=False)[0, 0]
    p = p.float().cpu().numpy()
    return (p, cl) if want_classes else p


def infer_mask(image_0_255: np.ndarray, checkpoint: PathLike, device: str = "auto",
               threshold: Optional[float] = None, dilate_kernel: Optional[int] = None,
               quad_split_above: Any = _CARD, min_island_frac: Optional[float] = None,
               sun: Optional[Any] = None, geo: Optional[Dict[str, Any]] = None,
               keep: Optional[Sequence[str]] = None, classes_out: Optional[list] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """-> (mask uint8 0/255, probability float32, model card).  ``quad_split_above``:
    see :func:`predict_probability` (default from the card; None disables).  ``threshold``, ``dilate_kernel``,
    ``min_island_frac``: None = the card's (cards before 0.99.9 have no islands: 0).  ``keep``, ``classes_out``
    (1.1.5.dev25): see :func:`predict_probability`."""
    model, card = get_model(checkpoint, device)
    prob = predict_probability(model, card, image_0_255, quad_split_above, sun, geo, keep=keep, classes_out=classes_out)
    thr = card["threshold"] if threshold is None else threshold
    dk = card["dilate_kernel"] if dilate_kernel is None else dilate_kernel
    mi = card.get("min_island_frac", 0.0) if min_island_frac is None else min_island_frac
    return probability_to_mask(prob, float(thr), int(dk), float(mi or 0.0)), prob, card
