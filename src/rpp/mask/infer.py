"""Mask inference with a cached model (loaded once per checkpoint and device)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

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
    name in ``checkpoints_dir()`` - see :func:`rpp.mask.hub.resolve_checkpoint`.  Cached."""
    from .hub import resolve_checkpoint
    path = resolve_checkpoint(checkpoint)
    return _cached(str(path), pick_device(device))


_CARD = object()          # sentinel: "take the value from the model card"


@torch.no_grad()
def predict_probability(model, card: Dict[str, Any], image_0_255: np.ndarray,
                        quad_split_above: Any = _CARD, sun: Optional[Any] = None,
                        geo: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """
    ``image_0_255``: H x W x 3 float/uint8 RGB on a 0-255 scale.
    Returns the H x W float32 probability of 'include' (terrain).

    Frames whose long side exceeds ``quad_split_above`` (default: the card's
    value; None in pre-v0p6 cards = never) are run as four overlapping
    quadrants, exactly as the model was trained, and stitched from the
    quadrant cores.  A quadrant whose core is all zero (padding) is not run:
    probability 0 there.

    ``geo`` (1.1.4): the frame's geometry (rpp.mask.geometry_maps.frame_geometry) for a model whose card has
    ``geometry_maps`` or ``camera_groups``; a quadrant takes its own part of the maps.
    """
    if image_0_255.ndim != 3 or image_0_255.shape[2] != 3:
        raise ValueError("image must be H x W x 3")
    if getattr(sun, "geo", None) is not None or type(sun).__name__ == "FrameGeometry":   # rpp.mask.sun_input.FrameGeometry
        geo = geo if geo is not None else sun.geo
        sun = list(sun) or None
    thr = card.get("quad_split_above") if quad_split_above is _CARD else quad_split_above
    H0, W0 = image_0_255.shape[:2]
    if not needs_quad_split(H0, W0, thr):
        return _predict_frame(model, card, image_0_255, sun, geo) if geo is not None else _predict_frame(model, card, image_0_255, sun)
    out = np.zeros((H0, W0), np.float32)
    for (y0, y1, x0, x1), (cy0, cy1, cx0, cx1) in quad_boxes(H0, W0, int(card.get("quad_overlap", 64))):
        if not np.any(image_0_255[cy0:cy1, cx0:cx1]):      # quadrant is pure padding
            continue
        crop = image_0_255[y0:y1, x0:x1]
        p = (_predict_frame(model, card, crop, sun, geo, (y0, y1, x0, x1), (H0, W0)) if geo is not None
             else _predict_frame(model, card, crop, sun))
        out[cy0:cy1, cx0:cx1] = p[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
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


def _predict_frame(model, card: Dict[str, Any], image_0_255: np.ndarray, sun: Optional[Any] = None,
                   geo: Optional[Dict[str, Any]] = None, box: Optional[Tuple[int, int, int, int]] = None,
                   full_hw: Optional[Tuple[int, int]] = None) -> np.ndarray:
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
    if getattr(model, "sun_input", False) and sun is not None:   # 1.1.0: the frame's Sun vector (rpp.mask.sun_input)
        s = torch.as_tensor(np.asarray(sun, np.float32)[None], device=device)
    if geo is not None and getattr(model, "geo_channels", 0):  # 1.1.4: no geometry where the image has no data
        from .multiclass import nodata_mask
        nd = np.zeros((ch, cw), np.uint8)
        nd[:nh, :nw] = cv2.resize(nodata_mask(image_0_255).astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
        nd[nh:, :], nd[:, nw:] = 1, 1
        geo = dict(geo, nodata_view=nd)
    g, c = geometry_inputs(model, card, geo, full_hw or (H0, W0), (nh, nw), (ch, cw), device, box)
    logit = model((x - mean) / std, s, g, c)
    if logit.shape[1] > 1:          # 1.1.3: a multi-class model (rpp.mask.multiclass): P(terrain + sky) = sigmoid(side logit)
        from .multiclass import side_logit_torch
        logit = side_logit_torch(logit)
    p = torch.sigmoid(logit)[:, :, :nh, :nw]
    p = F.interpolate(p, size=(H0, W0), mode="bilinear", align_corners=False)[0, 0]
    return p.float().cpu().numpy()


def infer_mask(image_0_255: np.ndarray, checkpoint: PathLike, device: str = "auto",
               threshold: Optional[float] = None, dilate_kernel: Optional[int] = None,
               quad_split_above: Any = _CARD, min_island_frac: Optional[float] = None,
               sun: Optional[Any] = None, geo: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """-> (mask uint8 0/255, probability float32, model card).  ``quad_split_above``:
    see :func:`predict_probability` (default from the card; None disables).  ``threshold``, ``dilate_kernel``,
    ``min_island_frac``: None = the card's (cards before 0.99.9 have no islands: 0)."""
    model, card = get_model(checkpoint, device)
    prob = predict_probability(model, card, image_0_255, quad_split_above, sun, geo)
    thr = card["threshold"] if threshold is None else threshold
    dk = card["dilate_kernel"] if dilate_kernel is None else dilate_kernel
    mi = card.get("min_island_frac", 0.0) if min_island_frac is None else min_island_frac
    return probability_to_mask(prob, float(thr), int(dk), float(mi or 0.0)), prob, card
