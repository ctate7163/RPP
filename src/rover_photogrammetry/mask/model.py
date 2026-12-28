"""
ConvNeXt segmentation network (terrain = 1 / exclude = 0) and checkpoint I/O.

Architecture of the network that produced ``convnext_tiny_seg_best.pt``:
timm ConvNeXt backbone (features_only) -> 3-level FPN (strides 8/16/32) ->
lite ASPP (stride 8) -> x2 upsample -> 1-channel logits at stride 4, bilinearly
resized to the input size.

``stride4=True`` (v0p6, the training default) adds the backbone's first stage
(stride 4) as a DeepLabv3+-style skip: 1x1 projection to 48 channels,
concatenated with the upsampled ASPP output, fused by a 3x3 conv.  Without it
the boundary is decided on the stride-8 grid (8 x 8 input pixels per cell).
Cards written before v0p6 have no ``stride4`` key and load as ``False``.

Every checkpoint ``<name>.pt`` travels with a model card ``<name>.json``.
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import ondisk

PathLike = Union[str, Path]

SUPPORTED_BACKBONES = ("convnext_tiny", "convnext_base")

DEFAULT_CARD: Dict[str, Any] = {
    "card_version": 1,
    "architecture": "ConvNeXtSeg",
    "backbone": "convnext_tiny",
    "fpn_width": 256,
    "input_size": 1648,              # long side after resizing (never enlarged beyond the canvas)
    # canvas [W, H] the resized image is zero-padded into (bottom/right).  Absent in
    # cards written before v0p5 -> square [input_size, input_size], the old behavior.
    "normalisation": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
    "input_range": "0-255 linear 8-bit-equivalent RGB (RPP color pipeline)",
    "output": "logit; sigmoid > threshold = include in reconstruction (terrain)",
    "threshold": 0.4,
    "dilate_kernel": 3,              # cards before 0.99.9 dilate the include region; new cards set 0
    "min_island_frac": 0.0,          # 0.99.9: islands under this share of the frame removed (connected components)
    "step_thresholds": None,         # 0.99.9: {"sfm": t, "tight": t} on the stored probability (rover_photogrammetry.mask_levels)
    "state_dict_key": "model",
    "stride4": False,                # stride-4 skip in the decoder (absent in older cards)
    "stride2": False,                # 1.1.0: a stride-2 refinement of the logit from an image skip (absent: off)
    "sun_input": False,              # 1.1.0: the Sun's geometry as an input (rover_photogrammetry.mask.sun_input; absent: off)
    "phase_corrected_input": False,  # 1.1.0: trained on images with the phase correction (rover_photogrammetry.phase): the pipeline
                                     # gives such a model the corrected image, any other the image before it
    # frames whose long side exceeds this are processed as four overlapping quadrants
    # (training and inference).  None (absent in older cards) = never split.
    "quad_split_above": None,
    "quad_overlap": 64,              # px at full resolution, each side of the center lines
}

S4_CHANNELS = 48
S2_CHANNELS = 24                 # the stride-2 image skip
S2_WIDTH = 48                    # the stride-2 refinement's width
PRIOR_CLIP = 0.02                # 1.1.4: the lookup prior is used between 2 % and 98 % (a log-odds of at most 3.9)
CAMERA_EMBED = 16                # 1.1.4: the width of the camera group's embedding (rover_photogrammetry.mask.geometry_maps.CAMERA_GROUPS)


class TinyFPN(nn.Module):
    def __init__(self, chs, out_ch=192):
        super().__init__()
        c2, c3, c4 = chs
        self.l2 = nn.Conv2d(c2, out_ch, 1, bias=False)
        self.l3 = nn.Conv2d(c3, out_ch, 1, bias=False)
        self.l4 = nn.Conv2d(c4, out_ch, 1, bias=False)
        self.bn2, self.bn3, self.bn4 = (nn.BatchNorm2d(out_ch) for _ in range(3))
        self.act = nn.ReLU(inplace=True)
        self.smooth = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)

    def forward(self, c2, c3, c4):
        p4 = self.act(self.bn4(self.l4(c4)))
        p3 = self.act(self.bn3(self.l3(c3))) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.act(self.bn2(self.l2(c2))) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        return self.smooth(p2)


class LiteASPP(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.b1 = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.b2 = nn.Conv2d(in_ch, out_ch, 3, padding=2, dilation=2, bias=False)
        self.b3 = nn.Conv2d(in_ch, out_ch, 3, padding=4, dilation=4, bias=False)
        self.proj = nn.Conv2d(out_ch * 3, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.proj(torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1))
        return self.act(self.bn(y))


def canvas_of(card: Dict[str, Any]) -> Tuple[int, int]:
    """(W, H) of the network input canvas described by a model card."""
    c = card.get("canvas")
    s = int(card["input_size"])
    return (int(c[0]), int(c[1])) if c else (s, s)


def fit_to_canvas(h: int, w: int, input_size: int, canvas: Tuple[int, int]) -> Tuple[int, int]:
    """New (h, w): long side -> input_size, then shrunk further if needed to fit the canvas."""
    cw, ch = canvas
    r = min(input_size / max(h, w), cw / w, ch / h)
    return min(ch, int(round(h * r))), min(cw, int(round(w * r)))


Box = Tuple[int, int, int, int]            # y0, y1, x0, x1 (end-exclusive)


def needs_quad_split(h: int, w: int, quad_split_above: Optional[int]) -> bool:
    """True when the long side exceeds ``quad_split_above`` (None / 0 = never)."""
    return bool(quad_split_above) and max(h, w) > int(quad_split_above)


def quad_boxes(h: int, w: int, overlap: int = 64) -> List[Tuple[Box, Box]]:
    """
    The four quadrants of an h x w frame as ``(crop, core)`` pairs, in the order
    top-left, top-right, bottom-left, bottom-right.  ``crop`` extends ``overlap``
    px past the center lines (context for the network); ``core`` is the exact
    quadrant, in frame coordinates, that the crop's prediction is kept for.
    The cores tile the frame exactly.
    """
    ym, xm = h // 2, w // 2
    oy, ox = min(int(overlap), h - ym), min(int(overlap), w - xm)
    out = []
    for (cy0, cy1, y0, y1) in ((0, ym, 0, min(h, ym + oy)), (ym, h, max(0, ym - oy), h)):
        for (cx0, cx1, x0, x1) in ((0, xm, 0, min(w, xm + ox)), (xm, w, max(0, xm - ox), w)):
            out.append(((y0, y1, x0, x1), (cy0, cy1, cx0, cx1)))
    return out


def _hub_reachable(host: str = "huggingface.co", timeout: float = 3.0) -> bool:
    import socket
    try:
        socket.setdefaulttimeout(timeout)
        socket.getaddrinfo(host, 443)
        return True
    except OSError:
        return False
    finally:
        socket.setdefaulttimeout(None)


def _cached_weights(model_name: str):
    """Path of timm/<model_name> weights already in the local Hugging Face cache, or None."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    for fname in ("model.safetensors", "pytorch_model.bin"):
        p = try_to_load_from_cache(f"timm/{model_name}", fname)
        if isinstance(p, str) and Path(p).is_file():
            return p
    return None


def read_state_dict(path: PathLike) -> Dict[str, torch.Tensor]:
    """Tensors from a ``.safetensors`` or torch (``.pt``/``.pth``/``.bin``) file; unwraps {"model": ...}."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"weights file not found: {path}")
    with open(path, "rb") as f:
        head = f.read(16)
    is_st = path.suffix.lower() == ".safetensors" or (len(head) >= 9 and head[8:9] == b"{")
    if is_st:
        from safetensors.torch import load_file
        return load_file(str(path), device="cpu")
    try:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:                                          # noqa: BLE001  e.g. FAIR .pth with argparse args
        warnings.warn(f"{Path(path).name} holds pickled Python objects; loading it with weights_only=False "
                      f"(only do this for files you trust)")
        state = torch.load(str(path), map_location="cpu", weights_only=False)
    for key in ("model", "state_dict", "model_state"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    return state


def load_backbone_weights(bb: nn.Module, backbone: str, path: PathLike) -> Dict[str, Any]:
    """
    Load ImageNet weights for a timm ConvNeXt into the ``features_only`` backbone
    ``bb``: a timm/Hugging Face ``model.safetensors`` or an original FAIR
    ``convnext_*.pth`` (converted with timm's filter).  The classifier head is
    dropped, so in1k, in22k and fine-tuned files all work.  Every backbone
    tensor must be matched, else ValueError (e.g. tiny weights for base).
    """
    import timm
    from timm.models.convnext import checkpoint_filter_fn
    state = read_state_dict(path)
    if any(k.startswith("bb.") for k in state):
        raise ValueError(f"{Path(path).name} is a ConvNeXtSeg checkpoint: use init_from=, not pretrained_file=")
    full = timm.create_model(backbone, pretrained=False, num_classes=0)
    state = checkpoint_filter_fn(state, full)                       # FAIR -> timm names; no-op for timm files
    state = {k: v for k, v in state.items() if not k.startswith("head.")}
    renamed = {}
    for k, v in state.items():
        top, _, rest = k.partition(".")
        if top in ("stem", "stages") and rest[:1].isdigit():
            idx, _, tail = rest.partition(".")
            k = f"{top}_{idx}.{tail}"
        renamed[k] = v
    own = bb.state_dict()
    bad = [k for k in own if k not in renamed or tuple(renamed[k].shape) != tuple(own[k].shape)]
    if bad:
        raise ValueError(f"{Path(path).name} does not fit timm {backbone}: {len(bad)} of {len(own)} backbone "
                         f"tensors missing or mis-shaped (e.g. {bad[0]}) — wrong model size?")
    bb.load_state_dict({k: renamed[k] for k in own}, strict=True)
    return {"file": str(path), "tensors": len(own), "summary": f"ImageNet backbone {len(own)}/{len(own)} tensors "
            f"from {Path(path).name}"}


def find_pretrained_file(backbone: str, extra: Sequence[PathLike] = ()) -> Tuple[Optional[str], List[str]]:
    """1.1.4: a local file of ImageNet weights for ``backbone``, and what was tried.  In order: RPP_IMAGENET_WEIGHTS,
    ``extra``, ``<backbone>.fb_in22k.safetensors`` (then ``.fb_in1k``) in RPP_CHECKPOINTS, the checkpoints folders of
    D:\\code\\RPP_mask and D:\\code\\RPP, the Hugging Face cache (HF_HOME or ~/.cache/huggingface, any snapshot),
    then a download from the hub into that cache."""
    import glob
    import os
    tried: List[str] = []
    names = [f"{backbone}.fb_in22k", f"{backbone}.fb_in22k_ft_in1k", f"{backbone}.fb_in1k"]
    cands: List[str] = []
    from .. import env as rpp_env
    if rpp_env.get("RPP_IMAGENET_WEIGHTS"):
        cands.append(rpp_env.get("RPP_IMAGENET_WEIGHTS"))
    cands += [str(p) for p in extra]
    dirs = [rpp_env.get("RPP_CHECKPOINTS") or "", r"D:\code\RPP_mask\checkpoints", r"D:\code\RPP\checkpoints"]
    for d in dirs:
        if d:
            cands += [str(Path(d) / f"{n}.safetensors") for n in names]
    hf = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")) / "hub"
    for n in names:
        cands += sorted(glob.glob(str(hf / f"models--timm--{n}" / "snapshots" / "*" / "model.safetensors")))
    for c in cands:
        tried.append(c)
        if c and Path(c).is_file():
            return c, tried
    for n in names[:1] + names[2:]:
        try:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(f"timm/{n}", "model.safetensors")
            tried.append(f"hub timm/{n}: {p}")
            return p, tried
        except Exception as e:                                # noqa: BLE001
            tried.append(f"hub timm/{n}: {type(e).__name__}: {str(e)[:200]}")
    return None, tried


def create_backbone(backbone: str, pretrained: bool, pretrained_file: str = None):
    """
    timm ConvNeXt (features_only).  ImageNet weights, in order: ``pretrained_file``
    (a local timm/HF ``model.safetensors`` or ``.pth``), the Hugging Face hub, the
    local HF cache (used automatically when the hub is unreachable).  Fails with
    instructions rather than silently training from random weights.
    """
    import timm
    if not pretrained:
        return timm.create_model(backbone, features_only=True, pretrained=False)
    if pretrained_file:
        bb = timm.create_model(backbone, features_only=True, pretrained=False)
        load_backbone_weights(bb, backbone, pretrained_file)
        return bb
    offline = not _hub_reachable()
    errors = []
    for name in (f"{backbone}.fb_in22k", backbone):
        if offline:                                           # no network: look in the HF cache only
            cached = _cached_weights(name)
            if cached:
                return timm.create_model(backbone, features_only=True, pretrained=True,
                                         pretrained_cfg_overlay=dict(file=cached))
            errors.append(f"{name}: not in local cache")
            continue
        try:
            return timm.create_model(name, features_only=True, pretrained=True)
        except Exception as e:                                # noqa: BLE001
            # 1.1.4 (12 Dec 2026, mask v6.5's first start): the hub answered DNS but the download failed, and the
            # cache was never looked at - now it is, and the error says why the download failed
            cached = _cached_weights(name)
            if cached:
                return timm.create_model(backbone, features_only=True, pretrained=True,
                                         pretrained_cfg_overlay=dict(file=cached))
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:200]}")
    raise RuntimeError(
        f"No ImageNet weights for {backbone}: huggingface.co is {'unreachable' if offline else 'reachable'} "
        f"and the local cache has none ({'; '.join(errors)}).  Options: "
        f"(1) TrainConfig(init_from=<existing ConvNeXtSeg checkpoint with the same backbone>);  "
        f"(2) TrainConfig(pretrained_file=<model.safetensors of timm/{backbone}.fb_in22k, or a FAIR .pth>) downloaded on a "
        f"networked machine, e.g. https://huggingface.co/timm/{backbone}.fb_in22k/resolve/main/model.safetensors "
        f"saved as checkpoints/{backbone}.fb_in22k.safetensors;  (3) pretrained=False (random init, not recommended).")


class ConvNeXtSeg(nn.Module):
    def __init__(self, backbone: str = "convnext_tiny", pretrained: bool = False, fpn_width: int = 256,
                 pretrained_file: str = None, stride4: bool = False, stride2: bool = False,
                 sun_input: bool = False, sun_dim: int = None, num_outputs: int = 1, geo_channels: int = 0,
                 camera_groups: int = 0, prior_start: Optional[Tuple[int, int]] = None):
        super().__init__()
        if backbone not in SUPPORTED_BACKBONES:
            raise ValueError(f"backbone must be one of {SUPPORTED_BACKBONES}; got {backbone!r}")
        self.backbone_name = backbone
        self.bb = create_backbone(backbone, pretrained, pretrained_file)
        chs = self.bb.feature_info.channels()
        self.stride4 = bool(stride4)
        self.pick = [-4, -3, -2, -1] if self.stride4 else [-3, -2, -1]
        self.fpn = TinyFPN([chs[i] for i in (-3, -2, -1)], out_ch=fpn_width)
        self.aspp = LiteASPP(fpn_width, fpn_width)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        if self.stride4:
            self.s4 = nn.Sequential(nn.Conv2d(chs[-4], S4_CHANNELS, 1, bias=False),
                                    nn.BatchNorm2d(S4_CHANNELS), nn.ReLU(inplace=True))
            self.fuse = nn.Sequential(nn.Conv2d(fpn_width + S4_CHANNELS, fpn_width, 3, padding=1, bias=False),
                                      nn.BatchNorm2d(fpn_width), nn.ReLU(inplace=True))
        # 1.1.3 (Christian, 11 Dec 2026: the six-class rover-image model, from rpi's mc_convnext): ``num_outputs`` > 1
        # gives one logit per class (rover_photogrammetry.mask.multiclass: hardware, boom, rover_shadow, terrain, sky); the card's
        # ``classes`` sets it.  The decoder is the same, so a multi-class model starts from a binary checkpoint by
        # splitting its last layer (rover_photogrammetry.mask.multiclass.from_binary).
        self.num_outputs = int(num_outputs)
        # 1.1.4 (Christian, 11 Dec 2026, 19:48): the stride-2 refinement takes a multi-class head too - its last layer
        # gives one correction per output (zero at the start), and it sees every output's stride-4 logit
        self.head = nn.Sequential(
            nn.Conv2d(fpn_width, fpn_width // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_width // 2), nn.ReLU(inplace=True),
            nn.Conv2d(fpn_width // 2, self.num_outputs, 1))
        if self.num_outputs == 1:
            with torch.no_grad():
                self.head[-1].bias.fill_(math.log(0.55 / 0.45))
        # 1.1.0 (Christian, 2 Dec 2026: "try using A finer decoder like stride 2"): ConvNeXt's first features are at
        # stride 4, so the finer level comes from the image itself - two 3x3 convolutions to stride 2 (skip2) - joined
        # with the decoder's features brought to stride 2 (reduce2), and a small head (refine2) whose output is ADDED to
        # the stride-4 logit upsampled to stride 2.  refine2's last layer starts at zero: a model started from a
        # stride-4 checkpoint gives that checkpoint's masks exactly until training moves it, and learns only the
        # correction at the borders.
        # 1.1.0 (Christian, 2 Dec 2026: "build Sun geometry as an input"): the frame's Sun vector
        # (rover_photogrammetry.mask.sun_input) through two layers to a scale and a shift of every decoder feature channel (FiLM).  The
        # last layer starts at zero - scale 1, shift 0 - so a model started from a checkpoint without it gives that
        # checkpoint's masks until training moves it; a frame without the vector (None) is decoded as before.
        # 1.1.3: ``sun_dim`` - the length of the geometry vector (rover_photogrammetry.mask.sun_input: 6 for version 1, the default; 33 for
        # version 2 with the rover frame, arm and suspension).
        self.sun_input = bool(sun_input)
        if self.sun_input:
            from .sun_input import SUN_DIM
            self.sun_dim = int(sun_dim or SUN_DIM)
            self.film = nn.Sequential(nn.Linear(self.sun_dim, 64), nn.ReLU(inplace=True), nn.Linear(64, 2 * fpn_width))
            with torch.no_grad():
                self.film[-1].weight.zero_()
                self.film[-1].bias.zero_()
        # 1.1.4 (Christian, 11 Dec 2026, 15:00: "Per-pixel geometry channels, not a global vector ... Widen the first
        # layer's input and add a 1x1 conv from the geometry channels into the decoder, with all new weights zero"):
        # ``geo_channels`` maps of the frame's geometry (rover_photogrammetry.mask.geometry_maps: each pixel's ray in the rover frame,
        # the Sun, the shadow's place on flat ground, the lookup prior) enter twice - as extra input channels of the
        # backbone's first convolution, and through a 1x1 convolution added to the decoder's stride-4 features before
        # the head.  Every new weight starts at zero: a model started from a checkpoint without the maps gives that
        # checkpoint's output until training moves it, and a frame without maps (None) is decoded as before.
        self.geo_channels = int(geo_channels or 0)
        if self.geo_channels:
            if not self.stride4:
                raise ValueError("geometry maps need the stride-4 decoder")
            old = self.bb.stem_0
            new = nn.Conv2d(3 + self.geo_channels, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :3].copy_(old.weight)
                if old.bias is not None:
                    new.bias.copy_(old.bias)
            self.bb.stem_0 = new
            self.geo4 = nn.Conv2d(self.geo_channels, fpn_width, 1)
            with torch.no_grad():
                self.geo4.weight.zero_()
                self.geo4.bias.zero_()
        # 1.1.4 (the same instructions: "a learned embedding for the camera group (NL, NR, ZL, ZR, FL, FR, RL, RR,
        # WATSON) plus log_hfov, fed through the existing global FiLM"): the rays say where each pixel points, the
        # embedding which camera's conventions apply.  A scale and a shift of the decoder's features, as the Sun
        # vector's; its last layer starts at zero.
        self.camera_groups = int(camera_groups or 0)
        if self.camera_groups:
            self.cam_embed = nn.Embedding(self.camera_groups, CAMERA_EMBED)
            self.cam_film = nn.Sequential(nn.Linear(CAMERA_EMBED + 1, 64), nn.ReLU(inplace=True), nn.Linear(64, 2 * fpn_width))
            with torch.no_grad():
                self.cam_film[-1].weight.zero_()
                self.cam_film[-1].bias.zero_()
        # 1.1.4 mask v6.5 (Christian, 11 Dec 2026, 19:19: "start knowing the ... rover pointing info"): the lookup
        # prior P(masked | camera group, azimuth, elevation) (rover_photogrammetry.mask.geometry_maps.PriorTable; alone a mask IoU of
        # about 0.53 on held-out sequences) is ADDED to the output as a log-odds - to the masked classes' logits of a
        # multi-class head (hardware, boom, rover_shadow: the side's log-odds moves by exactly that much), subtracted
        # from a binary keep logit - times a learned scale that starts at 1.  ``prior_start`` = (the prior channel, the
        # validity channel) of the geometry maps; where the geometry is not valid (or no data) nothing is added.  A
        # model whose head starts with zero weights (rover_photogrammetry.mask.multiclass.fresh) therefore starts out as the prior and
        # learns what to change about it.
        self.prior_start = tuple(int(v) for v in prior_start) if prior_start else None
        if self.prior_start:
            if not self.geo_channels:
                raise ValueError("prior_start needs the geometry maps")
            self.prior_scale = nn.Parameter(torch.ones(1))
        self.stride2 = bool(stride2)
        if self.stride2:
            self.skip2 = nn.Sequential(nn.Conv2d(3, S2_CHANNELS, 3, stride=2, padding=1, bias=False),
                                       nn.BatchNorm2d(S2_CHANNELS), nn.ReLU(inplace=True),
                                       nn.Conv2d(S2_CHANNELS, S2_CHANNELS, 3, padding=1, bias=False),
                                       nn.BatchNorm2d(S2_CHANNELS), nn.ReLU(inplace=True))
            self.reduce2 = nn.Sequential(nn.Conv2d(fpn_width, S2_WIDTH, 1, bias=False),
                                         nn.BatchNorm2d(S2_WIDTH), nn.ReLU(inplace=True))
            self.refine2 = nn.Sequential(nn.Conv2d(S2_WIDTH + S2_CHANNELS + self.num_outputs, S2_WIDTH, 3, padding=1, bias=False),
                                         nn.BatchNorm2d(S2_WIDTH), nn.ReLU(inplace=True),
                                         nn.Conv2d(S2_WIDTH, S2_WIDTH, 3, padding=1, bias=False),
                                         nn.BatchNorm2d(S2_WIDTH), nn.ReLU(inplace=True),
                                         nn.Conv2d(S2_WIDTH, self.num_outputs, 1))
            with torch.no_grad():
                self.refine2[-1].weight.zero_()
                self.refine2[-1].bias.zero_()

    def features(self, x, geo=None):
        """Backbone only (safe in fp16: residual stream stays < ~2e4 on M2020 imagery).  ``geo``: the geometry maps
        for a model with ``geo_channels`` (any resolution; None: zeros)."""
        if self.geo_channels:
            if geo is None:
                g = x.new_zeros((x.shape[0], self.geo_channels) + tuple(x.shape[-2:]))
            else:
                g = F.interpolate(geo.to(x.dtype), size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, g], dim=1)
        feats = self.bb(x)
        return [feats[i] for i in self.pick]

    def decode(self, feats, size, x=None, sun=None, geo=None, cam=None):
        """
        ``x``: the input image, needed by the stride-2 refinement (``stride2``); without it the stride-4 logit.
        ``sun``: (batch, SUN_DIM) Sun vectors for ``sun_input``; None: decoded without them.
        ``geo``: (batch, geo_channels, h, w) geometry maps (any resolution); None: decoded without them.
        ``cam``: (group indices (batch,) int64, log_hfov (batch,)) for ``camera_groups``; None: decoded without them.

        FPN -> ASPP -> head.  fpn.smooth -> aspp.b* -> aspp.proj is a chain of
        three convolutions with no normalization until aspp.bn, so the loss is
        invariant to their scale and their weight norms drift upward during
        training.  Pre-BN activations reached 2.3e4 on an ordinary frame with
        the 2025 checkpoint; fp16 overflows at 6.55e4.  Run this part in fp32
        or bf16, never fp16.
        """
        if self.stride4:
            c1, c2, c3, c4 = feats
            z = self.aspp(self.fpn(c2, c3, c4))
            z = F.interpolate(z, size=c1.shape[-2:], mode="bilinear", align_corners=False)
            z = self.fuse(torch.cat([z, self.s4(c1)], dim=1))
            if self.geo_channels and geo is not None:
                z = z + self.geo4(F.interpolate(geo.to(z.dtype), size=z.shape[-2:], mode="bilinear", align_corners=False))
        else:
            c2, c3, c4 = feats
            z = self.up2(self.aspp(self.fpn(c2, c3, c4)))
        if self.sun_input and sun is not None:
            f = self.film(sun.to(z.dtype))
            w = z.shape[1]
            z = z * (1.0 + f[:, :w, None, None]) + f[:, w:, None, None]
        if self.camera_groups and cam is not None:
            e = torch.cat([self.cam_embed(cam[0].long()), cam[1].to(z.dtype)[:, None]], dim=1)
            f = self.cam_film(e.to(z.dtype))
            w = z.shape[1]
            z = z * (1.0 + f[:, :w, None, None]) + f[:, w:, None, None]
        logit = self.head(z)
        if self.prior_start and geo is not None:
            logit = logit + self.prior_logit(geo, logit)
        if self.stride2 and x is not None:
            s2 = self.skip2(x.float())
            up = lambda t: F.interpolate(t, size=s2.shape[-2:], mode="bilinear", align_corners=False)   # noqa: E731
            l2 = up(logit)
            logit = l2 + self.refine2(torch.cat([up(self.reduce2(z)), s2, l2], dim=1))
        return F.interpolate(logit, size=size, mode="bilinear", align_corners=False)

    def prior_logit(self, geo, logit):
        """1.1.4: the lookup prior as a log-odds at the logit's size, on the masked classes (see ``prior_start``)."""
        ip, iv = self.prior_start
        g = F.interpolate(geo[:, [ip, iv]].float(), size=logit.shape[-2:], mode="bilinear", align_corners=False)
        p = g[:, :1].clamp(PRIOR_CLIP, 1.0 - PRIOR_CLIP)
        lo = (torch.log(p) - torch.log1p(-p)) * (g[:, 1:2] > 0.5).float() * self.prior_scale
        if logit.shape[1] == 1:                                  # a binary keep logit
            return -lo.to(logit.dtype)
        add = torch.zeros_like(logit)
        add[:, :3] = lo.to(logit.dtype)                          # hardware, boom, rover_shadow
        return add

    def forward(self, x, sun=None, geo=None, cam=None):
        return self.decode(self.features(x, geo), x.shape[-2:], x, sun, geo, cam)

    def load_without_geometry(self, state: Dict[str, torch.Tensor]) -> List[str]:
        """1.1.4: the weights of a checkpoint without the geometry maps and the camera embedding into this model.  The
        first convolution's image channels are copied and its geometry channels stay zero; the new layers keep their
        start (their joining weights zero), so the output is that checkpoint's.  Returns the names left at their start;
        raises when anything else is missing or unexpected."""
        state = dict(state)
        k = "bb.stem_0.weight"
        if self.geo_channels and k in state and state[k].shape[1] == 3:
            w = torch.zeros_like(self.bb.stem_0.weight)
            w[:, :3] = state[k]
            state[k] = w
        r = self.load_state_dict(state, strict=False)
        other = [n for n in r.missing_keys if not n.startswith(("geo4.", "cam_embed.", "cam_film.", "prior_scale"))]
        if other or r.unexpected_keys:
            raise RuntimeError(f"checkpoint does not fit: missing {other[:5]}, unexpected {list(r.unexpected_keys)[:5]}")
        return list(r.missing_keys)


def card_path(checkpoint: PathLike) -> Path:
    return Path(checkpoint).with_suffix(".json")


SAFETENSORS_CARD_KEY = ondisk.MASK_CARD_KEY  # "mppp_card" (rover_photogrammetry.ondisk): the model card travels inside the .safetensors metadata


def _safetensors_card(checkpoint: PathLike) -> Optional[Dict[str, Any]]:
    from safetensors import safe_open
    with safe_open(str(checkpoint), framework="pt") as f:
        meta = f.metadata() or {}
    return json.loads(meta[SAFETENSORS_CARD_KEY]) if SAFETENSORS_CARD_KEY in meta else None


def read_card(checkpoint: PathLike) -> Dict[str, Any]:
    """Model card: embedded in a ``.safetensors`` file, else the ``<name>.json`` beside the checkpoint."""
    card = dict(DEFAULT_CARD)
    p = card_path(checkpoint)
    emb = _safetensors_card(checkpoint) if Path(checkpoint).suffix == ".safetensors" and Path(checkpoint).is_file() \
        else None
    if emb is not None:
        card.update(emb)
    elif p.is_file():
        card.update(json.loads(p.read_text(encoding="utf-8")))
    else:
        warnings.warn(f"No model card {p.name} next to the checkpoint; assuming the "
                      f"convnext_tiny defaults.")
    return card


def read_state_dict_checkpoint(checkpoint: PathLike, card: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Weights of a ConvNeXtSeg checkpoint.  ``.safetensors``: plain tensors, no
    code.  ``.pt``: loaded with ``torch.load(weights_only=True)`` (v0p13; RPP
    checkpoints hold only tensors and numbers), so a file from elsewhere
    cannot execute code on load.
    """
    checkpoint = Path(checkpoint)
    if checkpoint.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(checkpoint), device="cpu")
    try:
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    except Exception as e:                                    # noqa: BLE001
        raise RuntimeError(f"{checkpoint.name} is not a plain-tensor checkpoint ({type(e).__name__}: {e}). "
                           f"If you trust it, convert it once with torch.load(..., weights_only=False) and "
                           f"rover_photogrammetry.mask.hub.export_safetensors.") from e
    key = (card or {}).get("state_dict_key", "model")
    return state[key] if isinstance(state, dict) and key in state else state


def write_card(checkpoint: PathLike, **fields: Any) -> Path:
    card = dict(DEFAULT_CARD)
    card.update(fields)
    p = card_path(checkpoint)
    p.write_text(json.dumps(card, indent=2), encoding="utf-8")
    return p


def _geometry_dim(card: Dict[str, Any]):
    """1.1.3: the length of a card's geometry vector (None: version 1's)."""
    from .sun_input import names_for_card
    names = names_for_card(card)
    return len(names) if names else None


def prior_start_of(card: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    """1.1.4: (prior channel, validity channel) of a card with ``prior_start``, else None."""
    if not card.get("prior_start"):
        return None
    names = list(card.get("geometry_maps") or [])
    return names.index("prior_masked"), names.index("geometry_valid")


def load_model(checkpoint: PathLike, device: str = "cpu") -> Tuple[ConvNeXtSeg, Dict[str, Any]]:
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Mask checkpoint not found: {checkpoint}")
    card = read_card(checkpoint)
    model = ConvNeXtSeg(backbone=card["backbone"], pretrained=False, fpn_width=int(card["fpn_width"]),
                        stride4=bool(card.get("stride4", False)), stride2=bool(card.get("stride2", False)),
                        sun_input=bool(card.get("sun_input", False)), sun_dim=_geometry_dim(card),
                        num_outputs=len(card.get("classes") or []) or 1,
                        geo_channels=len(card.get("geometry_maps") or []), camera_groups=len(card.get("camera_groups") or []),
                        prior_start=prior_start_of(card))
    model.load_state_dict(read_state_dict_checkpoint(checkpoint, card), strict=True)
    return model.to(device).eval(), card
