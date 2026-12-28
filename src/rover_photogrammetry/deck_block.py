"""
The rover-deck block (1.1.3; Christian, 8 Dec 2026: "Let's make a rover deck block where we align zcam images of the
rover deck with the ncam and z34 frames that were take at the same drive and arm motion indexes ... this block should
attempt to align them all at once").

A block whose world is the rover navigation frame: every station sits at the origin, so deck frames of many sols lie
on top of each other and the deck's own features tie them.  Three things make it (``Settings``):

* ``rover_deck_only``: of the block's sols, only frames that look at the rover are kept (:func:`deck_select`) - a
  frame whose rays, through its label's camera model, land on the deck's box - and, at a station where Mastcam-Z
  looked at the deck, only Navcam and 34 mm frames with the rover motion counter's DRIVE and ARM indexes of those
  Mastcam-Z frames (the arm and what it carries stand where the Mastcam-Z frames saw them);
* ``world_frame = "rover"``: the pose priors are the label's camera poses in the rover frame (``rover_photogrammetry.image``);
* ``brightness_factor = 0.5`` and ``infer_mask = False``: the deck is bright and is the subject, not masked;
* ``rover_deck_terrain_sols``: sols whose whole station is kept, terrain frames too (692, 1155, 1932);
* ``pose_guided = False``: no pose-guided rematching - terrains of different sols lie on top of each other in this
  world and must not be searched for ties across sols.  Their points stay apart: a tie needs matching features, and
  two sols' terrains share none; what ties the sols together is the deck.

Why: the deck is near, so its Mastcam-Z frames are focused at low motor counts - the block gives the focal-length-to-
focus lines of the zoom joints their short-focus end (the Mastcam-Z joint of the authors' calibration study reads it as any other block).

The high-gain antenna, the arm and the bar of the differential move between sols; the fixed deck outweighs them.
"""
from __future__ import annotations

import collections
import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

log = logging.getLogger("rpp.deck")

# the deck's box in the rover navigation frame (m; x forward, y right, z down; the origin is on the ground under the
# rover): the top deck is near z = -1.1, the body reaches x -1.5 (the RTG) to +1.2 (the arm's shoulder)
DECK_BOX = {"x": (-1.6, 1.3), "y": (-1.25, 1.25), "z_top": -1.10, "z_low": -0.55}
DECK_GRID = 3                    # rays per side through the frame (at 15, 50 and 85 % of the frame)
DECK_MIN_HITS = 3                # of the 9 rays, this many must land on the box
DECK_MAX_RANGE_M = 4.5


def rays_hit_deck(C: np.ndarray, d: np.ndarray, box: Dict[str, Any] = DECK_BOX) -> np.ndarray:
    """Which rays (origin ``C``, unit directions ``d``, rover frame) land on the deck's top plane inside the box, or
    pass through the box's upper slab, within DECK_MAX_RANGE_M."""
    C, d = np.asarray(C, float), np.asarray(d, float).reshape(-1, 3)
    hit = np.zeros(len(d), bool)
    for z in (box["z_top"], 0.5 * (box["z_top"] + box["z_low"])):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (z - C[2]) / d[:, 2]
        P = C + t[:, None] * d
        ok = (t > 0.05) & (t < DECK_MAX_RANGE_M) & (P[:, 0] > box["x"][0]) & (P[:, 0] < box["x"][1]) \
            & (P[:, 1] > box["y"][0]) & (P[:, 1] < box["y"][1])
        hit |= np.nan_to_num(ok, nan=False).astype(bool)
    return hit


def frame_info(label: Dict[str, Any], name: str) -> Dict[str, Any]:
    """What the selection needs of one product: {"deck" (bool), "hits", "rmc": {SITE, DRIVE, ARM, ...}, "family",
    "zoom", "station"}; ``deck`` False with ``"why"`` when the label has no camera model."""
    from .cmod import CameraModel, PixelCamera
    from .filenames import parse_filename
    from .labels import label_get
    fn = parse_filename(Path(name).name)
    out: Dict[str, Any] = {"family": fn.family, "zoom": fn.zoom_mm, "eye": fn.eye, "sol": fn.sol, "sequence": fn.sequence, "deck": False, "hits": 0}
    vals = label_get(label, "ROVER_MOTION_COUNTER") or []
    names = [str(n).upper() for n in (label_get(label, "ROVER_MOTION_COUNTER_NAME") or [])]
    if not names:
        names = ["SITE", "DRIVE", "POSE", "ARM", "SHA", "DRILL", "RSM", "HGA", "BITCAR", "SEAL"][:len(vals)]
    out["rmc"] = {n: int(v) for n, v in zip(names, vals)}
    out["station"] = (out["rmc"].get("SITE"), out["rmc"].get("DRIVE"))
    gcm = label_get(label, "GEOMETRIC_CAMERA_MODEL")
    if not gcm or gcm.get("MODEL_COMPONENT_1") is None:
        out["why"] = "no camera model in the label"
        return out
    w, h = int(label_get(label, "IMAGE.LINE_SAMPLES")), int(label_get(label, "IMAGE.LINES"))
    cm = CameraModel.from_label(gcm, w, h)
    f = np.linspace(0.15, 0.85, DECK_GRID)
    uv = np.array([[w * a, h * b] for a in f for b in f])
    _, R = cm.camera_frame()                               # camera <- rover
    d = PixelCamera.cahv(cm).rays(uv) @ R                  # camera rays in the rover frame
    hits = int(rays_hit_deck(np.asarray(cm.C, float), d).sum())
    out.update(hits=hits, deck=hits >= DECK_MIN_HITS)
    return out


def apply_rules(infos: Dict[str, Dict[str, Any]], terrain_sols: Sequence[int] = ()) -> Tuple[List[str], Dict[str, Any]]:
    """The kept product names of :func:`frame_info` records and a report.  Kept: every frame that looks at the deck;
    less, at a station (SITE, DRIVE) where Mastcam-Z above 34 mm looked at the deck, the Navcam and 34 mm frames whose
    ARM index is none of those Mastcam-Z frames'.  ``terrain_sols`` (Christian, 8 Dec 2026: "For Sol 692, 1155, and
    1932 it is important to align the whole terrain with the deck.  Note that 1932 has the arm extended and no ncam
    images exactly match that pose"): on these sols every frame taken at a station (SITE, DRIVE) with a deck frame is
    kept - terrain frames too, whatever their ARM index: the rover did not move, so its terrain is fixed in the rover
    frame and ties the deck's cameras to the terrain 360s."""
    deck = {n: i for n, i in infos.items() if i["deck"]}
    tsols = {int(x) for x in (terrain_sols or ())}
    deck_stations = {i["station"] for i in deck.values() if i["sol"] in tsols}
    terrain = {n: i for n, i in infos.items() if i["sol"] in tsols and i["station"] in deck_stations and not i.get("why")}
    arms: Dict[Any, set] = collections.defaultdict(set)
    for i in deck.values():
        if i["family"] == "Z" and (i["zoom"] or 0) > 34:
            arms[i["station"]].add(i["rmc"].get("ARM"))
    kept, other_arm = sorted(terrain), []
    for n, i in deck.items():
        if n in terrain:
            continue
        tele = i["family"] == "Z" and (i["zoom"] or 0) > 34
        if not tele and arms.get(i["station"]) and i["rmc"].get("ARM") not in arms[i["station"]]:
            other_arm.append(n)
            continue
        kept.append(n)
    by = collections.Counter()
    for n in kept:
        i = infos[n]
        by[(i["sol"], f"{i['family']}{int(i['zoom']):03d}" if i["zoom"] else i["family"])] += 1
    sols = sorted({s for s, _ in by})
    rep = {"products": len(infos), "looking_at_the_deck": len(deck), "other_arm_index": len(other_arm), "kept": len(kept),
           "kept_by_sol": {str(s): {c: k for (s2, c), k in sorted(by.items()) if s2 == s} for s in sols},
           "stations_with_mastcam_z_above_34": len(arms), "terrain_sols": sorted(tsols),
           "terrain_frames_kept": int(sum(1 for n in terrain if not infos[n]["deck"])), "box": DECK_BOX, "min_hits": DECK_MIN_HITS,
           "no_camera_model": sum(1 for i in infos.values() if i.get("why"))}
    return sorted(kept), rep


def deck_select(paths: Sequence[Path], read_label=None, terrain_sols: Sequence[int] = ()) -> Tuple[List[Path], Dict[str, Any]]:
    """Of ``paths`` (PDS products), those of the rover-deck block (:func:`apply_rules`), from their labels alone."""
    if read_label is None:
        from .labels import read_pds
        read_label = lambda p: read_pds(p, load_image=False)[0]       # noqa: E731
    infos: Dict[str, Dict[str, Any]] = {}
    by_name = {Path(p).name: Path(p) for p in paths}
    failed = []
    for n, p in by_name.items():
        try:
            infos[n] = frame_info(read_label(p), n)
        except Exception as e:                                        # noqa: BLE001 - a label that does not read
            failed.append(f"{n}: {type(e).__name__}: {e}")
    kept, rep = apply_rules(infos, terrain_sols)
    rep["labels_not_read"] = failed[:20]
    log.info("rover deck: %d of %d products look at the deck; %d kept (%d left out for another ARM index; %d terrain frames of sols %s); by sol: %s",
             rep["looking_at_the_deck"], rep["products"], rep["kept"], rep["other_arm_index"], rep["terrain_frames_kept"], rep["terrain_sols"],
             ", ".join(f"{s}: {sum(v.values())}" for s, v in rep["kept_by_sol"].items()))
    return [by_name[n] for n in kept], rep
