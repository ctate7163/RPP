"""
rover_photogrammetry.ibr.frame_state - the rover's articulation at the time of a frame, from the frame's PDS label (1.1.0).

Christian, 2 Dec 2026: "Include the rover mast in that shadow model, preferably with the rsm pointed how it was when
the frame taken. Same with the robotic arm. model the shadows with the rover in the correct position it was in when
the frame taken."

For each frame: the arm's five joint resolver angles (``ARM_ARTICULATION_STATE``, "JOINT 1 AZIMUTH-RESOLVER" ...
"JOINT 5 TURRET-RESOLVER") and the RSM's azimuth and elevation resolvers (``RSM_ARTICULATION_STATE``), in degrees in
the labels' convention (:func:`rover_photogrammetry.ibr.rover_model.arm_model_angles_deg`, :func:`rover_photogrammetry.ibr.rover_model.head_transform_mech`).
The labels are read from the local PDS archive (``RPP_PDS``; ``<root>/datadrive/<sol5>/ids/rdr/<camera>/<stem>.IMG``,
Mastcam-Z ``<root>/zcam[/<sol5>]/<stem>.IMG``; the ``.xml`` beside it when there is one) and kept in a cache file.
A frame whose label is not found has no state: its arm stays stowed and its head comes from its camera.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

log = logging.getLogger("rover_photogrammetry.ibr")
PathLike = Union[str, Path]

ARM_JOINTS = ("JOINT 1 AZIMUTH-RESOLVER", "JOINT 2 ELEVATION-RESOLVER", "JOINT 3 ELBOW-RESOLVER",
              "JOINT 4 WRIST-RESOLVER", "JOINT 5 TURRET-RESOLVER")
RSM_AZ, RSM_EL = "AZIMUTH FINAL-RESOLVER", "ELEVATION FINAL-RESOLVER"
STATE_VERSION = 2          # 2 (1.1.4): "hga_deg", the high-gain antenna's azimuth and elevation


def _floats(v: Any) -> List[Optional[float]]:
    if v is None:
        return []
    if not isinstance(v, (list, tuple)):
        v = [v]
    out: List[Optional[float]] = []
    for x in v:
        if isinstance(x, dict):
            x = x.get("value")
        try:
            out.append(float(x))
        except (TypeError, ValueError):
            out.append(None)
    return out


def _named(group: Optional[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    if not group:
        return {}
    names = group.get("ARTICULATION_DEVICE_ANGLE_NAME") or []
    if isinstance(names, str):
        names = [names]
    return {str(n).upper(): v for n, v in zip(names, _floats(group.get("ARTICULATION_DEVICE_ANGLE")))}


def state_from_label(label: Dict[str, Any]) -> Dict[str, Any]:
    """{"arm_deg": [5 floats] or None, "rsm_deg": [az, el] or None} of one label (angles in the labels' radians,
    returned in degrees)."""
    from ..labels import label_get
    arm = _named(label_get(label, "ARM_ARTICULATION_STATE"))
    a = [arm.get(n) for n in ARM_JOINTS]
    rsm = _named(label_get(label, "RSM_ARTICULATION_STATE"))
    az, el = rsm.get(RSM_AZ), rsm.get(RSM_EL)
    hga = _named(label_get(label, "HGA_ARTICULATION_STATE"))
    haz, hel = hga.get("AZIMUTH"), hga.get("ELEVATION")
    return {"arm_deg": [math.degrees(x) for x in a] if all(x is not None for x in a) else None,
            "rsm_deg": [math.degrees(az), math.degrees(el)] if az is not None and el is not None else None,
            "hga_deg": [math.degrees(haz), math.degrees(hel)] if haz is not None and hel is not None else None}


def label_path(root: PathLike, name: str) -> Optional[Path]:
    """The product (``.IMG``, else ``.xml``) of the frame ``name`` in the archive below ``root``, or None."""
    from ..pds import camera_of, local_folder, sol_of
    stem = Path(name).stem
    try:
        cam, sol = camera_of(stem), sol_of(stem)
    except ValueError:
        return None
    base = local_folder(root, cam, sol)
    dirs = [base, base / f"{sol:05d}"] if cam == "zcam" else [base]
    for d in dirs:
        for ext in (".IMG", ".img", ".xml", ".XML"):
            p = d / f"{stem}{ext}"
            if p.is_file():
                return p
    return None


def frame_states(names: Iterable[str], pds_root: Optional[PathLike] = None, cache_file: Optional[PathLike] = None) -> Dict[str, Dict[str, Any]]:
    """{frame name: state} for the frames whose label is found (cached in ``cache_file``)."""
    from ..labels import read_pds
    if pds_root is None:
        from ..pds import default_root
        pds_root = default_root()
    cache: Dict[str, Any] = {}
    cf = Path(cache_file) if cache_file else None
    if cf is not None and cf.is_file():
        try:
            c = json.loads(cf.read_text(encoding="utf-8"))
            if c.get("version") == STATE_VERSION:
                cache = c.get("frames") or {}
        except ValueError:
            cache = {}
    out, changed = {}, False
    for n in names:
        key = Path(n).stem
        if key in cache:
            if cache[key]:
                out[n] = cache[key]
            continue
        st = None
        p = label_path(pds_root, n) if pds_root else None
        if p is not None:
            try:
                label, _ = read_pds(p, load_image=False)
                st = state_from_label(label)
                st["label"] = p.name
            except Exception as e:                       # noqa: BLE001 - no state for this frame
                log.warning("frame state: %s not read (%s: %s)", p, type(e).__name__, e)
        cache[key] = st
        changed = True
        if st:
            out[n] = st
    if cf is not None and changed:
        try:
            cf.parent.mkdir(parents=True, exist_ok=True)
            cf.write_text(json.dumps({"version": STATE_VERSION, "pds_root": str(pds_root) if pds_root else None,
                                      "frames": cache}, indent=1), encoding="utf-8")
        except OSError:
            pass
    return out


def arm_deg(states: Dict[str, Dict[str, Any]], name: str) -> Optional[Sequence[float]]:
    st = states.get(name) or {}
    return st.get("arm_deg")


def hga_deg(states: Dict[str, Dict[str, Any]], name: str) -> Optional[Sequence[float]]:
    st = states.get(name) or {}
    return st.get("hga_deg")


def rsm_deg(states: Dict[str, Dict[str, Any]], name: str) -> Optional[Sequence[float]]:
    st = states.get(name) or {}
    return st.get("rsm_deg")
