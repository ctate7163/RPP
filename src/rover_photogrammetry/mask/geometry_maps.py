"""Per-pixel geometry of a frame as input channels of the mask network (1.1.4).

Christian, 11 Dec 2026: "the geometry layers are now inert and need fixing.  Note that the wind sensor mast only appears
in a specific az el in rover frame, so knowing the camera's pointing vector should help accuracy a lot ... add per-pixel
geometry channels to the convnext model ... it should work for all cameras, and preferably know what camera it is
evaluating", and his instructions of 15:00 for the next multi-class training.

Why the vector of :mod:`rover_photogrammetry.mask.sun_input` was inert: it is one value per frame, so it can say what may be in a frame
but not where.  Here every pixel carries its own line of sight, in groups a model's card selects (``geometry_maps``:
the channel names, :func:`names_for`):

    valid   geometry_valid      1 where the pixel has a ray from the frame's own camera model in the rover frame; where
                                it is 0 every other channel is 0
    rays    ray_x, ray_y, ray_z the unit ray in the rover navigation frame (+x forward, +y starboard, +z down): a unit
                                vector, so nothing wraps at +-180 deg
    moment  mom_x, mom_y, mom_z C x ray / MOMENT_SCALE_M (C: the camera center).  With the ray it names the line itself
                                (Pluecker coordinates), whichever camera looks along it - for cameras that are not on
                                the mast (the Hazcams, WATSON on the arm).  Not in the first comparison
    sun     cos_antisolar       cosine of the angle between the ray and the direction away from the Sun
            sin_sun_elevation   the Sun's height above the rover's deck plane (one value for the frame)
    ground  ground_hit          1 where the ray, below the rover's horizon, meets flat ground (z = 0 of the rover frame;
                                the camera's height is its -z, ``cam_pz`` of the geometry table)
            shadow_along,       where it meets the ground, from the point under the camera, in m / GROUND_CLIP_M
            shadow_across       clipped to +-1: along the shadow direction (away from the Sun) and across it.  The
                                camera's own shadow is at along = height / tan(Sun elevation), across = 0
    prior   prior_masked        P(masked | camera group, azimuth, elevation) from a lookup table of the binary labels
                                (:class:`PriorTable`), fitted without the frame's own sequence

The camera's identity is not a map: its group (:data:`CAMERA_GROUPS`) and log(horizontal field of view) go through a
learned embedding and FiLM (:class:`rover_photogrammetry.mask.model.ConvNeXtSeg`, ``camera_groups``).

The rays are those of the label's own camera model (CAHV, CAHVOR or CAHVORE with its H and V vectors: roll, distortion
and the fisheye Hazcams included), each checked by projecting it back; a node whose ray does not return to its pixel
within :data:`REPROJECTION_TOL_PX` is not valid.  The maps are smooth, so they are made on a coarse grid
(:func:`frame_geometry`, one node per 16 pixels: the pixel centers of the image resized to that grid); a later resize,
crop or flip of the image is applied to them by :func:`view` and :func:`flip`.

numpy only; cv2 for :func:`view`.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

GROUPS: Dict[str, Tuple[str, ...]] = {
    "valid": ("geometry_valid",),
    "rays": ("ray_x", "ray_y", "ray_z"),
    "moment": ("mom_x", "mom_y", "mom_z"),
    "sun": ("cos_antisolar", "sin_sun_elevation"),
    "ground": ("ground_hit", "shadow_along", "shadow_across"),
    "prior": ("prior_masked",),
}
BASE_NAMES = GROUPS["valid"] + GROUPS["rays"] + GROUPS["moment"] + GROUPS["sun"] + GROUPS["ground"]   # what a frame's file holds
ALL_NAMES = BASE_NAMES + GROUPS["prior"]
GEOMETRY_MAPS_VERSION = 2       # of the files; the no-data rule below is applied when the maps are used, not stored
MOMENT_SCALE_M = 2.0            # the mast head is about 2 m from the rover frame's origin
GROUND_CLIP_M = 15.0
GRID_STEP_PX = 16
REPROJECTION_TOL_PX = 0.5
# 1.1.4.dev2: the check projects the point REPROJECTION_RANGE_M along the ray, not 1 m: a CAHVORE with entrance-pupil
# terms (the rear Hazcams) is not central, so a point 1 m out projects off by up to several pixels at quarter
# resolution although the ray is right (6 Dec labels: 68 % of the nodes passed at 1 m, the rest within 7 px); at 10 m
# the error is under 1 px.  REPROJECTION_TOL_DEG keeps the test in angle for coarse images.
REPROJECTION_RANGE_M = 10.0
REPROJECTION_TOL_DEG = 0.25        # a quarter-resolution rear Hazcam: 1 to 2 px (0.2 deg) at 10 m; far below what a mask needs
# a left-right flip of the image is the mirror of the scene in the rover's x-z plane: y changes sign; of the moment (a
# pseudo-vector) x and z do; the shadow's across axis turns over with it
FLIP_NEGATE = ("ray_y", "mom_x", "mom_z", "shadow_across")

# the camera groups of the embedding (0: any other camera); a flip swaps left and right
CAMERA_GROUPS = ("OTHER", "NL", "NR", "ZL", "ZR", "FL", "FR", "RL", "RR", "WATSON",
                 "MSL_NL", "MSL_NR", "MSL_FL", "MSL_FR", "MSL_RL", "MSL_RR")
_MSL_RE = re.compile(r"^([NFR])([LR])[AB]_\d{9}[A-Z0-9]{3}_")
_VCE_RE = re.compile(r"^N([LR])M[A-Z]\d{4}_")          # Navcam frames of the vision compute element (NLMV0413_...)
_M2020_RE = re.compile(r"^([A-Z])([A-Z0-9])([A-Z0-9])_(\d{4})_(\d{10})_(\d{3})")


def names_for(groups: Sequence[str]) -> List[str]:
    """The channel names of ``groups`` in the fixed order of :data:`ALL_NAMES`; ``valid`` is always among them."""
    unknown = set(groups) - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown geometry groups {sorted(unknown)}; known: {sorted(GROUPS)}")
    want = {"valid", *groups}
    return [n for g, ns in GROUPS.items() if g in want for n in ns]


def camera_group(stem: Any) -> int:
    """The index in :data:`CAMERA_GROUPS` of a product's file name."""
    name = Path(str(stem)).name.upper()
    m = _M2020_RE.match(name)
    if m:
        fam, eye = m.group(1), m.group(2)
        if fam == "S":
            return CAMERA_GROUPS.index("WATSON")
        key = fam + eye
        return CAMERA_GROUPS.index(key) if key in CAMERA_GROUPS else 0
    m = _MSL_RE.match(name)
    if m:
        return CAMERA_GROUPS.index(f"MSL_{m.group(1)}{m.group(2)}")
    m = _VCE_RE.match(name)
    if m:
        return CAMERA_GROUPS.index("N" + m.group(1))
    return 0


def flip_group(group: int) -> int:
    """The camera group of the left-right flipped image: left and right swapped."""
    n = CAMERA_GROUPS[int(group)]
    other = n[:-1] + {"L": "R", "R": "L"}.get(n[-1], n[-1])
    return CAMERA_GROUPS.index(other) if other in CAMERA_GROUPS else int(group)


def grid_size(height: int, width: int, step: int = GRID_STEP_PX) -> Tuple[int, int]:
    return max(2, int(math.ceil(height / step))), max(2, int(math.ceil(width / step)))


def node_pixels(height: int, width: int, size: Tuple[int, int]) -> np.ndarray:
    """(gh * gw, 2) image coordinates (x, y; the center of the first pixel is (0, 0)) of the grid's nodes: the pixel
    centers of the image resized to ``size``."""
    gh, gw = size
    x = (np.arange(gw) + 0.5) * width / gw - 0.5
    y = (np.arange(gh) + 0.5) * height / gh - 0.5
    X, Y = np.meshgrid(x, y)
    return np.stack([X.ravel(), Y.ravel()], axis=1)


def ray_maps(rays: np.ndarray, center: Sequence[float], sun: Optional[Sequence[float]] = None,
             valid: Optional[np.ndarray] = None) -> np.ndarray:
    """The :data:`BASE_NAMES` channels (12 x gh x gw, float32) of unit ``rays`` (gh x gw x 3) from the camera
    ``center``, both in the rover navigation frame; ``sun``: the direction to the Sun in that frame (None: the sun and
    shadow channels 0); ``valid`` (gh x gw bool): the nodes that have a ray."""
    d = np.asarray(rays, np.float64)
    ok = np.isfinite(d).all(axis=-1) if valid is None else (np.asarray(valid, bool) & np.isfinite(d).all(axis=-1))
    d = np.where(ok[..., None], d, [1.0, 0.0, 0.0])
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    C = np.asarray(center, np.float64).reshape(3)
    out = np.zeros((len(BASE_NAMES),) + d.shape[:2], np.float64)
    ix = {n: i for i, n in enumerate(BASE_NAMES)}
    out[ix["geometry_valid"]] = 1.0
    out[ix["ray_x"]:ix["ray_z"] + 1] = np.moveaxis(d, -1, 0)
    out[ix["mom_x"]:ix["mom_z"] + 1] = np.moveaxis(np.cross(C[None, None], d), -1, 0) / MOMENT_SCALE_M
    dz = d[..., 2]
    hit = (dz > 1e-6) & (C[2] < 0)                               # z is down: the camera above the plane, the ray toward it
    t = np.where(hit, -C[2] / np.where(hit, dz, 1.0), 0.0)
    p = t[..., None] * d[..., :2]                                # on the ground, from the point under the camera
    out[ix["ground_hit"]] = hit
    if sun is not None and np.isfinite(np.asarray(sun, np.float64)).all():
        s = np.asarray(sun, np.float64).reshape(3)
        s = s / np.linalg.norm(s)
        out[ix["cos_antisolar"]] = -(d @ s)
        out[ix["sin_sun_elevation"]] = -s[2]
        h = -s[:2]                                               # the shadow direction on the ground
        if np.linalg.norm(h) > 1e-6:
            h = h / np.linalg.norm(h)
            across = np.array([-h[1], h[0]])
            out[ix["shadow_along"]] = np.where(hit, np.clip((p @ h) / GROUND_CLIP_M, -1.0, 1.0), 0.0)
            out[ix["shadow_across"]] = np.where(hit, np.clip((p @ across) / GROUND_CLIP_M, -1.0, 1.0), 0.0)
    out *= ok[None]                                              # not valid: every channel 0
    return out.astype(np.float32)


def empty_geometry(size: Tuple[int, int], stem: Any = None) -> Dict[str, Any]:
    """No geometry (a frame without a rover-frame camera model): every channel 0, the camera group kept."""
    return {"maps": np.zeros((len(BASE_NAMES),) + tuple(size), np.float32), "group": camera_group(stem) if stem is not None else 0,
            "log_hfov": 0.0, "valid_share": 0.0}


def camera_geometry(cm, height: int, width: int, sun: Optional[Sequence[float]] = None, stem: Any = None,
                    pad_left: int = 0, pad_top: int = 0, size: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
    """{"maps": the :data:`BASE_NAMES` channels (12 x gh x gw), "group": the camera group, "log_hfov": log of the
    image's horizontal field of view (rad), "valid_share"} of an image of ``height`` x ``width`` whose pixel (x, y) is
    the pixel (x - pad_left, y - pad_top) of the camera model ``cm`` (:class:`rover_photogrammetry.cmod.CameraModel`, in the rover
    frame).  The training set's images are padded to the full detector frame; the pipeline's are not when the mask is
    inferred."""
    from ..cmod import _rays_of
    size = size or grid_size(height, width)
    uv = node_pixels(height, width, size) - np.array([float(pad_left), float(pad_top)])
    with np.errstate(all="ignore"):
        d = _rays_of(cm, uv)
        back = cm.project(cm.C + REPROJECTION_RANGE_M * d)
        miss = np.linalg.norm(back - uv, axis=1)
        two = _rays_of(cm, np.array([[0.5 * (width - 1) - pad_left, 0.5 * (height - 1) - pad_top],
                                     [0.5 * (width - 1) - pad_left + 1.0, 0.5 * (height - 1) - pad_top]]))
        px_deg = math.degrees(float(np.arccos(np.clip(two[0] @ two[1], -1.0, 1.0)))) if np.isfinite(two).all() else 0.0
        tol = max(REPROJECTION_TOL_PX, REPROJECTION_TOL_DEG / px_deg) if px_deg > 0 else REPROJECTION_TOL_PX
        ok = np.isfinite(d).all(axis=1) & (miss < tol)
        mid = 0.5 * (height - 1) - pad_top
        ends = _rays_of(cm, np.array([[-pad_left, mid], [width - 1 - pad_left, mid], [0.5 * (width - 1) - pad_left, mid]]))
    if not ok.any():
        return empty_geometry(size, stem)
    hfov = 0.0
    if np.isfinite(ends).all():                                  # through the center: a fisheye's field can pass 180 deg
        hfov = float(np.arccos(np.clip(ends[0] @ ends[2], -1, 1)) + np.arccos(np.clip(ends[2] @ ends[1], -1, 1)))
    return {"maps": ray_maps(d.reshape(size + (3,)), cm.C, sun, ok.reshape(size)),
            "group": camera_group(stem) if stem is not None else 0,
            "log_hfov": math.log(hfov) if hfov > 0 else 0.0, "valid_share": float(ok.mean())}


def frame_geometry(label: Any, height: int, width: int, stem: Any = None, pad_left: int = 0, pad_top: int = 0,
                   size: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
    """:func:`camera_geometry` from a PDS product's label (:func:`rover_photogrammetry.labels.read_pds`): its camera model and the Sun in
    the rover frame.  A label without a camera model in the rover frame gives :func:`empty_geometry`."""
    size = size or grid_size(height, width)
    try:
        from ..camera import P_NED_ENU, quat_wxyz_to_rotation
        from ..cmod import CameraModel
        from ..labels import label_float, label_get
        gcm = label_get(label, "GEOMETRIC_CAMERA_MODEL", "GEOMETRIC_CAMERA_MODEL_PARMS")
        if gcm is None or "ROVER" not in str(gcm.get("REFERENCE_COORD_SYSTEM_NAME", "ROVER_NAV_FRAME")).upper():
            return empty_geometry(size, stem)
        cm = CameraModel.from_label(gcm)
        sun = None
        rcs = label_get(label, "ROVER_COORDINATE_SYSTEM", "ROVER_COORD_SYSTEM_PARMS")
        az = label_float(label, "SITE_DERIVED_GEOMETRY_PARMS.SOLAR_AZIMUTH")
        el = label_float(label, "SITE_DERIVED_GEOMETRY_PARMS.SOLAR_ELEVATION")
        if rcs is not None and az is not None and el is not None and math.isfinite(az) and math.isfinite(el):
            R = P_NED_ENU @ quat_wxyz_to_rotation(rcs["ORIGIN_ROTATION_QUATERNION"]).as_matrix()     # rover nav -> ENU
            a, e = math.radians(az), math.radians(el)
            sun = R.T @ np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
        return camera_geometry(cm, height, width, sun, stem, pad_left, pad_top, size)
    except Exception:                                            # noqa: BLE001 - a label that cannot be read: no geometry
        return empty_geometry(size, stem)


def save(path: Any, geo: Dict[str, Any]) -> None:
    np.savez_compressed(str(path), maps=geo["maps"].astype(np.float16), group=np.int64(geo["group"]),
                        log_hfov=np.float32(geo["log_hfov"]), valid_share=np.float32(geo.get("valid_share", 0.0)),
                        version=np.int64(GEOMETRY_MAPS_VERSION))


def load(path: Any) -> Optional[Dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return None
    with np.load(p) as z:
        if int(z["version"]) != GEOMETRY_MAPS_VERSION:
            return None
        return {"maps": z["maps"].astype(np.float32), "group": int(z["group"]), "log_hfov": float(z["log_hfov"]),
                "valid_share": float(z["valid_share"])}


def select(geo: Dict[str, Any], names: Sequence[str]) -> np.ndarray:
    """The channels ``names`` of a frame's geometry (len(names) x gh x gw); ``prior_masked`` from ``geo["prior"]``
    (gh x gw, :meth:`PriorTable.lookup`), 0 without it or where the geometry is not valid."""
    m = geo["maps"]
    out = np.zeros((len(names),) + m.shape[1:], np.float32)
    for i, n in enumerate(names):
        if n == "prior_masked":
            if geo.get("prior") is not None:
                out[i] = np.asarray(geo["prior"], np.float32) * (m[0] > 0.5)
        else:
            out[i] = m[BASE_NAMES.index(n)]
    return out


def flip(maps: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """The maps of the left-right flipped image (see :data:`FLIP_NEGATE`)."""
    out = np.ascontiguousarray(maps[:, :, ::-1]).copy()
    for i, n in enumerate(names):
        if n in FLIP_NEGATE:
            out[i] = -out[i]
    return out


def view(maps: np.ndarray, image_hw: Tuple[int, int], out_hw: Tuple[int, int],
         box: Optional[Tuple[int, int, int, int]] = None, canvas_hw: Optional[Tuple[int, int]] = None,
         stride: int = 4) -> np.ndarray:
    """The maps as the network sees the frame: the part ``box`` = (y0, y1, x0, x1) of the image of ``image_hw`` (None:
    all of it) resized to ``out_hw`` pixels and put in the top-left of a canvas of ``canvas_hw`` pixels (None:
    ``out_hw``), at 1 / ``stride`` of that resolution.  Outside the image every channel is 0 (not valid)."""
    import cv2
    H, W = image_hw
    y0, y1, x0, x1 = box or (0, H, 0, W)
    oh, ow = out_hw
    ch, cw = canvas_hw or out_hw
    gh, gw = maps.shape[1:]
    th, tw = int(math.ceil(oh / stride)), int(math.ceil(ow / stride))
    xo = (np.arange(tw) + 0.5) * stride - 0.5                    # the output cells' centers, in pixels of the resized view,
    yo = (np.arange(th) + 0.5) * stride - 0.5
    xi = x0 + (xo + 0.5) * (x1 - x0) / ow - 0.5                  # ... of the image,
    yi = y0 + (yo + 0.5) * (y1 - y0) / oh - 0.5
    mx = ((xi + 0.5) * gw / W - 0.5).astype(np.float32)          # ... of the grid
    my = ((yi + 0.5) * gh / H - 0.5).astype(np.float32)
    MX, MY = np.meshgrid(mx, my)
    out = np.stack([cv2.remap(np.ascontiguousarray(m), MX, MY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    for m in maps]).astype(np.float32)
    full = np.zeros((maps.shape[0], int(math.ceil(ch / stride)), int(math.ceil(cw / stride))), np.float32)
    full[:, :th, :tw] = out[:, :full.shape[1], :full.shape[2]]
    return full


def blank_nodata(maps: np.ndarray, nodata: Optional[np.ndarray]) -> np.ndarray:
    """1.1.4 (Christian, 11 Dec 2026, 16:35: "Does the geometry prior map filter for the no_data ... class? If not, then
    add that"): every channel 0 (not valid) where the image has no data - the exact-zero pixels joined to the frame's
    edge (:func:`rover_photogrammetry.mask.multiclass.nodata_mask`: the padding to the full detector frame, a sub-frame's black border).
    A camera model still gives those pixels a ray, but there is nothing in them to classify, and the lookup prior
    would put a P(masked) there.  ``maps``: (C, h, w) as the network sees them; ``nodata``: the image's (H, W) bool
    mask, already brought onto the same view as the maps (any size; a cell is blanked when most of it is no-data)."""
    if nodata is None:
        return maps
    import cv2
    nd = np.asarray(nodata, np.float32)
    if nd.shape != maps.shape[1:]:
        nd = cv2.resize(nd, (maps.shape[2], maps.shape[1]), interpolation=cv2.INTER_AREA)
    return (maps * (nd < 0.5)[None]).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------------
# P(masked | camera group, azimuth, elevation): a lookup table of the binary labels, fitted by sequence fold
# ---------------------------------------------------------------------------------------------------------------------
class PriorTable:
    """How often the binary labels are masked where a camera group's rays point, in bins of azimuth and elevation in
    the rover frame (the geometry probe of 11 Dec 2026: this lookup alone gets a mask IoU of 0.53 on held-out
    sequences).  As a network input it must not carry a frame's own labels: every sequence is in one of ``folds``
    folds, and a frame is looked up in the table WITHOUT its fold (:meth:`lookup` with its sequence); a frame of a
    sequence that was never added (a held-out frame, a new frame) is looked up in the table of all folds."""

    def __init__(self, bin_deg: float = 2.0, folds: int = 5, strength_px: float = 32.0):
        self.bin_deg, self.folds, self.strength = float(bin_deg), int(folds), float(strength_px)
        self.naz, self.nel = int(round(360 / bin_deg)), int(round(180 / bin_deg))
        shape = (len(CAMERA_GROUPS), self.folds, self.naz, self.nel)
        self.masked, self.n = np.zeros(shape, np.float64), np.zeros(shape, np.float64)
        self.sequences: Dict[str, int] = {}

    def fold_of(self, sequence: str) -> int:
        import zlib
        return zlib.crc32(str(sequence).encode("utf-8")) % self.folds

    def bins(self, maps: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ix = BASE_NAMES.index("ray_x")
        az = np.degrees(np.arctan2(maps[ix + 1], maps[ix]))
        el = -np.degrees(np.arcsin(np.clip(maps[ix + 2], -1.0, 1.0)))
        ia = np.floor((az + 180.0) / self.bin_deg).astype(np.int64) % self.naz
        ie = np.clip(np.floor((el + 90.0) / self.bin_deg).astype(np.int64), 0, self.nel - 1)
        return ia, ie

    def add(self, geo: Dict[str, Any], masked_share: np.ndarray, weight: np.ndarray, sequence: str) -> None:
        """One frame of ``sequence``: per node of its maps the share of its pixels that are masked and the share that
        count (``weight``: 0 for no-data)."""
        m = geo["maps"]
        ok = m[0] > 0.5
        if not ok.any():
            return
        f = self.fold_of(sequence)
        self.sequences[str(sequence)] = f
        ia, ie = self.bins(m)
        w = np.asarray(weight, np.float64)[ok]
        np.add.at(self.n[geo["group"], f], (ia[ok], ie[ok]), w)
        np.add.at(self.masked[geo["group"], f], (ia[ok], ie[ok]), w * np.asarray(masked_share, np.float64)[ok])

    def lookup(self, geo: Dict[str, Any], sequence: Optional[str] = None) -> np.ndarray:
        """P(masked) per node (gh x gw float32; 0 where the geometry is not valid).  A bin with few labels leans on its
        group's elevation row, that on the group's mean (``strength`` label nodes each)."""
        m = geo["maps"]
        g = int(geo["group"])
        M, N = self.masked[g].sum(axis=0), self.n[g].sum(axis=0)
        if sequence is not None and str(sequence) in self.sequences:
            f = self.sequences[str(sequence)]
            M, N = M - self.masked[g, f], N - self.n[g, f]
        if N.sum() <= 0:                                         # a camera group without labels: every group together
            M, N = self.masked.sum(axis=(0, 1)), self.n.sum(axis=(0, 1))
        p0 = M.sum() / max(N.sum(), 1e-9)
        pe = (M.sum(axis=0) + self.strength * p0) / (N.sum(axis=0) + self.strength)
        p = (M + self.strength * pe[None]) / (N + self.strength)
        ia, ie = self.bins(m)
        return (p[ia, ie] * (m[0] > 0.5)).astype(np.float32)

    def save(self, path: Any) -> None:
        import json
        np.savez_compressed(str(path), masked=self.masked.astype(np.float32), n=self.n.astype(np.float32),
                            meta=json.dumps({"bin_deg": self.bin_deg, "folds": self.folds, "strength_px": self.strength,
                                             "groups": list(CAMERA_GROUPS), "sequences": self.sequences}))

    @classmethod
    def load(cls, path: Any) -> "PriorTable":
        import json
        with np.load(str(path)) as z:
            meta = json.loads(str(z["meta"]))
            t = cls(meta["bin_deg"], meta["folds"], meta["strength_px"])
            if list(meta["groups"]) != list(CAMERA_GROUPS):
                raise ValueError("the table's camera groups are not this version's")
            t.masked, t.n = z["masked"].astype(np.float64), z["n"].astype(np.float64)
            t.sequences = {str(k): int(v) for k, v in meta["sequences"].items()}
        return t


def names_for_card(card: Optional[Dict[str, Any]]) -> Optional[List[str]]:
    """The channel names a model of ``card`` takes (None: a model without geometry maps)."""
    n = (card or {}).get("geometry_maps")
    return list(n) if n else None
