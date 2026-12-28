"""
rover_photogrammetry.ibr.photometry - per-image photometric angle maps from the station's surface (plan of 29 Oct 2026).

For every pixel with a surface: the **incidence** i = acos(n . s) (the surface and the Sun), the **emission**
e = acos(n . -r) (the surface and the camera; geometry only, the same at any time of day) and the **phase**
g = acos(-r . s) (the view ray and the Sun; it needs no normal), all in degrees in the image's camera frame, with
r the unit pixel ray, n the unit normal facing the camera and s the unit vector to the Sun.  **Shadow**: a ray from
the surface point toward the Sun that meets the mesh - i < 90 degrees alone does not mean lit.

The Sun per image comes from the project rows (``sun_enu`` from the label's SOLAR_AZIMUTH / ELEVATION), turned into
the block frame with the block's rotation away from label ENU (``R_block_from_enu`` of the station, from
``error_input/block_frame.json`` or :func:`rover_photogrammetry.sun.block_rotation`).

Output per image: ``photometry/<image>.npz`` (incidence, emission, phase as float16 degrees, shadow uint8:
0 unknown, 1 lit, 2 shadow) - the **photometric cube** of the station (Christian, 9 Nov: "the per image depth maps
and photometric cube from the cleaned up 3d mesh") - and, with ``colmap_bins`` (off since 0.97.13), the same as
``photometry_maps/<image>.{incidence,emission,phase}.bin`` in COLMAP's dense-map format.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np

from .raycast import LABEL_MESH, Scene

log = logging.getLogger("rover_photogrammetry.ibr.photometry")
PathLike = Union[str, Path]
SHADOW_UNKNOWN, SHADOW_LIT, SHADOW_SHADOW = 0, 1, 2


def angles(dirs_cam: np.ndarray, normal_cam: np.ndarray, sun_cam: Sequence[float], valid: np.ndarray) -> Dict[str, np.ndarray]:
    """i, e, g in degrees (NaN where ``valid`` is False) from the unit pixel rays ``dirs_cam`` (..., 3), the unit
    normals ``normal_cam`` (..., 3, facing the camera) and the unit Sun vector ``sun_cam`` (3,), all camera frame."""
    s = np.asarray(sun_cam, float)
    s = s / np.linalg.norm(s)
    r = np.asarray(dirs_cam, float)
    n = np.asarray(normal_cam, float)
    cos_i = np.clip(np.sum(n * s, axis=-1), -1, 1)
    cos_e = np.clip(np.sum(n * -r, axis=-1), -1, 1)
    cos_g = np.clip(np.sum(-r * s, axis=-1), -1, 1)
    i, e, g = (np.degrees(np.arccos(c)) for c in (cos_i, cos_e, cos_g))
    bad = ~np.asarray(valid, bool)
    for a in (i, e):
        a[bad] = np.nan
    g = g.astype(float)
    g[bad] = np.nan
    return {"incidence": i, "emission": e, "phase": g}


SHADOW_LIFT_M = 0.01            # the shadow ray starts this far off the surface, along its normal (see below)


def occluder(V: np.ndarray, F: np.ndarray):
    """A ray-casting scene of extra shadow casters (triangles in the block frame), or None without triangles."""
    if V is None or F is None or not len(F):
        return None
    import open3d as o3d
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
    return sc


def shadow_map(scene: Scene, X_world: np.ndarray, sun_world: Sequence[float], valid: np.ndarray, lift_m: float = SHADOW_LIFT_M,
               extra=None, normal_world: Optional[np.ndarray] = None) -> np.ndarray:
    """0 unknown / 1 lit / 2 shadow per pixel: a ray from the surface point toward the Sun that hits the mesh means
    shadow.  The ray starts ``lift_m`` off the surface along ``normal_world`` (the unit normals, on the side the
    surface is seen from; 0.97.11) - without normals, along the Sun's direction as before.  ``extra`` (0.97.7): a
    scene of :func:`occluder` - what casts a shadow and is not in the mesh (the rover's mast, booms and camera head)."""
    s = np.asarray(sun_world, float)
    s = s / np.linalg.norm(s)
    out = np.zeros(np.asarray(valid).shape, np.uint8)
    idx = np.flatnonzero(np.asarray(valid).reshape(-1))
    if not len(idx):
        return out
    if normal_world is not None:
        X = np.asarray(X_world, float).reshape(-1, 3)[idx] + lift_m * np.asarray(normal_world, float).reshape(-1, 3)[idx]
    else:
        X = np.asarray(X_world, float).reshape(-1, 3)[idx] + lift_m * s
    hit = scene.cast(X, np.broadcast_to(s, (len(idx), 3)))
    flat = out.reshape(-1)
    dark = np.isfinite(hit["t"]) & (hit["label"] == LABEL_MESH)
    if extra is not None:
        import open3d as o3d
        rays = np.ascontiguousarray(np.concatenate([X, np.broadcast_to(s, X.shape)], axis=1), np.float32)
        dark |= extra.test_occlusions(o3d.core.Tensor(rays)).numpy()
    flat[idx] = np.where(dark, SHADOW_SHADOW, SHADOW_LIT)
    return out


HEAD_FROM_NAVCAM_WITHIN_S = 1800.0     # a Hazcam frame's shadows: the head as in a Navcam frame at most this far in time
# 0.97.11 (Christian, 13 Nov 2026: "remove the shadow dilation.  Make sure that self occluded terrain and rover
# occluded faces get sharp shadow masks.  The incidence angle threshold should have a few degrees [to] catch any
# borderline faces"): the mask is what the rays say, pixel by pixel, plus every surface the Sun meets at more than
# SHADOW_INCIDENCE_DEG.  The hatching of 0.97.7 came from where the shadow ray started: 2 cm from the surface along
# the Sun's direction, which at grazing incidence is hardly off the surface at all (2 cm x cos i), so the ray met
# its own facets on and off.  It now starts SHADOW_LIFT_M off the surface along the surface normal.
SHADOW_INCIDENCE_DEG = 86.0     # a surface the Sun meets at more than this is in shadow, whatever the ray says
SHADOW_CLOSE_PX = 0             # (0.97.8 closed gaps of 2 px and grew the shadow by 3 px; both off)
SHADOW_GROW_PX = 0


def finish_shadow(shadow: np.ndarray, incidence: np.ndarray, grow_px: int = SHADOW_GROW_PX, close_px: int = SHADOW_CLOSE_PX,
                  incidence_deg: float = SHADOW_INCIDENCE_DEG) -> np.ndarray:
    """The shadow map as it is stored (0.97.8; Christian, 13 Nov 2026: "dilate the shadowed areas by 3 pixels.  A
    shadow can be defined as any surface with an incidence angle greater than 89 degrees.  Some borderline polygons
    have hashmarks.  Those should be all shadow"): the cast shadow, or an incidence above ``incidence_deg``; gaps up
    to 2 x ``close_px`` wide inside it closed; then grown by ``grow_px`` pixels.  Only pixels with a surface change
    (0 stays 0).  0.97.11: no closing and no growing by default - the mask is sharp."""
    import cv2
    sh = np.asarray(shadow)
    surface = sh != SHADOW_UNKNOWN
    dark = (sh == SHADOW_SHADOW) | (surface & (np.nan_to_num(incidence, nan=0.0) > incidence_deg))
    d = dark.astype(np.uint8)
    if close_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1, 2 * close_px + 1))
        d = cv2.morphologyEx(d, cv2.MORPH_CLOSE, k)
    if grow_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1, 2 * grow_px + 1))
        d = cv2.dilate(d, k)
    out = np.where(d > 0, SHADOW_SHADOW, SHADOW_LIT).astype(np.uint8)
    out[~surface] = SHADOW_UNKNOWN
    return out


def photometric_maps(scene: Scene, maps: Dict[str, np.ndarray], R: np.ndarray, C: np.ndarray, sun_world: Sequence[float],
                     with_shadow: bool = True, extra=None) -> Dict[str, np.ndarray]:
    """The i / e / g (and shadow) maps of one image from its cast ``maps`` (:func:`rover_photogrammetry.ibr.raycast.cast_image`:
    ``dirs_cam``, ``normal``, ``range``, ``label``), the world-to-camera rotation ``R``, the center ``C`` and the
    Sun in the block frame."""
    R = np.asarray(R, float)
    valid = maps["label"] == LABEL_MESH
    sun_cam = R @ (np.asarray(sun_world, float) / np.linalg.norm(sun_world))
    out = angles(maps["dirs_cam"], maps["normal"], sun_cam, valid)
    if with_shadow:
        d_world = maps["dirs_cam"].reshape(-1, 3) @ R                       # R^T d
        X = np.asarray(C, float) + maps["range"].reshape(-1, 1) * d_world
        n_world = maps["normal"].reshape(-1, 3) @ R                         # R^T n: the normals in the block frame
        toward = np.sum(n_world * (-d_world), axis=1) < 0                   # ... on the side the camera sees
        n_world = np.where(toward[:, None], -n_world, n_world)
        out["shadow"] = finish_shadow(shadow_map(scene, X, sun_world, valid, extra=extra, normal_world=n_world), out["incidence"])
    return out


# 1.1.0 (Christian, 2 Dec 2026, the photometry pictures: "The shadow mask does not need the rover hardware mask over it.
# put blue where ever there is a shadow whether it is natural or cast from the rover. Include the rover mast in that
# shadow model, preferably with the rsm pointed how it was when the frame taken. Same with the robotic arm"): every
# pixel with a surface - the terrain mesh, the ground plane and the rover model posed for the frame (its arm at the
# label's joint angles, its head at the label's RSM angles) - gets lit or shadow, without the rover mask.  Stored as
# ``shadow_all`` (0 no surface, 1 lit, 2 shadow) and ``surface`` (0 none, 1 terrain, 2 ground plane, 3 rover) beside
# the terrain-only ``shadow`` of before, which the photometric products keep using; the shadow picture shows
# ``shadow_all``.
SURFACE_NONE, SURFACE_TERRAIN, SURFACE_PLANE, SURFACE_ROVER = 0, 1, 2, 3
ALL_SURFACES = True
SEEN_WITHOUT = ("mast",)     # rover parts the frames do not see (the head is never in the seen model)
SEEN_BOOMS = True             # 3 Dec 2026: the mast's wind-sensor booms ARE seen (rover_photogrammetry.ibr.rover_model.boom_faces)
ROVER_RAYS_FROM_M = 0.12      # a camera's rays meet the rover model from this far out (the head holds the cameras)
FRAME_STATES_FILE = "frame_states.json"


def all_surfaces_shadow(scene: Scene, camera, R: np.ndarray, C: np.ndarray, scale: float, sun_world: Sequence[float],
                        rover=None, chunk: int = 500_000, seen=None) -> Dict[str, np.ndarray]:
    """{"shadow_all", "surface", "incidence_all"} of one frame: the camera's rays cast without the rover mask on
    ``scene`` and on ``rover`` (an open3d ray-casting scene of the posed rover, :func:`occluder`; nearer wins), and
    a ray toward the Sun from every surface point (the mesh and the rover both cast shadows).  ``seen``: the rover
    as the camera sees it, when that is less than what casts shadows (the mast and the head, which hold the mast
    cameras, cast shadows and are not seen); default ``rover``.  ``chunk`` rays at a time."""
    from .raycast import LABEL_MESH as _MESH, LABEL_PLANE, SKY_RANGE_M, pixel_rays
    R = np.asarray(R, float)
    _, d_world, valid = pixel_rays(camera, R, scale)
    H, W = valid.shape
    dw_all = d_world.reshape(-1, 3)
    val_all = valid.reshape(-1)
    s = np.asarray(sun_world, float)
    s = s / np.linalg.norm(s)
    surf_all = np.zeros(len(dw_all), np.uint8)
    sh_all = np.zeros(len(dw_all), np.uint8)
    inc_all = np.full(len(dw_all), np.nan, np.float32)
    emi_all = np.full(len(dw_all), np.nan, np.float32)          # 3 Dec 2026: every map with the rover in it (below)
    pha_all = np.full(len(dw_all), np.nan, np.float32)
    rng_all = np.full(len(dw_all), np.nan, np.float32)
    nrm_all = np.zeros((len(dw_all), 3), np.float32)
    Cf = np.asarray(C, np.float32)
    for a in range(0, len(dw_all), chunk):
        dw = dw_all[a:a + chunk]
        hit = scene.cast(Cf, dw)
        t, lab = hit["t"].astype(float), hit["label"]
        nrm = np.asarray(hit["normal"], float)
        surf = np.zeros(len(t), np.uint8)
        surf[(lab == _MESH) & (t < 0.5 * SKY_RANGE_M)] = SURFACE_TERRAIN
        surf[(lab == LABEL_PLANE) & (t < 0.5 * SKY_RANGE_M)] = SURFACE_PLANE
        vis = rover if seen is None else seen
        if vis is not None:
            import open3d as o3d
            o_r = Cf + ROVER_RAYS_FROM_M * dw.astype(np.float32)     # not the camera's own housing
            rays = np.ascontiguousarray(np.concatenate([o_r, dw.astype(np.float32)], axis=1))
            ans = vis.cast_rays(o3d.core.Tensor(rays))
            tr = ans["t_hit"].numpy().astype(float) + ROVER_RAYS_FROM_M
            near = np.isfinite(tr) & ((surf == SURFACE_NONE) | (tr < t))
            t = np.where(near, tr, t)
            nrm[near] = ans["primitive_normals"].numpy()[near]
            surf[near] = SURFACE_ROVER
        surf[~val_all[a:a + chunk]] = SURFACE_NONE
        ok = surf != SURFACE_NONE
        flip = np.sum(nrm * dw, axis=1) > 0              # the normals toward the camera
        nrm[flip] *= -1
        X = np.asarray(C, float) + np.where(ok, t, 0.0)[:, None] * dw
        inc = np.degrees(np.arccos(np.clip(nrm @ s, -1, 1)))
        inc[~ok] = np.nan
        emi = np.degrees(np.arccos(np.clip(np.sum(nrm * -dw, axis=1), -1, 1)))
        emi[~ok] = np.nan
        pha = np.degrees(np.arccos(np.clip(-dw @ s, -1, 1)))
        pha[~ok] = np.nan
        sh_all[a:a + chunk] = shadow_map(scene, X, s, ok, extra=rover, normal_world=nrm)
        surf_all[a:a + chunk] = surf
        inc_all[a:a + chunk] = inc
        emi_all[a:a + chunk] = emi
        pha_all[a:a + chunk] = pha
        rng_all[a:a + chunk] = np.where(ok, t, np.nan)
        nrm_all[a:a + chunk] = np.where(ok[:, None], nrm @ R.T, 0.0)       # the camera frame, as the maps' normals
    sh = finish_shadow(sh_all.reshape(H, W), inc_all.reshape(H, W))
    return {"shadow_all": sh, "surface": surf_all.reshape(H, W), "incidence_all": inc_all.reshape(H, W),
            "emission_all": emi_all.reshape(H, W), "phase_all": pha_all.reshape(H, W), "range_all": rng_all.reshape(H, W),
            "normal_all": nrm_all.reshape(H, W, 3), "ray_valid": valid}


def sun_for_image(row: Dict[str, Any], R_block_from_enu: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """The Sun in the block frame for a project row (``sun_enu``, or ``solar_azimuth_deg`` / ``solar_elevation_deg``)."""
    from ..sun import sun_in_block, sun_vector_enu
    s = row.get("sun_enu")
    if s is None:
        s = sun_vector_enu(row.get("solar_azimuth_deg"), row.get("solar_elevation_deg"))
    if s is None:
        return None
    Rb = np.eye(3) if R_block_from_enu is None else np.asarray(R_block_from_enu, float)
    return sun_in_block(s, Rb)


def write_colmap_array(path: PathLike, a: np.ndarray) -> Path:
    """COLMAP's dense-map format (``width&height&channels&`` then float32, column-major); NaN written as 0."""
    a = np.asarray(a, np.float32)
    if a.ndim == 2:
        a = a[..., None]
    h, w, c = a.shape
    a = np.nan_to_num(a, nan=0.0)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        f.write(f"{w}&{h}&{c}&".encode("ascii"))
        f.write(np.transpose(a, (1, 0, 2)).astype(np.float32).tobytes(order="F"))
    return p


# 1.1.4.dev18 (Christian, 14 Dec 2026: "The photometry npz files should have every back plain in consistent units
# specified somewhere in its metadata"): written into each cube's meta as "units".
PHOTOMETRY_UNITS = {
    "incidence": "deg, float16: angle between the surface normal and the direction to the Sun; -1 = none",
    "emission": "deg, float16: angle between the surface normal and the direction to the camera; -1 = none",
    "phase": "deg, float16: angle Sun - surface - camera; -1 = none",
    "shadow": "class, uint8: 0 unknown, 1 lit, 2 cast shadow (the rover-masked frame)",
    "shadow_all": "class, uint8: 0 no surface, 1 lit, 2 cast shadow (the rays without the rover mask)",
    "surface": "class, uint8: 0 none, 1 terrain, 2 ground plane, 3 rover",
    "incidence_all": "deg, float16: as incidence, without the rover mask; -1 = none",
    "emission_all": "deg, float16: as emission, without the rover mask; -1 = none",
    "phase_all": "deg, float16: as phase, without the rover mask; -1 = none",
    "range_all": "m, float32: along the pixel's ray from the camera center, without the rover mask; -1 = none",
    "angles": "every angle plane in degrees, every distance in meters (the block's frame is in meters)",
}


def save_photometry(path: PathLike, pm: Dict[str, np.ndarray], **meta) -> Path:
    """``photometry/<image>.npz``; ``meta`` as JSON with ``units`` (:data:`PHOTOMETRY_UNITS`, 1.1.4.dev18)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "units": PHOTOMETRY_UNITS}
    np.savez_compressed(p, incidence=np.nan_to_num(pm["incidence"], nan=-1).astype(np.float16),
                        emission=np.nan_to_num(pm["emission"], nan=-1).astype(np.float16),
                        phase=np.nan_to_num(pm["phase"], nan=-1).astype(np.float16),
                        shadow=pm.get("shadow", np.zeros(pm["phase"].shape, np.uint8)).astype(np.uint8),
                        **({"shadow_all": pm["shadow_all"].astype(np.uint8), "surface": pm["surface"].astype(np.uint8)}
                           if "shadow_all" in pm else {}),
                        **({k: np.nan_to_num(pm[k], nan=-1).astype(np.float16) for k in ("incidence_all", "emission_all", "phase_all")
                            if k in pm}),
                        **({"range_all": np.nan_to_num(pm["range_all"], nan=-1).astype(np.float32)} if "range_all" in pm else {}),
                        meta=np.array(json.dumps(meta, default=float)))
    return p


def load_photometry(path: PathLike) -> Dict[str, Any]:
    z = np.load(path, allow_pickle=False)
    out = {k: z[k].astype(np.float32) for k in ("incidence", "emission", "phase")}
    for k in out:
        out[k][out[k] < 0] = np.nan
    out["shadow"] = z["shadow"]
    for k in ("shadow_all", "surface"):                  # 1.1.0
        if k in z:
            out[k] = z[k]
    for k in ("incidence_all", "emission_all", "phase_all", "range_all"):      # 3 Dec 2026: with the rover in them
        if k in z:
            out[k] = z[k].astype(np.float32)
            out[k][out[k] < 0] = np.nan
    out["meta"] = json.loads(str(z["meta"])) if "meta" in z else {}
    return out


def preview_png(pm: Dict[str, np.ndarray], out_prefix: PathLike) -> list:
    """``<prefix>_incidence.png`` (0-90 degrees), ``_emission.png`` (0-90), ``_phase.png`` (0-180), ``_shadow.png``."""
    import cv2
    outs = []
    for k, vmax in (("incidence", 90.0), ("emission", 90.0), ("phase", 180.0)):
        a = pm[k]
        v = np.clip(np.nan_to_num(a, nan=0.0) / vmax, 0, 1)
        img = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        img[~np.isfinite(a)] = 0
        p = Path(str(out_prefix) + f"_{k}.png")
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), img)
        outs.append(p)
    if "shadow" in pm:
        sh = pm["shadow"]
        img = np.zeros(sh.shape + (3,), np.uint8)
        img[sh == SHADOW_LIT] = (90, 200, 255)
        img[sh == SHADOW_SHADOW] = (120, 40, 20)
        p = Path(str(out_prefix) + "_shadow.png")
        cv2.imwrite(str(p), img)
        outs.append(p)
    return outs


ALL_SURFACE_PICTURES = True                # 3 Dec 2026: the pictures from the maps of every surface (see below)
SHADOW_PICTURE_LIT = (90, 200, 255)        # BGR: the lit surface yellow
SHADOW_PICTURE_SHADOW = (120, 40, 20)      # BGR: shadow blue


# 3 Dec 2026 (Christian: "For the photometry rendering include rover geometry in the range, normal, incidences,
# emission, phase, and other maps. Include a another map for the rover mask. The the black should only be for the
# invalid pixels. The shadow mask should have a white sky like the others"): where the frame's maps of every surface
# are there (all_surfaces_shadow: the terrain, the ground plane and the rover model posed for the frame, its booms
# included), the pictures show them - the depth, normal, incidence, emission and phase pictures with the rover in
# them, the sky white in all of them and in the shadow picture, black only where the frame has no data or the camera
# model no ray.  ``<prefix>_rover_mask.jpg``: the frame's own rover mask (hardware white, the rest gray) with the
# outline of the rover model as the maps place it in red - where the two disagree is where the model's shape or
# placement is off.  The terrain-only maps of before stay in the cube's npz (incidence, emission, phase, shadow).
ROVER_MASK_HARDWARE = 255
ROVER_MASK_OTHER = 96
ROVER_MASK_MODEL_EDGE_BGR = (40, 40, 230)


def _all_surface_label(pm: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
    """The raycast labels of the every-surface maps: mesh (terrain or rover), plane, far (a valid ray that met
    nothing), none (no ray); None without them."""
    from .raycast import LABEL_FAR, LABEL_MESH, LABEL_NONE, LABEL_PLANE
    if "surface" not in pm or "ray_valid" not in pm:
        return None
    sf = np.asarray(pm["surface"])
    lab = np.full(sf.shape, LABEL_NONE, np.uint8)
    lab[np.asarray(pm["ray_valid"], bool)] = LABEL_FAR
    lab[(sf == SURFACE_TERRAIN) | (sf == SURFACE_ROVER)] = LABEL_MESH
    lab[sf == SURFACE_PLANE] = LABEL_PLANE
    return lab


def rover_mask_picture(pm: Dict[str, np.ndarray], mask_file: Optional[PathLike], no_data: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """BGR picture of the frame's rover mask (see above), or None without a mask file."""
    import cv2
    shape = np.asarray(pm["phase"]).shape[:2]
    if mask_file is None or not Path(mask_file).is_file():
        return None
    m = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if m.shape[:2] != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    img = np.full(shape + (3,), ROVER_MASK_OTHER, np.uint8)
    img[m == 0] = ROVER_MASK_HARDWARE                              # the mask: 0 = hardware (or no data), 255 = terrain
    if "surface" in pm:
        rov = (np.asarray(pm["surface"]) == SURFACE_ROVER).astype(np.uint8)
        edge = cv2.morphologyEx(rov, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        img[edge] = ROVER_MASK_MODEL_EDGE_BGR
    if no_data is not None:
        img[no_data] = 0
    if "ray_valid" in pm:
        img[~np.asarray(pm["ray_valid"], bool)] = 0
    return img


def preview_jpg(pm: Dict[str, np.ndarray], out_prefix: PathLike, rad_image: Optional[PathLike] = None,
                label: Optional[np.ndarray] = None, rover_mask_file: Optional[PathLike] = None) -> list:
    """0.97.0 (Christian, 12 Nov 2026: "In the photometry outputs, change png to jpg to save space and include an 8bit
    rad version of the other products for easy comparison"): ``<prefix>_incidence.jpg`` (0-90 degrees),
    ``_emission.jpg`` (0-90), ``_phase.jpg`` (0-180), ``_shadow.jpg`` and ``<prefix>_rad.jpg`` - the block's 8-bit RAD
    frame (``rad_image``) on the maps' pixel grid."""
    import cv2
    from .raycast import JPEG_QUALITY
    q = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    Path(str(out_prefix)).parent.mkdir(parents=True, exist_ok=True)
    outs = []
    shape = pm["incidence"].shape[:2]
    no_data = None                                   # 0.97.13: the frame's black areas are black in every picture
    if rad_image is not None and Path(rad_image).is_file():
        from .raycast import no_data_mask
        no_data = no_data_mask(rad_image, shape)
    if rad_image is not None and Path(rad_image).is_file():
        im = cv2.imread(str(rad_image), cv2.IMREAD_COLOR)
        if im is not None:
            if im.shape[:2] != shape:
                im = cv2.resize(im, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
            p = Path(str(out_prefix) + "_rad.jpg")
            cv2.imwrite(str(p), im, q)
            outs.append(p)
    from .raycast import LABEL_FAR
    lab_all = _all_surface_label(pm) if ALL_SURFACE_PICTURES else None
    if lab_all is not None:                          # 3 Dec 2026: every surface - the rover too - in the pictures
        label = lab_all
    for k, vmax in (("incidence", 90.0), ("emission", 90.0), ("phase", 180.0)):
        a = pm[k + "_all"] if (lab_all is not None and k + "_all" in pm) else pm[k]
        v = np.clip(np.nan_to_num(a, nan=0.0) / vmax, 0, 1)
        img = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        img[~np.isfinite(a)] = 0
        if label is not None:                        # 0.97.8 (Christian, 13 Nov 2026: "make the sky white")
            img[np.asarray(label) == LABEL_FAR] = 255
        if no_data is not None:
            img[no_data] = 0
        p = Path(str(out_prefix) + f"_{k}.jpg")
        cv2.imwrite(str(p), img, q)
        outs.append(p)
    if lab_all is not None and "range_all" in pm:    # the depth and normal pictures of the maps step, now with the rover
        from .raycast import preview_jpg as _maps_pictures
        outs += _maps_pictures({"range": pm["range_all"], "label": lab_all, "normal": pm["normal_all"]}, out_prefix,
                               no_data=no_data)
    if "shadow" in pm:
        sh = pm.get("shadow_all", pm["shadow"])       # 1.1.0: every surface, the rover's too - no hardware mask
        img = np.zeros(sh.shape + (3,), np.uint8)
        img[sh == SHADOW_LIT] = SHADOW_PICTURE_LIT
        img[sh == SHADOW_SHADOW] = SHADOW_PICTURE_SHADOW
        if label is not None:                        # 3 Dec 2026: the sky white, as in the other pictures
            img[np.asarray(label) == LABEL_FAR] = 255
        if no_data is not None:
            img[no_data] = 0
        p = Path(str(out_prefix) + "_shadow.jpg")
        cv2.imwrite(str(p), img, q)
        outs.append(p)
    rm = rover_mask_picture(pm, rover_mask_file, no_data) if lab_all is not None else None
    if rm is not None:
        p = Path(str(out_prefix) + "_rover_mask.jpg")
        cv2.imwrite(str(p), rm, q)
        outs.append(p)
    from .scales import tag                         # 0.97.7: each picture carries its value scale (XMP rpp:Scale)
    for g in outs:
        tag(g)
    return outs


def photometric_cube(project, rec, station, scene: Scene, maps_dir: PathLike, out_dir: PathLike, colmap_bins: bool = False,
                     previews: bool = True, with_shadow: bool = True, rover_pose: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The cube of the station: i / e / g / shadow for every image with maps in ``maps_dir`` (``<image>.npz`` from
    :func:`rover_photogrammetry.ibr.raycast.cast_station`), the Sun per image from the project rows.  Writes ``photometry/<image>.npz``,
    the COLMAP ``.bin`` maps, previews and ``photometry_report.json``.

    ``rover_pose`` (:func:`rover_photogrammetry.ibr.rover_deck.rover_pose`; 0.97.7, Christian 13 Nov 2026: "when rendering the
    shadows, make sure to include the rover mast and booms"): the shadows are then also cast by the rover hardware
    the mesh does not hold - the mast and its wind-sensor booms, the camera head turned to where the frame's own
    camera was (:func:`rover_photogrammetry.ibr.rover_model.shadow_casters`), and with a terrain-only mesh the whole rover model.
    The head of a frame is where that frame's camera had it; a Navcam pair is taken at one head pose."""
    from .raycast import load_maps, pixel_rays
    out = Path(out_dir)
    rows_by_name = {r["name"]: r for r in project.images}
    by_name = {im.name: im for im in rec.images.values()}
    rows = []
    mast_frames = []                                 # (sclk, R, eye) of the station's Navcam frames: where the head was
    for n in station.images:
        im_ = by_name.get(n)
        t_ = Path(n).name[9:19]
        if im_ is not None and im_.has_pose and Path(n).name[:2].upper() in ("NL", "NR") and t_.isdigit():
            mast_frames.append((float(t_), np.asarray(im_.cam_from_world().rotation.matrix(), float), Path(n).name[1:2].upper()))
    map_files = sorted(Path(maps_dir).glob("*.npz"))
    states: Dict[str, Dict[str, Any]] = {}
    if with_shadow and rover_pose is not None:       # 1.1.0: the arm and the mast as the frames' labels have them
        try:
            from .frame_state import frame_states
            names_ = [load_maps(f)["meta"].get("image") or f.stem for f in map_files]
            states = frame_states(names_ + list(station.images), cache_file=out / FRAME_STATES_FILE)
        except Exception as e:                       # noqa: BLE001 - the stowed arm, the head from the cameras
            log.warning("photometry: frame states not read (%s: %s)", type(e).__name__, e)
    for f in map_files:
        m = load_maps(f)
        name = m["meta"].get("image") or f.stem
        im = by_name.get(name)
        row = rows_by_name.get(name)
        if im is None or row is None:
            rows.append({"image": name, "error": "not in the model / project"})
            continue
        sun = sun_for_image(row, station.R_block_from_enu)
        if sun is None:
            rows.append({"image": name, "error": "no Sun vector in the project row (sun_enu)"})
            continue
        cam = rec.cameras[im.camera_id]
        cw = im.cam_from_world()
        R = np.asarray(cw.rotation.matrix(), float)
        C = np.asarray(im.projection_center(), float)
        scale = float(m["meta"].get("scale", 1.0))
        d_cam, _, _ = pixel_rays(cam, R, scale)
        m["dirs_cam"] = d_cam
        extra, cast_info, seen = None, None, None
        if with_shadow and rover_pose is not None:
            from . import rover_model
            if rover_model.available():
                fam = Path(name).name[:2].upper()
                static = ("mast",) if scene.rover_triangles is not None else rover_model.SHADOW_PARTS
                R_head, eye, head_from = R, {"NL": "L", "NR": "R"}.get(fam), "this frame"
                st_ = states.get(name) or {}
                head_az_el = None
                if fam[:1] not in "NZ":              # a Hazcam frame: the head as its label has it (1.1.0), else where the
                    t = Path(name).name[9:19]        # Navcam frame nearest in time had it
                    if st_.get("rsm_deg"):
                        head_az_el, head_from = st_["rsm_deg"], "this frame's label"
                    else:
                        near = min(mast_frames, key=lambda q: abs(q[0] - float(t))) if (mast_frames and t.isdigit()) else None
                        if near is not None and abs(near[0] - float(t)) <= HEAD_FROM_NAVCAM_WITHIN_S:
                            R_head, eye, head_from = near[1], near[2], f"the Navcam frame {abs(near[0] - float(t)):.0f} s away"
                        else:
                            R_head, head_from = None, "no Navcam frame near in time: no head"
                Vx, Fx, hinfo = rover_model.shadow_casters(rover_pose, R_head, eye=eye, static_parts=static,
                                                           head=R_head is not None or head_az_el is not None,
                                                           arm_label_deg=st_.get("arm_deg"), head_az_el=head_az_el)
                if hinfo:
                    hinfo["from"] = head_from
                extra = occluder(Vx, Fx)
                cast_info = {"rover_parts": list(static), "head": hinfo or None, "triangles": int(len(Fx)),
                             "arm_label_deg": st_.get("arm_deg")}
                vis_parts = tuple(q for q in static if q not in SEEN_WITHOUT)   # 1.1.0: what the frame can see of the rover:
                Vs_, Fs_ = np.zeros((0, 3)), np.zeros((0, 3), np.int64)         # not the mast and head that hold the cameras
                if vis_parts:
                    Vs_, Fs_, _ = rover_model.shadow_casters(rover_pose, None, static_parts=vis_parts, head=False,
                                                             arm_label_deg=st_.get("arm_deg"))
                if SEEN_BOOMS and "mast" in static:     # 3 Dec 2026: ... but the wind-sensor booms on the mast, which they do
                    Vb, Fb = rover_model.booms_in_block(rover_pose)
                    Fs_ = np.vstack([Fs_, Fb + len(Vs_)]) if len(Fb) else Fs_
                    Vs_ = np.vstack([Vs_, Vb]) if len(Fb) else Vs_
                    cast_info["booms_seen"] = int(len(Fb))
                if len(Fs_):
                    seen = occluder(Vs_, Fs_)
        pm = photometric_maps(scene, m, R, C, sun, with_shadow=with_shadow, extra=extra)
        if with_shadow and ALL_SURFACES:                 # 1.1.0: every surface, without the rover mask
            try:
                pm.update(all_surfaces_shadow(scene, cam, R, C, scale, sun, rover=extra, seen=seen))
            except Exception as e:                       # noqa: BLE001 - the terrain's shadow picture of before
                log.warning("photometry: %s: the shadow of every surface not made (%s: %s)", name, type(e).__name__, e)
        stem = Path(name).stem
        save_photometry(out / "photometry" / f"{stem}.npz", pm, image=name, scale=scale, sun_block=[float(v) for v in sun],
                        sun_enu=row.get("sun_enu"), lmst=row.get("lmst"), sol=row.get("sol"),
                        camera={"model": cam.model.name, "width": int(cam.width), "height": int(cam.height),
                                "params": [float(v) for v in cam.params]},          # 1.1.0: for rover_photogrammetry.ibr.frame_views
                        R_cam_from_block=R.tolist(), C_block=C.tolist())
        if colmap_bins:
            for k in ("incidence", "emission", "phase"):
                write_colmap_array(out / "photometry_maps" / f"{name}.{k}.bin", pm[k])
        if previews:                                 # 0.97.0: jpg, beside the depth and normal pictures
            from .raycast import PREVIEW_DIR
            from .rover_masks import mask_file as _mask_file
            preview_jpg(pm, out / PREVIEW_DIR / stem, rad_image=Path(project.root) / "images" / name, label=m.get("label"),
                        rover_mask_file=_mask_file(project.root, name))
        ok = np.isfinite(pm["emission"])
        rows.append({"image": name, "sol": row.get("sol"), "lmst": row.get("lmst"), "sun_block": [round(float(v), 4) for v in sun],
                     "pixels": int(ok.sum()),
                     "incidence_deg": _stats(pm["incidence"][ok]), "emission_deg": _stats(pm["emission"][ok]),
                     "phase_deg": _stats(pm["phase"][ok]),
                     "shadow_fraction": float((pm["shadow"] == SHADOW_SHADOW).sum() / max(1, ok.sum())) if "shadow" in pm else None,
                     "rover_pixels": int((pm["surface"] == SURFACE_ROVER).sum()) if "surface" in pm else None,
                     "rover_shadow_fraction": (float(((pm["surface"] == SURFACE_ROVER) & (pm["shadow_all"] == SHADOW_SHADOW)).sum()
                                                     / max(1, (pm["surface"] == SURFACE_ROVER).sum())) if "surface" in pm else None),
                     "shadow_casters": cast_info})
        log.info("photometry: %s i %s e %s g %s", name, rows[-1]["incidence_deg"]["median"], rows[-1]["emission_deg"]["median"],
                 rows[-1]["phase_deg"]["median"])
    rep = {"station": station.label, "n_images": len(rows), "images": rows}
    out.mkdir(parents=True, exist_ok=True)
    if previews:
        from .raycast import PREVIEW_DIR
        from .scales import write_scales
        rep["picture_scales"] = str(write_scales(out / PREVIEW_DIR))
    (out / "photometry_report.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    return rep


def _stats(a: np.ndarray) -> Dict[str, Optional[float]]:
    if not len(a):
        return {"median": None, "p10": None, "p90": None}
    return {"median": round(float(np.median(a)), 2), "p10": round(float(np.quantile(a, 0.1)), 2), "p90": round(float(np.quantile(a, 0.9)), 2)}
