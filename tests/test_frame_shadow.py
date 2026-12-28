"""1.1.0 (Christian, 2 Dec 2026): the shadow picture without the rover mask, the rover posed for the frame (arm and
mast from the label), and the full 3D model through a frame's camera."""
import math

import numpy as np
import pytest


def test_arm_posed_is_the_model_at_the_stow_pose_and_rigid_per_link():
    from rover_photogrammetry.ibr import rover_model as M
    if not (M.available() and M.arm_chain_available()):
        pytest.skip("no rover model")
    V, F, P, meta = M.load_with_parts(None)
    assert np.abs(M.arm_posed(V, F, P, meta, M.ARM_LABEL_STOW_DEG) - V).max() < 1e-9
    lab = list(M.ARM_LABEL_STOW_DEG)
    lab[0] += 60.0                                        # the shoulder azimuth: a turn about the vertical
    Vd = M.arm_posed(V, F, P, meta, lab)
    ai = np.unique(F[P == meta["parts"].index("arm")])
    assert np.abs(Vd[ai, 2] - V[ai, 2]).max() < 0.02      # heights kept (RMECH z down)
    assert np.linalg.norm(Vd[ai].mean(0) - V[ai].mean(0)) > 0.1
    other = np.setdiff1d(np.arange(len(V)), ai)
    assert np.abs(Vd[other] - V[other]).max() == 0.0
    for T in M.arm_link_transforms(M.arm_model_angles_deg(lab)):
        assert abs(np.linalg.det(T[:3, :3]) - 1.0) < 1e-9
    assert M.arm_needs_pose(lab) and not M.arm_needs_pose(M.ARM_LABEL_STOW_DEG) and not M.arm_needs_pose(None)


def test_frame_state_from_a_label():
    from rover_photogrammetry.ibr.frame_state import state_from_label
    lab = {"ARM_ARTICULATION_STATE": {"ARTICULATION_DEVICE_ANGLE_NAME": ["JOINT 1 AZIMUTH-RESOLVER", "JOINT 2 ELEVATION-RESOLVER",
                                                                        "JOINT 3 ELBOW-RESOLVER", "JOINT 4 WRIST-RESOLVER",
                                                                        "JOINT 5 TURRET-RESOLVER"],
                                      "ARTICULATION_DEVICE_ANGLE": [1.0, -0.2, -2.8, 3.1, 4.8]},
           "RSM_ARTICULATION_STATE": {"ARTICULATION_DEVICE_ANGLE_NAME": ["AZIMUTH FINAL-RESOLVER", "ELEVATION FINAL-RESOLVER"],
                                      "ARTICULATION_DEVICE_ANGLE": [{"value": 3.14159, "units": "rad"}, 1.5708]}}
    st = state_from_label(lab)
    assert st["arm_deg"][0] == pytest.approx(math.degrees(1.0))
    assert st["rsm_deg"] == pytest.approx([180.0, 90.0], abs=1e-3)
    assert state_from_label({})["arm_deg"] is None


def _ground_and_box():
    from rover_photogrammetry.ibr.photometry import occluder
    from rover_photogrammetry.ibr.raycast import Scene
    g = np.array([[-20, -20, 0], [20, -20, 0], [20, 20, 0], [-20, 20, 0]], float)
    scene = Scene((g, np.array([[0, 1, 2], [0, 2, 3]])))
    b = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (0.5, 1.5)], float)   # a box over the ground
    tri = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                    [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return scene, occluder(b, tri)


def test_every_surface_gets_its_shadow_the_rover_too():
    pytest.importorskip("open3d")
    pycolmap = pytest.importorskip("pycolmap")
    from rover_photogrammetry.ibr.photometry import SHADOW_LIT, SHADOW_SHADOW, SURFACE_ROVER, SURFACE_TERRAIN, all_surfaces_shadow
    scene, box = _ground_and_box()
    cam = pycolmap.Camera(model="PINHOLE", width=200, height=200, params=[100.0, 100.0, 100.0, 100.0])
    R = np.diag([1.0, -1.0, -1.0])                        # looking straight down
    C = np.array([0.0, 0.0, 10.0])
    out = all_surfaces_shadow(scene, cam, R, C, 1.0, [0.0, 0.0, 1.0], rover=box)    # the Sun overhead
    sh, surf = out["shadow_all"], out["surface"]
    mid = (100, 100)
    assert surf[mid] == SURFACE_ROVER and sh[mid] == SHADOW_LIT                     # the box's top: lit
    assert surf[100, 2] == SURFACE_TERRAIN and sh[100, 2] == SHADOW_LIT
    out2 = all_surfaces_shadow(scene, cam, R, C, 1.0, [0.35, 0.0, 1.0], rover=box)  # the Sun to one side
    ground = (out2["surface"] == SURFACE_TERRAIN)
    assert ((out2["shadow_all"] == SHADOW_SHADOW) & ground).sum() > 20            # the box's shadow on the ground
    assert (out2["shadow_all"][out2["surface"] == SURFACE_ROVER] == SHADOW_LIT).mean() > 0.9


def test_preview_shows_every_surface(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from rover_photogrammetry.ibr.photometry import SHADOW_PICTURE_SHADOW, SHADOW_SHADOW, SHADOW_UNKNOWN, preview_jpg
    h, w = 20, 30
    pm = {k: np.full((h, w), 30.0, np.float32) for k in ("incidence", "emission", "phase")}
    pm["shadow"] = np.full((h, w), SHADOW_UNKNOWN, np.uint8)        # the terrain-only map: the rover masked out
    pm["shadow_all"] = np.full((h, w), SHADOW_SHADOW, np.uint8)     # every surface: in shadow
    preview_jpg(pm, tmp_path / "f")
    img = cv2.imread(str(tmp_path / "f_shadow.jpg"))
    assert np.abs(img[10, 15].astype(int) - np.array(SHADOW_PICTURE_SHADOW)).max() < 12


def test_frame_views_draw_the_model_through_a_camera():
    pytest.importorskip("open3d")
    pycolmap = pytest.importorskip("pycolmap")
    from rover_photogrammetry.ibr.frame_views import Model, render
    m = Model.__new__(Model)
    from rover_photogrammetry.ibr.model_check import Caster
    V = np.array([[-50, -1.5, -50], [50, -1.5, -50], [50, -1.5, 50], [-50, -1.5, 50]], np.float32)   # ground 1.5 m below
    tex = np.zeros((4, 4, 3), np.uint8)
    tex[:] = (10, 200, 30)
    m.casters = {"terrain": Caster({"name": "terrain", "V": V, "F": np.array([[0, 1, 2], [0, 2, 3]], np.uint32),
                                    "uv": np.full((4, 2), 0.5, np.float32), "tex": tex})}
    m.fade_m = (36.0, 40.0)
    m.frame = {"pivot": np.zeros(3), "up": np.array([0, 0, 1.0]), "north": np.array([0, 1.0, 0]), "east": np.array([1.0, 0, 0])}
    m.pano, m.az0 = None, 0.0
    cam = pycolmap.Camera(model="PINHOLE", width=40, height=30, params=[30.0, 30.0, 20.0, 15.0])
    R = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])      # looking north, level
    pic = render(m, cam, R, np.zeros(3))
    assert tuple(pic[29, 20]) == (10, 200, 30)                    # the ground below the horizon
    assert tuple(pic[0, 20]) == (0, 0, 0)                         # nothing above it (no panorama)


def test_pair_picture_puts_the_frames_over_the_model(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from rover_photogrammetry.ibr.frame_views import MODEL_SUFFIX, PAIR_SUFFIX, levels_off, pair_pictures
    d = tmp_path / "photometry_jpg"
    d.mkdir()
    names = ["NLF_0052_0671564132_350RAD_N0032046NCAM00303_0A0195J02.png", "NRF_0052_0671564132_350RAD_N0032046NCAM00303_0A0195J01.png"]
    for n in names:
        stem = n[:-4]
        cv2.imwrite(str(d / f"{stem}_rad.jpg"), np.full((40, 60, 3), 100, np.uint8))
        cv2.imwrite(str(d / f"{stem}{MODEL_SUFFIX}"), np.full((40, 60, 3), 110, np.uint8))
    out = pair_pictures(tmp_path, names)
    assert len(out) == 1 and out[0]["left"].startswith("NLF")
    pic = cv2.imread(str(d / f"{names[0][:-4]}{PAIR_SUFFIX}"))
    assert pic.shape == (20 + 8 + 20, 30 + 8 + 30, 3)
    assert levels_off(np.full((4, 4, 3), 100, np.uint8), np.full((4, 4, 3), 110, np.uint8)) == 10.0


def test_a_jpeg_frames_padding_takes_its_ringing_edge(tmp_path):
    """1.1.0 (Christian, 2 Dec 2026): invalid pixels drawn at the padding's edge of the _render pictures - the JPEG
    rings there, near-black pixels a few levels over the padding's threshold."""
    import cv2
    from rover_photogrammetry.ibr.raycast import no_data_mask
    H, W = 240, 320
    yy, xx = np.mgrid[0:H, 0:W]
    frame = np.full((H, W, 3), 150, np.uint8)
    frame += (np.random.default_rng(1).integers(0, 60, (H, W, 1))).astype(np.uint8)
    pad = xx < (W - yy) * 0.6                                  # a diagonal edge, as a reduced frame's corner
    frame[pad] = 0
    f = tmp_path / "x_rad.jpg"
    cv2.imwrite(str(f), frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    nd = no_data_mask(f)
    back = cv2.imread(str(f))
    assert nd[pad].all()
    assert not (back.max(axis=2)[~nd] <= 24).any()             # no near-black ringing left outside the padding
    assert (nd & ~pad).sum() < 3 * H                           # it grows only over the edge
    small = no_data_mask(f, (H // 4, W // 4))
    assert small.shape == (H // 4, W // 4) and small.mean() >= pad.mean()


def test_maps_of_every_surface_hold_the_rover_and_a_white_sky(tmp_path):
    """3 Dec 2026 (Christian: "include rover geometry in the range, normal, incidences, emission, phase, and other maps.
    Include a another map for the rover mask. The the black should only be for the invalid pixels. The shadow mask
    should have a white sky like the others"): the box (the rover) has range, normals and angles; the pictures show
    it, the sky white (shadow too), black only where the camera has no ray; the rover-mask picture marks the frame's
    hardware white and the model's outline red."""
    pytest.importorskip("open3d")
    pycolmap = pytest.importorskip("pycolmap")
    cv2 = pytest.importorskip("cv2")
    from rover_photogrammetry.ibr.photometry import (ROVER_MASK_HARDWARE, SURFACE_ROVER, all_surfaces_shadow, preview_jpg)
    scene, box = _ground_and_box()
    cam = pycolmap.Camera(model="PINHOLE", width=200, height=200, params=[100.0, 100.0, 100.0, 100.0])
    dn = np.radians(10.0)                                  # looking along +x, 10 deg down: some sky in the top rows
    z_c = np.array([np.cos(dn), 0.0, -np.sin(dn)])         # (rows of R: the camera's x right, y down, z forward)
    x_c = np.array([0.0, -1.0, 0.0])
    R = np.array([x_c, np.cross(z_c, x_c), z_c])
    C = np.array([-3.0, 0.0, 2.5])
    out = all_surfaces_shadow(scene, cam, R, C, 1.0, [0.2, 0.1, 1.0], rover=box)
    rov = out["surface"] == SURFACE_ROVER
    assert rov.any() and np.isfinite(out["range_all"][rov]).all() and np.isfinite(out["emission_all"][rov]).all()
    sky = out["ray_valid"] & (out["surface"] == 0)
    assert sky.any()
    pm = dict(out)
    pm.update({k: np.full(rov.shape, np.nan, np.float32) for k in ("incidence", "emission", "phase")})   # terrain-only: none
    pm["shadow"] = np.zeros(rov.shape, np.uint8)
    mask = np.full(rov.shape, 255, np.uint8)
    mask[rov] = 0                                          # the frame's own mask: hardware 0
    cv2.imwrite(str(tmp_path / "m.png"), mask)
    preview_jpg(pm, tmp_path / "f", rover_mask_file=tmp_path / "m.png")
    for k in ("incidence", "emission", "phase", "depth_log", "normal", "shadow"):
        img = cv2.imread(str(tmp_path / f"f_{k}.jpg")).astype(int)
        assert img[sky].mean() > 240, k                    # the sky white
        assert img[rov].max(axis=1).mean() > 20, k         # the rover drawn, not black
    rm = cv2.imread(str(tmp_path / "f_rover_mask.jpg")).astype(int)
    inner = cv2.erode(rov.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    assert np.abs(rm[inner] - ROVER_MASK_HARDWARE).max(axis=1).mean() < 15
    assert (rm[..., 2] > 180).sum() > 20 and ((rm[..., 2] > 180) & (rm[..., 0] < 100)).sum() > 20     # the red outline


def test_the_mast_booms_are_found_in_the_rover_model():
    """3 Dec 2026: the wind-sensor booms (faces of the part "mast" off its axis at their height) - two booms reaching
    about 0.43 m out; at Van Zyl their outline lies on the white boom of NLF_0052_0671564415 within a few pixels."""
    from rover_photogrammetry.ibr import rover_model as M
    if not M.available():
        pytest.skip("no rover model")
    V, F, P, meta = M.load_with_parts(("mast",))
    b = M.boom_faces(V, F, meta)
    C = V[F[b]].mean(axis=1)
    r = np.linalg.norm(C[:, :2] - np.asarray(meta["mast_axis_xy_m"][:2]), axis=1)
    assert 300 < b.sum() < 0.3 * len(F) and r.max() > 0.38
