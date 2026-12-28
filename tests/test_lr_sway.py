"""1.1.0 (Christian, 2 Dec 2026): the left-right sway of a stereo pair - a looping MP4 whose camera swings from the left
frame to the right frame and back, simple harmonic, the camera's parameters interpolated."""
import numpy as np
import pytest


def test_the_swing_is_simple_harmonic_left_to_right_and_back():
    from rover_photogrammetry.ibr.lr_sway import sway_s
    n = 48
    s = [sway_s(k, n) for k in range(n)]
    assert s[0] == 0.0 and s[n // 2] == pytest.approx(1.0)
    assert s[n // 4] == pytest.approx(0.5)
    assert all(abs(s[k] - s[n - k]) < 1e-12 for k in range(1, n))


def test_the_virtual_camera_is_each_eye_at_the_ends_and_between_them_inside():
    pycolmap = pytest.importorskip("pycolmap")
    from rover_photogrammetry.ibr.lr_sway import virtual_camera
    cl = pycolmap.Camera(model="PINHOLE", width=40, height=30, params=[30.0, 30.0, 20.0, 15.0])
    cr = pycolmap.Camera(model="PINHOLE", width=40, height=30, params=[32.0, 31.0, 21.0, 14.0])
    a = np.radians(2.0)
    Rl, Rr = np.eye(3), np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Cl, Cr = np.zeros(3), np.array([0.4, 0.0, 0.0])
    cam, R, C = virtual_camera(cl, Rl, Cl, cr, Rr, Cr, 0.0)
    assert np.allclose(cam.params, cl.params) and np.allclose(R, Rl) and np.allclose(C, Cl)
    cam, R, C = virtual_camera(cl, Rl, Cl, cr, Rr, Cr, 1.0)
    assert np.allclose(cam.params, cr.params) and np.allclose(R, Rr) and np.allclose(C, Cr)
    cam, R, C = virtual_camera(cl, Rl, Cl, cr, Rr, Cr, 0.5)
    assert np.allclose(cam.params, [31.0, 30.5, 20.5, 14.5]) and np.allclose(C, [0.2, 0, 0])
    assert np.degrees(np.arccos((np.trace(R.T @ Rr) - 1) / 2)) == pytest.approx(1.0, abs=1e-6)


def _ground_model():
    """A flat, textured ground 1.5 m below the camera, as the frame_views model."""
    from rover_photogrammetry.ibr.frame_views import Model
    from rover_photogrammetry.ibr.model_check import Caster
    m = Model.__new__(Model)
    V = np.array([[-20, -1.5, -20], [20, -1.5, -20], [20, -1.5, 20], [-20, -1.5, 20]], np.float32)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    rng = np.random.default_rng(3)
    tex = np.kron(rng.integers(40, 220, (64, 64, 3)), np.ones((8, 8, 1))).astype(np.uint8)
    m.casters = {"terrain": Caster({"name": "terrain", "V": V, "F": np.array([[0, 1, 2], [0, 2, 3]], np.uint32), "uv": uv, "tex": tex})}
    m.fade_m = (36.0, 40.0)
    m.frame = {"pivot": np.zeros(3), "up": np.array([0, 0, 1.0]), "north": np.array([0, 1.0, 0]), "east": np.array([1.0, 0, 0])}
    m.pano, m.az0 = None, 0.0
    return m


def test_the_sway_ends_on_the_frames_and_matches_the_scene_between(tmp_path):
    pytest.importorskip("open3d")
    pycolmap = pytest.importorskip("pycolmap")
    from rover_photogrammetry.ibr import lr_sway as LS
    from rover_photogrammetry.ibr.frame_views import levels_off, render
    m = _ground_model()
    cam = pycolmap.Camera(model="PINHOLE", width=160, height=120, params=[100.0, 100.0, 80.0, 60.0])
    t = np.radians(35.0)                                    # looking north and down
    R = np.array([[1.0, 0, 0], [0, -np.sin(t), -np.cos(t)], [0, np.cos(t), -np.sin(t)]])
    Cl, Cr = np.zeros(3), np.array([0.4, 0.0, 0.0])
    img_l, img_r = render(m, cam, R, Cl), render(m, cam, R, Cr)
    dark_r = (img_r.astype(np.float32) * 0.8).astype(np.uint8)  # the right eye 20 % darker
    left = LS.Eye(m, cam, R, Cl, img_l, 1.0)
    right = LS.Eye(m, cam, R, Cr, dark_r, 1.0)
    k = LS.level_ratio(left, right)
    assert np.allclose(k, 0.8, atol=0.02)
    f0, sh0 = LS.draw(m, left, right, 0.0, k)
    assert np.array_equal(f0[left.ok], img_l[left.ok])      # the left end is the left frame itself ...
    f1, _ = LS.draw(m, left, right, 1.0, k)
    assert np.array_equal(f1[right.ok], dark_r[right.ok])
    # ... but its rim (the frames' outermost BORDER_PX, dark in the products) as the next frame has it (3 Dec 2026)
    ring = left.frame_ok & ~left.ok
    nxt, _ = LS.draw(m, left, right, 1.0 / 48, k)
    assert sh0["rim_from_the_next_frame"] == int(ring.sum()) > 0
    assert np.abs(f0[ring].astype(int) - nxt[ring].astype(int)).mean() < 12
    mid, sh = LS.draw(m, left, right, 0.5, k)
    cam5, R5, C5 = LS.virtual_camera(cam, R, Cl, cam, R, Cr, 0.5)
    truth = (render(m, cam5, R5, C5).astype(np.float32) * 0.9).astype(np.uint8)   # halfway between the eyes' levels
    assert levels_off(truth, mid) < 6.0
    assert sh["model"] < 0.05
    frames, rec = LS.sway(m, left, right, n=8, keep=True)
    assert rec["end_levels_off"] == [0.0, 0.0] and len(frames) == 8
    out = tmp_path / "x_lr_sway.mp4"
    codec = LS.write_mp4(frames, out, fps=8, loops=1)
    assert out.is_file() and out.stat().st_size > 1000 and codec in ("h264", "mp4v")


def test_the_padding_stays_black_its_edge_moving_straight_between_the_frames(monkeypatch):
    pytest.importorskip("open3d")
    pycolmap = pytest.importorskip("pycolmap")
    from rover_photogrammetry.ibr import lr_sway as LS
    monkeypatch.setattr(LS, "FILL_PADDING", False)          # 3 Dec 2026: with the padding fill off (--keep-padding)
    from rover_photogrammetry.ibr.frame_views import render
    m = _ground_model()
    cam = pycolmap.Camera(model="PINHOLE", width=160, height=120, params=[100.0, 100.0, 80.0, 60.0])
    t = np.radians(35.0)
    R = np.array([[1.0, 0, 0], [0, -np.sin(t), -np.cos(t)], [0, np.cos(t), -np.sin(t)]])
    Cl, Cr = np.zeros(3), np.array([0.4, 0.0, 0.0])
    yy, xx = np.mgrid[0:120, 0:160]
    nd_l, nd_r = xx < 40, xx < 60                           # the padding's edge at column 40 in the left frame, 60 in the right
    left = LS.Eye(m, cam, R, Cl, render(m, cam, R, Cl), 1.0, nd_l)
    right = LS.Eye(m, cam, R, Cr, render(m, cam, R, Cr), 1.0, nd_r)
    f0, _ = LS.draw(m, left, right, 0.0)
    assert (f0[nd_l] == 0).all() and (f0[~nd_l].max(axis=1) > 0).mean() > 0.95
    mid, sh = LS.draw(m, left, right, 0.5)
    pad = LS.padding_at(left, right, 0.5)
    assert pad[:, :49].all() and not pad[:, 51:].any()     # halfway: column 50
    assert (mid[pad] == 0).all() and sh["padding"] == pytest.approx(pad.mean(), abs=1e-3)


def test_a_station_gets_one_sway_per_stereo_pair_of_its_cube(tmp_path):
    pytest.importorskip("open3d")
    pycolmap = pytest.importorskip("pycolmap")
    import cv2
    import json
    from rover_photogrammetry.ibr import lr_sway as LS
    from rover_photogrammetry.ibr.frame_views import render
    from rover_photogrammetry.ibr.photometry import save_photometry
    m = _ground_model()
    cam = pycolmap.Camera(model="PINHOLE", width=160, height=120, params=[100.0, 100.0, 80.0, 60.0])
    t = np.radians(35.0)
    R = np.array([[1.0, 0, 0], [0, -np.sin(t), -np.cos(t)], [0, np.cos(t), -np.sin(t)]])
    (tmp_path / "photometry_jpg").mkdir()
    pm = {k: np.zeros((60, 80), np.float32) for k in ("incidence", "emission", "phase")}
    for eye, C in (("L", np.zeros(3)), ("R", np.array([0.4, 0.0, 0.0]))):
        stem = f"N{eye}F_0052_0671564415_007RAD_N0032046NCAM03052_0A0195J02"
        save_photometry(tmp_path / "photometry" / f"{stem}.npz", pm, image=stem + ".png", scale=0.5,
                        camera={"model": "PINHOLE", "width": 160, "height": 120, "params": [100.0, 100.0, 80.0, 60.0]},
                        R_cam_from_block=R.tolist(), C_block=C.tolist())
        cv2.imwrite(str(tmp_path / "photometry_jpg" / f"{stem}_rad.jpg"), render(m, cam, R, C))
    save_photometry(tmp_path / "photometry" / "NLF_0052_0671569999_007RAD_N0032046NCAM03052_0A0195J02.npz", pm)  # no pair
    rec = LS.station_sways(tmp_path, "Sol0052", n=4, fps=4, model=m)
    done = [r for r in rec["pairs"] if "video" in r]
    assert len(done) == 1 and done[0]["size"] == [80, 60]   # half the frame's size
    assert (tmp_path / "photometry_jpg" / done[0]["video"]).is_file()
    assert json.loads((tmp_path / LS.RECORD).read_text())["pairs"][0]["left"].startswith("NLF")


def test_a_diagonal_padding_edge_moves_as_one_straight_line():
    from rover_photogrammetry.ibr import lr_sway as LS

    class E:                                                # just what padding_at reads
        pass
    H, W = 120, 160
    yy, xx = np.mgrid[0:H, 0:W]
    eyes = []
    for c in (40, 60):                                      # the corner cut along x + y = 40 (left), 60 (right)
        e = E()
        e.shape = (H, W)
        e.data_polygon = LS.data_polygon(~((xx + yy) < c) & ~(xx > W - 20))   # and a band on the right in both
        eyes.append(e)
    pad = LS.padding_at(eyes[0], eyes[1], 0.5)
    s = xx + yy + 1.0                                       # pixel centers: x + y + 1
    assert pad[s < 49].all() and not pad[(s > 52) & (xx < W - 21)].any()
    assert pad[:, W - 19:].all()



def test_the_padding_is_drawn_from_the_model_by_default():
    """3 Dec 2026 (Christian: "for the videos, render and fill the non-valid pixels. Make this option easy to turn
    off"): the padding is the model's picture, at the ends and between."""
    pytest.importorskip("open3d")
    pycolmap = pytest.importorskip("pycolmap")
    from rover_photogrammetry.ibr import lr_sway as LS
    from rover_photogrammetry.ibr.frame_views import render
    assert LS.FILL_PADDING
    m = _ground_model()
    cam = pycolmap.Camera(model="PINHOLE", width=160, height=120, params=[100.0, 100.0, 80.0, 60.0])
    t = np.radians(35.0)
    R = np.array([[1.0, 0, 0], [0, -np.sin(t), -np.cos(t)], [0, np.cos(t), -np.sin(t)]])
    Cl, Cr = np.zeros(3), np.array([0.4, 0.0, 0.0])
    yy, xx = np.mgrid[0:120, 0:160]
    nd_l, nd_r = xx < 40, xx < 60
    il, ir = render(m, cam, R, Cl), render(m, cam, R, Cr)
    left = LS.Eye(m, cam, R, Cl, np.where(nd_l[..., None], 0, il).astype(np.uint8), 1.0, nd_l)
    right = LS.Eye(m, cam, R, Cr, np.where(nd_r[..., None], 0, ir).astype(np.uint8), 1.0, nd_r)
    f0, _ = LS.draw(m, left, right, 0.0)
    assert (f0[nd_l].max(axis=1) > 0).mean() > 0.95                        # the end: the padding rendered
    assert np.abs(f0[nd_l].astype(int) - il[nd_l].astype(int)).mean() < 8
    mid, sh = LS.draw(m, left, right, 0.5)
    assert (mid.max(axis=2) > 0).mean() > 0.97 and sh["padding"] == 0.0     # between: no black
    frames, rec = LS.sway(m, left, right, n=4, keep=True)
    assert rec["padding_filled_from_the_model"] is True


def test_units_in_both_npz_files(tmp_path):
    """1.1.4.dev18: maps/ and photometry/ npz carry every plane's units (range float16 again in dev20)."""
    import json
    from rover_photogrammetry.ibr import photometry as PH, raycast as RC
    H, W = 4, 6
    maps = {"depth": np.full((H, W), 5.0, np.float32), "range": np.full((H, W), 5.1234, np.float32),
            "normal": np.zeros((H, W, 3), np.float32), "label": np.ones((H, W), np.uint8), "tri": np.zeros((H, W), np.int32)}
    m = RC.load_maps(RC.save_maps(tmp_path / "a.npz", maps, image="x"))
    assert m["meta"]["units"]["range"].startswith("m") and abs(m["range"][0, 0] - 5.1234) < 3e-3
    pm = {k: np.full((H, W), 30.0, np.float32) for k in ("incidence", "emission", "phase")}
    z = np.load(PH.save_photometry(tmp_path / "b.npz", pm, image="x"))
    u = json.loads(str(z["meta"]))["units"]
    assert all(u[k].startswith("deg") for k in ("incidence", "emission", "phase"))


def test_sampled_colors_keep_a_moving_texture_free_of_beat_lines():
    """1.1.4.dev18: the eyes' colors are read by sampling, not thrown pixel by pixel: no rows of doubled or missing
    pixels sweep through a sway frame (the Mastcam-Z "wrinkle")."""
    from rover_photogrammetry.ibr import lr_sway as L
    assert L.SAMPLE_COLORS is True and L.PAIR_DEPTH is False
