"""1.0.7: the mesh that hangs in the sky (rpp.ibr.sky), the shell's picture behind the near terrain, the dcs view."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")


def _scene():
    H, W = 360, 720
    rng = np.full((H, W), np.inf, np.float32)
    eye = np.empty((H, W, 3), np.uint16)
    eye[:] = (20000, 20500, 21000)                      # the sky
    rng[190:] = 10.0                                    # the ground, from 5 deg under the horizon down
    eye[190:] = (6000, 9000, 14000)
    rng[150:190, 100:200] = 9.0                         # a rock ridge that reaches 15 deg up
    eye[150:190, 100:200] = (5000, 8000, 12000)
    rng[120:150, 120:180] = 8.0                         # a skin from the ridge into the sky, painted with sky
    rng[116:120, 130:140] = 8.0                         # and a rock-colored sliver at its end
    eye[116:120, 130:140] = (5000, 8000, 12000)
    return rng, eye


def test_painted_and_hanging_found():
    from rpp.ibr import sky
    rng, eye = _scene()
    r = sky.find(rng, eye)
    assert r["painted"][121:149, 121:179].all()         # the skin, to its middle
    assert not r["painted"][150:, :].any()              # neither the ridge nor the ground
    assert r["hanging"][116:120, 130:140].all()         # the sliver, once the skin is gone
    assert not r["hanging"][150:].any()


def test_drop_faces_takes_the_skin_only():
    from rpp.ibr import sky
    rng, eye = _scene()
    r = sky.find(rng, eye)
    H, W = rng.shape

    def tri(row, col, t):                               # a small triangle about a pixel's direction at range t
        el, az = np.radians(90 - (row + 0.5) / H * 180), np.radians((col + 0.5) / W * 360)
        c = np.array([np.cos(el) * np.sin(az), np.sin(el), -np.cos(el) * np.cos(az)]) * t
        return [c + (0, 0.01, 0), c + (0.01, 0, 0), c + (0, 0, 0.01)]
    V = np.array(tri(135, 150, 8.0) + tri(170, 150, 9.0) + tri(135, 150, 30.0), np.float32)
    F = np.arange(9).reshape(3, 3)
    keep = sky.drop_faces(V, F, rng, r["painted"] | r["hanging"])
    assert keep.tolist() == [False, True, True]         # the skin; the ridge; a surface behind the skin stays


def test_behind_the_near_paints_the_far_side():
    from rpp.ibr import shell
    rng, eye16 = _scene()
    eye = (eye16 // 256).astype(np.uint8)
    near = shell.near_mask(rng, eye.shape[:2], 17.0)
    out = shell.behind_the_near(eye, near)
    assert (out[100] == eye[100]).all()                 # the sky as it was
    assert np.abs(out[160, 150].astype(int) - eye[100, 150].astype(int)).max() <= 2   # the ridge's place: sky
    assert (eye[160, 150] != out[160, 150]).any()


def test_dcs_view_takes_the_color_noise_down():
    from rpp.ibr.color_products import dcs_view
    g = np.random.default_rng(1)
    base = np.clip(0.4 + 0.1 * g.standard_normal((64, 96, 1)).astype(np.float32).repeat(3, axis=2), 0, 1)
    base = cv2.GaussianBlur(base, (0, 0), 4)
    noisy = base + 0.004 * g.standard_normal(base.shape).astype(np.float32)
    mu = np.full(3, 0.4, np.float32)
    e = np.array([1, 1, 1], np.float32) / np.sqrt(3)
    T = (2.0 * np.outer(e, e) + 20.0 * (np.eye(3) - np.outer(e, e))).astype(np.float32)   # brightness x 2, color x 20
    d = dcs_view(noisy, mu, T)
    plain = np.clip((noisy - mu) @ T.T + 0.5, 0, 1)
    chroma = lambda a: float((a - a.mean(axis=2, keepdims=True)).std())                   # noqa: E731
    assert d.shape == noisy.shape and 0 <= d.min() and d.max() <= 1
    assert chroma(d) < 0.6 * chroma(plain)


def test_off_terrain_takes_the_wall_and_keeps_the_ground():
    from rpp.ibr import sky
    H, W = 360, 720
    el = np.radians(90 - (np.arange(H) + 0.5) / H * 180)[:, None] * np.ones((1, W))
    ground = np.where(el < -0.02, 2.0 / np.maximum(np.sin(-el), 1e-6), np.inf).astype(np.float32)   # the ground 2 m under the pivot
    td = np.where(ground * np.cos(el) < 20.0, ground, np.inf).astype(np.float32)                     # the terrain part: within 20 m
    rng = ground.copy()
    rng[170:230, 300:330] = 5.0                              # a wall 5 m off, from 5 deg over the horizon to 25 deg under it
    out, m, rec = sky.off_terrain(rng, td)
    assert m[175:212, 305:325].all() and rec["pieces"] == 1   # to where the wall is 25 % in front of the ground
    assert not m[:, :280].any() and not m[240:].any()        # the ground itself is not taken
    assert np.allclose(out[205, 310], ground[205, 310], rtol=0.05)       # the depth of the terrain part where it has one
    assert not np.isfinite(out[172, 310]) or out[172, 310] > 20.0        # over the horizon: what is around it (sky)
    assert np.array_equal(out[:, :280], rng[:, :280])


def test_clean_sky_takes_a_free_patch_and_keeps_a_distant_hill(tmp_path):
    """Christian, 24 Nov 2026: "cleaning the sky without removing distant hill, Mt, and valleys"."""
    import json
    from rpp.ibr import sky
    H, W = 512, 1024
    glow = 1.0 + 0.3 * np.cos(np.radians((np.arange(W) + 0.5) / W * 360.0 - 30.0))     # brighter toward the Sun, azimuth 30
    clean = (np.array([20000, 20500, 21000])[None, None, :] * glow[None, :, None] * np.ones((H, 1, 1))).astype(np.uint16)
    eye = clean.copy()
    eye[256:] = (6000, 9000, 14000)                          # the ground from the horizon down
    eye[226:256, 300:420] = (12000, 13500, 16000)            # a distant hill, 10 deg high, hazy
    eye[120:150, 700:800] = (eye[120:150, 700:800] * 0.85).astype(np.uint16)     # a dark patch free in the sky (a frame's edge)
    weight = np.zeros((H, W), np.uint8)
    weight[:210] = 255                                       # the render's weight: 1 well above the skyline ...
    weight[210:250] = np.linspace(255, 0, 40).astype(np.uint8)[:, None]      # ... fading to 0 at it
    weight[200:256, 290:430] = np.minimum(weight[200:256, 290:430], 120)     # (lower about the hill, as the render makes it)
    rng = np.full((H, W), np.inf, np.float32)
    rng[256:] = 10.0
    cv2.imwrite(str(tmp_path / "S_ods_left_16.png"), eye)
    cv2.imwrite(str(tmp_path / "S_ods_sky_weight.png"), weight)
    np.savez(tmp_path / "S_ods_centre_depth.npz", range=rng)
    (tmp_path / sky.SETTINGS_FILE).write_text(json.dumps({"sky": 1}))
    r = sky.station_sky(tmp_path, "S")
    assert r["record"]["kept_deg2"] > 0
    out = sky.clean_sky(tmp_path, eye.copy())
    assert np.array_equal(out[256:], eye[256:])              # the ground: as rendered
    assert np.array_equal(out[226:256, 300:420], eye[226:256, 300:420])      # the hill: as rendered, to its last pixel
    assert r["record"]["axis_azimuth_deg"] in (29, 30, 31)
    patch = out[125:145, 710:790].astype(float) / clean[125:145, 710:790]
    assert np.abs(patch - 1.0).max() < 0.03                  # the free patch: sky again (it was 15 % dark)


def test_the_pole_takes_the_imaged_sky_not_the_renders_flat_fill():
    """1.0.8 (Christian, 26 Nov 2026: "Sometimes the top pole has a dark color"): the clean sky's model is made from
    the sky the frames saw; the render's flat fill above them (dark under a bright sky) and a dark blot are left out."""
    import numpy as np
    from rpp.ibr import sky
    H, W = 720, 1440
    eye = np.full((H, W, 3), 8000, np.uint16)                    # the fill: dark, up to the zenith
    r0, r1 = int((90 - 40) / 180 * H), int((90 - 3) / 180 * H)
    eye[r0:r1] = 40000                                           # the sky the frames saw
    eye[r0:r0 + 40, 300:420] = 2000                              # a dark blot at its top
    eye[r1:] = 12000                                             # the ground
    weight = np.zeros((H, W), np.uint8)
    weight[:r1] = 255
    imaged = np.ones((H, W), bool)
    imaged[:r0] = False
    old, _ = sky.sky_model_sym(eye, weight)
    new, rec = sky.sky_model_sym(eye, weight, imaged)
    assert old[2].mean() < 12000 and new[2].mean() > 36000      # the zenith: the fill before, the imaged sky now
    assert new[45:50].min() > 30000 and rec["fill_deg2"] > 10000 and rec["dark_cells_out"] > 0
