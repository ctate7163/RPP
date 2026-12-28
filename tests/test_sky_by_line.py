"""One sky (rover_photogrammetry.ibr.sky with a station's skyline): the smooth sky above the line, every pixel below it as the frames saw it."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")
from rover_photogrammetry.ibr import gates, orbital_horizon as oh, single_sites as S, sky, sky_labels, skyline as K         # noqa: E402
from test_skyline import AZ, EL, H, W, hills, strip, terrain                                               # noqa: E402

PH, PW = 1024, 2048
E = 90 - (np.arange(PH) + 0.5) * 180 / PH
SKY = np.array([14000.0, 15000.0, 17000.0])                     # blue, green, red


def station(tmp_path, monkeypatch, line, name="SolX", slab=None, points=None, dem=True, **kw):
    """A station's folder: the strip of its frames, the left and the right 16-bit eye (the strip's land, a sky with a slab of a frame
    ``slab``: az from, to, top, factor), the center depth (ground below -2 deg); ``dem``: with an orbital terrain that has its hills."""
    monkeypatch.setattr(oh, "DEM_ROOTS_FALLBACK", ())
    monkeypatch.setattr(oh, "_TERRAIN", {})
    monkeypatch.delenv("RPP_SCAPES", raising=False)
    if dem:
        monkeypatch.setattr(oh, "terrain", lambda root=None: SimpleNamespace(name="made up"))
        monkeypatch.setattr(oh, "waypoint", lambda site, drive: {})
        monkeypatch.setattr(oh, "pivot_latlon", lambda wp: {"lat": 0.0, "lon": 0.0, "h": 0.0, "radius": oh.AREOID_RADIUS_M})
        monkeypatch.setattr(oh, "cast", lambda *a, **k: terrain(line))
        monkeypatch.setattr(oh, "with_far_land", lambda hz: hz)
    monkeypatch.setattr(K, "hand_points", lambda station, path=None: list(points or []))
    for c in (sky._SKY, sky._PAINT):
        c.clear()
    d = tmp_path / name
    d.mkdir(exist_ok=True)
    a, f = strip(line, slab=None if slab is None else (slab[0], slab[1], slab[2], -np.log(slab[3])), **kw)
    cv2.imwrite(str(d / f"{name}_ods_left_presky_strip_16.png"), a)
    cv2.imwrite(str(d / f"{name}_ods_left_presky_strip_frames.png"), f)
    r = np.random.default_rng(3)
    land = E[:, None] < line[None]
    eye = np.where(land[..., None], SKY * [0.49, 0.55, 0.60] * (1 + 0.1 * r.normal(0, 1, (PH, PW)))[..., None], SKY * (1 + 0.1 * np.cos(np.radians(AZ - 250)))[None, :, None])
    if slab:
        k = (AZ > slab[0]) & (AZ < slab[1])
        eye = np.where((k[None] & ~land & (E[:, None] < slab[2]))[..., None], eye * slab[3], eye)
    eye = np.clip(eye, 1, 65535).astype(np.uint16)
    for side in ("left", "right"):
        cv2.imwrite(str(d / f"{name}_ods_{side}_16.png"), eye)
    cv2.imwrite(str(d / f"{name}_ods_sky_weight.png"), np.zeros((512, 1024), np.uint8))
    rng = np.full((512, 1024), np.inf, np.float32)
    rng[int(512 * 92 / 180):] = 30.0
    np.savez(d / f"{name}_ods_centre_depth.npz", range=rng)
    (d / "ods.json").write_text(json.dumps({"ipd_m": 0.064, "azimuth_of_column_0_deg": 0.0}))
    (d / "station.json").write_text(json.dumps({"site": 1, "drive": 2}))
    (d / sky.SETTINGS_FILE).write_text(json.dumps({"sky": sky.SKY_VERSION, "paint": 1}))
    return d, eye


def test_land_as_rendered_and_one_smooth_sky(tmp_path, monkeypatch):
    line = hills()
    d, eye = station(tmp_path, monkeypatch, line, slab=(100, 135, 9.0, 0.75))
    r = sky.station_sky(d, "SolX")
    assert r["record"]["by"] == "line" and r["record"]["version"] == sky.SKY_VERSION
    out = sky.paint_eye(d, eye.copy())
    found = sky.line_at(r["line"], PW)
    assert np.median(np.abs(found - line)) < 0.1
    below = E[:, None] < found[None] - 0.2
    assert np.array_equal(out[below], eye[below])                                    # not one pixel of the land changes
    k = (AZ > 102) & (AZ < 133)
    slab = k[None] & (E[:, None] > line[None] + 0.6) & (E[:, None] < 8.5)
    left = out[slab].astype(float).mean() / out[(E[:, None] > 12) & (E[:, None] < 20) & k[None]].astype(float).mean()
    assert abs(np.log(left)) < 0.05 and eye[slab].mean() < 0.8 * out[slab].mean()    # the slab is gone


def test_a_hill_in_the_haze_stays(tmp_path, monkeypatch):
    """What the color rules took for sky: land a few percent darker than the sky, and hardly redder."""
    line = hills()
    line[(AZ > 200) & (AZ < 230)] += 1.5
    d, eye = station(tmp_path, monkeypatch, line, faint=(195, 235, 0.03, 0.05))
    k = (AZ > 200) & (AZ < 230)
    hazy = np.where(((E[:, None] < line[None]) & k[None])[..., None], (SKY * [0.925, 0.95, 0.975]).astype(np.uint16), eye).astype(np.uint16)
    for side in ("left", "right"):
        cv2.imwrite(str(d / f"SolX_ods_{side}_16.png"), hazy)
    sky.station_sky(d, "SolX")
    out = sky.paint_eye(d, hazy.copy())
    hill = (E[:, None] < line[None] - 0.4) & (E[:, None] > line[None] - 1.4) & ((AZ > 203) & (AZ < 227))[None]
    assert np.array_equal(out[hill], hazy[hill])


def test_no_light_outline_over_a_crest(tmp_path, monkeypatch):
    """A camera's sharpening leaves one row brighter than the sky over every crest."""
    line = hills()
    d, eye = station(tmp_path, monkeypatch, line)
    over = (E[:, None] > line[None]) & (E[:, None] < line[None] + 0.18)
    eye = np.where(over[..., None], np.minimum(eye * 1.15, 65535), eye).astype(np.uint16)
    for side in ("left", "right"):
        cv2.imwrite(str(d / f"SolX_ods_{side}_16.png"), eye)
    sky.station_sky(d, "SolX")
    out = sky.paint_eye(d, eye.copy()).astype(float).mean(axis=2)
    up = np.where((E[:, None] > line[None] + 1.0) & (E[:, None] < line[None] + 1.5), out, np.nan)
    ratio = np.where(over, out, np.nan) / np.nanmean(up, axis=0)[None]
    assert np.nanpercentile(ratio, 95) < 1.02 and np.nanpercentile(eye.mean(axis=2)[over] / 15300.0, 50) > 1.1


def test_no_dark_seam_where_the_frames_sky_is_darker(tmp_path, monkeypatch):
    """The frames' own sky just above the line is 15 % darker than the smooth one over 60 deg: at the line it is brought to it, not away
    from it.  With the sign turned round every other test passed (the audit of 27 Dec 2026)."""
    line = hills()
    d, eye = station(tmp_path, monkeypatch, line)
    dark = ((E[:, None] > line[None]) & (E[:, None] < line[None] + 1.2)) & ((AZ > 140) & (AZ < 200))[None]
    eye = np.where(dark[..., None], eye * 0.85, eye).astype(np.uint16)
    for side in ("left", "right"):
        cv2.imwrite(str(d / f"SolX_ods_{side}_16.png"), eye)
    r = sky.station_sky(d, "SolX")
    out = sky.paint_eye(d, eye.copy()).astype(float).mean(axis=2)
    found, k = sky.line_at(r["line"], PW), (AZ > 150) & (AZ < 190)
    at = (np.abs(E[:, None] - found[None]) < 0.5 * 180 / PH) & (E[:, None] > line[None]) & k[None]        # the pixel on the line, sky by the frames
    up = np.where((E[:, None] > line[None] + 2.0) & (E[:, None] < line[None] + 3.0), out, np.nan)
    ratio = np.where(at, out, np.nan) / np.nanmean(up, axis=0)[None]
    assert at.sum() > 50 and np.nanpercentile(ratio, 10) > 0.93


def test_not_over_the_rover(tmp_path, monkeypatch):
    line = hills()
    d, eye = station(tmp_path, monkeypatch, line)
    sky.station_sky(d, "SolX")
    v = d / "with_rover"
    v.mkdir()
    rover = np.zeros((512, 1024), bool)
    rover[200:300, 500:560] = True                                                    # a mast up to 20 deg
    np.savez(v / "SolX_rover_ods_centre_depth.npz", range=np.full((512, 1024), np.inf, np.float32), rover=rover)
    other = eye.copy()
    other[400:600, 1000:1120] = 900
    out = sky.paint_eye(v, other.copy())
    assert np.array_equal(out[410:500, 1005:1115], other[410:500, 1005:1115])
    sky._SKY.clear()


def test_the_table_the_model_and_the_page_read_is_the_same_line(tmp_path, monkeypatch):
    line = hills()
    d, _ = station(tmp_path, monkeypatch, line)
    cv2.imwrite(str(d / "SolX_ods_left.png"), np.full((512, 1024, 3), 128, np.uint8))
    assert sky.the_table_line(d, "SolX") is None                                      # not before the display step has used it
    sky.station_sky(d, "SolX")
    rec = K.read_line(d, "SolX")
    t = np.array(sky.skyline_table(d, "SolX"))
    n = len(rec["both_eyes_el_deg"])
    want = np.full(360, -90.0)                                                        # the highest of the line in each degree
    np.maximum.at(want, ((np.arange(n) + 0.5) / n * 360).astype(int), rec["both_eyes_el_deg"])
    assert np.abs(t - want).max() < 0.011


def test_a_new_hand_point_makes_the_views_again(tmp_path, monkeypatch):
    line = hills()
    d, _ = station(tmp_path, monkeypatch, line)
    run = {"out": str(d)}
    rec = {"version": S.DISPLAY_VERSION, "sky": sky.SKY_VERSION, "line": S.line_inputs(d)}
    (d / "post_display.json").write_text(json.dumps(rec))
    assert S.display_current(run)
    monkeypatch.setattr(K, "hand_points", lambda station, path=None: [{"az_deg": 10, "el_deg": 5}, {"az_deg": 14, "el_deg": 5}])
    assert not S.display_current(run)
    first = sky.station_sky(d, "SolX")
    assert "h" in K.read_line(d, "SolX")["witness"] and sky.station_sky(d, "SolX")["record"] == first["record"]


def test_a_station_without_the_strip_keeps_the_older_rules(tmp_path, monkeypatch):
    line = hills()
    d, eye = station(tmp_path, monkeypatch, line)
    for f in d.glob("*presky_strip*"):
        f.unlink()
    weight = np.clip((E[::2, None] - line[None, ::2]) / 2.5, 0, 1)
    cv2.imwrite(str(d / "SolX_ods_sky_weight.png"), (weight * 255).astype(np.uint8))
    r = sky.station_sky(d, "SolX")
    assert "by" not in r["record"] and r["line"] is None and S.line_inputs(d) is None and r["record"]["version"] == sky.SKY_VERSION


def test_without_the_orbital_terrain_the_older_rules_hold(tmp_path, monkeypatch):
    """From the picture alone the line comes down from far hills: it is kept to be looked at, and nothing is painted by it."""
    line = hills()
    d, eye = station(tmp_path, monkeypatch, line, dem=False)
    weight = np.clip((E[::2, None] - line[None, ::2]) / 2.5, 0, 1)
    cv2.imwrite(str(d / "SolX_ods_sky_weight.png"), (weight * 255).astype(np.uint8))
    r = sky.station_sky(d, "SolX")
    assert K.read_line(d, "SolX")["seat"]["why"] == "no terrain files"
    assert "by" not in r["record"] and r["line"] is None and sky.the_table_line(d, "SolX") is None
    assert S.line_inputs(d) is not None                                               # terrain files that come later make the views again


def three_eyes(ipd=0.25):
    """(the line, the range, what each eye sees): flat ground 2 m under the mast with hills 3 km off.  What is ``r`` off lies
    asin(ipd / 2 / r) to the right in the left eye, as far to the left in the right one, and at its own place seen from the pivot."""
    line = hills()
    tex = cv2.GaussianBlur(np.random.default_rng(5).normal(0, 1, (PH, PW)).astype(np.float32), (0, 0), 2.0)
    land = E[:, None] < line[None]
    left = np.where(land[..., None], SKY * [0.49, 0.55, 0.60] * np.exp(0.15 * tex / tex.std())[..., None], SKY).astype(np.uint16)
    r = np.where(E < -1.0, 2.0 / np.sin(np.radians(np.maximum(-E, 1.0))), 3000.0)
    step = np.degrees(np.arcsin(ipd / 2 / r)) / 360 * PW
    eyes = {k: np.stack([np.roll(row, -int(round(s * v)), axis=0) for row, v in zip(left, step)]) for k, s in (("left", 0), ("center", 1), ("right", 2))}
    return line, np.repeat(r[:, None], PW, 1).astype(np.float32), eyes


def test_land_an_earlier_step_painted_comes_back_in_every_eye():
    line, r, eyes = three_eyes()
    r0, r1 = sky_labels.strip_rows(PH)
    kept, far = eyes["left"][r0:r1].copy(), r[r0:r1]
    hill = (E[:, None] < line[None] - 0.3) & (E[:, None] > line[None] - 1.6)
    bad = {}
    for k, (a0, a1) in {"left": (100, 107), "center": (99, 107), "right": (100, 109)}.items():        # each eye was painted by itself
        bad[k] = np.where((hill & ((AZ > a0) & (AZ < a1))[None])[..., None], (SKY * 0.98).astype(np.uint16), eyes[k])
    painted = sky.painted_land(bad["left"], kept, line)
    assert 5.0 < painted.sum() * (360 / PW) ** 2 < 10.0
    assert not sky.painted_land(eyes["left"], kept, line).any()                       # nothing to take back in a sound eye
    for k in eyes:
        out, rec = sky.give_land_back(bad[k].copy(), painted, kept, line, far, ipd_m=0.25)
        assert rec["eye"] == k and rec["deg2"] >= 5.0
        assert np.array_equal(out, eyes[k])                                           # the hill is whole, and nothing else was touched
    clear = np.ones((512, 1024), np.float32)
    clear[:, 250:320] = 0                                                             # the rover stands before it (az 88 to 112)
    assert np.array_equal(sky.give_land_back(bad["left"].copy(), painted, kept, line, far, 0.25, clear)[0], bad["left"])


def test_a_station_takes_its_painted_land_back(tmp_path, monkeypatch):
    """From the strip through the sky's file to the picture the display step makes."""
    line, r, eyes = three_eyes(ipd=0.064)
    d, _ = station(tmp_path, monkeypatch, line)
    r0, r1 = sky_labels.strip_rows(PH)
    hill = (E[:, None] < line[None] - 0.3) & (E[:, None] > line[None] - 1.6) & ((AZ > 100) & (AZ < 107))[None]
    bad = {k: np.where(hill[..., None], (SKY * 0.98).astype(np.uint16), v) for k, v in eyes.items()}
    for side in ("left", "right"):
        cv2.imwrite(str(d / f"SolX_ods_{side}_16.png"), bad[side])
    monkeypatch.setattr(sky, "_kept_strip", lambda folder: eyes["left"][r0:r1].copy())                  # at the eyes' own scale
    monkeypatch.setattr(sky, "_strip_range", lambda folder, rows: (r[r0:r1], 0.064))
    rec = sky.station_sky(d, "SolX")["record"]
    assert 5.0 < rec["land_taken_back_deg2"] < 10.0
    for side in ("left", "right"):
        out = sky.paint_eye(d, bad[side].copy())
        assert np.array_equal(out[hill], eyes[side][hill])


def test_the_eyes_share_one_line():
    """Land 10 m off lies 0.37 deg farther left in the right eye: the line both use stands over it in both."""
    el = np.zeros(4096)
    el[1000:1040] = 5.0
    both = K.both_eyes(el, np.where(el > 0, 10.0, np.inf), 0.064)
    assert (both[996:1040] == 5.0).all() and (both[:994] == 0).all() and (both[1041:] == 0).all()
    assert np.array_equal(K.both_eyes(el, np.full(4096, 500.0), 0.064), el)


def test_a_stations_gate(tmp_path, monkeypatch):
    line = hills()
    d, eye = station(tmp_path, monkeypatch, line, dem=False)
    assert gates.station(d)["verdict"] == gates.NOT_CHECKED
    a, f = strip(line)
    rec = K.find_line(K.strip_of(a, f, W), np.full(W, -5.0), terrain(line))
    num = lambda v: [None if not np.isfinite(x) else float(x) for x in v]              # noqa: E731
    K.line_file(d, "SolX").write_text(json.dumps({"version": K.LINE_VERSION, "azimuth0_deg": 0.0, "el_deg": num(rec["el_deg"]), "seat": rec["seat"],
                                                  "terrain_el_deg": num(rec["terrain_el_deg"]), "terrain_range_m": num(rec["terrain_range_m"]),
                                                  "witness": rec["witness"]}))
    pic = (eye / 256).astype(np.uint8)
    cv2.imwrite(str(d / "SolX_ods_left.png"), pic)
    r = gates.station(d)                                          # no product here says which skyline it was made with
    assert [g["answer"] for g in r["gates"][:5]] == [gates.PASS, gates.PASS, gates.NOT_CHECKED, gates.PASS, gates.PASS] and r["verdict"] == gates.NOT_CHECKED
    assert [(g["gate"], g["answer"]) for g in r["gates"][5:]] == [("two eyes", gates.NOT_CHECKED)]                     # there is no right one here
    k = ((AZ > 60) & (AZ < 80))[None] & (E[:, None] < line[None] + 0.1) & (E[:, None] > line[None] - 2.5)
    pic[k] = np.broadcast_to(pic[300], pic.shape)[k]                                  # a hill painted over with the sky above it
    cv2.imwrite(str(d / "SolX_ods_left.png"), pic)
    r = gates.station(d)
    assert r["verdict"] == gates.FAIL and 55 < r["gates"][0]["spans"][0]["from_deg"] < 65
    assert EL.shape == (H,)


# ------------------------------------------------------------------------------------------- 1.2.1.dev9: toward the Sun
def test_the_smooth_sky_never_reaches_the_views_white():
    from rover_photogrammetry.ibr import linear16, sky
    unit = 64.0
    m = np.full((180, 360, 3), 300.0 * unit, np.float32) * np.array([1.0, 0.95, 0.93], np.float32)
    m[40:80, 100:140] *= 4.0                                     # 1200 units: far over what the view shows as white
    out, share = sky.under_white(m, unit)
    assert out.max() / unit < sky.SKY_WHITE_TOP <= linear16.PIPELINE_FADE_FROM and 0.02 < share < 0.2
    assert np.array_equal(out[:30], m[:30]) and np.allclose(out[60, 120] / out[60, 120, 0], m[60, 120] / m[60, 120, 0], atol=1e-4)
    v = linear16.tone_pipeline(out / unit)
    assert v[60, 120].min() < 250                                # its color is still there


def test_far_land_in_glare_follows_its_sky():
    from rover_photogrammetry.ibr import sky
    W = 64
    S, M = np.full((W, 3), 40000.0, np.float32), np.full((W, 3), 20000.0, np.float32)
    S[W // 2:] = 20000.0                                         # the other half has no glare
    ramp = np.linspace(2000.0, 42000.0, 50, dtype=np.float32)[:, None, None] * np.ones((1, W, 3), np.float32)
    below, far = np.full((50, W), 0.5, np.float32), np.ones((50, W), np.float32)
    y = sky.haze_under(ramp, below, S, M, far)
    a = y[:, 0, 0]
    assert a.max() <= 20000.0 + 1 and np.all(np.diff(a) >= -1e-3)                                  # never brighter than the sky, in its order
    assert np.array_equal(y[ramp[:, 0, 0] < 0.8 * 20000.0][:, 0], ramp[ramp[:, 0, 0] < 0.8 * 20000.0][:, 0])   # dark land as it was
    calm = ramp[:, 0, 0] <= 1.05 * 20000.0
    assert np.array_equal(y[calm][:, W // 2:], ramp[calm][:, W // 2:])                             # no glare: as it was ...
    assert np.allclose(y[ramp[:, 0, 0] > 1.2 * 20000.0][:, W // 2:], 20000.0)                                # ... but land 1.2 times as bright as the sky in every channel
    red = ramp * np.array([0.4, 0.7, 1.0], np.float32)                                             # sunlit red ground, blue under the sky's: as it was
    assert np.array_equal(sky.haze_under(red, below, S, M, far)[:, W // 2:], red[:, W // 2:])
    assert np.array_equal(sky.haze_under(ramp, below, S, M, 0 * far), ramp)                        # not near ground
    assert np.array_equal(sky.haze_under(ramp, -below, S, M, far), ramp)                           # not above the line
    assert np.array_equal(sky.haze_under(ramp, below + sky.HAZE_DEG, S, M, far), ramp)


def test_land_whose_red_and_green_are_clipped_is_no_violet_shred():
    """Sol0477, az 224 to 245: the frame's red and green stand still at 490 and 515 of the view's units while its blue goes on to 820; the sky
    shown there is (577, 550, 552), the frame's own just over the crest (800, 600, 620)."""
    from rover_photogrammetry.ibr import sky
    S, M = np.array([[800.0, 600.0, 620.0]], np.float32), np.array([[577.0, 550.0, 552.0]], np.float32)
    one = np.ones((1, 1), np.float32)

    def violet(v):
        v = np.log(v.reshape(3) / M[0])
        return v[0] - v[1:].min()
    clipped = np.array([[[770.0, 465.0, 495.0]]], np.float32)
    y = sky.haze_under(clipped, 0.5 * one, S, M, one)
    assert violet(clipped) > 0.4 and violet(y) < 0.14 and np.all(y <= M[None] + 0.1)
    p0 = np.minimum(0.55 * S, 0.8 * M)
    for own_color in ([0.90, 0.85, 0.83], [0.55, 0.75, 0.95]):                                     # a haze, and red ground: each channel its own way
        px = np.array([[own_color]], np.float32) * S
        assert np.allclose(sky.haze_under(px, 0.5 * one, S, M, one), np.where(px > p0, p0 + (px - p0) * (M - p0) / (S - p0), px), rtol=1e-3)


def test_the_table_is_made_before_the_checks_and_the_model(tmp_path, monkeypatch):
    """1.2.1.dev12: a finished station's model is cut along the line of its sky, and a second pass with another line passes."""
    from rover_photogrammetry.ibr import linear16, shell
    line = hills()
    d, _ = station(tmp_path, monkeypatch, line)
    (d / "SolX_station_scape_terrain.npz").write_bytes(b"")                           # the model step's own sign of a terrain
    table = d / "SolX_station_scape_skyline.json"
    old = {"made_from": ["line of-the-time-before"], "step_deg": 1.0, "skyline_deg": [9.0] * 360, "by": "the station's line", "unseen_bins": []}
    table.write_text(json.dumps(old))
    monkeypatch.setattr(linear16, "retone", lambda folder, prefix, **k: cv2.imwrite(str(d / "SolX_ods_left.png"), np.full((512, 1024, 3), 128, np.uint8)))
    seen = []
    monkeypatch.setattr(shell, "write_shell", lambda folder, prefix: seen.append(shell.skyline_of(folder, prefix + "_")))
    (d / sky.SETTINGS_FILE).unlink()
    assert S.post_display(d, True)
    rec = K.read_line(d, "SolX")
    said = {g["gate"]: g for g in json.loads((d / sky.SETTINGS_FILE).read_text())["gates"]["gates"]}
    assert said["one line"]["answer"] == gates.PASS, said["one line"]                 # not "made with an older skyline"
    table.unlink()                                                                    # a station that never had one
    S.post_model(d)
    assert len(seen) == 1 and seen[0] is not None and max(seen[0][0]) == pytest.approx(max(rec["both_eyes_el_deg"]), abs=0.011)
    assert json.loads(table.read_text())["by"] == "the station's line"


def test_a_table_that_cannot_be_made_stops_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sky, "skyline_table", lambda *a, **k: 1 / 0)
    S.line_table(tmp_path, "SolX")
    assert "ZeroDivisionError" in capsys.readouterr().out
