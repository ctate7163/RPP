"""A hill that a station's frames cut off, lent by the other station of the same place (rover_photogrammetry.ibr.same_place): a made-up pair of stations."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")
from rover_photogrammetry.ibr import gates, orbital_horizon as oh, same_place as P, sky, skyline as K                       # noqa: E402
from rover_photogrammetry.ibr.sky_labels import strip_rows                                                                  # noqa: E402

NAV, ZCAM = 4096, 8192                                           # columns of the two stations' panoramas
GAP, UNDER = (100.0, 112.0), 1.2                                 # the Navcam frames end this far (deg) under the crest there


def crest(az):
    a = np.radians(az)
    return 2.5 + 1.6 * np.sin(a + 0.3) + 0.8 * np.sin(2 * a + 2.0) + 0.5 * np.sin(5 * a) + 0.25 * np.sin(13 * a + 1.0)


def rocks(az, el, seed=0):
    """What the ground looks like (log brightness), the same at any size of picture."""
    r, out = np.random.default_rng(seed), 0.0
    for _ in range(24):
        k, f = int(r.integers(200, 900)), r.uniform(0.4, 2.0) * r.choice([-1, 1])
        out = out + np.cos(np.radians(k * az)[None] + 2 * np.pi * f * el[:, None] + r.uniform(0, 6.3))
    return 0.04 * out


def seen(width, light=(1.0, 1.0, 1.0), sky=1.0, seed=0):
    """(strip, frames, el, az) of a station that sees everything; ``light``: its land's brightness (blue, green, red), ``sky``: its sky's."""
    r0, r1 = strip_rows(width // 2)
    el, az = 90.0 - (np.arange(r0, r1) + 0.5) * 360.0 / width, (np.arange(width) + 0.5) * 360.0 / width
    land = el[:, None] < crest(az)[None]
    lum = 9.6 + np.where(land, rocks(az, el, seed) - 0.35, 0.002 * el[:, None]) + 0.02 * np.cos(np.radians(az))[None]
    bgr = np.stack([lum + np.where(land, np.log(c) + b * 0.18, np.log(sky)) for c, b in zip(light, (-1.0, 0.0, 1.0))], axis=2)
    bgr = np.exp(bgr) * np.random.default_rng(5).normal(1, 0.003, bgr.shape[:2])[..., None]
    return np.clip(bgr, 1, 65535).astype(np.uint16), (1 + (az // 40).astype(int))[None].repeat(len(el), 0).astype(np.uint16), el, az


def station(folder, a, f, pivot=(1.0, 2.0, 3.0)):
    folder.mkdir()
    n = folder.name
    cv2.imwrite(str(folder / f"{n}_ods_left_presky_strip_16.png"), a)
    cv2.imwrite(str(folder / f"{n}_ods_left_presky_strip_frames.png"), f)
    rng = np.full((512, 1024), np.inf, np.float32)
    rng[int(512 * 92 / 180):] = 30.0
    np.savez(folder / f"{n}_ods_centre_depth.npz", range=rng)
    (folder / "ods.json").write_text(json.dumps({"ipd_m": 0.064, "azimuth_of_column_0_deg": 0.0}))
    (folder / "station.json").write_text(json.dumps({"site": 1, "drive": 2, "pivot_block_m": pivot, "east_block": [1, 0, 0],
                                                     "north_block": [0, 1, 0], "up_block": [0, 0, 1]}))
    return folder


@pytest.fixture
def navcam(tmp_path, monkeypatch):
    """(its folder, its strip as if nothing had been cut off, where it was): alone in its folder, on a terrain that has the hills."""
    q = np.arange(0, 360, 0.25)
    monkeypatch.setattr(oh, "terrain", lambda root=None: SimpleNamespace(name="made up"))
    monkeypatch.setattr(oh, "waypoint", lambda site, drive: {})
    monkeypatch.setattr(oh, "pivot_latlon", lambda wp: {"lat": 0.0, "lon": 0.0, "h": 0.0, "radius": oh.AREOID_RADIUS_M})
    monkeypatch.setattr(oh, "cast", lambda *a, **k: {"az_deg": q, "el_deg": crest(q), "range_m": 0 * q + 3000.0, "known_m": 0 * q + 60000.0})
    monkeypatch.setattr(oh, "with_far_land", lambda hz: hz)
    for c in (sky._SKY, sky._PAINT):
        c.clear()
    whole, f, el, az = seen(NAV)
    gone = ((az > GAP[0]) & (az < GAP[1]))[None] & (el[:, None] > crest(az)[None] - UNDER)
    a, f = np.where(gone[..., None], 0, whole).astype(np.uint16), np.where(gone, 0, f).astype(np.uint16)
    return station(tmp_path / "SolA", a, f), whole, gone


def the_other(navcam, name="SolB_Z34", seed=0, **kw):
    """The Mastcam-Z station of the same place: twice the detail, another light."""
    a, f, _, _ = seen(ZCAM, light=(0.62, 0.7, 0.8), sky=1.25, seed=seed)
    return station(navcam[0].parent / name, a, f, **kw)


def test_the_other_stations_land_makes_the_hill_whole(navcam):
    d, whole, gone = navcam
    b = the_other(navcam)
    before = {f.name: f.read_bytes() for f in sorted(d.iterdir()) + sorted(b.iterdir())}
    r = K.station_line(d, "SolA")
    az = (np.arange(4096) + 0.5) * 360 / 4096
    cut = (az > GAP[0] + 0.2) & (az < GAP[1] - 0.2)
    off = np.abs(np.array(r["el_deg"]) - crest(az))
    assert {q for q, k in zip(r["witness"], cut) if k} == {"s"} and "u" not in r["witness"] and r["unseen"] == []
    assert np.median(off[cut]) < 0.03 and off[cut].max() < 0.12 and np.percentile(off[~cut], 95) < 0.12
    q = r["lent"][0]
    assert q["from"] == "SolB_Z34" and q["alike"] > 0.8 and max(map(abs, q["shift_deg"])) < 0.02 and q["deg2"] == pytest.approx(12 * UNDER, rel=0.05)
    # the picture: what this station's own frames would have seen there, brightness and color
    strip = P._read(P._names(d))[0]
    lent = P.with_lent(strip, P.lent(d))
    el = 90.0 - (strip_rows(NAV // 2)[0] + np.arange(len(strip)) + 0.5) * 360.0 / NAV
    crop = gone & (el[:, None] < crest((np.arange(NAV) + 0.5) * 360 / NAV)[None] - 0.1)
    rel = np.log(cv2.blur(lent.astype(np.float32), (5, 5))[crop] / cv2.blur(whole.astype(np.float32), (5, 5))[crop])
    assert np.abs(np.median(rel, axis=0)).max() < 0.02 and np.percentile(np.abs(rel), 90) < 0.08
    assert np.array_equal(lent[:, 2000:], strip[:, 2000:])                                        # nothing else of the strip changes
    assert gates.outline(r)["answer"] == gates.PASS
    # the files of neither station are touched, and the line stays until one of them changes
    assert all((q / n).read_bytes() == v for n, v in before.items() for q in (d, b) if (q / n).exists() and n.startswith(q.name))
    t = K.line_file(d, "SolA").stat().st_mtime_ns
    assert K.station_line(d, "SolA") == r and K.line_file(d, "SolA").stat().st_mtime_ns == t and not K.line_file(b, "SolB_Z34").exists()
    assert any(s.startswith("same place SolB_Z34:") for s in r["made_from"])
    f = b / "SolB_Z34_ods_left_presky_strip_16.png"
    f.write_bytes(f.read_bytes() + b"0")                                                          # it was made again
    assert K.inputs(d, "SolA") != r["made_from"]


@pytest.mark.parametrize("who", ["nobody", "another block", "another picture"])
def test_without_the_same_land_the_line_stays_at_the_end_of_the_picture_and_the_station_fails(navcam, who):
    d = navcam[0]
    if who != "nobody":
        the_other(navcam, **({"pivot": (2.0, 2.0, 3.0)} if who == "another block" else {"seed": 9}))
    r = K.station_line(d, "SolA")
    az = (np.arange(4096) + 0.5) * 360 / 4096
    cut = (az > GAP[0] + 0.2) & (az < GAP[1] - 0.2)
    assert {q for q, k in zip(r["witness"], cut) if k} == {"u"} and np.abs(np.array(r["el_deg"]) - crest(az) + UNDER)[cut].max() < 0.1
    assert not P.lent_file(d, "SolA").exists() and P.lent(d) == []
    assert [q.get("why") for q in r["lent"]] == (["the two pictures do not agree on the land both saw"] if who == "another picture" else [])
    g = gates.outline(r)
    assert g["answer"] == gates.FAIL and "the hill goes on where no frame looked" in g["why"] and "az 100 to 112" in g["why"]


def test_lent_land_is_in_both_eyes_under_the_smooth_sky(navcam):
    d, whole, gone = navcam
    the_other(navcam)
    r0, r1 = strip_rows(NAV // 2)
    cut = P._read(P._names(d))[0]
    eye = np.empty((NAV // 2, NAV, 3), np.uint16)
    eye[:r0], eye[r1:] = cut[0].max(axis=0), cut[-1]
    eye[r0:r1] = np.where(gone[..., None], np.uint16([15000, 15000, 15000]), cut)                 # as rendered: a sky where no frame looked
    for side in ("left", "right"):
        cv2.imwrite(str(d / f"SolA_ods_{side}_16.png"), eye)
    cv2.imwrite(str(d / "SolA_ods_sky_weight.png"), np.zeros((512, 1024), np.uint8))
    (d / sky.SETTINGS_FILE).write_text(json.dumps({"sky": sky.SKY_VERSION, "paint": 1}))
    r = sky.station_sky(d, "SolA")["record"]
    assert r["by"] == "line" and r["line"]["lent"][0]["from"] == "SolB_Z34" and r["land_taken_back_deg2"] > 10
    lent = sky._kept_strip(d)
    el = 90.0 - (np.arange(r0, r1) + 0.5) * 360.0 / NAV
    line = crest((np.arange(NAV) + 0.5) * 360 / NAV)
    land, over = gone & (el[:, None] < line[None] - 0.12), gone & (el[:, None] > line[None] + 0.12)
    for side in ("left", "right"):                               # (the land is 3 km off: the eyes see it at the same place)
        out = sky.paint_eye(d, eye.copy())[r0:r1]
        assert np.array_equal(out[land], lent[land])
        s = out[over].astype(float)                              # one even sky down to the crest: no rest of the frames' end
        assert np.log(s.max(axis=0) / s.min(axis=0)).max() < 0.15


def test_the_credit_names_the_mastcamz_when_its_land_is_in_the_views(navcam, monkeypatch):
    """Christian, 13 Nov 2026: NASA/JPL-Caltech/MSSS for a Navcam station, with /ASU when Mastcam-Z frames are in."""
    from rover_photogrammetry.ibr import nadir, web
    d, b = navcam[0], the_other(navcam)

    def disc(folder, credit):
        lines = [nadir.TITLE, "Sol 784 - Belva Crater", f"Image credit: {credit}", nadir.AUTHOR]
        rec = json.loads((folder / "ods.json").read_text())
        rec["nadir_mark"] = {"lines": lines, "texture": f"{folder.name}_nadir_mark.png", "radius_deg": 10.0, "radius_m": 0.4, "depth_below_pivot_m": 2.0}
        (folder / "ods.json").write_text(json.dumps(rec))
        (folder / f"{folder.name}_nadir_mark.png").write_bytes(b"as it was")
    disc(d, nadir.CREDIT_NAVCAM)
    disc(b, nadir.CREDIT_ZCAM)
    drawn = []
    monkeypatch.setattr(nadir, "write_texture", lambda mark, path, size=0: (drawn.append(mark["lines"]), path.write_bytes(b"new")))
    out = navcam[0].parent / "web"
    (out / "panos").mkdir(parents=True)
    assert web.lent_credit(d) is None and web.ground_mark(d, out)["file"] == "panos/SolA_nadir_mark.png"         # nothing lent yet
    K.station_line(d, "SolA")
    assert P.lenders(d) == ["SolB_Z34"] and P.lenders(b) == [] and web.lent_credit(d / "with_rover") == nadir.CREDIT_ZCAM
    gm = web.ground_mark(d, out)
    assert gm["file"] == "panos/SolA_nadir_mark_asu.png" and (out / gm["file"]).read_bytes() == b"new"
    assert drawn == [[nadir.TITLE, "Sol 784 - Belva Crater", "Image credit: NASA/JPL-Caltech/MSSS/ASU", nadir.AUTHOR]]
    assert web.ground_mark(d, out, name="Belva")["file"] == "panos/SolA_nadir_mark_belva_asu.png"
    assert web.ground_mark(b, out)["file"] == "panos/SolB_Z34_nadir_mark.png"                       # it has that credit already


def test_which_stations_stand_in_the_same_place(tmp_path):
    a = np.zeros((8, 16, 3), np.uint16)
    f = np.ones((8, 16), np.uint16)
    d = station(tmp_path / "Sol0784", a, f)
    assert P.others(d) == [] and P.stamps(d) == ["same place: no other station"]
    station(tmp_path / "Sol0789_Z34", a, f)
    station(tmp_path / "Sol0790", a, f, pivot=(1.0, 2.0, 3.02))                                   # another block, 2 cm off
    q = station(tmp_path / "Sol0791", a, f)
    rec = json.loads((q / "station.json").read_text())
    (q / "station.json").write_text(json.dumps(dict(rec, drive=3)))                               # the next stop
    station(tmp_path / "Sol0792", a, f).joinpath("Sol0792_ods_left_presky_strip_frames.png").unlink()
    assert [n for _, n in P.others(d)] == ["Sol0789_Z34"]


def test_a_gap_over_north_is_one_gap():
    m = np.zeros(4096, bool)
    m[4090:] = m[:6] = m[200:210] = m[215:220] = True
    runs = P._runs(m, 10)
    assert sorted(map(len, runs)) == [12, 20] and next(r for r in runs if len(r) == 12)[0] == 4090
    assert P._runs(np.zeros(8, bool), 1) == [] and len(P._runs(np.ones(8, bool), 1)[0]) == 8


def test_two_pictures_are_laid_over_each_other():
    r = np.random.default_rng(3)
    a = cv2.GaussianBlur(r.normal(0, 1, (200, 400)).astype(np.float32), (0, 0), 2.0)
    b = np.roll(a, (2, -3), axis=(0, 1))                         # what stands at (y, x) of a stands at (y + 2, x - 3) of b
    m = np.ones(a.shape, bool)
    alike, dx, dy = P.laid_over(a, b, m, m, 22.0)
    assert alike > 0.95 and dx * 22 == pytest.approx(-3, abs=0.2) and dy * 22 == pytest.approx(2, abs=0.2)
    assert P.laid_over(a, cv2.GaussianBlur(r.normal(0, 1, a.shape).astype(np.float32), (0, 0), 2.0), m, m, 22.0)[0] < P.ALIKE


def test_the_light_is_carried_on_into_the_gap():
    v = np.linspace(0.0, 1.0, 60)[None, :, None] * np.ones((40, 1, 3))
    known = np.ones((40, 60), bool)
    known[:25, 20:40] = False                                    # open at the top, as over a hill
    out = P.carried_on(np.where(known[..., None], v, 7.0).astype(np.float32), known)
    assert np.abs(out - v)[25:].max() < 1e-6 and np.abs(out - v)[~known].max() < 0.08
