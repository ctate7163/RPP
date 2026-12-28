"""The gates a finished station passes before its new version goes public (rover_photogrammetry.ibr.gates), on made-up pictures."""
import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("cv2")
from rover_photogrammetry.ibr import gates as G                                                          # noqa: E402
from rover_photogrammetry.ibr.linear16 import tone_pipeline                                              # noqa: E402

AZ = G.azimuths()


def horizon():
    p = 2.0 + 1.5 * np.sin(np.radians(AZ * 3)) + np.cos(np.radians(AZ))
    return p, np.full(len(AZ), 3000.0)


def picture(p, erase=(), washed=()):
    """Sky (bright, a little blue) over land (darker, red); ``erase``: [(from, to)] deg where the hill is painted with sky;
    ``washed``: where the land is only a little darker than the sky."""
    H, W = G.STRIP_SHAPE
    el = 24.0 - (np.arange(H) + 0.5) * 30.0 / H
    rng = np.random.default_rng(0)
    im = np.empty((H, W, 3), np.float32)
    top = p.copy()
    for a, b in erase:
        k = (AZ >= a) & (AZ <= b) if a < b else (AZ >= a) | (AZ <= b)
        top[k] -= 2.5
    land = el[:, None] < top[None, :]
    sky = np.array([190.0, 185.0, 180.0]) * (1 + 0.004 * el)[:, None, None]
    im[:] = np.where(land[..., None], np.array([70.0, 90.0, 120.0]), sky)
    for a, b in washed:
        k = (AZ >= a) & (AZ <= b)
        im[:, k] = np.where(land[:, k, None], np.array([165.0, 165.0, 168.0]), sky)
    return np.clip(im * rng.normal(1, 0.01, (H, W, 1)), 0, 255)


def test_a_whole_skyline_passes_and_an_erased_hill_fails():
    p, r = horizon()
    a = G.skyline(picture(p), p, r)
    assert a["answer"] == G.PASS and a["spans"] == [] and a["looked_at_deg"] == 360.0
    b = G.skyline(picture(p, erase=[(100, 112)]), p, r)
    assert b["answer"] == G.FAIL and len(b["spans"]) == 1
    assert b["spans"][0]["from_deg"] == pytest.approx(100, abs=0.8) and b["spans"][0]["to_deg"] == pytest.approx(112, abs=0.8)
    assert "az 100 to 112" in b["why"] and "fail (sky where" in G.line(b)


def test_a_hill_missing_in_one_eye_alone_is_seen():
    """All other gates look at the left eye, so a fault in the right one alone passed (the audit of 27 Dec 2026)."""
    p, r = horizon()
    whole, hole = picture(p), picture(p, erase=[(100, 112)])
    assert G.two_eyes(whole, whole, p, r) == {"gate": "two eyes", "answer": G.PASS, "spans": []}
    assert G.two_eyes(hole, hole, p, r)["answer"] == G.PASS                                        # in both: the skyline gate's
    a = G.two_eyes(whole, hole, p, r)
    assert a["answer"] == G.FAIL and "the right eye has sky where the left one has land: az 101 to 111" in a["why"] and "look" not in a
    b = G.two_eyes(hole, whole, p, r)                                                              # the left one's faults are for the other gates
    assert b["answer"] == G.PASS and b["look"][0]["from_deg"] == pytest.approx(100, abs=1) and "look at: the left eye has sky" in b["why"]
    assert G.two_eyes(whole, hole, p, np.full(len(AZ), 60.0))["answer"] == G.NOT_CHECKED


def test_a_span_over_north_is_one_span_and_a_narrow_one_is_not_seen():
    p, r = horizon()
    b = G.skyline(picture(p, erase=[(355, 6), (200, 201)]), p, r)
    assert len(b["spans"]) == 1 and b["spans"][0]["from_deg"] > 350 and b["spans"][0]["to_deg"] < 10


def test_near_land_and_missing_terrain_are_not_checked():
    p, r = horizon()
    im = picture(p, erase=[(100, 112)])
    near = r.copy()
    near[(AZ > 90) & (AZ < 120)] = 60.0
    assert G.skyline(im, p, near)["answer"] == G.PASS                             # not the gate's business: rocks and ledges
    assert G.skyline(im, p, np.full(len(AZ), 60.0))["answer"] == G.NOT_CHECKED
    assert G.skyline(im, np.full(len(AZ), np.nan), r)["answer"] == G.NOT_CHECKED


def test_washed_land_still_counts_as_land():
    p, r = horizon()
    assert G.skyline(picture(p, washed=[(20, 60)]), p, r)["answer"] == G.PASS


def test_not_checked_is_never_a_pass():
    ok, no = {"gate": "a", "answer": G.PASS}, G.not_checked("b", "no terrain")
    assert G.verdict([ok, ok]) == G.PASS and G.verdict([ok, no]) == G.NOT_CHECKED and G.verdict([]) == G.NOT_CHECKED
    assert G.verdict([ok, no, {"gate": "c", "answer": G.FAIL}]) == G.FAIL and G.line(no) == "b: not checked (no terrain)"


def test_the_strip_of_a_panorama():
    pano = np.zeros((1800, 3600, 3), np.uint8)
    pano[660:960] = 200                                      # 24 to -6 deg
    s = G.strip(pano)
    assert s.shape == (300, 1024, 3) and s.min() == 200.0


# ------------------------------------------------------------------------------------------- the land the frames saw
H2, W2 = G.LAND_SHAPE
EL2 = 30.0 - (np.arange(H2) + 0.5) * 38.0 / H2
AZ2 = (np.arange(W2) + 0.5) * 360.0 / W2


SKY2 = np.array([14000.0, 15000.0, 16500.0])


def shown(linear):
    """As the display makes it (rover_photogrammetry.ibr.linear16.retone)."""
    return np.rint(tone_pipeline(np.asarray(linear, np.float32) / 80.0))


def scene(haze=0.0):
    """(the frames' strip, 16 bit; the picture made of it; the skyline): rough land, a hill that is only 9 % darker than the sky at az
    200 to 230 (``haze``: how much of its color it has lost)."""
    r = np.random.default_rng(2)
    line = 2.0 + 1.5 * np.sin(np.radians(AZ2 * 3))
    ground = EL2[:, None] < line[None]
    rough = np.exp(0.25 * r.normal(0, 1, (H2, W2)))[..., None]
    fr = np.where(ground[..., None], np.array([5200.0, 6900.0, 9000.0]) * rough, SKY2)
    hill = ground & (EL2[:, None] > line[None] - 1.8) & ((AZ2 > 200) & (AZ2 < 230))[None]
    fr = np.where(hill[..., None], SKY2 * (np.array([0.84, 0.91, 0.97]) + haze * np.array([0.12, 0.05, 0.0])), fr)
    fr = np.clip(fr * r.normal(1, 0.01, (H2, W2, 1)), 1, 65535).astype(np.uint16)
    return fr, shown(fr), line


def test_the_land_the_frames_saw_is_in_the_picture():
    fr, pic, line = scene()
    a = G.land(pic, fr, line, 30.0, -8.0)
    assert a["answer"] == G.PASS and a["painted_deg2"] == 0 and a["patches"] == [] and G.line(a) == "land: pass"


@pytest.mark.parametrize("az,el", [((200, 230), (-1.0, 4.0)), ((100, 106), (-3.0, -1.0)), ((357, 4), (-3.0, 0.0))])
def test_sky_painted_on_land_is_found_wherever_it_lies(az, el):
    """A hill in the haze, a patch in the middle of a slope, and one over north (it is one patch)."""
    fr, pic, line = scene()
    k = (((AZ2 > az[0]) & (AZ2 < az[1])) if az[0] < az[1] else ((AZ2 > az[0]) | (AZ2 < az[1])))[None] & (EL2[:, None] > el[0]) & (EL2[:, None] < el[1])
    pic = np.where(k[..., None], shown(SKY2), pic)
    b = G.land(pic, fr, line, 30.0, -8.0, azimuth0_deg=0.0)
    size = float((k & (EL2[:, None] < line[None] - 0.25)).sum()) * 0.01
    assert b["answer"] == G.FAIL and len(b["patches"]) == 1 and b["painted_deg2"] == pytest.approx(size, rel=0.25)
    q = b["patches"][0]
    assert abs((q["from_deg"] - az[0] + 180) % 360 - 180) < 1.5 and abs((q["to_deg"] - az[1] + 180) % 360 - 180) < 1.5
    assert "sky painted on" in b["why"]


def test_land_that_a_glare_took_most_of_the_contrast_from_is_a_place_to_look_at():
    """No failure (the rule for glare does that), but somebody should look: when that rule was changed on 25 Dec 2026, five stations went from
    "fail" to "pass" without a word, and at one of them the hill was wrong (the audit of 27 Dec 2026)."""
    from rover_photogrammetry.ibr import sky
    fr, _, line = scene()
    k = ((AZ2 > 100) & (AZ2 < 130))[None]
    below = line[None] - EL2[:, None]
    bright = np.clip(fr * np.where((k & (below < 5.0))[..., None], 2.2, 1.0), 1, 65535)
    own = np.where(k[0][:, None], 2.2 * SKY2, SKY2)
    lin = sky.haze_under(bright.astype(np.float32), below.astype(np.float32), own, np.broadcast_to(SKY2, own.shape), np.ones(below.shape, np.float32))
    a = G.land(shown(np.where((below < 0)[..., None], SKY2, lin)), bright.astype(np.uint16), line, 30.0, -8.0)
    assert a["answer"] == G.PASS and a["painted_deg2"] == 0
    assert a["look"][0]["from_deg"] == pytest.approx(100, abs=2) and a["look"][0]["to_deg"] == pytest.approx(130, abs=2) and "look at" in a["why"]
    fr, pic, line = scene()
    assert "look" not in G.land(pic, fr, line, 30.0, -8.0)


def test_a_hill_shown_lighter_is_not_painted_and_too_little_is_not_checked():
    fr, pic, line = scene()
    k = (EL2[:, None] < line[None]) & ((AZ2 > 150) & (AZ2 < 170))[None]
    lighter = np.where(k[..., None], np.minimum(pic * 1.15, 255), pic)                    # its color stays
    assert G.land(lighter, fr, line, 30.0, -8.0)["answer"] == G.PASS
    assert G.land(pic, 0 * fr, line, 30.0, -8.0)["answer"] == G.NOT_CHECKED
    fr, pic, line = scene(haze=1.0)                                                       # as the sky in the frames themselves
    assert G.land(pic, fr, line, 30.0, -8.0)["answer"] == G.PASS


def test_the_gates_rule_for_glare_is_the_sky_steps():
    """The land gate must not ask the function that it judges, so the rule stands in both files.  Changed in one, it has to change in the other."""
    from rover_photogrammetry.ibr import sky
    r = np.random.default_rng(5)
    H, W = 120, 400
    below = np.linspace(-1.0, 6.0, H)[:, None] * np.ones((1, W))
    smooth = np.array([14000.0, 15000.0, 16500.0]) * r.uniform(0.7, 1.3, (W, 1))
    own = smooth * r.uniform(0.6, 3.0, (W, 1)) * r.uniform(0.9, 1.1, (W, 3))
    land = smooth[None] * np.exp(r.uniform(-3.0, 1.2, (H, W, 1)) + r.normal(0, 0.15, (H, W, 3)))
    want = sky.haze_under(land.astype(np.float32), below.astype(np.float32), own, smooth, np.ones((H, W), np.float32))
    got = G.under_glare(land.astype(np.float32), below.astype(np.float32), own, smooth)
    assert np.allclose(got, want, rtol=2e-3) and (np.abs(want / land - 1).max(axis=2) > 0.05).mean() > 0.15       # ... and it had something to do


def test_a_marked_stretch_fails_only_for_paint_or_a_low_skyline():
    p, r = horizon()
    im = picture(p, erase=[(40, 50), (100, 112), (200, 210), (300, 310)])
    one = G.skyline(im, p, r)
    assert one["answer"] == G.FAIL and len(one["spans"]) == 4
    paint = {"gate": "land", "answer": G.PASS, "patches": [{"from_deg": 101.0, "to_deg": 104.0, "deg2": 1.0}]}
    line, unseen = p.copy(), np.zeros(len(AZ), bool)
    unseen[(AZ > 199) & (AZ < 211)] = True
    line[(AZ > 299) & (AZ < 311)] -= 2.0
    j = G.judged(one, paint, AZ, line, p, unseen)
    assert j["answer"] == G.FAIL and [s["why"] for s in j["spans"]] == ["painted over", "the skyline runs under it"]
    assert [s["why"] for s in j["look"]] == ["as bright as the sky in the frames", "no frame saw it"] and "look at az 40 to 50" in j["why"]
    small = dict(paint, patches=[{"from_deg": 101.0, "to_deg": 102.6, "deg2": 1.1}])             # Sol0484_Z34: at a frame's border, beside 14 deg of hill
    j = G.judged(one, small, AZ, line, p, unseen)
    assert [s["why"] for s in j["spans"]] == ["the skyline runs under it"] and len(j["look"]) == 3
    assert "painted over" in [s["why"] for s in G.judged(one, dict(small, answer=G.FAIL), AZ, line, p, unseen)["spans"]]     # with the land gate's own failure it counts
    clear = G.judged(G.skyline(picture(p, erase=[(40, 50)]), p, r), dict(paint, patches=[]), AZ, p, p, np.zeros(len(AZ), bool))
    assert clear["answer"] == G.PASS and clear["spans"] == [] and len(clear["look"]) == 1
    assert G.judged(one, G.not_checked("land", "no strip"), AZ, line, p, unseen) is one    # nobody to ask: the mark stands


def test_land_that_no_frame_saw_is_a_place_to_look_at_and_no_failure():
    """1.2.1, gate 3: Sol0449 has 35 deg of land that no frame looked at.  A remake cannot mend it."""
    H, W, top, bottom = 300, 3600, 24.0, -6.0
    fr = np.full((H, W, 3), 9000, np.uint16)
    line = np.full(W, 3.0)
    assert G.unseen(fr, line, top, bottom)["look"] == [] and G.unseen(fr, line, top, bottom)["answer"] == G.PASS
    fr[:, 1680:2030] = 0                                         # az 168 to 203, up into the sky: only the land counts
    r = G.unseen(fr, line, top, bottom)
    assert r["answer"] == G.PASS and len(r["look"]) == 1 and "look at" in r["why"]
    q = r["look"][0]
    assert (q["from_deg"], q["to_deg"]) == (168.0, 203.0) and q["deg2"] == pytest.approx(35 * 8.75, rel=0.02)
    fr[:] = 9000
    fr[250:, 3500:] = fr[250:, :120] = 0                         # over north: one patch, from 350 to 12
    r = G.unseen(fr, line, top, bottom, azimuth0_deg=90.0)
    assert [(q["from_deg"], q["to_deg"]) for q in r["look"]] == [(80.0, 102.0)]
    fr[:] = 9000
    fr[260:270, 100:120] = 0                                     # 2 deg2: too small to mention
    assert G.unseen(fr, line, top, bottom)["look"] == []


def test_products_of_another_skyline_fail():
    """1.2.1, gate 2: the pictures, the sky and the normal map's white come from one line."""
    n = 1440
    el = 3.0 + 2.0 * np.sin(np.radians(np.arange(n) / 4.0))
    line = {"stamp": "abc", "azimuth0_deg": 0.0, "both_eyes_el_deg": el.tolist(), "el_deg": el.tolist()}
    table = el.reshape(-1, 4).max(axis=1)                        # as sky.skyline_table makes it, 1 deg steps
    ok = {"the sky": "abc", "the normal map's white": "abc"}
    assert G.one_line(line, ok, table)["answer"] == G.PASS
    r = G.one_line(line, dict(ok, **{"the sky": "old"}), table)
    assert r["answer"] == G.FAIL and "older skyline: the sky" in r["why"]
    bad = table.copy()
    bad[100:104] += 2.0                                          # Sol0286, 0784 and 1947 before 1.2.1
    r = G.one_line(line, ok, bad)
    assert r["answer"] == G.FAIL and r["spans"][0]["width_deg"] == 4.0 and "100 to 104" in r["why"]
    bad = table.copy()
    bad[7] += 2.0                                                # one step alone is not an edge of its own
    assert G.one_line(line, ok, bad)["answer"] == G.PASS
    assert G.one_line(line, {"the sky": None})["answer"] == G.NOT_CHECKED


def test_haze_toward_the_sun_is_not_paint_and_paint_there_is_found():
    """1.2.1.dev13: a frame's glare (its sky and its land brighter) is taken off with the sky's (sky.haze_under, 1.2.1.dev9): that hill has
    lost much of its contrast and is there.  Painted over it has none."""
    from rover_photogrammetry.ibr import sky
    fr, _, line = scene()
    k = ((AZ2 > 190) & (AZ2 < 240))[None]
    glare = np.where((k & (EL2[:, None] > line[None] - 5.0))[..., None], 1.6, 1.0)
    bright = np.clip(fr * glare, 1, 65535)
    below = line[None] - EL2[:, None]
    own = np.where(k[0][:, None], 1.6 * SKY2, SKY2)
    lin = sky.haze_under(bright.astype(np.float32), below.astype(np.float32), own, np.broadcast_to(SKY2, own.shape), np.ones(below.shape, np.float32))
    lin = np.where((below < 0)[..., None], SKY2, lin)
    got = G.land(shown(lin), bright.astype(np.uint16), line, 30.0, -8.0)
    assert got["answer"] == G.PASS and got["painted_deg2"] < 1.0, got
    hill = ((AZ2 > 200) & (AZ2 < 230))[None] & (below > 0) & (below < 1.8)
    got = G.land(shown(np.where(hill[..., None], SKY2, lin)), bright.astype(np.uint16), line, 30.0, -8.0)
    assert got["answer"] == G.FAIL and got["painted_deg2"] > 20.0, got


def test_land_has_no_box_on_its_crest_and_no_flat_cut():
    """Gate 4, 27 Dec 2026: four public stations passed the other gates with a gray box on a crest (Sol0805_Z34) or a hill cut flat
    where the frames end (Sol0784, 0797, 0422)."""
    n = 4096
    az = (np.arange(n) + 0.5) * 360 / n
    p = 2.0 + 1.5 * np.sin(np.radians(az))
    num = lambda v: v[::4].tolist()                                                                 # noqa: E731

    def line(el=p, witness=None, rng=3000.0, **kw):
        return dict({"el_deg": np.asarray(el).tolist(), "witness": "".join(np.full(n, "w") if witness is None else witness), "azimuth0_deg": 0.0,
                     "terrain_el_deg": num(p), "terrain_range_m": num(np.full(n, rng))}, **kw)
    assert G.outline(line())["answer"] == G.PASS and G.line(G.outline(line())) == "outline: pass"
    k = (az > 62.3) & (az < 63.4)
    box = np.where(k, p + 1.9, p)
    r = G.outline(line(box))
    assert r["answer"] == G.FAIL and len(r["spans"]) == 1 and r["spans"][0]["deg"] == 1.9 and "az 62 to 63: a box on the crest" in r["why"]
    assert G.outline(line(box, rng=60.0))["answer"] == G.PASS                                       # a rock close by
    assert G.outline(line(box, np.where(k, "m", "w")))["answer"] == G.PASS                         # one that was measured
    k = (az > 299) & (az < 310)
    flat, u = np.where(k, p - 1.0, p), np.where(k, "u", "w")
    r = G.outline(line(flat, u))
    assert r["answer"] == G.FAIL and "az 299 to 310: the hill goes on where no frame looked (1 deg)" in r["why"]
    assert G.outline(line(np.where(k, p - 0.2, p), u))["answer"] == G.PASS                         # within the terrain's own error
    assert G.outline(line(flat))["answer"] == G.PASS                                                # the frames did look: the terrain is too high there
    narrow = (az > 299) & (az < 300)
    assert G.outline(line(np.where(narrow, p - 1.0, p), np.where(narrow, "u", "w")))["answer"] == G.PASS
    turned = G.outline(line(flat, u, azimuth0_deg=90.0))
    assert "az 29 to 40" in turned["why"]
    assert G.outline(line(terrain_el_deg=[None] * 1024))["answer"] == G.NOT_CHECKED
    assert G.outline({k: v for k, v in line().items() if k != "witness"})["answer"] == G.NOT_CHECKED
