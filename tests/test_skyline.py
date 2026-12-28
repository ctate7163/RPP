"""One skyline for a station (rover_photogrammetry.ibr.skyline), on made-up strips: hills, a slab of a frame's own sky, seams, places no frame saw."""
import json

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("scipy")
from rover_photogrammetry.ibr import orbital_horizon as oh, skyline as K                             # noqa: E402

H, W = 865, 2048
EL = 30.0 - (np.arange(H) + 0.5) * 38.0 / H
AZ = (np.arange(W) + 0.5) * 360.0 / W


def hills(seed=0):
    r = np.random.default_rng(seed)
    e = np.full(W, 1.5)
    for k in range(1, 9):
        e += 1.6 / k * np.sin(np.radians(k * AZ) + r.uniform(0, 6.3))
    return e


def strip(line, contrast=0.25, slab=None, faint=None, gap=None, seed=1, redder=0.12):
    """A 16-bit strip and its frames: sky over land, each 40 deg of azimuth its own frame with its own brightness.  The land is darker
    than the sky over it (``contrast``, in log brightness) and redder (``redder``, in log blue / red).  ``slab``: (az from, to, top deg,
    step) - a frame whose sky is darker by ``step`` ends in a sharp edge over the hills; ``faint``: (from, to, contrast, redder);
    ``gap``: (from, to) where no frame looked above -1 deg."""
    r = np.random.default_rng(seed)
    land = EL[:, None] < line[None]
    c, q = np.full(W, contrast), np.full(W, redder)
    if faint:
        k = (AZ >= faint[0]) & (AZ <= faint[1])
        c[k], q[k] = faint[2:]
    lum = np.full((H, W), 10.0) - 0.004 * EL[:, None] - land * c[None] - land * 0.02 * np.abs(r.normal(0, 1, (H, W)))
    blue = -0.18 - 0.002 * EL[:, None] - land * q[None]          # log blue / red: the sky's own gradient, and the land's step
    frame = 1 + (AZ // 40).astype(int)[None].repeat(H, 0)
    lum += 0.03 * np.cos(frame * 2.1)                          # frames differ a little
    if slab:
        k = (AZ >= slab[0]) & (AZ <= slab[1])
        m = k[None] & (EL[:, None] < slab[2])
        lum = lum - m * slab[3]
        frame = np.where(m, 40, frame)
    if gap:
        m = ((AZ >= gap[0]) & (AZ <= gap[1]))[None] & (EL[:, None] > -1.0)
        frame = np.where(m, 0, frame)
        lum = np.where(m, 0.0, lum)
    bgr = np.stack([np.where(frame > 0, np.exp(lum + b * blue + r.normal(0, 0.004, (H, W))), 0) for b in (0.5, 0.0, -0.5)], axis=2)
    return np.clip(bgr, 0, 65535).astype(np.uint16), frame.astype(np.uint16)


def terrain(line, known=20000.0, rng=5000.0):
    """The horizon as orbital_horizon.cast gives it, every 0.25 deg."""
    a = np.arange(0, 360, 0.25)
    v = lambda x: np.broadcast_to(np.asarray(x, float), (W,))                      # noqa: E731
    return {"az_deg": a, "el_deg": np.interp(a, AZ, line, period=360), "range_m": np.interp(a, AZ, v(rng), period=360), "known_m": np.interp(a, AZ, v(known), period=360)}


def run(a, f, hz=None, top=-5.0, hand=()):
    return K.find_line(K.strip_of(a, f, W), np.broadcast_to(np.asarray(top, float), (W,)), hz, hand)


def off(r, line, k=slice(None)):
    return np.abs(r["el_deg"] - line)[k]


def test_the_picture_alone_gives_the_hills():
    line = hills()
    r = run(*strip(line), top=line - 4.0)
    assert np.median(off(r, line)) < 0.05 and np.percentile(off(r, line), 98) < 0.25
    assert set(r["witness"]) <= {"p", "m"} and not r["seat"]["ok"] and r["look"] == []


def test_a_slab_of_a_frames_own_sky_is_no_land():
    """Its edge is a seam between two frames, so it is no skyline, however sharp it is."""
    line = hills()
    r = run(*strip(line, slab=(100, 135, 9.0, 0.3)))
    k = (AZ > 101) & (AZ < 134)
    assert np.percentile(off(r, line, k), 95) < 0.3


def test_a_faint_far_hill_stays_land():
    """A hill in the haze is hardly darker than the sky, but redder."""
    line = hills()
    line[(AZ > 200) & (AZ < 230)] += 1.5
    r = run(*strip(line, faint=(195, 235, 0.02, 0.05)), top=line - 3.0)                  # (alone, the line keeps to what the mesh has)
    k = (AZ > 203) & (AZ < 227)
    assert np.percentile(off(r, line, k), 90) < 0.3


def test_a_dark_piece_of_sky_inside_one_frame_is_no_land():
    """It has the sky's color; only its brightness steps."""
    line = hills()
    a, f = strip(line)
    k = (AZ > 60) & (AZ < 75)
    dark = (EL[:, None] < line[None] + 3.0) & (EL[:, None] > line[None]) & k[None]
    a = np.where(dark[..., None], a * 0.8, a).astype(np.uint16)
    m = (AZ > 62) & (AZ < 73)
    for hz in (None, terrain(line)):
        assert np.percentile(off(run(a, f, hz, top=line - 0.5), line, m), 95) < 0.3


def test_the_terrain_is_seated():
    line = hills()
    tilted = line + 0.15 * np.cos(np.radians(AZ - 40))
    r = run(*strip(tilted), hz=terrain(np.roll(line, 3)))        # the terrain turned by half a degree
    assert r["seat"]["ok"] and abs(r["seat"]["fit"]["heading_deg"] + 0.5) < 0.15
    assert np.median(off(r, tilted)) < 0.05


def test_where_no_frame_looked_the_line_is_the_top_of_the_picture_and_says_so():
    line = hills()
    r = run(*strip(line, gap=(300, 312)), hz=terrain(line))
    k = (AZ > 301) & (AZ < 311)
    hidden = k & (line > -0.8)
    assert hidden.any() and set(np.array(list(r["witness"]))[hidden]) == {"u"} and np.abs(r["el_deg"][hidden] + 1.0).max() < 0.15
    assert len(r["unseen"]) >= 1 and np.percentile(off(r, line, ~((AZ > 299) & (AZ < 313))), 95) < 0.25


def test_an_edge_is_found_beside_and_above_a_seam():
    """The windows over which an edge is measured end at a seam: what lies in another frame is not compared, and a seam just under the
    crest takes nothing from the crest's own edge."""
    line = np.full(W, 2.0)
    a, f = strip(line)
    k = (AZ > 100) & (AZ < 140)
    f = np.where((EL[:, None] < 1.8) & k[None], 50, f).astype(np.uint16)              # another frame from 0.2 deg under the crest ...
    a = np.where(((EL[:, None] < 1.8) & k[None])[..., None], a * 0.9, a).astype(np.uint16)       # ... with its own brightness
    r = run(a, f, top=0.0)
    assert np.percentile(off(r, line), 98) < 0.15


def test_strips_of_the_sky_do_not_make_an_edge_where_a_frame_ends():
    lum = np.full((H, W), 10.0) - 0.02 * EL[:, None]             # a sky that darkens upward, two frames blended along a sloping border
    f = np.where(EL[:, None] > 12 + 6 * np.sin(np.radians(AZ))[None], 2, 1).astype(np.int32)
    edge, share = K.contrast(lum, f, 8)
    assert np.abs(edge[f == np.roll(f, 1, 0)]).max() < 0.02 * 8 * 38 / H * 1.5 and share.min() >= 0 and share.max() <= 1


def test_land_behind_the_end_of_the_terrain_file_is_kept():
    line = hills()
    seen = line.copy()
    seen[(AZ > 95) & (AZ < 130)] += 1.6
    known = np.where((AZ > 90) & (AZ < 135), 7000.0, 20000.0)
    r = run(*strip(seen, faint=(90, 135, 0.03, 0.06)), hz=terrain(line, known))
    k = (AZ > 98) & (AZ < 127)
    assert np.percentile(off(r, seen, k), 90) < 0.3 and set(np.array(list(r["witness"]))[k]) == {"f"}


def test_the_measured_surface_and_hand_points_hold():
    line = hills()
    rock = np.where((AZ > 20) & (AZ < 24), 9.0, line)            # a rock close by: in the picture and in the mesh, not in the terrain
    top = np.where((AZ > 20) & (AZ < 24), 8.9, -5.0)
    a, f = strip(rock)
    k = (AZ > 20.4) & (AZ < 23.6)
    r = K.find_line(K.strip_of(a, f, W), top, terrain(line))
    assert np.abs(r["el_deg"][k] - 9.0).max() < 0.2
    a, f = strip(line)                                           # the same mesh where the picture has sky: it hangs there
    r = K.find_line(K.strip_of(a, f, W), top, terrain(line))
    assert np.percentile(off(r, line, k), 90) < 0.5 and r["mesh_above"] != []
    hand = [{"az_deg": 180, "el_deg": 6.0}, {"az_deg": 186, "el_deg": 7.0}, {"az_deg": 250, "el_deg": 3.0}]
    r = run(a, f, terrain(line), hand=hand)
    k = (AZ > 180.2) & (AZ < 185.8)
    assert np.allclose(r["el_deg"][k], 6.0 + (AZ[k] - 180) / 6.0, atol=0.02) and set(np.array(list(r["witness"]))[k]) == {"h"}
    assert "h" not in set(np.array(list(r["witness"]))[(AZ > 200) & (AZ < 240)])        # points far apart are not joined


def test_the_path_is_closed():
    cost = np.ones((50, 400), np.float32)
    y = (25 + 15 * np.sin(np.arange(400) / 400 * 2 * np.pi * 3)).round().astype(int)
    cost[y, np.arange(400)] = 0
    assert np.array_equal(K.closed_path(cost, 0.01), y)


def test_a_station_keeps_its_line_until_something_changes(tmp_path, monkeypatch):
    import cv2
    monkeypatch.setattr(oh, "DEM_ROOTS_FALLBACK", ())
    monkeypatch.setattr(oh, "_TERRAIN", {})
    monkeypatch.delenv("RPP_SCAPES", raising=False)
    line = hills()
    d = tmp_path / "SolX"
    d.mkdir()
    assert K.station_line(d, "SolX") is None                                           # no strip: the older rules
    a, f = strip(line)
    cv2.imwrite(str(d / "SolX_ods_left_presky_strip_16.png"), a)
    cv2.imwrite(str(d / "SolX_ods_left_presky_strip_frames.png"), f)
    r = np.full((512, 1024), np.inf, np.float32)
    r[300:] = 10.0
    np.savez(d / "SolX_ods_centre_depth.npz", range=r)
    one = K.station_line(d, "SolX", tmp_path)
    assert one["seat"]["why"] == "no terrain files" and len(one["el_deg"]) == W and one == K.read_line(d, "SolX")
    t = K.line_file(d, "SolX").stat().st_mtime_ns
    assert K.station_line(d, "SolX", tmp_path) == one and K.line_file(d, "SolX").stat().st_mtime_ns == t
    pts = tmp_path / "p.json"
    pts.write_text(json.dumps({"stations": {"SolX": [{"az_deg": 10, "el_deg": 5}, {"az_deg": 14, "el_deg": 5}]}}))
    two = K.station_line(d, "SolX", tmp_path, points=pts)
    assert two["made_from"] != one["made_from"] and "h" in two["witness"]
    now = K.inputs(d, "SolX", tmp_path)
    f = tmp_path / "far.json"
    f.write_text(json.dumps({"crests": [{"name": "a new hill", "points": [[18.4, 77.3, 0.0], [18.4, 77.31, 0.0]]}]}))
    monkeypatch.setattr(oh, "far_land_stamp", lambda path=None, real=oh.far_land_stamp: real(f))
    assert now == one["made_from"] != K.inputs(d, "SolX", tmp_path)                    # a crest is added to the far land


def test_the_line_goes_over_a_light_rock_close_by():
    """The top of a rock as bright as the sky has a weak edge, the foot of its lit face a strong one."""
    line = np.full(W, 1.0)
    k = (AZ > 50) & (AZ < 54)
    a, f = strip(line)
    rock = (EL[:, None] < 1.7) & (EL[:, None] >= line[None]) & k[None]
    a = np.where(rock[..., None], a * np.exp(np.array([-0.045, 0.0, 0.045]))[None, None], a).astype(np.uint16)                 # hardly redder, as bright
    S = K.strip_of(a, f, W)
    el = np.where(k, 1.0, line)
    m = (AZ > 50.5) & (AZ < 53.5)
    q = K.steps(S, K.FINE_DEG)
    up = K.over_near_ground(S, q, el, np.where(k, 1.8, -90.0))
    assert np.abs(up[m] - 1.7).max() < 0.2 and np.abs(up[~k] - 1.0).max() < 0.1
    assert np.array_equal(K.over_near_ground(S, q, el, np.full(W, -90.0)), el)         # no ground close by: the line as it was
    a = np.where(((EL[:, None] >= line[None]) & k[None])[..., None], a * 0.8, a).astype(np.uint16)                               # darker without an end
    f = np.where((EL[:, None] > 2.2) & k[None], 50, f).astype(np.uint16)
    S = K.strip_of(a, f, W)
    up = K.over_near_ground(S, K.steps(S, K.FINE_DEG), el, np.where(k, 1.8, -90.0))
    assert np.array_equal(up[m], el[m])                                                  # another frame's sky says nothing


def test_a_sky_that_changes_by_itself_lifts_nothing():
    """A sky that gets darker toward the ground differs from the sky 2 deg higher, but nowhere by a step."""
    line = np.full(W, 1.0)
    a, f = strip(line)
    low = np.clip((2.4 - EL) / 1.4, 0, 1)[:, None] * (EL[:, None] >= line[None])       # darker by 0.16 from 2.4 deg down to the line
    S = K.strip_of(np.clip(a * np.exp(-0.16 * low)[..., None], 0, 65535).astype(np.uint16), f, W)
    up = K.over_near_ground(S, K.steps(S, K.FINE_DEG), line, np.full(W, 1.2))
    assert np.abs(up - line).max() < 0.1


def between(a, line, top, k, dark, red):
    """The picture ``a`` darker by ``dark`` and redder by ``red`` (log) between ``line`` and ``top`` in the columns ``k``."""
    m = (EL[:, None] >= line[None]) & (EL[:, None] < top[None]) & k[None]
    return np.where(m[..., None], a * np.exp(np.array([-dark - red / 2, -dark, -dark + red / 2]))[None, None], a).astype(np.uint16)


def test_the_upper_one_of_two_crests():
    """A far ridge 0.25 deg over a nearer one, hardly to be seen in the haze: at the first pass' scale they are one edge."""
    line = hills()
    k = (AZ > 60) & (AZ < 120)
    top = line + 0.25
    a, f = strip(line, contrast=0.16, redder=0.05)
    a = between(a, line, top, k, 0.06, 0.02)
    inside = (AZ > 62) & (AZ < 118)
    r = run(a, f, terrain(line), top=line - 4.0)                                       # the terrain has the nearer ridge alone
    assert np.percentile(off(r, top, inside), 95) < 0.08
    assert np.abs(np.diff(r["el_deg"][inside] - top[inside])).max() < 0.1              # and it does not jump between the two
    assert np.percentile(off(r, line, ~k), 95) < 0.12


def test_neither_glare_nor_a_frames_band_is_a_crest():
    line = hills()
    k = (AZ > 60) & (AZ < 120)
    inside = (AZ > 62) & (AZ < 118)
    a, f = strip(line, contrast=0.6)                                                   # a dark crest: its light bleeds into the sky
    r = run(between(a, line, line + 0.25, k, 0.05, 0.017), f, terrain(line), top=line - 4.0)
    assert np.percentile(off(r, line, inside), 95) < 0.08
    a, f = strip(line)
    r = run(between(a, line, np.full(W, line[k].max() + 0.1), k & (line > line[k].max() - 0.25), 0.13, 0.015), f, terrain(line), top=line - 4.0)
    assert np.percentile(off(r, line, inside), 95) < 0.08


def test_a_patch_of_glare_is_no_land():
    """1.2.1.dev9 (Sol1154): redder than the sky above it and brighter, its rim inside one frame; the line stays on the rocks under it."""
    line = np.full(W, 2.0)
    k = (AZ > 200) & (AZ < 214)
    a, f = strip(line, contrast=1.2)
    r = run(between(a, line, line + 2.5, k, -0.10, 0.09), f, None, top=line)
    assert np.percentile(off(r, line, (AZ > 201) & (AZ < 213)), 95) < 0.15


def test_a_far_crest_goes_on_behind_a_nearer_hill():
    """Fainter there than beside it, and the terrain has a hole in it: the two sides say that there is one."""
    line, far = np.full(W, 0.7), np.full(W, 1.0)
    k = (AZ > 150) & (AZ < 152.5)
    a, f = strip(line, contrast=0.3)
    a = between(between(a, line, far, ~k, 0.10, 0.035), line, far, k, 0.027, 0.0098)
    r = run(a, f, terrain(np.where(k, line, far)), top=-4.0)
    assert off(r, far, (AZ > 145) & (AZ < 157)).max() < 0.1


def test_a_hill_of_the_terrain_that_cannot_be_seen():
    """The terrain stands 0.35 deg over all that the frames show: the line is what they show."""
    line = hills()
    k = (AZ > 150) & (AZ < 156)
    r = run(*strip(line), terrain(np.where(k, line + 0.35, line)), top=line - 4.0)
    assert np.percentile(off(r, line, k), 90) < 0.08


def test_a_hill_higher_than_the_terrain_has_it():
    """Where the terrain is far too low the crest stands over the line's window; its sides say how high to look."""
    line = np.full(W, 3.2)
    k = (AZ > 200) & (AZ < 202.5)
    a, f = strip(line)
    a = between(a, np.full(W, -9.0), np.full(W, 1.2), k, 0.5, 0.15)                    # dark rocks in its flank: a sure edge inside the window
    r = run(a, f, terrain(np.where(k, 0.9, line), known=900.0, rng=600.0), top=-4.0)
    assert off(r, line, k).max() < 0.1 and np.percentile(off(r, line), 99) < 0.1


def test_a_seam_across_the_line_is_bridged_only_when_its_sides_agree():
    v = np.r_[np.full(50, 2.0), np.full(10, 9.0), np.full(60, 2.2)]
    good = v < 5
    out = K._bridge(v, good, 20, 0.5)
    assert np.all((out[50:60] > 1.99) & (out[50:60] < 2.21)) and np.array_equal(out[good], v[good])
    assert np.array_equal(K._bridge(v, good, 5, 0.5), v) and np.array_equal(K._bridge(v, good, 20, 0.1), v)


def near_scene(line, k, top_frame, low_frame, redder=0.12, contrast=0.9, light=0.5):
    """Land 60 m off over ``k`` (in no terrain model), rocky, and far hills round it.  1 deg under the crest a shelf (a sure edge in the
    rocks).  ``top_frame`` and ``low_frame``: the frames above and below the crest."""
    a, f = strip(line, contrast=contrast, redder=redder)
    shelf = (EL[:, None] < line[None] - 1.0) & k[None]
    a = np.where(shelf[..., None], a * np.array([light * 0.8, light, light * 1.25]), a)
    f = np.where(k[None], np.where(EL[:, None] < line[None], low_frame, top_frame), f).astype(np.uint16)
    return np.clip(a, 1, 65535).astype(np.uint16), f


def test_a_crest_close_by_on_the_seam_of_two_frames():
    """1.2.1.dev13, Sol1155_Z48, az 151 to 153: one frame ends where the hill begins, and the line went to the next edge in the rocks."""
    line = hills()
    k = (AZ > 150) & (AZ < 154)
    rng = np.where((AZ > 120) & (AZ < 180), 60.0, 5000.0)
    for frames in ((50, 51), (52, 52)):                          # on a seam, and in one frame
        r = run(*near_scene(line, k, *frames), hz=terrain(line, rng=rng), top=line - 0.1)
        m = (AZ > 150.4) & (AZ < 153.6)
        assert r["seat"]["ok"] and np.percentile(off(r, line, m), 95) < 0.15, frames


def test_a_faint_border_in_the_sky_is_not_the_crest_of_land_close_by():
    """... and az 239 to 241: a border of two blended frames 1.7 deg over a dark crest, a little redder below, counted as much."""
    line = hills()
    k = (AZ > 230) & (AZ < 236)
    rng = np.where((AZ > 200) & (AZ < 260), 60.0, 5000.0)
    a, f = strip(line, contrast=1.2, redder=0.35)
    m = k[None] & (EL[:, None] > line[None]) & (EL[:, None] < line[None] + 1.7)
    a = np.where(m[..., None], a * np.exp(np.array([-0.025, 0.0, 0.025]) - 0.02), a).astype(np.uint16)
    r = run(a, f, hz=terrain(line - 0.3, rng=rng), top=line - 0.4)
    assert np.percentile(off(r, line, (AZ > 230.5) & (AZ < 235.5)), 95) < 0.15


def test_far_land_is_found_as_before():
    """The rule for land close by leaves the edges of the other columns alone."""
    line = hills()
    a, f = strip(line)
    S = K.strip_of(a, f, W)
    S.update(K.steps(S, K.EDGE_DEG))
    S.update(K.edges(S))
    N = K.edges_close_by(S, np.zeros(W, bool), line, line - 1.0)
    assert np.array_equal(N["crest"], S["crest"]) and np.allclose(N["left"], S["left"]) and not N["over_seam"].any()


# ------------------------------------------------------------------------------------------- 27 Dec 2026: no box, no cut-off hill
def test_a_box_that_stands_on_far_land_is_no_land():
    """Sol0805_Z34, az 62 to 63.5: the border of a frame, blended into the sky, stood 1.9 deg over the crest as a gray box.  Where the
    terrain files end sooner, land behind them may stand higher than they have it; a box is none all the same."""
    line = hills()
    a, f = strip(line)
    k, here = (AZ > 62) & (AZ < 64), (AZ > 40) & (AZ < 90)
    a = between(a, line, np.full(W, line[k].max() + 1.9), k, 0.47, 0.06)
    known = np.where(here, 900.0, 20000.0)
    r = run(a, f, terrain(line, known, np.where(here, 890.0, 5000.0)), top=line - 4.0)
    assert off(r, line, k).max() < 0.1                           # (version 3: 1.9 deg)
    assert [(round(q["from_deg"]), round(q["to_deg"])) for q in r["boxes"]] == [(62, 64)]
    r = run(a, f, terrain(line, known, np.where(here, 40.0, 5000.0)), top=line - 0.4)              # the same 40 m off is a rock
    m = (AZ > 62.4) & (AZ < 63.6)
    assert np.median(r["el_deg"][m] - line[m]) > 1.8 and r["boxes"] == []


def test_what_is_a_box():
    ground, far = np.full(4096, 1.0), np.ones(4096, bool)
    az = (np.arange(4096) + 0.5) * 360 / 4096

    def at(*parts):
        v = ground.copy()
        for a, b, h in parts:
            v[(az > a) & (az < b)] = h
        return v

    def found(v, g=ground, f=far):
        i = np.flatnonzero(K.boxes(v, g, f))
        return [(round(float(az[r[0]])), round(float(az[r[-1]]))) for r in np.split(i, np.flatnonzero(np.diff(i) > 1) + 1) if len(r)]
    assert found(at((100, 102, 2.0))) == [(100, 102)]
    assert found(at((100, 102, 1.45))) == [] and found(at((100, 107, 2.0))) == []                  # too low; as wide as a hill
    slope = np.maximum(ground, 3.0 - 0.8 * np.abs(az - 101))
    assert found(slope) == []                                                                       # a hill has slopes
    assert found(at((100, 102, 2.0)), at((100, 102, 1.9))) == []                                    # the ground makes the step itself
    assert found(at((100, 102, 2.0)), f=az < 101) == []                                             # not all of it over far land
    assert found(np.roll(at((100, 102, 2.0)), -1149)) != []                                         # over north


def test_a_line_that_fell_off_a_far_rim_is_no_box():
    """Sol1154, az 63 to 73: the crater's far rim, which the terrain files lack, 0.8 deg over the nearer crest.  The line jumps between the
    two; where it is on the rim it must stay.  Land does not end in the air, a frame does."""
    line = np.full(W, 1.0)
    a, f = strip(line, contrast=0.3)
    rim = between(a, line, line + 0.8, np.ones(W, bool), 0.06, 0.03)
    box = np.where((AZ > 100) & (AZ < 102), 1.8, 1.0)
    where = K.boxes(box, line, np.ones(W, bool))
    assert where.sum() == 11
    for picture, stays in ((rim, True), (between(a, line, line + 0.8, (AZ > 100) & (AZ < 102), 0.06, 0.03), False),
                           (between(a, line, line + 0.8, AZ < 102, 0.06, 0.03), False)):               # on both sides, on none, on one
        S = K.strip_of(picture, f, W)
        got = K.goes_on(K.steps(S, K.FINE_DEG), S["el"], box, where)
        assert np.array_equal(got, where if stays else np.zeros(W, bool))


def test_where_the_frames_end_under_the_terrains_horizon_no_edge_below_is_the_crest():
    """Sol0797, az 11 to 17: the picture ends in the slope, 0.8 deg under the crest, and the line went on through dark rocks below its end."""
    line = np.full(W, 2.5)
    a, f = strip(line)
    k = (AZ > 200) & (AZ < 206)
    a = between(a, np.full(W, -9.0), np.full(W, 1.2), k, 0.5, 0.15)                                  # a sure edge 0.5 deg under the picture's end
    gone = k[None] & (EL[:, None] > 1.7)
    a, f = np.where(gone[..., None], 0, a).astype(np.uint16), np.where(gone, 0, f).astype(np.uint16)
    r = run(a, f, terrain(line), top=-4.0)
    m = (AZ > 200.3) & (AZ < 205.7)
    assert np.abs(r["el_deg"][m] - 1.7).max() < 0.06 and set(np.array(list(r["witness"]))[m]) == {"u"}
    assert [(round(s["from_deg"]), round(s["to_deg"])) for s in r["unseen"]] == [(200, 206)]
    assert np.percentile(off(r, line, ~k), 99) < 0.1
    hand = [{"az_deg": 199, "el_deg": 2.5}, {"az_deg": 207, "el_deg": 2.5}]                        # given by hand it is as given
    r = run(a, f, terrain(line), top=-4.0, hand=hand)
    assert np.abs(r["el_deg"][m] - 2.5).max() < 0.01 and set(np.array(list(r["witness"]))[m]) == {"h"}


def test_a_picture_that_ends_a_little_under_the_horizon_is_no_cut():
    there = EL[:, None] < np.full(W, 2.0)[None]
    p, rng = np.full(W, 2.05), np.full(W, 5000.0)
    assert not K.cut_off(there, EL[0] - EL[1], p, rng)[0].any()                                     # within the terrain's own error
    assert not K.cut_off(there, EL[0] - EL[1], p + 0.3, 0 * rng + 40.0)[0].any()                    # 0.2 m on a slope 40 m off
    assert K.cut_off(there, EL[0] - EL[1], p + 0.3, rng)[0].all()
    narrow = np.where((AZ > 50) & (AZ < 50.3), 2.35, 1.5)
    assert not K.cut_off(there, EL[0] - EL[1], narrow, rng)[0].any()
    cut, end = K.cut_off(there, EL[0] - EL[1], np.where((AZ > 359) | (AZ < 2), 2.35, 1.5), rng)     # over north
    assert cut.sum() == ((AZ > 359) | (AZ < 2)).sum() and np.abs(end[cut] - 2.0).max() < 0.05


def test_a_line_of_the_version_before_stands_where_it_has_neither_fault(tmp_path, monkeypatch):
    """Or every public station's views would be made again for the six that needed it."""
    import cv2
    from types import SimpleNamespace
    line = hills()
    monkeypatch.setattr(oh, "terrain", lambda root=None: SimpleNamespace(name="made up"))
    monkeypatch.setattr(oh, "waypoint", lambda site, drive: {})
    monkeypatch.setattr(oh, "pivot_latlon", lambda wp: {"lat": 0.0, "lon": 0.0, "h": 0.0, "radius": oh.AREOID_RADIUS_M})
    monkeypatch.setattr(oh, "cast", lambda *a, **k: terrain(line))
    monkeypatch.setattr(oh, "with_far_land", lambda hz: hz)
    d = tmp_path / "SolX"
    d.mkdir()
    a, f = strip(line)
    cv2.imwrite(str(d / "SolX_ods_left_presky_strip_16.png"), a)
    cv2.imwrite(str(d / "SolX_ods_left_presky_strip_frames.png"), f)
    np.savez(d / "SolX_ods_centre_depth.npz", range=np.where(np.arange(512)[:, None] > 270, 30.0, np.inf) * np.ones((1, 1024)))
    (d / "station.json").write_text(json.dumps({"site": 1, "drive": 2}))
    r = K.station_line(d, "SolX")
    assert r["version"] == K.LINE_VERSION == 4 and r["made_from"][0] == "version 4" and r["seat"]["ok"] and r["boxes"] == [] and "lent" not in r

    def before(**kw):                                            # as version 3 wrote it, without the new entries
        q = dict({k: v for k, v in r.items() if k != "boxes"}, version=3, **kw)
        q["made_from"] = ["version 3"] + r["made_from"][1:]
        K.line_file(d, "SolX").write_text(json.dumps(q))
        return q
    q = before()
    t = K.line_file(d, "SolX").stat().st_mtime_ns
    assert K.inputs(d, "SolX") == q["made_from"] and K.station_line(d, "SolX") == q and K.line_file(d, "SolX").stat().st_mtime_ns == t
    k = (AZ > 100) & (AZ < 102)
    el = np.where(k, np.array(r["el_deg"]) + 1.5, r["el_deg"])
    for bad in ({"el_deg": el.tolist()}, {"witness": "".join(np.where(k, "u", list(r["witness"])))}):
        q = before(**bad)
        assert K.inputs(d, "SolX")[0] == "version 4" and K.read_line(d, "SolX") == q                  # it is there to be read until it is made again
        assert K.station_line(d, "SolX")["el_deg"] == r["el_deg"] and K.read_line(d, "SolX")["version"] == 4
    K.line_file(d, "SolX").write_text(json.dumps(dict(r, version=2)))
    assert K.read_line(d, "SolX") is None and K.inputs(d, "SolX")[0] == "version 4"
