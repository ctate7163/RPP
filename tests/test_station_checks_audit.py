"""Ways past a station's checks that the audit of 27 Dec 2026 found, each written by the chat that found it, before the mend.

A fault in the sky step that erases a hill; a painted hill where the terrain does not fit; a check that breaks; a hill that no frame saw
(public on that day at Sol0784); a frame's border on the crest (Sol0805_Z34)."""
import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")
import test_skyline as TS                                                                          # noqa: E402
from test_gates import AZ2, EL2, SKY2, scene, shown                                                # noqa: E402

from rover_photogrammetry.ibr import gates as G, sky, skyline as SL                                                 # noqa: E402
from rover_photogrammetry.ibr.sky_labels import STRIP_EL_DEG                                                        # noqa: E402


def _pano(strip8):
    """A whole panorama, 0.1 deg a pixel, with this strip in its place and the strip's first row up to the zenith."""
    pano = np.zeros((1800, 3600, 3), np.uint8)
    r0, r1 = (int(round((90 - e) * 10)) for e in STRIP_EL_DEG)
    pano[r0:r1] = np.clip(cv2.resize(strip8.astype(np.float32), (3600, r1 - r0), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)
    pano[:r0] = pano[r0]
    return pano


def _folder(tmp_path, picture, frames, by, line):
    d = tmp_path / "SolX"
    d.mkdir(exist_ok=True)
    cv2.imwrite(str(d / "SolX_ods_left.png"), picture)
    cv2.imwrite(str(d / "SolX_ods_left_presky_strip_16.png"), frames)
    cv2.imwrite(str(d / "SolX_ods_left_presky_strip_frames.png"), by)
    SL.line_file(d, "SolX").write_text(json.dumps(dict({"version": SL.LINE_VERSION, "azimuth0_deg": 0.0, "stamp": "new"}, **line), default=float))
    return d


# ------------------------------------------------------------------------------- the sky step's fault, and the terrain that does not fit
def test_a_fault_in_the_sky_step_that_erases_a_hill_fails_the_land_gate(monkeypatch):
    """The sky step and the gate called one function.  Break it so that it paints far land in glare with the sky: the picture has no hill."""
    good = sky.haze_under

    def broken(px, below_deg, frame_sky, sky_, far):
        out = good(px, below_deg, frame_sky, sky_, far)
        hit = (below_deg >= 0) & (below_deg < 1.8) & (np.abs(out - px).max(axis=2) > 0)
        return np.where(hit[..., None], np.maximum(sky_, 1.0)[None], out)
    fr, _, line = scene()
    k = ((AZ2 > 190) & (AZ2 < 240))[None]
    glare = np.where((k & (EL2[:, None] > line[None] - 5.0))[..., None], 1.6, 1.0)
    bright = np.clip(fr * glare, 1, 65535)
    below = line[None] - EL2[:, None]
    own = np.where(k[0][:, None], 1.6 * SKY2, SKY2)

    def made():
        lin = sky.haze_under(bright.astype(np.float32), below.astype(np.float32), own, np.broadcast_to(SKY2, own.shape), np.ones(below.shape, np.float32))
        return shown(np.where((below < 0)[..., None], SKY2, lin))
    whole = G.land(made(), bright.astype(np.uint16), line, 30.0, -8.0)
    assert whole["answer"] == G.PASS and whole["painted_deg2"] == 0                                # the right step's picture
    monkeypatch.setattr(sky, "haze_under", broken)
    assert G.land(made(), bright.astype(np.uint16), line, 30.0, -8.0)["answer"] == G.FAIL


def _painted(tmp_path, seat_ok):
    fr, pic, line = scene()
    k = ((AZ2 > 200) & (AZ2 < 230))[None] & (EL2[:, None] > -1) & (EL2[:, None] < 4)
    pic = np.where(k[..., None], shown(SKY2), pic)                                                 # a hill painted over: 30 deg wide
    n = 1440
    el = np.interp((np.arange(n) + .5) / n, (np.arange(3600) + .5) / 3600, line)
    return _folder(tmp_path, _pano(pic), fr, np.ones(fr.shape[:2], np.uint8),
                   {"el_deg": el.tolist(), "both_eyes_el_deg": el.tolist(), "terrain_el_deg": el[::4].tolist(), "terrain_range_m": [3000.0] * (n // 4),
                    "seat": {"ok": seat_ok, "why": "3 deg off"}})


@pytest.mark.parametrize("fits", [True, False])
def test_a_painted_hill_fails_a_station_whether_its_terrain_fits_or_not(tmp_path, fits):
    r = G.station(_painted(tmp_path, fits))
    say = {g["gate"]: g for g in r["gates"]}
    assert r["verdict"] == G.FAIL and say["land"]["answer"] == G.FAIL
    assert set(say) == {"skyline", "land", "two eyes", "one line", "unseen ground", "outline"} and say["unseen ground"]["answer"] == G.PASS
    if not fits:                                                                                   # what needs the terrain says that it has none
        assert all(say[g]["answer"] == G.NOT_CHECKED and "3 deg off" in say[g]["why"] for g in ("skyline", "two eyes", "outline"))


@pytest.mark.parametrize("eye", ["left", "right"])
def test_each_eyes_picture_is_looked_at(tmp_path, eye):
    """A hill painted over in one eye alone.  ``station()`` reading the wrong eye passed every test (the audit of 27 Dec 2026)."""
    d = _painted(tmp_path, True)
    fr, pic, _ = scene()
    whole, painted = _pano(pic), cv2.imread(str(d / "SolX_ods_left.png"))
    cv2.imwrite(str(d / "SolX_ods_left.png"), painted if eye == "left" else whole)
    cv2.imwrite(str(d / "SolX_ods_right.png"), painted if eye == "right" else whole)
    r = G.station(d)
    failed = {g["gate"] for g in r["gates"] if g["answer"] == G.FAIL}
    assert r["verdict"] == G.FAIL and failed == ({"skyline", "land"} if eye == "left" else {"two eyes"})


# ------------------------------------------------------------------------------- hills that no frame saw, and boxes on the crest
def _finished(tmp_path, a, f, r):
    """A station's folder as the pipeline leaves it: the frames' strip, the skyline, and the picture: smooth sky above the line, the frames below it."""
    a = np.clip(a * 0.6, 0, 65535).astype(np.uint16)
    line = np.asarray(r["el_deg"], float)
    over = np.median(a[TS.EL > 20][:, ::7].reshape(-1, 3), axis=0)
    lin = np.where((TS.EL[:, None] > line[None])[..., None], over, a)
    return _folder(tmp_path, _pano(shown(lin)), a, f.astype(np.uint8),
                   {"el_deg": line.tolist(), "both_eyes_el_deg": line.tolist(), "witness": r["witness"],
                    "terrain_el_deg": np.asarray(r["terrain_el_deg"])[::4].tolist(), "terrain_range_m": np.asarray(r["terrain_range_m"])[::4].tolist(),
                    "look": r["look"], "unseen": r["unseen"], "seat": r["seat"]})


def _named(rec, a, b):
    """Does a gate name the azimuths a to b, as a failure or as a place to look at?"""
    return any(min(s["to_deg"], b) - max(s["from_deg"], a) > 0.5 * (b - a) for g in rec["gates"] for k in ("spans", "look", "patches") for s in g.get(k) or [])


def test_the_same_station_whole_passes(tmp_path):
    line = TS.hills()
    a, f = TS.strip(line)
    r = SL.find_line(SL.strip_of(a, f, TS.W), np.full(TS.W, -5.0), TS.terrain(line))
    g = G.station(_finished(tmp_path, a, f, r))
    assert g["verdict"] in (G.PASS, G.NOT_CHECKED) and all(x["answer"] != G.FAIL for x in g["gates"])


def test_a_hill_that_no_frame_saw_fails_or_is_whole(tmp_path):
    """Sol0784: the skyline had been lowered to the end of the picture there, so no gate looked."""
    line = TS.hills()
    k = (TS.AZ > 298) & (TS.AZ < 314)
    line[k] = np.maximum(line[k], 2.5)
    a, f = TS.strip(line, gap=(300, 312))                                                          # no frame looked above -1 deg there
    r = SL.find_line(SL.strip_of(a, f, TS.W), np.full(TS.W, -5.0), TS.terrain(line))
    m = (TS.AZ > 300.5) & (TS.AZ < 311.5)
    lost = float((line - r["el_deg"])[m].sum() * 360 / TS.W)
    g = G.station(_finished(tmp_path, a, f, r))
    assert lost < G.UNSEEN_DEG2 or g["verdict"] == G.FAIL, f"{lost:.1f} deg2 of a hill are painted as sky and the station passes"


def test_a_box_on_the_crest_is_left_out_or_named(tmp_path):
    """Sol0805_Z34: a piece of a frame, 1.3 deg wide, stands 1.9 deg over the terrain's horizon."""
    line = TS.hills()
    a, f = TS.strip(line)
    x = (TS.AZ > 62.0) & (TS.AZ < 63.4)
    box = x[None] & (TS.EL[:, None] < line[None] + 1.9) & (TS.EL[:, None] > line[None])
    a = np.where(box[..., None], a * np.array([0.80, 0.84, 0.88]), a).astype(np.uint16)
    r = SL.find_line(SL.strip_of(a, f, TS.W), np.full(TS.W, -5.0), TS.terrain(line, known=3000.0, rng=900.0))
    up = float(np.median((r["el_deg"] - line)[(TS.AZ > 62.3) & (TS.AZ < 63.1)]))
    assert up < 0.5 or _named(G.station(_finished(tmp_path, a, f, r)), 62.0, 63.4), f"the line stands {up:.1f} deg over the terrain and no gate says so"
