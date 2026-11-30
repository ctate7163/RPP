"""rpp.ibr.sky_model (1.0.9): the trees in numpy, the land's top climbed from the ground, the cleaning fading in."""
import numpy as np
import pytest

from rpp.ibr import sky_model as SM


def _stump_model(tmp_path, feature="L", threshold=-0.5):
    """One tree: terrain (raw +4) where the feature is at most ``threshold``, sky (raw -4) above it."""
    n = 3
    z = dict(feature_idx=np.array([[0, 0, 0]], np.int32), num_threshold=np.array([[threshold, 0, 0]], np.float64),
             missing_go_to_left=np.zeros((1, n), np.int32), left=np.array([[1, 0, 0]], np.int32),
             right=np.array([[2, 0, 0]], np.int32), is_leaf=np.array([[0, 1, 1]], np.int32),
             value=np.array([[0.0, 4.0, -4.0]]), baseline=np.array([0.0]), classes=np.array([1, 2]),
             names=np.array([feature]), meta=np.array("{}"))
    p = tmp_path / "m.npz"
    np.savez(p, **z)
    SM._MODEL.clear()
    return SM.load(p)


def test_numpy_trees(tmp_path):
    m = _stump_model(tmp_path)
    F = np.array([[[-1.0, 7.0]], [[0.2, 7.0]]], np.float32)           # (2, 1, 2): names L, other
    p = SM.sky_chance(m, F, ["L", "other"])
    assert p[0, 0] < 0.05 and p[1, 0] > 0.95


def test_land_top_climbs_from_the_ground_and_skips_floating_patches():
    p = np.ones((SM.NR, SM.W), np.float32)
    p[300:] = 0.0                                                        # land from row 300 down
    p[100:110, :50] = 0.0                                                # a dark patch afloat in the sky
    im = np.ones_like(p)
    top = SM.land_top(p, im)
    assert np.allclose(top[100:200], 300, atol=1)
    assert np.all(top[:40] > 250)                                        # the patch is not reached


def test_clean_weight_fades_in_above_the_land():
    p = np.ones((SM.NR, SM.W), np.float32)
    p[300:] = 0.0
    w = SM.clean_weight(p, np.ones_like(p))
    c = 2000
    assert w[310, c] == 0.0 and w[299, c] < 0.05                         # the land, and just over it: the frames' colors
    mid = 300 - int(round(0.5 * (SM.FADE_FROM_DEG + SM.FADE_DEG) / SM.DEG))
    assert 0.2 < w[mid, c] < 0.8                                         # halfway: a blend
    assert w[300 - int(round((SM.FADE_DEG + 0.5) / SM.DEG)), c] > 0.99   # above the fade: the cleaned sky
    assert np.all(np.diff(w[150:300, c]) <= 1e-6)                        # smooth, falling toward the land
    w2 = SM.clean_weight(p, np.zeros_like(p))                            # no frame colored it: the cleaned eye
    assert np.all(w2[5:-5] == 1.0)


def test_restore_puts_the_far_land_back(tmp_path, monkeypatch):
    from rpp.ibr.raycast import LABEL_FAR
    m = _stump_model(tmp_path, "L", -0.5)
    monkeypatch.setattr(SM, "load", lambda path=None: m)
    H, Wf = 2048, 4096                                                   # (at least MIN_WIDTH)
    from rpp.ibr.sky_labels import strip_rows
    r0, r1 = strip_rows(H)
    pre_rgb = np.full((r1 - r0, Wf, 3), 200.0, np.float32)               # sky
    land = np.zeros((r1 - r0, 1), bool); land[(r1 - r0) // 2:] = True   # far land (no depth), dark
    pre_rgb[land[:, 0]] = 40.0
    rgb = np.full((H, Wf, 3), 200.0, np.float32)                         # the sky steps painted it all over as sky
    label = np.full((H, Wf), LABEL_FAR, np.uint8)
    rng = np.zeros((H, Wf), np.float32)
    sw = np.ones((H // 4, Wf // 4), np.float32)
    rec = SM.restore(rgb, {"rows": (r0, r1), "rgb": pre_rgb, "source": np.zeros((r1 - r0, Wf), np.int16)}, label, rng, sky_weight=sw)
    mid = r0 + (r1 - r0) * 3 // 4
    assert rgb[mid, 100, 0] == pytest.approx(40.0, abs=1.0)              # the land is back
    assert rgb[r0 + 5, 100, 0] == pytest.approx(200.0, abs=1.0)          # the sky high up stays cleaned
    assert sw[mid // 4, 25] < 0.05 and sw[0, 0] == 1.0                   # the sky weight follows
    assert rec["kept_share"] > 0.3


def test_frames_between_picks_the_station_frames_by_clock(tmp_path):
    from rpp.ibr.single_sites import frames_between
    d = tmp_path / "colmap" / "images"
    d.mkdir(parents=True)
    names = ["NLF_1397_0790964251_897RAD_N0650802NCAM03397_0A0195J01.png", "NRF_1397_0790964251_897RAD_N0650802NCAM03397_0A0195J01.png",
             "NLF_1397_0790970000_100RAD_N0650802NCAM02397_0A0195J01.png", "NLF_1398_0791046658_159RAD_N0650802NCAM14397_0A0195J01.png",
             "NLF_1398_0791050000_159RAD_N0650802NCAM00709_0A0195J01.png",          # after the last
             "NLF_1397_0790970000_100RAD_N0660000NCAM02397_0A0195J01.png",          # another station
             "ZL0_1397_0790970000_100EBY_N0650802ZCAM08000_0340LUJ01.png"]          # not a Navcam frame
    for n in names:
        (d / n).write_bytes(b"")
    fr = frames_between({"between": [names[0], names[3]]}, tmp_path, "x")
    assert fr["images"] == sorted(names[:4]) and "between" not in fr
    assert frames_between({"between": [names[0], names[3]]}, tmp_path / "none", "x") == {"between": [names[0], names[3]]}


def test_terrain_texture_px_is_16k_for_mastcam_z_and_full_resolution_navcam():
    from types import SimpleNamespace as S
    from rpp.ibr.ods import terrain_texture_px
    half = S(name="NLF_x", W=2560, fill_only=False, context=False)
    full = S(name="NLF_y", W=5120, fill_only=False, context=False)
    z = S(name="ZL0_z", W=824, fill_only=False, context=False)
    fill = S(name="FLF_f", W=5120, fill_only=True, context=False)
    assert terrain_texture_px([half, fill]) == 8192
    assert terrain_texture_px([half, full]) == 16384 and terrain_texture_px([z, half]) == 16384


def test_remake_older_waits_for_the_block(tmp_path, monkeypatch):
    """1.0.9: a station of an older RPP is made again only once its block is aligned (the new small blocks)."""
    from rpp.ibr import single_sites as SS
    work = tmp_path / "mars2020_sol_1922_groloy_zcam"
    out = tmp_path / "single_sites" / "Sol1932"
    out.mkdir(parents=True)
    run = {"label": "Sol1932", "out": str(out), "work": str(work), "variants": ["masked"]}
    calls = []
    monkeypatch.setattr(SS, "_finishing_pass", lambda todo, todo_remake, *a, **k: calls.append(set(todo_remake)) or 0)
    SS.finishing_pass([run], "1.0.6", lambda labels: "", upload=False, out_root=tmp_path, remaker=lambda r: 0, remake_older="1.0.9")
    assert calls == [set()]                                          # not aligned: left
    (work / "colmap").mkdir(parents=True)
    (work / "colmap" / "run_done.json").write_text("{}")
    monkeypatch.setattr(SS, "block_aligned", lambda w: True)
    SS.finishing_pass([run], "1.0.6", lambda labels: "", upload=False, out_root=tmp_path, remaker=lambda r: 0, remake_older="1.0.9")
    assert calls[-1] == {"Sol1932"}
