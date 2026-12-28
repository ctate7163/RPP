"""rover_photogrammetry.ibr.sky_model (1.0.9): the trees in numpy, the land's top climbed from the ground, the cleaning fading in."""
import numpy as np
import pytest

from rover_photogrammetry.ibr import sky_model as SM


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
    from rover_photogrammetry.ibr.raycast import LABEL_FAR
    m = _stump_model(tmp_path, "L", -0.5)
    monkeypatch.setattr(SM, "load", lambda path=None: m)
    H, Wf = 2048, 4096                                                   # (at least MIN_WIDTH)
    from rover_photogrammetry.ibr.sky_labels import strip_rows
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
    from rover_photogrammetry.ibr.single_sites import frames_between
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
    from rover_photogrammetry.ibr.ods import terrain_texture_px
    half = S(name="NLF_x", W=2560, fill_only=False, context=False)
    full = S(name="NLF_y", W=5120, fill_only=False, context=False)
    z = S(name="ZL0_z", W=824, fill_only=False, context=False)
    fill = S(name="FLF_f", W=5120, fill_only=True, context=False)
    assert terrain_texture_px([half, fill]) == 8192
    assert terrain_texture_px([half, full]) == 16384 and terrain_texture_px([z, half]) == 16384


def test_remake_older_waits_for_the_block(tmp_path, monkeypatch):
    """1.0.9: a station of an older RPP is made again only once its block is aligned (the new small blocks)."""
    from rover_photogrammetry.ibr import single_sites as SS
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


# ---------------------------------------------------------------------------------------------------- 1.1.1 (5 Dec)
def _strip_eye(H=2048, Wf=4096):
    """An eye with far sky over a measured ground from 2 deg below the horizon, a pale slab of another frame in the sky
    (az columns 1000-2000, from the ground to 16 deg: a sharp step at its top and its sides), and the strip's snapshot."""
    from rover_photogrammetry.ibr.raycast import LABEL_FAR, LABEL_MESH
    from rover_photogrammetry.ibr.sky_labels import strip_rows
    el = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    rgb = np.full((H, Wf, 3), 200.0, np.float32)
    label = np.full((H, Wf), LABEL_FAR, np.uint8)
    ground = el < -2.0
    label[ground] = LABEL_MESH
    rgb[ground] = 60.0
    slab = (el < 16.0) & (el >= -2.0)
    rgb[np.ix_(slab, np.arange(1000, 2000))] = 300.0
    r0, r1 = strip_rows(H)
    source = np.zeros((H, Wf), np.int16)
    pre = {"rows": (r0, r1), "rgb": rgb[r0:r1].copy(), "source": source[r0:r1].copy()}
    rng = np.where(ground, 10.0, np.inf).astype(np.float32)[:, None] * np.ones((1, Wf), np.float32)
    return rgb, label, rng, source, pre, el


def test_features_2_do_not_see_the_black_above_the_frames():
    """Features 2: a strip whose frames end low (black above them) gives an imaged sky pixel under the black the
    features of the same strip with the sky filled in; features 1 give it the black's."""
    x = {"rgb": np.full((SM.NR, SM.W, 3), 200.0, np.float32), "cnt": np.zeros((SM.NR, SM.W), np.float32),
         "lr": np.zeros((SM.NR, SM.W), np.float32), "imaged": np.ones((SM.NR, SM.W), np.float32)}
    x["cnt"][350:] = 1.0; x["rgb"][350:] = 60.0                       # measured ground
    top = int(round((30.0 - 12.0) / SM.DEG))                            # the frames end at 12 deg
    full, _ = SM.features(x, 2)
    x["rgb"][:top] = 0.0; x["imaged"][:top] = 0.0
    F2, names = SM.features(x, 2)
    F1, _ = SM.features(x, 1)
    r, c = top + 60, 2000                                               # imaged sky, 5 deg under the frames' edge
    for n in ("L", "L_min_above", "L_vs_top", "L_s48"):
        i = names.index(n)
        assert abs(F2[r, c, i] - full[r, c, i]) < 0.05, n
    assert F1[r, c, names.index("L_min_above")] < -1.0                 # the model of 1 Dec saw the black


def test_sure_sky_is_above_the_land_and_never_on_the_surface():
    p = np.ones((SM.NR, SM.W), np.float32)
    p[300:] = 0.0
    p[150:160, 100:200] = 0.2                                           # the model unsure of a patch in the sky
    top = SM.land_top(p, np.ones_like(p))
    cnt = np.zeros_like(p); cnt[300:] = 1.0
    s = SM.sure_sky(p, top, cnt)
    c = 2000
    assert not s[300:, c].any() and not s[300 - 2, c]                   # the land, and just over it
    assert s[300 - int(round((SM.SURE_ABOVE_DEG + 0.3) / SM.DEG)), c] and s[50, c]
    assert not s[300 - int(round((SM.SURE_ABOVE_DEG - 0.5) / SM.DEG)), c]   # the first degrees over the land stay the steps' own
    assert not s[155, 150] and s[155, 400]                             # not where the model is unsure


def test_sure_sky_grows_down_a_smooth_sky_and_stops_at_a_step():
    """5 Dec 2026: the 2 deg over the land top left the slabs' feet as a band; the sure sky grows down a column while
    the strip's brightness has no step - a far hilltop the model missed is one."""
    p = np.ones((SM.NR, SM.W), np.float32)
    p[300:] = 0.0
    top = SM.land_top(p, np.ones_like(p))
    cnt = np.zeros_like(p); cnt[300:] = 1.0
    rgb = np.full((SM.NR, SM.W, 3), 4000.0, np.float32)
    rgb[300:] = 2000.0
    hill = 300 - int(round(1.2 / SM.DEG))                              # a hazy hilltop 1.2 deg over the model's land top
    rgb[hill:300, 1000:1400] = 3600.0                                   # 10 % darker than the sky
    im = np.ones_like(p)
    s0 = SM.sure_sky(p, top, cnt)
    s = SM.sure_sky(p, top, cnt, rgb, im)
    near = 300 - int(round((SM.SURE_GROW_DEG + 0.3) / SM.DEG))
    assert not s0[near, 2000] and s[near, 2000]                         # the foot of the sky, down to SURE_GROW_DEG
    assert not s[300 - 2, 2000] and not s[300:, 2000].any()            # not the last half degree, never the land
    assert not s[hill + 2:300, 1200].any() and s[hill - 6, 1200]        # the hilltop stays out, the sky over it is in
    assert (s | ~s0).all()                                              # it only grows


def test_a_seam_is_no_skyline_where_the_model_is_sure_of_sky():
    """1.1.1: even_sky took the top of another frame's slab for the skyline; with the model's sure sky the weight
    reaches down to the land."""
    from rover_photogrammetry.ibr import ods
    rgb, label, rng, source, pre, el = _strip_eye()
    w0 = ods.even_sky(rgb.copy(), label)["weight"]
    sure = np.zeros(label.shape, bool)
    sure[el > -1.0] = True
    w1 = ods.even_sky(rgb.copy(), label, sure=sure)["weight"]
    h = w0.shape[0]
    els = 90.0 - (np.arange(h) + 0.5) / h * 180.0
    col = int(1500 / label.shape[1] * w0.shape[1])
    end = lambda w: float(els[np.argmax(w[:, col] < 0.5)])             # noqa: E731 - where the sky weight ends
    assert end(w0) > 14.0                                               # the slab's top edge
    assert end(w1) < 4.0                                                # the land


def test_restore_takes_the_cleaned_sky_for_a_slab_at_the_horizon(tmp_path, monkeypatch):
    """1.1.1: in the fade above the land the frames' colors come back - but not a sure-sky pixel far from the cleaned
    sky (the foot of a slab); hazy land the model calls land stays."""
    m = _stump_model(tmp_path, "L", -0.5)                               # terrain where darker than the sky's 0.6
    m["feature_version"] = 2                                            # the sure sky needs a model of features 2
    monkeypatch.setattr(SM, "load", lambda path=None: m)
    rgb, label, rng, source, pre, el = _strip_eye()
    cleaned = np.full_like(rgb, 200.0)                                  # the sky steps made one smooth sky
    cleaned[label != 2] = rgb[label != 2]
    j = SM.judge(pre, label, rng)
    assert j["sure"][:, 1500 * SM.W // 4096].any()
    out = cleaned.copy()
    SM.restore(out, pre, label, rng, judged=j)
    r = int(np.argmin(np.abs(el - 0.7)))                                # 2.7 deg over the land: in the fade, inside the slab
    assert abs(out[r, 1500, 0] - 200.0) < 8.0                           # the cleaned sky, not the slab's 300
    monkeypatch.setattr(SM, "SURE", False)
    out2 = cleaned.copy()
    SM.restore(out2, pre, label, rng, judged=SM.judge(pre, label, rng))
    assert out2[r, 1500, 0] > 215.0                                     # before: the slab's foot came back


def test_the_model_of_1_dec_has_no_sure_sky(tmp_path, monkeypatch):
    """The sure sky is only for a model trained on features 2; 1.1.2: the model in use is the one of 5 Dec
    (Christian: "Sky model v2: promote because it looks better"), the one of 1 Dec with RPP_SKY_MODEL=1."""
    m = _stump_model(tmp_path, "L", -0.5)
    monkeypatch.setattr(SM, "load", lambda path=None: m)
    rgb, label, rng, source, pre, el = _strip_eye()
    assert SM.judge(pre, label, rng)["sure"] is None and SM.sure_eye(SM.judge(pre, label, rng), label.shape) is None
    monkeypatch.delenv("RPP_SKY_MODEL", raising=False)
    assert SM.MODEL_FILE_2.is_file() and SM.model_file() == SM.MODEL_FILE_2
    monkeypatch.setenv("RPP_SKY_MODEL", "1")
    assert SM.model_file() == SM.MODEL_FILE
    SM._MODEL.clear()
    monkeypatch.delenv("RPP_SKY_MODEL", raising=False)
    monkeypatch.undo()
    m2 = SM.load()
    assert int(m2.get("feature_version", 1)) == 2                       # the packaged model in use has the sure sky


def test_viewer_only_and_publish_passed(tmp_path):
    """1.1.2 (Christian, 5 Dec 2026: "For now the rpv viewer should just show the five minus Sol1454 and show the
    recently updated versions if they pass quality tests")."""
    import json
    from rover_photogrammetry.ibr import single_sites as S
    web = tmp_path / "web"; web.mkdir()
    (web / "panos.json").write_text(json.dumps({"traverse": {"a": 1}, "panos": [{"id": k} for k in ("Sol0052", "Sol0474", "Sol1454", "Sol0009")]}), encoding="utf-8")
    r = S.viewer_only(web, ["Sol0052", "Sol0474", "Sol1965"])
    doc = json.loads((web / "panos.json").read_text(encoding="utf-8"))
    assert [p["id"] for p in doc["panos"]] == ["Sol0052", "Sol0474"] and doc["traverse"] == {"a": 1}
    assert sorted(r["removed"]) == ["Sol0009", "Sol1454"] and r["missing"] == ["Sol1965"]
    before = json.loads((web / "panos_before_viewer_only.json").read_text(encoding="utf-8"))
    assert len(before["panos"]) == 4                                   # the list before, kept once
    S.viewer_only(web, ["Sol0052"])
    assert len(json.loads((web / "panos_before_viewer_only.json").read_text(encoding="utf-8"))["panos"]) == 4
    out = tmp_path / "Sol0052"; out.mkdir()
    assert S.passed_check(out, "Sol0052") == (False, "no model check")
    (out / "Sol0052_model_check.json").write_text(json.dumps({"flags": []}), encoding="utf-8")
    assert S.passed_check(out, "Sol0052") == (True, "no flag")
    (out / "Sol0052_model_check.json").write_text(json.dumps({"flags": ["the terrain has no measured surface"]}), encoding="utf-8")
    assert S.passed_check(out, "Sol0052")[0] is False
    (out / "Sol0052_model_check.json").write_text(json.dumps({"failed": "ValueError: x", "flags": ["the check did not run"]}), encoding="utf-8")
    assert S.passed_check(out, "Sol0052")[0] is False


def test_zcam_rovers_take_the_nearest_good_texture(tmp_path, monkeypatch):
    """1.1.2 (Christian, 5 Dec 2026: "the zcam Rover texture is ugly, so swap out with the nearest sites good texture
    until they are remade"): the donor nearest in sol; a station made again by 1.1.2 keeps its own rover."""
    import json
    from rover_photogrammetry.ibr import rover_swap as RS, single_sites as S
    assert RS.nearest_donor("Sol1968_Z34", ["Sol0052", "Sol1965", "Sol2022"]) == "Sol1965"
    assert RS.nearest_donor("Sol0090_Z34", ["Sol0052", "Sol0474"]) == "Sol0052"
    assert RS.nearest_donor("Sol0263_Z34", ["Sol0052", "Sol0474"]) == "Sol0474"     # 211 against 211: the later one
    assert RS.nearest_donor("Sol0090_Z34", []) is None
    web, out = tmp_path / "web", tmp_path / "out"
    web.mkdir(); out.mkdir()
    (out / "Sol1968_Z34" / "with_rover").mkdir(parents=True)
    (out / "Sol1968_Z34" / "ods.json").write_text(json.dumps({"software": "RPP 1.1.2"}), encoding="utf-8")
    (web / "panos.json").write_text(json.dumps({"panos": [{"id": "Sol1968_Z34", "variants": []}]}), encoding="utf-8")
    monkeypatch.setattr(RS, "good_donor", lambda d: True)
    r = S.zcam_rovers(web, out)
    assert r["changed"] == [] and "made again" in r["skipped"]["Sol1968_Z34"]


def test_rover_swap_matches_the_same_model_turned_and_leaves_a_moved_part():
    """rover_photogrammetry.ibr.rover_swap.match: the same triangles turned and shifted a little are found again; a part moved by
    10 cm (an arm elsewhere) is not."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from rover_photogrammetry.ibr import rover_swap as RS
    rng = np.random.default_rng(1)
    n = 3000
    c = rng.uniform(-1, 1, (n, 3))
    V = np.concatenate([c + rng.normal(0, 0.01, (n, 3)) for _ in range(3)])
    F = np.arange(3 * n).reshape(3, n).T
    R = Rotation.from_rotvec([0.0, 0.0, 0.04]).as_matrix()
    Vd = V @ R.T + [0.003, -0.002, 0.001]
    Vd[F[:200].ravel()] += [0.10, 0.0, 0.0]                    # 200 triangles moved
    m = RS.match(V, F, Vd, F)
    assert (m["idx"][200:] == np.arange(200, n)).mean() > 0.98
    assert (m["idx"][:200] == -1).mean() > 0.9


def test_restore_brings_the_frames_sky_over_a_far_ridge_to_the_cleaned_sky(tmp_path, monkeypatch):
    """Christian, 10 Dec 2026 (Sol2022): "the skyline still has a double appearance" - over a far ridge the mesh does not
    reach, the frames' own darker sky came back between the ridge and the sure sky: a second skyline.  The frames are
    brought to the cleaned sky before they come back; the ridge stays."""
    from rover_photogrammetry.ibr.raycast import LABEL_FAR
    m = _stump_model(tmp_path, "L", -0.5)
    m["feature_version"] = 2
    monkeypatch.setattr(SM, "load", lambda path=None: m)
    rgb, label, rng, source, pre, el = _strip_eye()
    r0, r1 = pre["rows"]
    rgb[:] = 170.0                                                      # the frames' sky: 15 % under the cleaned sky's 200
    rgb[label != LABEL_FAR] = 60.0                                      # the measured ground
    ridge = (el < 1.5) & (el >= -2.0)
    rgb[np.ix_(ridge, np.arange(2500, 3500))] = 60.0                    # a far ridge, no depth, 3.5 deg over the ground
    pre = {"rows": (r0, r1), "rgb": rgb[r0:r1].copy(), "source": pre["source"]}
    cleaned = np.full_like(rgb, 200.0)
    land = (rgb < 100.0).all(axis=2)
    cleaned[land] = rgb[land]

    def run(on):
        monkeypatch.setattr(SM, "GAIN", on)
        out = cleaned.copy()
        rec = SM.restore(out, pre, label, rng, judged=SM.judge(pre, label, rng))
        return out, rec

    off, _ = run(False)
    on, rec = run(True)
    band = (el < 1.9) & (el > 1.6)                                      # just over the ridge
    lvl = lambda o: float(o[np.ix_(band, np.arange(2800, 3200))].mean())   # noqa: E731
    assert lvl(off) < 185.0 and abs(lvl(on) - 200.0) < 6.0              # the second skyline: there before, gone now
    body = (el < 0.5) & (el > -1.5)                                     # the ridge under its top's fade
    assert np.allclose(on[np.ix_(body, np.arange(2800, 3200))], 60.0, rtol=0.02)
    assert np.array_equal(on[label != LABEL_FAR], off[label != LABEL_FAR])       # the measured ground: untouched
    crest = (el < 1.45) & (el > 1.2)                                    # the ridge's own top: at most a few percent
    assert np.allclose(on[np.ix_(crest, np.arange(2800, 3200))], 60.0, rtol=0.2) and float(on[np.ix_((el < 1.1) & (el > 0.9), [3000])].mean()) < 62.0
    step = lambda o: float(np.abs(np.diff(np.log(o[np.ix_(el > 2.2, [3000])][:, 0, 0]))).max())    # noqa: E731
    assert step(on) <= step(off) + 1e-3                                 # no new step in the sky over it
    assert rec["frame_gain"] and rec["frame_gain"]["log_median"] < -0.1
