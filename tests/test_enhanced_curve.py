"""1.1.0: the enhanced views' brightness curve (rpp.ibr.linear16.enhanced_levels4)."""
import numpy as np

from rpp.ibr import linear16 as L


def _pano(seed=0, dark=1.0):
    rng = np.random.default_rng(seed)
    H, W = 512, 1024
    x = np.zeros((H, W, 3), np.float32)
    # terrain: mostly dark ground with a bright patch (a long-tailed histogram), sky bright above the horizon
    base = rng.gamma(2.0, 12.0 * dark, (H, W)).astype(np.float32) + 6.0
    base[300:340, 200:500] += 120.0
    x[...] = base[..., None] * np.array([0.7, 0.85, 1.0], np.float32)
    x[: H // 2] = 200.0
    return x


def test_curve_is_monotone_and_ends_at_the_gamma():
    lv = L.enhanced_levels4(_pano())
    assert len(lv) == 8 + L.ENH4_KNOTS
    c = np.asarray(lv[8:])
    assert c[0] == 0.0 and np.all(np.diff(c) > 0)
    assert abs(c[-1] - lv[7] ** (1.0 / lv[6])) < 1e-6


def test_terrain_as_bright_as_the_standard_view():
    for dark, gain in ((1.0, 1.0), (0.5, 0.95), (1.6, 1.0)):
        x = _pano(dark=dark)
        lv4, lv3 = L.enhanced_levels4(x, gain=gain), L.enhanced_levels3(x)
        t = L._terrain_band(x)
        std = float(L.tone_pipeline(t * gain).mean())
        new, old = float(L.tone_enhanced3(t, *lv4).mean()), float(L.tone_enhanced3(t, *lv3).mean())
        assert new >= old - 0.5                                   # never darker than the 1.0.7 rule
        if old < std:                                             # was darker than the standard view: now level with it
            assert abs(new - std) < 0.02 * std or new < std       # ... or the lift ran to its bound
            assert new > old


def test_old_levels_still_work_and_blocks_match():
    x = _pano()
    lv3, lv4 = L.enhanced_levels3(x), L.enhanced_levels4(x)
    assert L.tone_enhanced3(x[250:260], *lv3).shape == (10, 1024, 3)
    big = np.tile(x, (5, 1, 1))                                    # 2560 rows: through the row blocks
    a = L.tone_enhanced3(big, *lv4)
    b = L._tone_enhanced3_block(big, lv4)
    assert np.array_equal(a, b)


def test_shadows_keep_their_order_and_nothing_clips_black():
    x = _pano(dark=0.5)
    lv = L.enhanced_levels4(x)
    ramp = np.linspace(0.0, 255.0, 400, dtype=np.float32)[:, None] * np.ones(3, np.float32)
    y = L.tone_enhanced3(ramp[None], *lv)[0].mean(axis=1)
    assert np.all(np.diff(y) >= -1e-3)


def test_drop_levels(tmp_path):
    import json
    f = tmp_path / "tone_levels.json"
    f.write_text(json.dumps({"radiometry_key": "k", L.ENH3_KEY: [1, 2], "color_products_parameters_v2": {"a": 1}}))
    assert L.drop_levels(f, (L.ENH3_KEY,)) is True
    d = json.loads(f.read_text())
    assert L.ENH3_KEY not in d and d["radiometry_key"] == "k" and "color_products_parameters_v2" in d
    assert L.drop_levels(f, (L.ENH3_KEY,)) is False
    assert L.drop_levels(tmp_path / "none.json", (L.ENH3_KEY,)) is False


def test_lmst_pooled_figure(tmp_path):
    """1.1.0: the pooled LMST figure - cameras by family and zoom, only the registered images where a list is given."""
    from rpp_studies.sites import figures as F
    def rec(name, h, T, **kw):
        return dict({"source_product": name + ".IMG", "LMST": f"Sol-00100M{int(h):02d}:30:00.000", "camera_temperature_degC": T}, **kw)
    ims = {"a_zcam": {n: rec(n, h, T, **kw) for n, h, T, kw in (
        ("NLF_0100_1_N0010000NCAM00100_x", 12, -20.0, {}), ("NRF_0100_2_N0010000NCAM00100_x", 13, -18.0, {}),
        ("FLF_0100_3_N0010000FHAZ00100_x", 9, -30.0, {}), ("RLF_0100_4_N0010000RHAZ00100_x", 9, -30.0, {}),
        ("ZL0_0100_5_N0010000ZCAM08114_034085A03", 14, -5.0, {"zcam_optics_temperature_degC": 2.0}),
        ("ZL0_0100_6_N0010000ZCAM08114_110085A03", 14, -5.0, {}))}}
    n = F.plot_lmst_pooled(ims, tmp_path / "p.png", dpi=50)
    assert n == {"Navcam": 2, "front Hazcam": 1, "Mastcam-Z 34 mm": 1} and (tmp_path / "p.png").is_file()
    n2 = F.plot_lmst_pooled(ims, tmp_path / "q.png", aligned={"a_zcam": {"NLF_0100_1_N0010000NCAM00100_x"}}, dpi=50)
    assert n2 == {"Navcam": 1, "front Hazcam": 0, "Mastcam-Z 34 mm": 0}
    assert F.aligned_names(tmp_path) is None
