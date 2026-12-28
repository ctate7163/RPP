"""1.1.5.dev26 / dev24 bundle e (Christian, 17 Dec 2026, Belva Sol0797: a black ellipse high in the sky): the render's
sky fit fell through 0 where the frames saw only a low band of sky, and the clean-sky step left the 0 pixels black."""
import json

import numpy as np


def _station(tmp_path, alpha_value=255):
    from rover_photogrammetry.ibr import sky as S
    d = tmp_path / "Sol0797"
    d.mkdir()
    ah, aw = S.SKY_ALPHA_SHAPE
    model = np.full((180, 360, 3), 15000.0, np.float32)
    alpha = np.zeros((ah, aw), np.uint8)
    alpha[: ah // 2 - 20] = alpha_value                          # the clean sky reaches the upper sky
    np.savez_compressed(d / f"Sol0797_{S.SKY_NAME}", model=model, alpha=alpha,
                        gain=np.zeros((ah, aw), np.float16), record=json.dumps({"version": S.SKY_VERSION}))
    (d / S.SETTINGS_FILE).write_text(json.dumps({"sky": S.SKY_VERSION}), encoding="utf-8")
    return d


def test_clean_sky_fills_a_hole_left_at_zero(tmp_path):
    from rover_photogrammetry.ibr import sky as S
    d = _station(tmp_path)
    H, W = 512, 1024
    eye = np.full((H, W, 3), 12000, np.uint16)
    eye[60:110, 700:900] = 0                                     # the hole, el 51-69
    eye[H // 2 + 10:] = 3000                                     # the ground (no clean sky there)
    eye[H // 2 + 20: H // 2 + 30, 10:20] = 0                     # a 0 pixel under the horizon: not the sky's to fill
    S._SKY.clear()
    out = S.clean_sky(d, eye.copy())
    assert (out[60:110, 700:900] > 14000).all()                 # filled with the smooth sky, not black
    assert (out[H // 2 + 20: H // 2 + 30, 10:20] == 0).all()     # outside the clean sky nothing changes
    assert np.array_equal(out[H // 2 + 10:], np.where(eye[H // 2 + 10:] == 0, 0, eye[H // 2 + 10:]))


def test_clean_sky_leaves_an_eye_without_holes_as_before(tmp_path):
    """The rule is only for 0 pixels: a sky with none is cleaned exactly as before (half alpha: the blend)."""
    from rover_photogrammetry.ibr import sky as S
    d = _station(tmp_path, alpha_value=128)
    eye = np.full((512, 1024, 3), 12000, np.uint16)
    S._SKY.clear()
    out = S.clean_sky(d, eye.copy())
    a = 128 / 255.0
    want = np.rint(12000 * (1 - a) + 15000 * a)
    assert abs(float(out[50, 500, 0]) - want) <= 2              # the blend of before
    eye[50:60, 500:510] = 0
    S._SKY.clear()
    out2 = S.clean_sky(d, eye.copy())
    assert (out2[50:60, 500:510] > 14000).all()                  # a hole under a half alpha takes the sky in full
    assert abs(float(out2[100, 100, 0]) - want) <= 2


def test_the_sky_fit_stays_within_the_sky_it_was_fitted_to():
    """Frames that see the sky to 56 deg in most azimuths but only to 30 deg over az 245-336, with darker top rows:
    with the bound the fit is nowhere darker than its samples' 1st percentile less 0.1 (log) nor brighter than their
    99.9th plus 0.1, in any channel; without it, the same scene leaves that range."""
    from rover_photogrammetry.ibr import ods as O
    from rover_photogrammetry.ibr.raycast import LABEL_FAR, LABEL_MESH

    def scene():
        H, W = 360, 720
        el = 90.0 - (np.arange(H)[:, None] + 0.5) / H * 180.0
        az = (np.arange(W)[None, :] + 0.5) / W * 360.0
        elw, azw = np.broadcast_to(el, (H, W)), np.broadcast_to(az, (H, W))
        label = np.where(elw > 2.0, LABEL_FAR, LABEL_MESH).astype(np.uint8)
        top = np.where((azw > 245) & (azw < 336), 30.0, 56.0)
        base = 14000.0 * (1 + 0.6 * np.exp(-np.maximum(elw, 0) / 6.0)) * (1 - 0.7 * np.clip(1 - (top - elw) / 6.0, 0, 1) ** 2)
        rgb = np.stack([base * 1.1, base, base * 0.85], axis=-1)
        rgb[elw <= 2.0] = 4000.0
        seen = (elw <= 2.0) | (elw < top)
        rgb[~seen] = 0
        return rgb.astype(np.uint16), label, np.where(seen, 0, -1).astype(np.int16), elw, seen

    keep = O.SKY_FIT_RANGE
    try:
        res = {}
        for on in (False, True):
            O.SKY_FIT_RANGE = on
            rgb, label, source, elw, seen = scene()
            y = np.log1p(rgb[seen & (elw > 8.0)].astype(float))
            lo = np.percentile(y, O.SKY_FIT_RANGE_PCT[0], axis=0) - O.SKY_FIT_RANGE_LOG - 0.02
            hi = np.percentile(y, O.SKY_FIT_RANGE_PCT[1], axis=0) + O.SKY_FIT_RANGE_LOG + 0.02
            assert O.skyline_sky(rgb, label, source)
            fit = np.log1p(rgb[elw > 10.0].astype(float))
            res[on] = bool(((fit < lo) | (fit > hi)).any())
        assert res[True] is False
    finally:
        O.SKY_FIT_RANGE = keep


def test_dark_slab_on_the_ridge_is_cleaned_far_hills_are_not():
    """Belva Sol0797 az 280-310: a frame's gray, sky-colored, untextured slab standing 6 deg above the measured
    ridge is sky; a red far hill beside it, and a gray piece where the measured land does not reach the horizon
    (the rover hides it), are left alone."""
    from rover_photogrammetry.ibr import sky as S
    ah, aw = 360, 720
    el = 90.0 - (np.arange(ah)[:, None] + 0.5) / ah * 180.0
    az = (np.arange(aw)[None, :] + 0.5) / aw * 360.0
    elw, azw = np.broadcast_to(el, (ah, aw)), np.broadcast_to(az, (ah, aw))
    ms = np.stack([np.full((ah, aw), 18000.0), np.full((ah, aw), 17000.0), np.full((ah, aw), 20000.0)], axis=-1).astype(np.float32)
    es = ms.copy()
    surface = elw < 4.0                                          # the ridge measured to 4 deg ...
    surface[:, (az[0] > 100) & (az[0] < 140)] = elw[:, (az[0] > 100) & (az[0] < 140)] < -20.0   # ... but behind the rover
    slab = (azw > 280) & (azw < 300) & (elw > 5) & (elw < 11)
    es[slab] *= 0.6                                              # a gray slab of sky
    hill = (azw > 320) & (azw < 330) & (elw > 4) & (elw < 9)
    es[hill] = es[hill] * np.array([0.5, 0.55, 0.85])            # a far hill: darker and redder (BGR)
    hidden = (azw > 110) & (azw < 130) & (elw > 1) & (elw < 8)
    es[hidden] *= 0.6                                            # gray, but over land the rover hides
    lr = np.log(es / ms).mean(axis=2)
    share = np.zeros((ah, aw), np.float32)
    out = S._dark_slabs(es, ms, lr, share, surface)
    assert out[slab].mean() > 0.95
    assert not out[hill].any()
    assert not out[hidden].any()
    assert not out[surface].any()


def test_dark_slab_rule_leaves_hazy_far_hills():
    """SKY_VERSION 9 (Van Zyl Sol0052 az 150-240, Seitah Overlook Sol0116, 20 Dec 2026): far hills in the haze are
    sky-colored and smooth like a slab, but as dark as land and low over the measured land - they are not slabs, and a
    slab beside them does not grow into them; the slab itself is still cleaned."""
    from rover_photogrammetry.ibr import sky as S
    ah, aw = 360, 720
    el = 90.0 - (np.arange(ah)[:, None] + 0.5) / ah * 180.0
    az = (np.arange(aw)[None, :] + 0.5) / aw * 360.0
    elw, azw = np.broadcast_to(el, (ah, aw)), np.broadcast_to(az, (ah, aw))
    ms = np.stack([np.full((ah, aw), 18000.0), np.full((ah, aw), 17000.0), np.full((ah, aw), 20000.0)], axis=-1).astype(np.float32)
    es = ms.copy()
    surface = elw < 0.5
    hill = (azw > 150) & (azw < 240) & (elw >= 0.5) & (elw < 4.5)            # a hazy far ridge, 4 deg over the land
    es[hill] *= 0.62                                                          # 0.48 log darker, the sky's own color
    slab = (azw > 200) & (azw < 215) & (elw >= 5.5) & (elw < 14.0)            # a frame's gray slab over it (a degree of sky between: joined to the hill's smooth part they would be one piece)
    es[slab] *= 0.85
    lr = np.log(es / ms).mean(axis=2)
    share = np.zeros((ah, aw), np.float32)
    share[(azw > 150) & (azw < 240) & (elw >= 0.5) & (elw < 2.5)] = 0.5      # the ridge's lower part has detail
    out = S._dark_slabs(es, ms, lr, share, surface)
    assert out[slab].mean() > 0.95
    assert out[hill].mean() < 0.01
    assert S.SKY_VERSION == 12
