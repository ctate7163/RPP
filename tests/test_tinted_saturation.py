"""1.1.1 (Christian, 4 Dec 2026, the lavender on the rover deck: "Add a saturation restoration making that white,
meaning restore the approximate clipping in the red and green"): where the detector's red and green saturated under
a brighter blue, the pixel is found within the rover's pixels and made white; the sky is not touched."""
import numpy as np

from rover_photogrammetry.ibr import linear16 as L


def _frame():
    rng = np.random.default_rng(0)
    H, W = 240, 320
    img = np.zeros((H, W, 3), np.float32)
    img[:60] = np.array([14000, 13500, 15500]) * rng.uniform(0.9, 1.3, (60, W, 1))      # sky, blue over red by 1.11
    img[60:140] = np.array([9000, 7000, 6000]) * rng.uniform(0.6, 1.2, (80, W, 1))      # terrain, red
    white = rng.uniform(20000, 62000, (100, W))                                        # the deck: white of any level,
    deck = np.stack([np.minimum(white, 31000), np.minimum(white, 36000), white], -1)   # red and green stopped
    img[140:] = deck
    region = np.zeros((H, W), bool)
    region[140:] = True
    return np.clip(img, 1, 65535).astype(np.uint16), region, white


def test_saturated_deck_is_found_and_the_sky_is_not():
    img, region, white = _frame()
    m, rec = L.tinted_saturation_mask(img, region=region)
    sat = white > 31000 * 1.04                               # blue clearly over the stopped red
    assert rec["pixels"] > 0 and abs(rec["red_level"] - 31000) < 1500
    assert m[140:][sat].mean() > 0.98                        # the saturated deck
    assert not m[:140].any()                                 # sky and terrain: outside the rover's pixels
    assert m[140:][white < 28000].mean() < 0.01              # the unsaturated white stays as it is


def test_nothing_without_saturation():
    img, region, _ = _frame()
    img[140:] = (np.array([20000, 20500, 21000])[None, None] * np.ones((100, 320, 1))).astype(np.uint16)   # white, not saturated
    m, rec = L.tinted_saturation_mask(img, region=region)
    assert rec["pixels"] == 0 and not m.any()


def test_restored_white_takes_the_blue():
    img, region, white = _frame()
    m, _ = L.tinted_saturation_mask(img, region=region)
    out = img.astype(np.float32)
    out[m] = out[m].max(axis=1, keepdims=True)               # what SourceImage.rgb does with saturated pixels
    assert np.allclose(out[m][:, 0], out[m][:, 2]) and np.allclose(out[m][:, 1], out[m][:, 2])


def _flat_field_frame():
    """A deck saturated at a red level that grows toward the frame's edges (the flat field), a black target in it
    blurred into the white, and the sky outside the rover's pixels."""
    rng = np.random.default_rng(1)
    H, W = 300, 400
    yy, xx = np.mgrid[0:H, 0:W]
    r2 = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / (0.25 * (W * W + H * H))
    clip = 24000.0 * (1.0 + 0.55 * r2)                              # the red's level: 24,000 at the center
    white = rng.uniform(1.25, 1.8, (H, W)) * clip                   # the deck's blue, over the stopped red
    img = np.stack([clip * rng.uniform(0.92, 1.0, (H, W)), clip * 1.02, white], -1)   # a noisy plateau (22,100 - 24,800
    #                                                                 at NRF_0052_0671568487's center)
    shade = (r2 > 0.03) & (r2 < 0.2)                                # the deck saturated at the center and beyond
    img[shade] = img[shade] * np.array([0.5, 0.5, 0.5]) * np.array([1.0, 1.0, 0.62])      # r^2 0.2; shade between
    target = (np.hypot(xx - 200, yy - 150) < 14).astype(np.float32)
    import cv2
    a = cv2.GaussianBlur(target, (0, 0), 1.5)[..., None]          # the target's rim: white blended with black
    img = img * (1 - a) + np.array([900.0, 900.0, 900.0]) * a
    region = np.ones((H, W), bool)
    return np.clip(img, 1, 65535).astype(np.uint16), region, target > 0, a[..., 0], shade


def test_level_follows_the_flat_field():
    """4 Dec 2026, evening: one level for the frame left the center of NRF_0052_0671568487 blue-violet (its red
    stops lower there); the level by r^2 finds it."""
    img, region, target, a, shade = _flat_field_frame()
    keep = (L.TINT_RADIAL, L.TINT_CORE_CANDIDATES, L.TINT_FRINGE_PX, L.TINT_SPECKLE, L.TINT_LEVEL)
    try:                                                          # the radial level alone, at the old margin (0.93)
        L.TINT_RADIAL, L.TINT_CORE_CANDIDATES, L.TINT_FRINGE_PX, L.TINT_SPECKLE, L.TINT_LEVEL = True, False, 0, False, 0.93
        m, rec = L.tinted_saturation_mask(img, region=region)
        assert "red_level_by_r2" in rec
        lv = rec["red_level_by_r2"]["level"]
        assert lv[0] < lv[-1] and all(b >= a_ for a_, b in zip(lv, lv[1:]))
        deck = (a < 0.02) & ~shade
        assert m[deck].mean() > 0.97
        L.TINT_RADIAL = False                                     # one level: the high edges set it over the center
        m1, _ = L.tinted_saturation_mask(img, region=region)
        assert m1[deck].mean() < m[deck].mean()
    finally:
        L.TINT_RADIAL, L.TINT_CORE_CANDIDATES, L.TINT_FRINGE_PX, L.TINT_SPECKLE, L.TINT_LEVEL = keep


def test_blue_rim_of_a_dark_target_is_white_too():
    img, region, target, a, shade = _flat_field_frame()
    m, rec = L.tinted_saturation_mask(img, region=region)
    rim = (a > 0.15) & (a < 0.85)
    R, B = img[..., 0].astype(float), img[..., 2].astype(float)
    assert (B[rim] > 1.12 * R[rim]).mean() > 0.9                 # the rim is blue before
    assert m[rim].mean() > 0.9 and rec.get("fringe", 0) > 0
    assert not m[a > 0.995].any()                                # the black target itself is not touched


def test_too_few_candidates_is_no_saturation():
    """FLF_0052_0671563995: a few hundred blue rim pixels where the rover mask runs into a near-neutral sky are no
    saturation; nothing is made white."""
    rng = np.random.default_rng(2)
    H, W = 400, 600
    img = np.zeros((H, W, 3), np.float32)
    img[:] = np.array([12000, 11800, 12300]) * rng.uniform(0.95, 1.05, (H, W, 1))    # a near-neutral sky
    region = np.zeros((H, W), bool)
    region[:300] = True                                                             # the rover (dark) above it ...
    img[:300] = np.array([1500, 1400, 1300])
    img[299, 100:250] = np.array([10000, 10200, 11800])                             # ... and a blue rim in the sky
    m, rec = L.tinted_saturation_mask(np.clip(img, 1, 65535).astype(np.uint16), region=region)
    assert rec["pixels"] == 0 and not m.any()
