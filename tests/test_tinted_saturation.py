"""1.1.1 (Christian, 4 Dec 2026, the lavender on the rover deck: "Add a saturation restoration making that white,
meaning restore the approximate clipping in the red and green"): where the detector's red and green saturated under
a brighter blue, the pixel is found within the rover's pixels and made white; the sky is not touched."""
import numpy as np

from rpp.ibr import linear16 as L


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
