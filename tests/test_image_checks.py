"""1.1.3: measured image checks (rpp.ibr.image_checks), moved from rpi."""
import numpy as np

from rpp.ibr import image_checks as ic


def _scene(blob=True, hill=True, W=1440, H=720):
    deg = 360.0 / W
    el = 90.0 - (np.arange(H) + 0.5) * deg
    img = np.zeros((H, W, 3), np.float32)
    sky_col = np.array([0.85, 0.75, 0.80], np.float32)            # BGR lavender
    img[:] = sky_col * (1.0 - 0.002 * np.clip(el, 0, 90))[:, None, None]
    land = np.broadcast_to((el < 0)[:, None], (H, W)).copy()
    img[land] = (0.35, 0.40, 0.55)
    sky = ~land
    if hill:                                                     # a far hill rising from the horizon (no surface behind it)
        x = np.arange(W)
        top = 4.0 * np.exp(-((x - 400) / 40.0) ** 2)
        m = (el[:, None] >= 0) & (el[:, None] < top[None, :])
        img[m] = (0.45, 0.50, 0.62)
    if blob:                                                     # a patch hanging 6 deg up
        yy, xx = np.mgrid[0:H, 0:W]
        m = ((xx - 1000) / 12.0) ** 2 + ((yy - (90 - 6) / deg) / 5.0) ** 2 < 1
        img[m] = (0.55, 0.55, 0.62)
    painted = sky.copy()
    painted[img.sum(-1) < 2.0] = False                           # the sky step keeps the hill and the patch
    return img, sky, deg, painted


def test_a_patch_hanging_in_the_sky_is_flagged_and_a_far_hill_is_not():
    img, sky, deg, painted = _scene()
    r = ic.sky_blobs(img, sky, deg, 0.0, painted)
    assert len(r["flags"]) == 1 and "hangs in the sky" in r["flags"][0]
    f = [b for b in r["darker"] if b["floating"]]
    assert len(f) == 1 and abs(f[0]["azimuth_deg"] - 250.0) < 2 and abs(f[0]["elevation_deg"] - 6.0) < 1


def test_a_clean_sky_has_no_flag():
    img, sky, deg, painted = _scene(blob=False)
    assert ic.sky_blobs(img, sky, deg, 0.0, painted)["flags"] == []


def test_saturation_zones():
    H, W = 180, 360
    a = np.full((H, W, 3), 30000, np.uint16)
    sky = np.zeros((H, W), bool)
    sky[:80] = True
    a[150:160, :50] = 65535                                     # clipped ground
    r = ic.saturation(a, sky, 1.0)
    assert r["ground"] > 0 and r["sky"] == 0 and r["flags"]
